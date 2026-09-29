r"""
watch_planner_play.py (v6)

v5's MATCH/MISMATCH data was decisive: every mismatch landed exactly at
the piece's own spawn column (movement had zero effect), and every match
was either piece 0, the piece right after a reset, or a delta=0 piece
(nothing was attempted). That's the signature of taps being sent during
the post-lock ARE (entry delay) -- the few frames after a piece locks
before the NEW piece has actually spawned and become controllable. We
already saw evidence of this delay directly: current_piece stayed frozen
on the old piece for ~6 frames after a lock in an earlier diagnostic.
Only piece 0 (no preceding lock) and the piece right after a reset (same
reason) skip the problem.

Fix: after detecting a lock, wait (sending NOOP) until current_piece
actually changes away from the piece that just locked, THEN plan and
execute movement for the genuinely-spawned new piece.

Usage (PowerShell):
    python watch_planner_play.py --rom "C:\Users\liuka\Downloads\Tetris (USA).nes" --pieces 20
"""

import argparse

import cv2
import numpy as np

from wrappers import GymCompatEnv
import board_reader
import placement_search


PIECE_SPAWN_COLUMN = {
    "I": 3,
    "J": 4,
    "L": 4,
    "O": 4,
    "S": 4,
    "T": 4,
    "Z": 4,
}


def piece_letter(piece_code):
    if piece_code is None:
        return None
    return piece_code[0]


def build_raw_env(rom_path):
    import gym_tetris
    from gym_tetris.actions import SIMPLE_MOVEMENT
    from nes_py.wrappers import JoypadSpace

    try:
        env = gym_tetris.make("TetrisA-v0", rom_path=rom_path)
    except TypeError:
        env = gym_tetris.make("TetrisA-v0")

    env = JoypadSpace(env, SIMPLE_MOVEMENT)
    env = GymCompatEnv(env)
    return env, SIMPLE_MOVEMENT


def find_action(movement_list, combo):
    for i, c in enumerate(movement_list):
        if c == combo:
            return i
    raise ValueError(f"Couldn't find action {combo} in {movement_list}")


def read_board(env):
    return board_reader.read_board(env.unwrapped.ram)


def ascii_board(board):
    return "\n".join("".join("#" if cell else "." for cell in row) for row in board)


def generate_no_rotation(board, piece_letter_):
    all_candidates = placement_search.generate_all_placements(board, piece_letter_)
    return [p for p in all_candidates if p.rotation_index == 0]


def best_no_rotation(board, piece_letter_, next_letter=None):
    candidates = generate_no_rotation(board, piece_letter_)
    if not candidates:
        return None
    if next_letter is None:
        return max(candidates, key=placement_search.score_placement)

    best, best_score = None, float("-inf")
    for cand in candidates:
        follow_ups = generate_no_rotation(cand.resulting_board, next_letter)
        lookahead = max((placement_search.score_placement(f) for f in follow_ups), default=float("-inf"))
        combined = placement_search.score_placement(cand) + 0.7 * lookahead
        if combined > best_score:
            best_score = combined
            best = cand
    return best


def render(env, scale=3, every=4, _counter=[0]):
    _counter[0] += 1
    if _counter[0] % every != 0:
        return
    frame = getattr(env.unwrapped, "screen", None)
    if frame is None:
        return
    bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    bgr = cv2.resize(bgr, (bgr.shape[1] * scale, bgr.shape[0] * scale), interpolation=cv2.INTER_NEAREST)
    cv2.imshow("Planner (rotation disabled)", bgr)
    cv2.waitKey(1)


def tap(env, action, noop_action):
    env.step(action)
    render(env)
    result = env.step(noop_action)
    render(env)
    return result


def execute_placement(env, target_col, spawn_col, right_action, left_action, noop_action):
    delta = target_col - spawn_col
    direction_action = right_action if delta > 0 else left_action
    for _ in range(abs(delta)):
        tap(env, direction_action, noop_action)


def wait_for_new_piece(env, old_piece_code, noop_action, max_wait=30):
    """Sends NOOP until current_piece actually changes away from
    old_piece_code (the piece that just locked), confirming the new piece
    has genuinely spawned and is controllable. This is the ARE delay we
    saw directly in earlier diagnostics (~6 frames). Returns (info, died)."""
    for _ in range(max_wait):
        obs, reward, terminated, truncated, info = env.step(noop_action)
        render(env)
        if terminated or truncated:
            return info, True
        if info.get("current_piece") != old_piece_code:
            return info, False
    # Didn't change within budget -- return whatever we have; this would
    # be worth investigating directly if it ever actually happens, since
    # ~6 frames of ARE was the observed norm.
    return info, False


def drop_until_locked(env, prev_board, down_action, max_steps=1000):
    for step in range(max_steps):
        obs, reward, terminated, truncated, info = env.step(down_action)
        render(env)
        if terminated or truncated:
            return None, None, info, True
        new_board = read_board(env)
        if not np.array_equal(new_board, prev_board):
            diff = np.argwhere(new_board & ~prev_board)
            return new_board, diff, info, False

    print("\n--- STALL DIAGNOSTICS ---")
    print(ascii_board(prev_board))
    print("--- END DIAGNOSTICS ---\n")
    return None, None, None, False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rom", type=str, required=True)
    parser.add_argument("--pieces", type=int, default=200)
    parser.add_argument("--max-down-steps", type=int, default=1000)
    args = parser.parse_args()

    env, movement_list = build_raw_env(args.rom)
    right_action = find_action(movement_list, ["right"])
    left_action = find_action(movement_list, ["left"])
    down_action = find_action(movement_list, ["down"])
    noop_action = find_action(movement_list, ["NOOP"])

    obs, info = env.reset()
    board = read_board(env)
    render(env, every=1)
    # No wait needed here -- the very first piece of a life is already
    # controllable immediately, per v5's data (piece 0 and the piece right
    # after a reset both matched with no wait at all).

    placed = 0
    mismatches = 0

    while placed < args.pieces:
        piece_code = info.get("current_piece")
        next_code = info.get("next_piece")
        letter = piece_letter(piece_code)
        next_letter = piece_letter(next_code)

        if letter not in PIECE_SPAWN_COLUMN:
            print(f"[piece {placed}] unknown piece letter '{letter}' from code '{piece_code}' -- stopping")
            break

        placement = best_no_rotation(board, letter, next_letter)
        target_col = None
        if placement is None:
            print(f"[piece {placed}] no legal no-rotation placement found for '{letter}' -- board likely topped out")
        else:
            spawn_col = PIECE_SPAWN_COLUMN[letter]
            target_col = placement.target_col
            print(f"[piece {placed}] {piece_code} (next={next_code}) spawn_col={spawn_col} -> target_col={target_col} "
                  f"delta={target_col - spawn_col} lines_cleared={placement.lines_cleared}")
            execute_placement(env, target_col, spawn_col, right_action, left_action, noop_action)

        new_board, diff, latest_info, died = drop_until_locked(env, board, down_action, args.max_down_steps)

        if died:
            print(f"[piece {placed}] game over, resetting. Total pieces placed this life: {placed}")
            obs, info = env.reset()
            board = read_board(env)
            continue

        if new_board is None:
            print(f"[piece {placed}] anomaly: piece never locked -- stopping")
            break

        if target_col is not None and diff is not None and len(diff) > 0:
            actual_landed_col = int(diff[:, 1].min())
            status = "MATCH" if actual_landed_col == target_col else "*** MISMATCH ***"
            if actual_landed_col != target_col:
                mismatches += 1
            print(f"[piece {placed}] landed_col={actual_landed_col}  {status} (planner asked for {target_col})")

        board = new_board
        locked_piece_code = latest_info.get("current_piece")  # the piece that just locked
        placed += 1

        # v6 fix: wait out the ARE delay before the NEXT loop iteration
        # reads piece_code/next_code and plans movement for it.
        info, died = wait_for_new_piece(env, locked_piece_code, noop_action)
        if died:
            print(f"[piece {placed}] game over during ARE wait, resetting.")
            obs, info = env.reset()
            board = read_board(env)

    env.close()
    cv2.destroyAllWindows()
    print(f"\nDone. Placed {placed} pieces, {mismatches} landed-column mismatches.")


if __name__ == "__main__":
    main()
