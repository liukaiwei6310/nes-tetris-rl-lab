r"""
watch_planner_play.py (v5)

User observation: only piece 0 appeared to visibly move left/right on
screen; later pieces looked like they stayed at their spawn column. This
COULD be a real regression (taps not registering past the first piece --
which would echo the down-hold quirk found earlier) or it could just be
the throttled rendering (every 4th frame) making a real shift look like
an invisible jump. Rather than trust what's visible on screen, this
version computes the actual landed column from a board diff (same method
calibrate_piece_columns.py used) and compares it against the planner's
target_col for every piece, printing an explicit MATCH/MISMATCH -- so
this is settled with data, not visual impression.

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
    print("prev_board:")
    print(ascii_board(prev_board))
    print("board at give-up:")
    print(ascii_board(read_board(env)))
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
            if actual_landed_col == target_col:
                print(f"[piece {placed}] landed_col={actual_landed_col}  MATCH (planner asked for {target_col})")
            else:
                mismatches += 1
                print(f"[piece {placed}] landed_col={actual_landed_col}  *** MISMATCH *** planner asked for {target_col} "
                      f"-- movement did NOT reach the intended column")

        board = new_board
        info = latest_info
        placed += 1

    env.close()
    cv2.destroyAllWindows()
    print(f"\nDone. Placed {placed} pieces, {mismatches} landed-column mismatches out of pieces that had a target.")
    if mismatches > 0:
        print("Mismatches confirm lateral movement is genuinely failing for some pieces -- not just a rendering illusion.")
    else:
        print("No mismatches -- every piece landed exactly where the planner intended. If it still LOOKED like only")
        print("piece 0 moved, that's the throttled rendering (every 4th frame) making fast jumps hard to see, not a bug.")


if __name__ == "__main__":
    main()
