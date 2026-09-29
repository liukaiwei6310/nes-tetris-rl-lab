r"""
watch_planner_play.py (v4)

minimal_repro.py's step-budget test proved: 'down' needs to be held
continuously to work at all (v3's tap-based down caused piece 0 to move
NOT AT ALL, worse than v1/v2). Soft-drop's fast speed only ever engaged on
the very first press of the whole episode; every piece after that falls
at slow, un-accelerated NES gravity instead -- still real progress, just
slow (piece 1 took 826 frames, piece 2 took 731, both well under 1000).
Chasing why the acceleration doesn't re-engage isn't worth it right now;
the pragmatic fix is continuous-hold 'down' (confirmed to work) with a
generous step budget instead of assuming fast soft-drop speed.

Still true from v2/v3:
  - ROTATION IS DELIBERATELY DISABLED. Only default spawn-orientation
    placements are made.
  - PIECE_SPAWN_COLUMN verified via build_column_table.py (100% agreement).
  - left/right still use tap-with-release (that fix WAS correct and
    confirmed by calibrate_piece_columns.py's clean +/-1-per-tap results).
  - Diagnostics (ASCII board + current_piece/next_piece trace) still fire
    on a genuine stall.

Usage (PowerShell):
    python watch_planner_play.py --rom "C:\Users\liuka\Downloads\Tetris (USA).nes" --pieces 20 --max-down-steps 1000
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
    """Only redraws every `every` calls -- v1-v3 redrew on literally every
    single frame, including all 700+ slow-gravity frames per piece, which
    is unnecessary and was a candidate suspect for the stalls (turned out
    not to be the cause, but there's no reason to keep hammering the
    window that hard now that pieces take hundreds of frames to fall)."""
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
    """v4: back to continuous-hold down (confirmed to work, just slow
    after the first piece of the episode)."""
    trace_sample = []
    for step in range(max_steps):
        obs, reward, terminated, truncated, info = env.step(down_action)
        render(env)
        if step % 100 == 0:
            trace_sample.append((step, info.get("current_piece")))
        if terminated or truncated:
            return None, info, True
        new_board = read_board(env)
        if not np.array_equal(new_board, prev_board):
            return new_board, info, False

    print("\n--- STALL DIAGNOSTICS (v4) ---")
    print("prev_board:")
    print(ascii_board(prev_board))
    print(f"\ncurrent_piece sampled every 100 steps over {max_steps} steps:")
    for step, cur in trace_sample:
        print(f"  step={step:4d} current_piece={cur!r}")
    print("\nboard at give-up:")
    print(ascii_board(read_board(env)))
    print("--- END DIAGNOSTICS ---\n")
    return None, None, False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rom", type=str, required=True)
    parser.add_argument("--pieces", type=int, default=200)
    parser.add_argument("--max-down-steps", type=int, default=1000,
                         help="Per-piece frame budget for the down-hold. Slow normal gravity after the first "
                              "piece can take 700-900+ frames on an empty-ish board, so this needs headroom.")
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

    while placed < args.pieces:
        piece_code = info.get("current_piece")
        next_code = info.get("next_piece")
        letter = piece_letter(piece_code)
        next_letter = piece_letter(next_code)

        if letter not in PIECE_SPAWN_COLUMN:
            print(f"[piece {placed}] unknown piece letter '{letter}' from code '{piece_code}' -- stopping")
            break

        placement = best_no_rotation(board, letter, next_letter)
        if placement is None:
            print(f"[piece {placed}] no legal no-rotation placement found for '{letter}' -- board likely topped out")
        else:
            spawn_col = PIECE_SPAWN_COLUMN[letter]
            print(f"[piece {placed}] {piece_code} (next={next_code}) spawn_col={spawn_col} -> target_col={placement.target_col} "
                  f"delta={placement.target_col - spawn_col} lines_cleared={placement.lines_cleared}")
            execute_placement(env, placement.target_col, spawn_col, right_action, left_action, noop_action)

        new_board, latest_info, died = drop_until_locked(env, board, down_action, args.max_down_steps)

        if died:
            print(f"[piece {placed}] game over, resetting. Total pieces placed this life: {placed}")
            obs, info = env.reset()
            board = read_board(env)
            continue

        if new_board is None:
            print(f"[piece {placed}] anomaly: piece never locked even within {args.max_down_steps} steps -- stopping")
            break

        board = new_board
        info = latest_info
        placed += 1

    env.close()
    cv2.destroyAllWindows()
    print(f"\nDone. Placed {placed} pieces (rotation disabled -- this only tests spawn-column + tap execution).")


if __name__ == "__main__":
    main()
