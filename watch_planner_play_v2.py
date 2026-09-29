r"""
watch_planner_play.py

Lets you watch placement_search.py's planner actually play, using ONLY the
pieces of this pipeline that are verified so far:

  - info['current_piece'] / info['next_piece']  (verified reliable, see
    verify_piece_ram.py results)
  - board_reader.py's locked-stack read + lock detection via board diff
  - PIECE_SPAWN_COLUMN below (verified 100% agreement per piece, see
    build_column_table.py)
  - discrete left/right TAPS with a NOOP release frame between each

ROTATION IS DELIBERATELY DISABLED (see v1 docstring reasoning -- kept
below). This only ever places pieces in their default spawn orientation.

v2: the first run stalled specifically on the piece immediately after a
successful placement, and specifically when target_col == spawn_col (zero
taps). Rather than guess why, this version instruments drop_until_locked
to print an ASCII board snapshot and a frame-by-frame trace of
info['current_piece'] whenever a stall happens, so the actual cause shows
up in the output instead of staying a mystery.

Usage (PowerShell):
    python watch_planner_play.py --rom "C:\Users\liuka\Downloads\Tetris (USA).nes" --pieces 100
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
    lines = []
    for row in board:
        lines.append("".join("#" if cell else "." for cell in row))
    return "\n".join(lines)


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


def render(env, scale=3):
    frame = getattr(env.unwrapped, "screen", None)
    if frame is None:
        return
    bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    bgr = cv2.resize(bgr, (bgr.shape[1] * scale, bgr.shape[0] * scale), interpolation=cv2.INTER_NEAREST)
    cv2.imshow("Planner (rotation disabled)", bgr)
    cv2.waitKey(1)


def execute_placement(env, target_col, spawn_col, right_action, left_action, noop_action):
    delta = target_col - spawn_col
    direction_action = right_action if delta > 0 else left_action
    for _ in range(abs(delta)):
        env.step(direction_action)
        render(env)
        env.step(noop_action)
        render(env)


def drop_until_locked(env, prev_board, down_action, max_steps=80):
    """Returns (new_board, latest_info, died). new_board is None on
    anomaly (never locked) -- in that case, prints diagnostics instead of
    just reporting failure, so the actual cause is visible."""
    trace = []
    for step in range(max_steps):
        obs, reward, terminated, truncated, info = env.step(down_action)
        render(env)
        trace.append((step, info.get("current_piece"), info.get("next_piece")))
        if terminated or truncated:
            return None, info, True
        new_board = read_board(env)
        if not np.array_equal(new_board, prev_board):
            return new_board, info, False

    print("\n--- STALL DIAGNOSTICS ---")
    print("prev_board (snapshot taken right before this piece's turn):")
    print(ascii_board(prev_board))
    print(f"\ncurrent_piece/next_piece trace over {max_steps} down-presses:")
    for step, cur, nxt in trace:
        print(f"  step={step:3d} current_piece={cur!r} next_piece={nxt!r}")
    final_board = read_board(env)
    print("\nboard read at the moment we gave up (should differ from prev_board if")
    print("board_reader just wasn't diffed correctly, or match it if truly nothing moved):")
    print(ascii_board(final_board))
    print("--- END DIAGNOSTICS ---\n")
    return None, None, False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rom", type=str, required=True)
    parser.add_argument("--pieces", type=int, default=200)
    args = parser.parse_args()

    env, movement_list = build_raw_env(args.rom)
    right_action = find_action(movement_list, ["right"])
    left_action = find_action(movement_list, ["left"])
    down_action = find_action(movement_list, ["down"])
    noop_action = find_action(movement_list, ["NOOP"])

    obs, info = env.reset()
    board = read_board(env)
    render(env)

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

        new_board, latest_info, died = drop_until_locked(env, board, down_action)

        if died:
            print(f"[piece {placed}] game over, resetting. Total pieces placed this life: {placed}")
            obs, info = env.reset()
            board = read_board(env)
            continue

        if new_board is None:
            print(f"[piece {placed}] anomaly: piece never locked -- stopping so the diagnostics above can be reviewed")
            break

        board = new_board
        info = latest_info
        placed += 1

    env.close()
    cv2.destroyAllWindows()
    print(f"\nDone. Placed {placed} pieces (rotation disabled -- this only tests spawn-column + tap execution).")


if __name__ == "__main__":
    main()
