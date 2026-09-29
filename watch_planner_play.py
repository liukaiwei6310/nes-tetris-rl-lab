r"""
watch_planner_play.py

Lets you watch placement_search.py's planner actually play, using ONLY the
pieces of this pipeline that are verified so far:

  - info['current_piece'] / info['next_piece']  (verified reliable, see
    verify_piece_ram.py results)
  - board_reader.py's locked-stack read + lock detection via board diff
    (verified reliable since the project's original board_reader work)
  - PIECE_SPAWN_COLUMN below (verified 100% agreement per piece across
    all clean low-tap-count calibration rows, see build_column_table.py)
  - discrete left/right TAPS with a NOOP release frame between each
    (verified to give a clean +/-1 column shift per tap, fixing the
    earlier DAS-hold confound)

ROTATION IS DELIBERATELY DISABLED. placement_search.py's rotation_index
convention (0-3 in an arbitrary internal numbering) has NOT been checked
against the real game's actual rotation button behavior or against
whether rotating a piece shifts its column (a "kick") -- guessing that
now would just hide a real bug behind "the bot looks like it's playing
tetris". So this version only ever places pieces in their default spawn
orientation, picking columns via placement_search's own scoring
(holes/bumpiness/height/lines), with 1-ply next-piece lookahead. Watch
it: if it's making genuinely reasonable no-rotation placements and
locking in the right spot, the verified layer is solid and rotation is
the one remaining thing to build. If something looks wrong even without
rotation involved, that's a bug in the verified layer itself and worth
fixing before touching rotation at all.

Usage (PowerShell):
    python watch_planner_play.py --rom "C:\Users\liuka\Downloads\Tetris (USA).nes" --pieces 100
"""

import argparse

import cv2
import numpy as np

from wrappers import GymCompatEnv
import board_reader
import placement_search


# From build_column_table.py's output, run against calibration.csv --
# 100% agreement across all 7 default spawn orientations.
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
    """info['current_piece']/['next_piece'] are 2-char codes like 'Ih', 'Td',
    except O which has no orientation suffix. The first character is always
    the piece letter, matching placement_search.PIECE_SHAPES keys."""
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


def generate_no_rotation(board, piece_letter_):
    """Only rotation_index == 0 -- the piece's default spawn shape.
    Rotation is the unverified part of this pipeline; keep it out."""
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
    frame = env.unwrapped.screen if hasattr(env.unwrapped, "screen") else None
    if frame is None:
        return
    bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    bgr = cv2.resize(bgr, (bgr.shape[1] * scale, bgr.shape[0] * scale), interpolation=cv2.INTER_NEAREST)
    cv2.imshow("Planner (rotation disabled)", bgr)
    cv2.waitKey(1)


def execute_placement(env, target_col, spawn_col, right_action, left_action, down_action, noop_action):
    delta = target_col - spawn_col
    direction_action = right_action if delta > 0 else left_action
    for _ in range(abs(delta)):
        env.step(direction_action)
        render(env)
        env.step(noop_action)
        render(env)


def drop_until_locked(env, prev_board, down_action, max_steps=80):
    for _ in range(max_steps):
        obs, reward, terminated, truncated, info = env.step(down_action)
        render(env)
        if terminated or truncated:
            return None, info, True
        new_board = read_board(env)
        if not np.array_equal(new_board, prev_board):
            return new_board, info, False
    return None, None, False  # anomaly: never locked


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
    lines_total = 0

    while placed < args.pieces:
        piece_code = info.get("current_piece")
        next_code = info.get("next_piece")
        letter = piece_letter(piece_code)
        next_letter = piece_letter(next_code)

        if letter not in PIECE_SPAWN_COLUMN:
            print(f"[piece {placed}] unknown piece letter '{letter}' from code '{piece_code}' -- stopping, this needs investigating before continuing")
            break

        placement = best_no_rotation(board, letter, next_letter)
        if placement is None:
            print(f"[piece {placed}] no legal no-rotation placement found for '{letter}' -- board likely topped out")
        else:
            spawn_col = PIECE_SPAWN_COLUMN[letter]
            execute_placement(env, placement.target_col, spawn_col, right_action, left_action, down_action, noop_action)
            print(f"[piece {placed}] {piece_code} (next={next_code}) spawn_col={spawn_col} -> target_col={placement.target_col} "
                  f"lines_cleared={placement.lines_cleared}")

        new_board, latest_info, died = drop_until_locked(env, board, down_action)

        if died:
            print(f"[piece {placed}] game over, resetting. Total pieces placed this life: {placed}")
            obs, info = env.reset()
            board = read_board(env)
            continue

        if new_board is None:
            print(f"[piece {placed}] anomaly: piece never locked -- stopping so this can be looked at directly")
            break

        board = new_board
        info = latest_info
        placed += 1

    env.close()
    cv2.destroyAllWindows()
    print(f"\nDone. Placed {placed} pieces (rotation disabled -- this only tests spawn-column + tap execution).")
    print("If placements looked reasonable (piece lands where the planner intended, no")
    print("silent drift), that layer is solid and rotation/kick calibration is next.")
    print("If something looked wrong even without rotation, that's the thing to fix first.")


if __name__ == "__main__":
    main()
