r"""
minimal_repro.py (v2)

v1 showed piece 0 locks fast (40 continuous-hold-down frames) but piece 1
never locks within 100 frames, with zero rendering and zero lateral
movement involved in either case. Two very different explanations would
look IDENTICAL to us right now, because board_reader can only see LOCKED
cells -- it has no way to see a piece that's still airborne:

  (a) soft-drop somehow stops re-engaging after the first piece, so piece
      1 is falling at NES's much slower *normal* gravity instead -- it's
      still working, just slow, and would eventually lock given enough
      frames.
  (b) piece 1 is truly stuck and will never lock no matter how long we
      wait -- a real bug, not just a speed difference.

This version just raises the step budget a lot for the specific
second-piece case (via --max-steps) so these two possibilities produce
different, distinguishable outcomes instead of both looking like "gave up
at 100".

Usage (PowerShell):
    python minimal_repro.py --rom "C:\Users\liuka\Downloads\Tetris (USA).nes" --pieces 3 --max-steps 1000
"""

import argparse

import numpy as np

from wrappers import GymCompatEnv
import board_reader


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


def drop_no_movement(env, prev_board, down_action, max_steps, label=""):
    for step in range(max_steps):
        obs, reward, terminated, truncated, info = env.step(down_action)
        if terminated or truncated:
            print(f"[{label}] died at step {step}")
            return None, info, True
        new_board = read_board(env)
        if not np.array_equal(new_board, prev_board):
            print(f"[{label}] locked at step {step} (of {max_steps} budget), current_piece was {info.get('current_piece')!r}")
            return new_board, info, False
    print(f"[{label}] NEVER LOCKED within {max_steps} steps. current_piece={info.get('current_piece')!r}, "
          f"next_piece={info.get('next_piece')!r}")
    print(ascii_board(read_board(env)))
    return None, info, False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rom", type=str, required=True)
    parser.add_argument("--pieces", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=1000,
                         help="Step budget per piece. Set high (1000+) for the second/third piece to tell "
                              "'slow normal gravity' apart from 'truly stuck' -- if it locks anywhere before "
                              "this many steps, it wasn't stuck, just slow.")
    args = parser.parse_args()

    env, movement_list = build_raw_env(args.rom)
    down_action = find_action(movement_list, ["down"])

    obs, info = env.reset()
    board = read_board(env)
    print(f"spawned: current_piece={info.get('current_piece')!r} next_piece={info.get('next_piece')!r}")

    for i in range(args.pieces):
        new_board, latest_info, died = drop_no_movement(env, board, down_action, args.max_steps, label=f"piece {i}")
        if died:
            print("resetting")
            obs, info = env.reset()
            board = read_board(env)
            continue
        if new_board is None:
            print(f"Stopping at piece {i} -- truly stuck even with a {args.max_steps}-step budget.")
            break
        board = new_board
        info = latest_info

    env.close()
    print("\nIf piece 1 locked somewhere well before max-steps (e.g. a few hundred),")
    print("it's normal (slow) gravity, not a stuck piece -- meaning soft-drop just isn't")
    print("re-engaging after the first piece, which is a fixable input-sequencing issue.")
    print("If it STILL never locks even at 1000+, that's a different, deeper problem.")


if __name__ == "__main__":
    main()
