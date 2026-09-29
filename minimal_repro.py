r"""
minimal_repro.py

Isolates the "second piece never locks" bug by stripping out EVERYTHING
watch_planner_play.py does except the bare minimum: reset, hold 'down'
until the first piece locks (this always works), then immediately try to
hold 'down' until the SECOND piece locks too -- no rendering, no lateral
movement, no planner involved at all. If piece 2 still gets stuck here,
the bug is in how repeated placements are driven in general, not in
rendering or the planner. If piece 2 locks fine here, rendering (or
something else watch_planner_play.py adds) is the actual cause.

Usage (PowerShell):
    python minimal_repro.py --rom "C:\Users\liuka\Downloads\Tetris (USA).nes"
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


def drop_no_movement(env, prev_board, down_action, max_steps=100, label=""):
    for step in range(max_steps):
        obs, reward, terminated, truncated, info = env.step(down_action)
        if terminated or truncated:
            print(f"[{label}] died at step {step}")
            return None, info, True
        new_board = read_board(env)
        if not np.array_equal(new_board, prev_board):
            print(f"[{label}] locked at step {step}, current_piece was {info.get('current_piece')!r}")
            return new_board, info, False
    print(f"[{label}] NEVER LOCKED within {max_steps} steps. current_piece={info.get('current_piece')!r}, "
          f"next_piece={info.get('next_piece')!r}")
    print(ascii_board(read_board(env)))
    return None, info, False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rom", type=str, required=True)
    parser.add_argument("--pieces", type=int, default=5)
    args = parser.parse_args()

    env, movement_list = build_raw_env(args.rom)
    down_action = find_action(movement_list, ["down"])

    obs, info = env.reset()
    board = read_board(env)
    print(f"spawned: current_piece={info.get('current_piece')!r} next_piece={info.get('next_piece')!r}")

    for i in range(args.pieces):
        new_board, latest_info, died = drop_no_movement(env, board, down_action, label=f"piece {i}")
        if died:
            print("resetting")
            obs, info = env.reset()
            board = read_board(env)
            continue
        if new_board is None:
            print(f"Stopping at piece {i} -- this is the bug, reproduced with zero rendering and zero lateral movement.")
            break
        board = new_board
        info = latest_info

    env.close()
    print("\nIf every piece above locked cleanly with no stall, the bug is specific to")
    print("something watch_planner_play.py adds (rendering, or the tap-based lateral")
    print("movement). If a later piece stalled here too, it's a deeper issue with how")
    print("consecutive placements are driven, unrelated to rendering or the planner.")


if __name__ == "__main__":
    main()
