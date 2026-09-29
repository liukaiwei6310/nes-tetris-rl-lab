r"""
Verifies that reading the playfield straight from NES RAM (board_reader.py)
actually matches reality, before we trust it enough to use for reward
shaping in training.

This prints an ASCII rendering of the board computed from RAM every N
steps, alongside gym-tetris's own board_height (from the info dict) and
our RAM-derived aggregate/max height/holes/bumpiness. Two things to check:

1. Does the ASCII board look like a sane, physically plausible Tetris
   board? (pieces stacking near the bottom, not scattered randomly, no
   sudden nonsense patterns)
2. Do our RAM-derived heights roughly track gym-tetris's own board_height
   field as pieces land? They don't have to match exactly (gym-tetris's
   board_height may be defined slightly differently, e.g. max column
   height vs a different metric), but they should move in the same
   direction over time.

If you have --render on, you can also literally watch the game window
and compare it against the printed ASCII board by eye -- that's the
strongest check available.

Usage (PowerShell):
    python verify_board_ram.py --rom "C:\Users\liuka\Downloads\Tetris (USA).nes" --steps 5000 --print-every 200 --render
"""

import argparse
import random

import cv2

from wrappers import GymCompatEnv
import board_reader


def build_raw_env(rom_path, render_mode=None):
    import gym_tetris
    from gym_tetris.actions import SIMPLE_MOVEMENT
    from nes_py.wrappers import JoypadSpace

    try:
        env = gym_tetris.make("TetrisA-v0", rom_path=rom_path, render_mode=render_mode)
    except TypeError:
        env = gym_tetris.make("TetrisA-v0", render_mode=render_mode)

    env = JoypadSpace(env, SIMPLE_MOVEMENT)
    env = GymCompatEnv(env)
    return env, SIMPLE_MOVEMENT


def find_down_action(movement_list):
    """Finds the action index whose button combo is exactly ['down'],
    rather than assuming a fixed index -- SIMPLE_MOVEMENT's ordering
    isn't something to hardcode blindly."""
    for i, combo in enumerate(movement_list):
        if combo == ["down"]:
            return i
    return None


def get_ram(env):
    """Digs down through the wrapper chain to the raw nes-py env's .ram"""
    u = env.unwrapped
    return u.ram


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rom", type=str, required=True)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--print-every", type=int, default=200)
    parser.add_argument("--render", action="store_true", help="Also open the real game window (via nes-py's own renderer) so you can eyeball it against the ASCII board")
    parser.add_argument("--bias-down", type=float, default=0.4, help="Fraction of random actions forced to be 'down' (soft drop), so pieces actually land within --steps instead of drifting")
    args = parser.parse_args()

    env, movement_list = build_raw_env(args.rom, render_mode=None)
    down_action = find_down_action(movement_list)
    if down_action is None:
        print(f"[warn] couldn't find a pure 'down' action in {movement_list}; --bias-down will do nothing")

    obs, info = env.reset()
    print(f"action_space: {env.action_space} (n={env.action_space.n})")
    print(f"movement list: {movement_list} (down action index: {down_action})")
    print("-" * 60)

    for step in range(1, args.steps + 1):
        if down_action is not None and random.random() < args.bias_down:
            action = down_action
        else:
            action = random.randrange(env.action_space.n)

        obs, reward, terminated, truncated, info = env.step(action)

        if args.render:
            bgr = cv2.cvtColor(obs, cv2.COLOR_RGB2BGR)
            bgr = cv2.resize(bgr, (bgr.shape[1] * 3, bgr.shape[0] * 3), interpolation=cv2.INTER_NEAREST)
            cv2.imshow("NES Tetris (RAM verification view)", bgr)
            cv2.waitKey(1)

        if step % args.print_every == 0:
            ram = get_ram(env)
            metrics = board_reader.board_metrics(ram)
            board = board_reader.read_board(ram)
            print(f"=== step {step} ===")
            print(f"gym-tetris info: board_height={info.get('board_height')} lines={info.get('number_of_lines')} score={info.get('score')} piece={info.get('current_piece')}")
            print(f"RAM-derived:     aggregate_height={metrics['aggregate_height']} max_height={metrics['max_height']} holes={metrics['holes']} bumpiness={metrics['bumpiness']}")
            print(f"column heights: {list(metrics['heights'])}")
            print(board_reader.render_board_ascii(board))
            print()

        if terminated or truncated:
            print(f"[episode ended at step {step}, resetting]")
            obs, info = env.reset()

    env.close()
    if args.render:
        cv2.destroyAllWindows()
    print("Done. Scroll back through the printed boards -- do they look")
    print("like plausible, physically-sane Tetris stacks? Does RAM-derived")
    print("height move the same direction as gym-tetris's board_height over time?")


if __name__ == "__main__":
    main()
