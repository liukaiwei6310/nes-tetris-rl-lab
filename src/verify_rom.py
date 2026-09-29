r"""
Verifies whether gym-tetris's info dict (score, number_of_lines,
board_height, current_piece, next_piece) actually reads sane values
from a given ROM. Bypasses this project's reward shaping / frame
skipping entirely -- prints the RAW info dict every step so you can
see whether it looks like a real, incrementing game state or garbage
(which would mean the ROM's RAM layout doesn't match what gym-tetris
expects, e.g. an unlicensed/different-publisher version).

Usage (PowerShell):
    python verify_rom.py --rom "C:\path\to\your.nes" --steps 200

What to look for:
    - "obs shape" should be (240, 256, 3) -- if this fails entirely,
      the ROM isn't loading at all.
    - score/lines/board_height should start at/near 0 and change as
      random inputs move pieces around and pieces land. If they stay
      frozen at 0 the whole run, or show huge/negative/nonsensical
      numbers, gym-tetris is very likely reading the wrong RAM
      addresses for this ROM.
    - If the process crashes on env.step(), note the exact traceback
      and share it -- that alone is useful diagnostic info.
"""

import argparse
import random

from wrappers import GymCompatEnv


def build_raw_env(rom_path):
    """Builds just JoypadSpace + GymCompatEnv -- no reward shaping,
    frame skip, or preprocessing -- so we see gym-tetris's info dict
    exactly as it comes out of the emulator."""
    import gym_tetris
    from gym_tetris.actions import SIMPLE_MOVEMENT
    from nes_py.wrappers import JoypadSpace

    try:
        env = gym_tetris.make("TetrisA-v0", rom_path=rom_path)
    except TypeError:
        env = gym_tetris.make("TetrisA-v0")

    env = JoypadSpace(env, SIMPLE_MOVEMENT)
    env = GymCompatEnv(env)
    return env


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rom", type=str, required=True)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--print-every", type=int, default=1, help="Print info every N steps (default: every step)")
    args = parser.parse_args()

    random.seed(args.seed)

    print(f"Loading ROM: {args.rom}")
    env = build_raw_env(args.rom)
    print(f"action_space: {env.action_space} (n={env.action_space.n})")

    obs, info = env.reset()
    print(f"obs shape: {getattr(obs, 'shape', None)}, dtype: {getattr(obs, 'dtype', None)}")
    print(f"initial info dict: {info}")
    print("-" * 60)

    seen_score_change = False
    seen_lines_change = False
    prev_score = info.get("score")
    prev_lines = info.get("number_of_lines")

    for step in range(1, args.steps + 1):
        action = random.randrange(env.action_space.n)
        try:
            obs, reward, terminated, truncated, info = env.step(action)
        except Exception as e:
            print(f"\n!!! env.step() raised an exception at step {step}: {e!r}")
            print("This alone is useful -- share this traceback.")
            raise

        score = info.get("score")
        lines = info.get("number_of_lines")
        if score is not None and score != prev_score:
            seen_score_change = True
        if lines is not None and lines != prev_lines:
            seen_lines_change = True
        prev_score, prev_lines = score, lines

        if step % args.print_every == 0:
            print(f"step={step:4d} action={action} reward={reward} terminated={terminated} truncated={truncated} info={info}")

        if terminated or truncated:
            print(f"[episode ended at step {step}, resetting]")
            obs, info = env.reset()

    env.close()

    print("-" * 60)
    print("SUMMARY")
    print(f"  score ever changed from its initial value: {seen_score_change}")
    print(f"  number_of_lines ever changed:               {seen_lines_change}")
    if not seen_score_change and not seen_lines_change:
        print(
            "  Neither score nor lines ever changed across "
            f"{args.steps} random steps. Either the run was too short/unlucky, "
            "or (more likely for a non-Nintendo ROM) gym-tetris is reading the "
            "wrong RAM addresses for this cartridge."
        )
    else:
        print(
            "  At least one field changed -- info dict looks at least partially "
            "live. Compare the printed values against what you see on-screen "
            "to confirm they're actually accurate, not just non-zero."
        )


if __name__ == "__main__":
    main()
