r"""
verify_piece_ram.py

Before generate_imitation_data.py can convert a placement_search.py
Placement (target rotation + column) into real button presses, it needs
to know, frame by frame, the *falling* piece's identity, orientation, and
column while it's still airborne. board_reader.py deliberately only reads
the locked stack at 0x0400 -- it says nothing about the piece currently
falling.

This script does NOT assume those addresses are correct. It prints
several candidates every step, alongside gym-tetris's own info dict, so
you can eyeball them against the live game window (--render) exactly the
way verify_board_ram.py was used to confirm 0x0400 originally. Once you
identify which field(s) actually track the falling piece correctly,
report back which ones worked and generate_imitation_data.py's action
conversion can be built on top of them -- not before.

Candidate RAM addresses below come from publicly documented NES Tetris
disassembly notes referenced in various fan Tetris-AI projects. They are
UNVERIFIED for this specific ROM dump until you confirm them here --
treat every printed value with exactly as much suspicion as any new ROM
gets in this project (see PROJECT_HANDOFF.md lesson #2 and #5).

Usage (PowerShell):
    python verify_piece_ram.py --rom "C:\Users\liuka\Downloads\Tetris (USA).nes" --steps 3000 --print-every 30 --render
"""

import argparse
import random

import cv2

from wrappers import GymCompatEnv
import board_reader

# UNVERIFIED candidates -- confirm each one against --render before trusting it.
CANDIDATE_ADDRS = {
    "falling_piece_row": 0x0040,
    "falling_piece_col": 0x0041,
    "current_piece_id": 0x0042,   # possibly a combined piece+orientation ID, not just piece type
    "next_piece_id": 0x0019,
}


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


def find_action(movement_list, combo):
    for i, c in enumerate(movement_list):
        if c == combo:
            return i
    return None


def get_ram(env):
    return env.unwrapped.ram


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rom", type=str, required=True)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--print-every", type=int, default=30, help="Print every N steps -- keep this small, unlike verify_board_ram.py's default, since a falling piece only exists for a couple dozen frames")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--bias-down", type=float, default=0.15, help="Lower than verify_board_ram.py's default -- we want MORE frames where a piece is actively falling, not fewer")
    args = parser.parse_args()

    env, movement_list = build_raw_env(args.rom, render_mode=None)
    down_action = find_action(movement_list, ["down"])
    left_action = find_action(movement_list, ["left"])
    right_action = find_action(movement_list, ["right"])

    obs, info = env.reset()
    print(f"action_space: {env.action_space} (n={env.action_space.n})")
    print(f"movement list: {movement_list}")
    print(f"initial info dict keys: {list(info.keys())}")
    print("-" * 70)
    print("Watch --render and compare against these printed values.")
    print("Specifically check:")
    print("  1. Does 'current_piece_id' (or info['current_piece']) change")
    print("     the instant a NEW piece spawns, and stay constant while it")
    print("     falls (only changing again on the next spawn)?")
    print("  2. Do 'falling_piece_row'/'falling_piece_col' actually move in")
    print("     the direction you'd expect as you press left/right/down?")
    print("  3. Does info dict contain a 'next_piece' key at all?")
    print("-" * 70)

    for step in range(1, args.steps + 1):
        roll = random.random()
        if down_action is not None and roll < args.bias_down:
            action = down_action
        elif left_action is not None and roll < args.bias_down + 0.15:
            action = left_action
        elif right_action is not None and roll < args.bias_down + 0.30:
            action = right_action
        else:
            action = random.randrange(env.action_space.n)

        obs, reward, terminated, truncated, info = env.step(action)

        if args.render:
            bgr = cv2.cvtColor(obs, cv2.COLOR_RGB2BGR)
            bgr = cv2.resize(bgr, (bgr.shape[1] * 3, bgr.shape[0] * 3), interpolation=cv2.INTER_NEAREST)
            cv2.imshow("NES Tetris (piece RAM verification)", bgr)
            cv2.waitKey(1)

        if step % args.print_every == 0:
            ram = get_ram(env)
            candidates = {name: int(ram[addr]) for name, addr in CANDIDATE_ADDRS.items()}
            print(
                f"step={step:5d} action={movement_list[action]!s:10} "
                f"info.current_piece={info.get('current_piece')!r} "
                f"info.next_piece={info.get('next_piece')!r} "
                f"candidates={candidates}"
            )

        if terminated or truncated:
            print(f"[episode ended at step {step}, resetting]")
            obs, info = env.reset()

    env.close()
    if args.render:
        cv2.destroyAllWindows()
    print("-" * 70)
    print("Done. Report back which of info['current_piece'], info['next_piece'],")
    print("or the RAM candidates above actually tracked the falling piece")
    print("correctly (matched what you saw in --render) -- generate_imitation_data.py")
    print("gets built on whichever ones actually work, not on the candidates as-is.")


if __name__ == "__main__":
    main()
