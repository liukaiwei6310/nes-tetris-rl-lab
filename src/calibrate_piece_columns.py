r"""
calibrate_piece_columns.py

Determines, for each piece spawn orientation, how many left/right button
TAPS land it in which column -- empirically, using only signals already
verified trustworthy (board_reader.py's locked-stack read, and
info['current_piece'], both confirmed reliable against verify_piece_ram.py's
output).

v2 fixes two issues found in the first run's data:

  1. DAS confound: the first version held right/left for N consecutive
     frames. NES Tetris's DAS (delayed auto-shift) means a held direction
     only moves once immediately, then waits a much longer delay (~16
     frames) before repeating -- so N=1 through N=9 all produced the
     *same single shift*, which is why e.g. every Ih right-press count
     from 1-9 landed at the identical column. Fixed by inserting a NOOP
     release frame between each press, so every press is a discrete tap
     (press, release, press, release...) rather than one long hold.
  2. Board clutter: lines never clear during calibration (single pieces
     dropped with no strategy), so the board silently fills up over many
     trials and only reset on game-over. That let leftover clutter distort
     later trials in a run. Fixed by also forcing a reset every
     --reset-every trials, not just on game-over.

Method, per trial:
  1. Snapshot the board (board_reader) right before a piece spawns.
  2. Tap 'right' or 'left' a chosen number of times (0-9), each tap
     followed by one NOOP release frame, then hold 'down' every
     following step until board_reader's locked-stack read actually
     changes -- that's the moment the piece locked.
  3. Diff the board before/after: the newly-filled cells ARE the piece.
     leftmost column of that diff = landed_col (matches
     placement_search.py's target_col convention).
  4. Log (piece_code, direction, press_count, landed_col, cell_cols) to
     a CSV. Anomalies (piece never locked in the step budget, or the
     diff wasn't exactly 4 cells -- e.g. a line clear fired mid-trial)
     are skipped and reported, not silently kept.

Usage (PowerShell):
    python src\calibrate_piece_columns.py --rom "C:\Users\liuka\Downloads\Tetris (USA).nes" --trials 300 --reset-every 12 --out data\calibration\piece_columns.csv
"""

import argparse
import csv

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


def trial_plan_sequence():
    """0-9 right taps, then 1-9 left taps (0 left would just duplicate
    the 0-right baseline). Cycled repeatedly by the caller."""
    plans = [("right", n) for n in range(10)]
    plans += [("left", n) for n in range(1, 10)]
    return plans


def run_trial(env, direction, press_count, right_action, left_action, down_action, noop_action, prev_board, max_down_steps=80):
    """Returns (new_board, diff_cells, latest_info, died). new_board/
    diff_cells are None if the piece never locked within max_down_steps
    (anomaly, not a crash) or the episode ended mid-trial (died=True).

    Each tap is followed by a NOOP release frame so DAS auto-repeat never
    kicks in -- press_count taps == press_count discrete single-column
    shifts, not press_count frames of hold."""
    info = None
    move_action = right_action if direction == "right" else left_action
    for _ in range(press_count):
        obs, reward, terminated, truncated, info = env.step(move_action)
        if terminated or truncated:
            return None, None, info, True
        obs, reward, terminated, truncated, info = env.step(noop_action)
        if terminated or truncated:
            return None, None, info, True

    for _ in range(max_down_steps):
        obs, reward, terminated, truncated, info = env.step(down_action)
        if terminated or truncated:
            return None, None, info, True
        new_board = read_board(env)
        if not np.array_equal(new_board, prev_board):
            diff = np.argwhere(new_board & ~prev_board)
            return new_board, diff, info, False

    return None, None, info, False  # never locked -- anomaly, not death


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rom", type=str, required=True)
    parser.add_argument("--trials", type=int, default=300)
    parser.add_argument("--reset-every", type=int, default=12,
                         help="Force env.reset() after this many trials regardless of game-over, to keep the board from clutter-drifting across a long run.")
    parser.add_argument(
        "--out", type=str, default="data\\calibration\\piece_columns.csv"
    )
    args = parser.parse_args()

    env, movement_list = build_raw_env(args.rom)
    right_action = find_action(movement_list, ["right"])
    left_action = find_action(movement_list, ["left"])
    down_action = find_action(movement_list, ["down"])
    noop_action = find_action(movement_list, ["NOOP"])

    obs, info = env.reset()
    prev_board = read_board(env)

    plans = trial_plan_sequence()
    plan_idx = 0

    rows = []
    trial = 0
    anomalies = 0
    trials_since_reset = 0

    while trial < args.trials:
        piece_code = info.get("current_piece")
        direction, press_count = plans[plan_idx % len(plans)]
        plan_idx += 1

        new_board, diff, latest_info, died = run_trial(
            env, direction, press_count, right_action, left_action, down_action, noop_action, prev_board
        )

        if died:
            print(f"[trial {trial}] game over mid-trial, resetting")
            obs, info = env.reset()
            prev_board = read_board(env)
            trials_since_reset = 0
            continue

        if new_board is None:
            anomalies += 1
            print(f"[trial {trial}] anomaly: piece never locked within step budget "
                  f"(piece={piece_code}, {direction} x{press_count}) -- skipping")
            trial += 1
            info = latest_info if latest_info is not None else info
            trials_since_reset += 1
        elif len(diff) != 4:
            anomalies += 1
            print(f"[trial {trial}] anomaly: diff had {len(diff)} cells, expected 4 "
                  f"(maybe a line clear fired mid-trial) -- skipping, piece={piece_code}")
            prev_board = new_board
            trial += 1
            info = latest_info
            trials_since_reset += 1
        else:
            landed_col = int(diff[:, 1].min())
            cell_cols = sorted(set(int(c) for c in diff[:, 1]))
            rows.append(
                {
                    "piece_code": piece_code,
                    "direction": direction,
                    "press_count": press_count,
                    "landed_col": landed_col,
                    "cell_cols": cell_cols,
                }
            )
            print(f"[trial {trial}] piece={piece_code} {direction} x{press_count} "
                  f"-> landed_col={landed_col} cell_cols={cell_cols}")

            prev_board = new_board
            info = latest_info
            trial += 1
            trials_since_reset += 1

        if trials_since_reset >= args.reset_every:
            obs, info = env.reset()
            prev_board = read_board(env)
            trials_since_reset = 0

    env.close()

    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["piece_code", "direction", "press_count", "landed_col", "cell_cols"])
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    print(f"\nWrote {len(rows)} calibration rows to {args.out} ({anomalies} anomalies skipped).")
    print("Next: group rows by piece_code to build a tap_count -> landed_col table per")
    print("piece orientation -- that's what generate_imitation_data.py needs to convert")
    print("placement_search.py's target_col into real left/right button presses.")


if __name__ == "__main__":
    main()
