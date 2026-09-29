r"""
calibrate_rotation.py

Empirically measures what the A and B buttons do to each piece, so that
generate_imitation_data can be re-run WITH rotation. For every piece type it
records, per (button, tap count):

  * the orientation code the ROM reports right after the taps
    (info["current_piece"], e.g. Td -> Tl -> Tu -> Tr for a T piece),
  * the shape and leftmost column the piece actually LOCKS in, read from the
    locked-stack board diff (same trusted signal calibrate_piece_columns.py
    uses),
  * which placement_search.PIECE_SHAPES rotation_index that locked shape is.

It then writes rotation_table.json:

    table[letter][str(planner_rotation_index)] = {
        "button": "A" | "B" | None,       # None == no rotation needed
        "taps": int,                       # fewest taps that reach it
        "leftmost_col_at_zero_shift": int  # leftmost column after rotating,
    }                                      # with NO left/right taps

so a planner target_col becomes: rotate first (button x taps, each tap
followed by a NOOP release), then shift by (target_col -
leftmost_col_at_zero_shift) columns.

Design notes (all learned from problems in earlier scripts' data):

  1. Piece label is read AFTER the piece has spawned. The old
     calibrate_piece_columns.py took piece_code from the previous trial's
     final info, which is stale -- that is why calibration.csv has rows like
     an "O" piece landing in 3 columns. Here we wait settle-frames of NOOP
     (ARE), then read the code.
  2. Rotation is edge-triggered like left/right: every tap is followed by a
     NOOP release frame, so N taps == N rotations, never a held button.
  3. Every trial's locked shape is validated: it must be exactly 4 cells AND
     match one of that piece's known orientations. Anything else (line clear
     mid-trial, stale read, blocked rotation) is skipped and reported.
  4. Soft drop is slow at low levels (700-900+ frames per piece), so the
     default drop budget is 1500 steps, not the ~80 the first calibration
     assumed.
  5. Plans are coverage-driven: each time a piece spawns, we pick the plan
     for that piece with the fewest successful samples so far, so all
     (piece, button, taps) combos get covered without depending on the RNG.

Usage (PowerShell, from the project folder):
  python src\calibrate_rotation.py --rom "C:\Users\liuka\Downloads\Tetris (USA).nes" --reps 3 --out data\calibration\rotation.csv --table-out configs\rotation_table.json
"""

import argparse
import csv
import json
from collections import Counter, defaultdict

import numpy as np

import placement_search
from calibrate_piece_columns import build_raw_env, find_action, read_board


def plans_for(letter):
    """(button, taps) plans worth measuring for this piece.
    ("none", 0) is the spawn-orientation baseline."""
    if letter == "O":
        max_taps = 1
    elif letter in ("I", "S", "Z"):
        max_taps = 2
    else:  # T, J, L
        max_taps = 3
    plans = [("none", 0)]
    for button in ("A", "B"):
        for taps in range(1, max_taps + 1):
            plans.append((button, taps))
    return plans


def normalize(cells):
    """Translate a set of (row, col) cells so its top-left bounding-box
    corner is (0, 0); returns a frozenset for order-free comparison."""
    cells = [(int(r), int(c)) for r, c in cells]
    min_r = min(r for r, _ in cells)
    min_c = min(c for _, c in cells)
    return frozenset((r - min_r, c - min_c) for r, c in cells)


def match_rotation_index(letter, shape):
    """Index into placement_search.PIECE_SHAPES[letter] whose normalized
    cells equal `shape`, or None if the shape isn't a known orientation."""
    for idx, cells in enumerate(placement_search.PIECE_SHAPES[letter]):
        if normalize(cells) == shape:
            return idx
    return None


def wait_for_spawn(env, noop_action, min_frames, max_frames):
    """Step NOOP until at least min_frames have passed (covers ARE / entry
    delay) and a piece code is reported. Returns (info, died)."""
    info = None
    for i in range(max_frames):
        _, _, terminated, truncated, info = env.step(noop_action)
        if terminated or truncated:
            return info, True
        if i + 1 >= min_frames and info.get("current_piece") is not None:
            return info, False
    return info, False


def execute_plan(env, letter, plan, actions, max_down_steps):
    """Run one (button, taps) plan on the freshly spawned piece and measure
    where/how it locks. Returns a dict with status "ok" or a failure reason."""
    button, taps = plan
    pre_board = read_board(env)
    info = None

    if taps > 0:
        button_action = actions[button]
        for _ in range(taps):
            _, _, terminated, truncated, info = env.step(button_action)
            if terminated or truncated:
                return {"status": "died"}
            _, _, terminated, truncated, info = env.step(actions["noop"])
            if terminated or truncated:
                return {"status": "died"}
    code_after = info.get("current_piece") if info is not None else None

    for _ in range(max_down_steps):
        _, _, terminated, truncated, info = env.step(actions["down"])
        if terminated or truncated:
            return {"status": "died"}
        new_board = read_board(env)
        if not np.array_equal(new_board, pre_board):
            diff = np.argwhere(new_board & ~pre_board)
            if len(diff) != 4:
                return {"status": "bad_diff", "n_cells": len(diff)}
            shape = normalize(diff.tolist())
            rot_idx = match_rotation_index(letter, shape)
            if rot_idx is None:
                return {"status": "bad_shape", "shape": sorted(shape)}
            return {
                "status": "ok",
                "landed_col": int(diff[:, 1].min()),
                "shape": sorted(shape),
                "rot_idx": rot_idx,
                "code_after": code_after,
            }
    return {"status": "never_locked"}


def build_table(rows):
    """Collapse raw rows into the planner-facing rotation table.
    Returns (table, spawn_rotation_index, warnings)."""
    groups = defaultdict(list)
    for r in rows:
        groups[(r["letter"], r["button"], r["taps"])].append((r["rot_idx"], r["landed_col"]))

    candidates = defaultdict(list)  # (letter, rot_idx) -> [(taps, pref, button, col)]
    spawn_idx = {}
    warnings = []

    for (letter, button, taps), obs in sorted(groups.items()):
        (rot_idx, col), count = Counter(obs).most_common(1)[0]
        if count < len(obs):
            warnings.append(f"{letter} {button} x{taps}: inconsistent results {dict(Counter(obs))}")
        if taps == 0:
            spawn_idx[letter] = rot_idx
        pref = 0 if button in ("none", "A") else 1
        candidates[(letter, rot_idx)].append((taps, pref, button, col))

    table = {}
    for (letter, rot_idx), cands in sorted(candidates.items()):
        cols = {c[3] for c in cands}
        if len(cols) > 1:
            warnings.append(f"{letter} rotation {rot_idx}: different tap paths give different leftmost columns {sorted(cols)}")
        taps, _pref, button, col = min(cands)
        table.setdefault(letter, {})[str(rot_idx)] = {
            "button": None if button == "none" else button,
            "taps": taps,
            "leftmost_col_at_zero_shift": col,
        }

    for letter, shapes in placement_search.PIECE_SHAPES.items():
        for idx in range(len(shapes)):
            if str(idx) not in table.get(letter, {}):
                warnings.append(f"{letter}: planner rotation_index {idx} was never reached in calibration")
        spawn = spawn_idx.get(letter)
        if spawn not in (None, 0):
            warnings.append(
                f"{letter}: the real spawn orientation matches planner rotation_index {spawn}, NOT 0. "
                f"Anything that planned with rotation_index 0 as 'no rotation' (generate_imitation_data.py) "
                f"was planning a different shape than the game actually dropped."
            )
        if len(shapes) > 2 and spawn is not None:
            a1 = groups.get((letter, "A", 1))
            if a1 and Counter(a1).most_common(1)[0][0][0] == spawn:
                warnings.append(f"{letter}: pressing A once did not change the locked shape (input ignored?)")

    return table, spawn_idx, warnings


def print_summary(table, spawn_idx, warnings):
    print("\n=== Rotation table (planner rotation_index -> how to reach it) ===")
    for letter in sorted(table):
        print(f"{letter}: real spawn orientation == planner rotation_index {spawn_idx.get(letter, '?')}")
        for idx in sorted(table[letter], key=int):
            e = table[letter][idx]
            how = "no taps" if e["button"] is None else f"{e['button']} x{e['taps']}"
            print(f"   rot {idx}: {how:8s} leftmost col at zero shift = {e['leftmost_col_at_zero_shift']}")
    if warnings:
        print("\n=== WARNINGS ===")
        for w in warnings:
            print(" -", w)
    else:
        print("\nNo warnings.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rom", type=str, required=True)
    parser.add_argument("--reps", type=int, default=3, help="Successful samples wanted per (piece, button, taps) plan")
    parser.add_argument("--max-trials", type=int, default=1500, help="Hard cap on attempts, so a stuck run can't loop forever")
    parser.add_argument("--reset-every", type=int, default=10, help="Force env.reset() after this many attempts (lines never clear here, so the board clutters)")
    parser.add_argument("--settle-frames", type=int, default=30, help="NOOP frames after a lock/reset before reading the new piece (covers ARE)")
    parser.add_argument("--max-settle-frames", type=int, default=300)
    parser.add_argument("--max-down-steps", type=int, default=1500, help="Soft-drop step budget per piece; low levels need 700-900+")
    parser.add_argument(
        "--out", type=str, default="data\\calibration\\rotation.csv"
    )
    parser.add_argument(
        "--table-out", type=str, default="configs\\rotation_table.json"
    )
    args = parser.parse_args()

    env, movement_list = build_raw_env(args.rom)
    actions = {
        "noop": find_action(movement_list, ["NOOP"]),
        "A": find_action(movement_list, ["A"]),
        "B": find_action(movement_list, ["B"]),
        "down": find_action(movement_list, ["down"]),
    }
    print(f"[actions] {actions} from {movement_list}")

    env.reset()

    counts = Counter()  # (letter, plan) -> successful samples
    rows = []
    attempts = 0
    since_reset = 0
    skipped = Counter()

    def all_covered():
        for letter in placement_search.PIECE_SHAPES:
            for plan in plans_for(letter):
                if counts[(letter, plan)] < args.reps:
                    return False
        return True

    while attempts < args.max_trials and not all_covered():
        attempts += 1
        info, died = wait_for_spawn(env, actions["noop"], args.settle_frames, args.max_settle_frames)
        if died:
            print(f"[attempt {attempts}] game over while waiting for spawn, resetting")
            env.reset()
            since_reset = 0
            skipped["died"] += 1
            continue

        spawn_code = info.get("current_piece")
        if spawn_code is None:
            skipped["no_piece"] += 1
            print(f"[attempt {attempts}] no piece reported after settle -- skipping")
            continue
        letter = spawn_code[0]
        if letter not in placement_search.PIECE_SHAPES:
            skipped["unknown_piece"] += 1
            print(f"[attempt {attempts}] unknown piece code {spawn_code!r} -- skipping")
            continue

        plan = min(plans_for(letter), key=lambda p: counts[(letter, p)])
        result = execute_plan(env, letter, plan, actions, args.max_down_steps)
        since_reset += 1

        if result["status"] == "died":
            print(f"[attempt {attempts}] game over mid-trial, resetting")
            env.reset()
            since_reset = 0
            skipped["died"] += 1
            continue

        if result["status"] != "ok":
            skipped[result["status"]] += 1
            print(f"[attempt {attempts}] {letter} {plan[0]} x{plan[1]}: {result['status']} {result} -- skipping")
        else:
            counts[(letter, plan)] += 1
            rows.append({
                "letter": letter,
                "spawn_code": spawn_code,
                "button": plan[0],
                "taps": plan[1],
                "code_after": result["code_after"],
                "landed_col": result["landed_col"],
                "shape": json.dumps(result["shape"]),
                "rot_idx": result["rot_idx"],
            })
            print(f"[attempt {attempts}] {spawn_code} {plan[0]} x{plan[1]} -> code_after={result['code_after']} "
                  f"rot_idx={result['rot_idx']} landed_col={result['landed_col']}")

        if since_reset >= args.reset_every:
            env.reset()
            since_reset = 0

    env.close()

    fieldnames = ["letter", "spawn_code", "button", "taps", "code_after", "landed_col", "shape", "rot_idx"]
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    table, spawn_idx, warnings = build_table(rows)
    if not all_covered():
        warnings.append(f"Stopped at --max-trials={args.max_trials} before every plan reached --reps={args.reps}")
    output = dict(table)
    output["_spawn_rotation_index"] = spawn_idx
    with open(args.table_out, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\nWrote {len(rows)} rows to {args.out}; skipped: {dict(skipped)}")
    print(f"Wrote rotation table to {args.table_out}")
    print_summary(table, spawn_idx, warnings)


if __name__ == "__main__":
    main()
