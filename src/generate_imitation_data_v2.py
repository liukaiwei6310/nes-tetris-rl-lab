r"""
generate_imitation_data_v2.py

Rotation-aware version of generate_imitation_data.py. Uses the
placement_search planner (all rotations, bounded three-ply lookahead) and
converts each chosen (rotation_index, target_col) into real button decisions
using rotation_table.json from calibrate_rotation.py.

What changed vs v1, and why:

  1. ROTATION. Each piece is rotated first (button x taps, every tap followed
     by a NOOP release decision -- rotation is edge-triggered), then shifted.
  2. LATERAL TAPS ARE NOW TAP + RELEASE. v1 emitted consecutive `right`
     decisions. With frame-skip 4 that is one continuous HOLD, and DAS only
     repeats after ~16 frames, so a 3-column shift likely moved 1 column. v2
     inserts a NOOP between every tap, matching the verified +/-1-per-tap
     behavior.
  3. J/L SPAWN ORIENTATION. The real spawn orientation of J and L is planner
     rotation_index 2, not 0. v1 planned them as index 0. The rotation table
     encodes the real mapping, so this is handled automatically.
  4. NEW-PIECE DETECTION. v1 ignored a new piece whose code equalled the piece
     that just locked (a repeat piece). v2 also treats "saw no piece code
     (ARE) since the lock" as proof a new piece has spawned.
  5. AUDIT. At every lock, the locked shape/column read from the board is
     compared to what was planned. Counts of ok / rotation mismatch / column
     mismatch / ambiguous (line clear) are printed at the end, so we KNOW
     whether the planner's placements are being executed, instead of assuming.

Every decision is stored, including ARE and release NOOPs, because
ReplayBuffer rebuilds 4-frame stacks from consecutive entries.

Usage (PowerShell, from the project folder):
  python src\generate_imitation_data_v2.py --rom "C:\Users\liuka\Downloads\Tetris (USA).nes" --rotation-table configs\rotation_table.json --num-frames 200000 --out artifacts\datasets\imitation_data_v2.npz
"""

import argparse
import json
import os
from collections import Counter, deque

import numpy as np

import board_reader
import placement_search
from calibrate_rotation import match_rotation_index, normalize
from replay_buffer import ReplayBuffer
from wrappers import make_env


def piece_letter(piece_code):
    if piece_code is None:
        return None
    return piece_code[0]


def read_board(env):
    return board_reader.read_board(env.unwrapped.ram)


def find_action(combo):
    """Index of `combo` in gym_tetris's SIMPLE_MOVEMENT (the constant every
    wrapper was built with)."""
    from gym_tetris.actions import SIMPLE_MOVEMENT

    for i, c in enumerate(SIMPLE_MOVEMENT):
        if c == combo:
            return i
    raise ValueError(f"Couldn't find action {combo} in SIMPLE_MOVEMENT")


class PieceDriver:
    """Plans once per spawned piece, then feeds one action per decision:
    rotation taps, lateral taps (each followed by a NOOP release), then
    down until the piece locks."""

    def __init__(self, actions, rotation_table):
        self.actions = actions  # keys: noop, A, B, right, left, down
        self.table = rotation_table
        self.reset_for_new_episode()

    def reset_for_new_episode(self):
        self.queue = deque()
        self.pre_board = None  # None == no active planned piece
        self.plan = None  # (letter, rotation_index, target_col)
        self.locked_code = None
        self.saw_none_since_lock = True  # at episode start, accept the first piece

    # -- planning ---------------------------------------------------------
    def _start_piece(self, env, info):
        code = info.get("current_piece")
        letter = piece_letter(code)
        if letter not in self.table:
            return self.actions["noop"], "unknown_piece"

        board = np.asarray(read_board(env)).astype(bool)
        placement = placement_search.best_placement(
            board.astype(int).tolist(), letter, piece_letter(info.get("next_piece"))
        )

        self.pre_board = board.copy()
        self.queue = deque()
        self.plan = None
        if placement is None:
            return self.actions["down"], "no_placement"  # topped out; just drop

        entry = self.table[letter].get(str(placement.rotation_index))
        if entry is None:
            return self.actions["down"], "no_rotation_entry"

        self.plan = (letter, placement.rotation_index, placement.target_col)
        if entry["button"] is not None:
            for _ in range(entry["taps"]):
                self.queue.append(self.actions[entry["button"]])
                self.queue.append(self.actions["noop"])
        shift = placement.target_col - entry["leftmost_col_at_zero_shift"]
        lateral = self.actions["right"] if shift > 0 else self.actions["left"]
        for _ in range(abs(shift)):
            self.queue.append(lateral)
            self.queue.append(self.actions["noop"])

        return (self.queue.popleft() if self.queue else self.actions["down"]), None

    def choose_action(self, env, info):
        code = info.get("current_piece")
        if self.pre_board is None:
            if code is None:  # ARE / line-clear animation: nothing controllable yet
                self.saw_none_since_lock = True
                return self.actions["noop"], None
            if not self.saw_none_since_lock and code == self.locked_code:
                return self.actions["noop"], None  # still the piece that just locked
            return self._start_piece(env, info)
        if self.queue:
            return self.queue.popleft(), None
        return self.actions["down"], None

    # -- lock detection + audit --------------------------------------------
    def _audit(self, new_board):
        if self.plan is None:
            return "unplanned"
        letter, rot_idx, target_col = self.plan
        pre = self.pre_board
        if int(new_board.sum()) != int(pre.sum()) + 4:
            return "ambiguous"  # a line clear (or partial top-out) changed the count
        diff = np.argwhere(new_board & ~pre)
        if len(diff) != 4:
            return "ambiguous"
        actual_rot = match_rotation_index(letter, normalize(diff.tolist()))
        actual_col = int(diff[:, 1].min())
        if actual_rot != rot_idx:
            return "rotation_mismatch"
        if actual_col != target_col:
            return "column_mismatch"
        return "ok"

    def note_possible_lock(self, env, info):
        """Call after every step. Returns the audit label when a lock is
        detected on this step, else None."""
        if self.pre_board is None:
            return None
        new_board = np.asarray(read_board(env)).astype(bool)
        if np.array_equal(new_board, self.pre_board):
            return None
        label = self._audit(new_board)
        self.locked_code = info.get("current_piece")
        self.saw_none_since_lock = False
        self.queue = deque()
        self.pre_board = None
        self.plan = None
        return label


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rom", type=str, required=True)
    parser.add_argument(
        "--rotation-table",
        type=str,
        default="configs\\rotation_table.json",
    )
    parser.add_argument("--num-frames", type=int, default=200_000)
    parser.add_argument("--frame-skip", type=int, default=4)
    parser.add_argument("--out", type=str, default="artifacts\\datasets\\imitation_data_v2.npz")
    parser.add_argument("--log-every", type=int, default=5_000)
    args = parser.parse_args()

    with open(args.rotation_table) as f:
        rotation_table = {k: v for k, v in json.load(f).items() if not k.startswith("_")}

    env = make_env(args.rom, skip=args.frame_skip)
    actions = {
        "noop": find_action(["NOOP"]),
        "A": find_action(["A"]),
        "B": find_action(["B"]),
        "right": find_action(["right"]),
        "left": find_action(["left"]),
        "down": find_action(["down"]),
    }
    print(f"[actions] {actions}")

    buffer = ReplayBuffer(capacity=args.num_frames)
    driver = PieceDriver(actions, rotation_table)

    obs, info = env.reset()
    driver.reset_for_new_episode()

    audit = Counter()
    problems = Counter()
    pieces_completed = 0
    episodes = 0
    stall_counter = 0
    STALL_LIMIT = 2000  # decisions without a lock -- something's wrong, not just slow
    next_log = args.log_every

    while buffer.size < args.num_frames:
        action, problem = driver.choose_action(env, info)
        if problem is not None:
            problems[problem] += 1

        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        # Store the observation BEFORE the action so labels line up with frames.
        buffer.store(obs, action, reward, done)
        obs = next_obs

        if done:
            episodes += 1
            obs, info = env.reset()
            driver.reset_for_new_episode()
            stall_counter = 0
            continue

        label = driver.note_possible_lock(env, info)
        if label is not None:
            audit[label] += 1
            pieces_completed += 1
            stall_counter = 0
        else:
            stall_counter += 1

        if stall_counter > STALL_LIMIT:
            print(f"[warn] {STALL_LIMIT} decisions without a lock -- forcing a reset.")
            buffer.mark_last_done()  # keep 4-frame stacks from splicing two games
            episodes += 1
            problems["forced_reset"] += 1
            obs, info = env.reset()
            driver.reset_for_new_episode()
            stall_counter = 0

        if buffer.size >= next_log:
            next_log += args.log_every
            print(f"[progress] frames={buffer.size}/{args.num_frames} pieces={pieces_completed} "
                  f"episodes={episodes} audit={dict(audit)} problems={dict(problems)}")

    env.close()

    output_dir = os.path.dirname(args.out)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    n = buffer.size
    np.savez(
        args.out,
        frames=buffer.frames[:n],
        actions=buffer.actions[:n],
        rewards=buffer.rewards[:n],
        dones=buffer.dones[:n],
    )

    counts = np.bincount(buffer.actions[:n], minlength=len(actions))
    print(f"\nSaved {n} frames ({pieces_completed} pieces, {episodes} episodes) to {args.out}")
    print(f"Audit (planned vs. actually locked): {dict(audit)}")
    checked = audit["ok"] + audit["rotation_mismatch"] + audit["column_mismatch"]
    if checked:
        print(f"  plan executed exactly on {audit['ok'] / checked:.1%} of {checked} auditable placements "
              f"({audit['ambiguous']} ambiguous, e.g. line clears)")
    print(f"Planner problems: {dict(problems)}")
    print("Action histogram (index: count, share):")
    for i, c in enumerate(counts):
        name = next((k for k, v in actions.items() if v == i), str(i))
        print(f"  {i} {name:5s}: {c:7d}  {c / n:.1%}")


if __name__ == "__main__":
    main()
