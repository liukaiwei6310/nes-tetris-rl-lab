r"""
generate_imitation_data.py

Runs placement_search.py's no-rotation planner through the REAL training
environment (wrappers.make_env -- reward wrapper, skip=4, 84x84 grayscale,
gym-compat), recording every decision as (frame, action, reward, done)
into a replay_buffer.ReplayBuffer, then saves it to disk. pretrain.py can
load this straight into a ReplayBuffer and sample batches exactly the way
train.py already does -- no second storage format to keep in sync.

Why the real wrapped env, not the raw one verify_piece_ram.py/
calibrate_piece_columns.py/watch_planner_play.py used: those needed
raw single-frame control to empirically discover DAS/ARE/gravity
behavior. Now that it's understood, this script needs its observations
and action granularity to match what the DQN will actually see during
real training (MaxAndSkipEnv repeats one action for 4 raw frames per
decision). Conveniently, DAS means holding right/left for 4 frames
still produces exactly ONE column shift (same as a single tap) -- so
the verified "+/-1 column per decision" result transfers directly to
this coarser granularity with no extra reconciliation needed.

Every decision step is recorded, including ARE (entry-delay) steps where
nothing is controllable yet -- logged as NOOP. This is necessary, not
just simple: ReplayBuffer reconstructs 4-frame stacks from CONSECUTIVE
stored frames, so skipping any frame would corrupt stack reconstruction
for its neighbors.

ROTATION IS STILL DISABLED (unverified -- see placement_search.py /
watch_planner_play.py). This generates a no-rotation-only expert dataset:
a real but incomplete warm start. Good enough to validate the whole
pipeline (data -> pretrain -> resumed RL) works end to end; rotation
calibration is a separate follow-up that will let this be regenerated
with genuinely better placements later.

Usage (PowerShell):
    python generate_imitation_data.py --rom "C:\Users\liuka\Downloads\Tetris (USA).nes" --num-frames 200000 --out imitation_data.npz
"""

import argparse
import os

import numpy as np

from wrappers import make_env
from replay_buffer import ReplayBuffer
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


def read_board(env):
    return board_reader.read_board(env.unwrapped.ram)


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


def find_action(env, combo):
    """SIMPLE_MOVEMENT's actual list isn't directly on the wrapped env,
    but action_space.n and the underlying JoypadSpace are reachable via
    unwrapped's chain -- easiest reliable path is asking gym_tetris's
    action list directly, same constant every wrapper was built with."""
    from gym_tetris.actions import SIMPLE_MOVEMENT
    for i, c in enumerate(SIMPLE_MOVEMENT):
        if c == combo:
            return i
    raise ValueError(f"Couldn't find action {combo} in SIMPLE_MOVEMENT")


class PieceDriver:
    """Tracks planning state across the multiple decision-steps it takes
    to place one piece (lateral shift steps, then drop steps), mirroring
    watch_planner_play.py v7's logic but adapted to one-action-per-decision
    (skip=4) granularity instead of raw per-frame taps."""

    def __init__(self, right_action, left_action, down_action, noop_action):
        self.right_action = right_action
        self.left_action = left_action
        self.down_action = down_action
        self.noop_action = noop_action
        self.locked_piece_code = None  # the piece we're waiting to move away from (ARE)
        self.remaining_shift = None    # signed columns left to shift for the current piece
        self.pre_piece_board = None    # board snapshot right before the current piece spawned

    def reset_for_new_episode(self):
        self.locked_piece_code = None
        self.remaining_shift = None
        self.pre_piece_board = None

    def choose_action(self, env, info):
        piece_code = info.get("current_piece")
        next_code = info.get("next_piece")

        # Still in ARE (or a line-clear animation reporting None) -- nothing
        # controllable yet, matching watch_planner_play.py v7's fix.
        if piece_code is None or piece_code == self.locked_piece_code:
            return self.noop_action, None

        letter = piece_letter(piece_code)
        next_letter = piece_letter(next_code)

        if self.remaining_shift is None:
            # First decision-step for this newly-spawned piece: plan once.
            self.pre_piece_board = read_board(env)
            if letter not in PIECE_SPAWN_COLUMN:
                return self.noop_action, "unknown_piece"
            placement = best_no_rotation(self.pre_piece_board, letter, next_letter)
            if placement is None:
                return self.noop_action, "no_placement"
            spawn_col = PIECE_SPAWN_COLUMN[letter]
            self.remaining_shift = placement.target_col - spawn_col

        if self.remaining_shift > 0:
            self.remaining_shift -= 1
            return self.right_action, None
        if self.remaining_shift < 0:
            self.remaining_shift += 1
            return self.left_action, None
        return self.down_action, None

    def note_possible_lock(self, env, info):
        """Call after every step. Detects a lock via board diff against
        the snapshot taken when this piece spawned, and if so, resets
        planning state for the next piece."""
        if self.pre_piece_board is None:
            return
        new_board = read_board(env)
        if not np.array_equal(new_board, self.pre_piece_board):
            self.locked_piece_code = info.get("current_piece")
            self.remaining_shift = None
            self.pre_piece_board = None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rom", type=str, required=True)
    parser.add_argument("--num-frames", type=int, default=200_000)
    parser.add_argument("--frame-skip", type=int, default=4)
    parser.add_argument("--out", type=str, default="artifacts\\datasets\\imitation_data.npz")
    parser.add_argument("--log-every", type=int, default=5_000)
    args = parser.parse_args()

    env = make_env(args.rom, skip=args.frame_skip)
    right_action = find_action(env, ["right"])
    left_action = find_action(env, ["left"])
    down_action = find_action(env, ["down"])
    noop_action = find_action(env, ["NOOP"])

    buffer = ReplayBuffer(capacity=args.num_frames)
    driver = PieceDriver(right_action, left_action, down_action, noop_action)

    obs, info = env.reset()
    driver.reset_for_new_episode()

    pieces_completed = 0
    episodes = 0
    anomalies = 0
    stall_counter = 0
    STALL_LIMIT = 2000  # decisions without a single lock -- something's wrong, not just slow

    while buffer.size < args.num_frames:
        action, problem = driver.choose_action(env, info)
        if problem is not None:
            anomalies += 1

        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        # Replay entries must pair the observation before the action with the
        # planner action. Storing next_obs would shift imitation labels.
        buffer.store(obs, action, reward, done)
        obs = next_obs

        if done:
            episodes += 1
            obs, info = env.reset()
            driver.reset_for_new_episode()
            stall_counter = 0
            continue

        prev_locked = driver.locked_piece_code
        driver.note_possible_lock(env, info)
        if driver.locked_piece_code != prev_locked:
            pieces_completed += 1
            stall_counter = 0
        else:
            stall_counter += 1

        if stall_counter > STALL_LIMIT:
            print(f"[warn] {STALL_LIMIT} decisions without a lock -- forcing a reset. "
                  f"This would be worth investigating directly if it happens often.")
            # This intentional reset must end the trajectory, otherwise the
            # next 4-frame stack would splice together two different games.
            buffer.mark_last_done()
            episodes += 1
            obs, info = env.reset()
            driver.reset_for_new_episode()
            stall_counter = 0

        if buffer.size % args.log_every == 0:
            print(f"[progress] frames={buffer.size}/{args.num_frames} pieces={pieces_completed} "
                  f"episodes={episodes} anomalies={anomalies}")

    env.close()

    output_dir = os.path.dirname(args.out)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    np.savez(
        args.out,
        frames=buffer.frames[: buffer.size],
        actions=buffer.actions[: buffer.size],
        rewards=buffer.rewards[: buffer.size],
        dones=buffer.dones[: buffer.size],
    )
    print(f"\nSaved {buffer.size} frames ({pieces_completed} pieces placed, {episodes} episodes, "
          f"{anomalies} anomalies) to {args.out}")
    print("Next: pretrain.py loads this into a ReplayBuffer and does behavior cloning on model.py's network.")


if __name__ == "__main__":
    main()
