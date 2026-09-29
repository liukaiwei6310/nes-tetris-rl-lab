"""Watch a trained TetrisGYM placement-DQN checkpoint."""

import argparse
import glob
import os
import pickle
import re
import time

import matplotlib.pyplot as plt
import numpy as np

from placement_dqn import PlacementDQNAgent
from candidate_ranker import CandidateRanker, candidate_batch
import placement_search
from placement_search import best_placement
from tetrisgym_env import TetrisGym, _max_elevation
from train_tetrisgym_dqn import state_for


def latest_checkpoint(checkpoint_dir):
    numbered = glob.glob(os.path.join(checkpoint_dir, "placement_step*.pt"))
    checkpoints = []
    for path in numbered:
        match = re.search(r"placement_step(\d+)\.pt$", path)
        if match:
            checkpoints.append((int(match.group(1)), path))
    if checkpoints:
        return max(checkpoints)[1]
    final_path = os.path.join(checkpoint_dir, "placement_final.pt")
    return final_path if os.path.isfile(final_path) else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--policy", choices=("planner", "dqn", "candidate"), default="planner"
    )
    parser.add_argument("--checkpoint")
    parser.add_argument(
        "--watch-checkpoint-dir",
        help="follow the newest placement_step*.pt saved in this agent directory",
    )
    parser.add_argument("--checkpoint-poll-steps", type=int, default=25)
    parser.add_argument(
        "--episodes",
        type=int,
        default=3,
        help="episode count; use 0 to watch continuously",
    )
    parser.add_argument("--delay", type=float, default=0.08)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lookahead-width", type=int, default=4)
    parser.add_argument("--elevation-limit", type=int)
    parser.add_argument("--elevation-seed-attempts", type=int, default=128)
    parser.add_argument("--ideal-reward-weight", type=float, default=0.5)
    parser.add_argument("--elevation-penalty", type=float, default=1.0)
    parser.add_argument("--elevation-lookahead-width", type=int, default=3)
    parser.add_argument(
        "--three-piece-clear",
        action="store_true",
        help="watch randomized, verified three-piece full-clear puzzles",
    )
    parser.add_argument("--puzzle-seed-attempts", type=int, default=256)
    args = parser.parse_args()
    if (
        args.episodes < 0
        or args.delay < 0
        or args.lookahead_width < 1
        or args.checkpoint_poll_steps < 1
    ):
        parser.error(
            "episodes/poll steps/lookahead width must be positive "
            "(episodes may be 0) and delay non-negative"
        )
    if args.watch_checkpoint_dir and args.checkpoint:
        parser.error("use either --checkpoint or --watch-checkpoint-dir, not both")
    if args.watch_checkpoint_dir and args.policy != "dqn":
        parser.error("--watch-checkpoint-dir requires --policy=dqn")
    if args.policy == "dqn" and not (args.checkpoint or args.watch_checkpoint_dir):
        parser.error(
            "--checkpoint or --watch-checkpoint-dir is required for --policy=dqn"
        )
    if args.policy == "candidate" and not args.checkpoint:
        parser.error("--checkpoint is required for --policy=candidate")
    if args.elevation_limit is not None and not 1 <= args.elevation_limit <= 20:
        parser.error("--elevation-limit must be between 1 and 20")
    if (
        args.elevation_seed_attempts < 1
        or args.puzzle_seed_attempts < 1
        or args.ideal_reward_weight < 0
        or args.elevation_penalty < 0
        or args.elevation_lookahead_width < 1
    ):
        parser.error(
            "curriculum attempts/width must be positive and reward weights non-negative"
        )

    env = TetrisGym(
        seed=args.seed,
        elevation_limit=args.elevation_limit,
        elevation_seed_attempts=args.elevation_seed_attempts,
        ideal_reward_weight=args.ideal_reward_weight,
        elevation_penalty=args.elevation_penalty,
        lookahead_width=args.elevation_lookahead_width,
        clear_puzzle=args.three_piece_clear,
        puzzle_seed_attempts=args.puzzle_seed_attempts,
    )
    agent = None
    loaded_checkpoint = None
    candidate_checkpoint = None
    candidate_signature = None
    if args.policy in {"dqn", "candidate"}:
        agent = (
            CandidateRanker(device="cpu")
            if args.policy == "candidate"
            else PlacementDQNAgent(device="cpu")
        )
        loaded_checkpoint = (
            latest_checkpoint(args.watch_checkpoint_dir)
            if args.watch_checkpoint_dir
            else args.checkpoint
        )
        while args.watch_checkpoint_dir and not loaded_checkpoint:
            print(
                f"[viewer] waiting for first checkpoint in "
                f"{args.watch_checkpoint_dir}"
            )
            time.sleep(1.0)
            loaded_checkpoint = latest_checkpoint(args.watch_checkpoint_dir)
        if not loaded_checkpoint:
            parser.error(
                f"no placement checkpoint found in {args.watch_checkpoint_dir!r}"
            )
        agent.load(loaded_checkpoint)
    figure, axis = plt.subplots(figsize=(5, 8))
    image = axis.imshow(np.zeros((20, 10)), cmap="Blues", vmin=0, vmax=1)
    axis.set_xticks(range(10))
    axis.set_yticks(range(20))
    axis.grid(color="white", linewidth=0.5)
    if args.elevation_limit is not None:
        axis.axhline(
            20 - args.elevation_limit - 0.5,
            color="red",
            linewidth=1.5,
            linestyle="--",
            label=f"height cap {args.elevation_limit}",
        )
        axis.legend(loc="upper right", fontsize=8)
    axis.set_title(f"TetrisGYM {args.policy} policy")
    episode_count = args.episodes if args.episodes else float("inf")
    total_steps = 0
    last_reward = 0.0
    last_action = None

    try:
        episode = 0
        while episode < episode_count:
            episode += 1
            observation = env.reset(seed=args.seed + episode - 1)
            while True:
                total_steps += 1
                image.set_data(observation.board)
                current_height = _max_elevation(observation.board.tolist())
                checkpoint_label = (
                    os.path.basename(loaded_checkpoint)
                    if loaded_checkpoint
                    else "planner"
                )
                axis.set_title(
                    f"Episode {episode} | lines {observation.lines} | "
                    f"height {current_height}"
                    + (
                        f"/{args.elevation_limit}"
                        if args.elevation_limit is not None
                        else ""
                    )
                    + f" | {observation.current_piece} -> {observation.next_piece}"
                    + f" -> {observation.next_next_piece} | "
                    + f"reward {last_reward:+.2f} | "
                    + (
                        f"move r{last_action // 10} c{last_action % 10} | "
                        if last_action is not None
                        else ""
                    )
                    + checkpoint_label
                )
                figure.canvas.draw_idle()
                plt.pause(args.delay)
                mask = env.get_valid_actions_mask()
                if (
                    args.watch_checkpoint_dir
                    and total_steps % args.checkpoint_poll_steps == 0
                ):
                    candidate = latest_checkpoint(args.watch_checkpoint_dir)
                    if candidate and candidate != loaded_checkpoint:
                        stat = os.stat(candidate)
                        signature = (stat.st_size, stat.st_mtime_ns)
                        if candidate == candidate_checkpoint and signature == candidate_signature:
                            try:
                                agent.load(candidate)
                            except (
                                OSError,
                                EOFError,
                                RuntimeError,
                                ValueError,
                                pickle.UnpicklingError,
                            ) as error:
                                print(
                                    f"[viewer] waiting for complete checkpoint "
                                    f"{os.path.basename(candidate)}: {error}"
                                )
                            else:
                                loaded_checkpoint = candidate
                                print(
                                    f"[viewer] loaded {os.path.basename(candidate)}"
                                )
                        candidate_checkpoint = candidate
                        candidate_signature = signature
                if args.policy == "planner":
                    placement = best_placement(
                        observation.board.astype(int).tolist(),
                        observation.current_piece,
                        observation.next_piece,
                        strategy_mode="adaptive",
                        lookahead_width=args.lookahead_width,
                        rng_lookahead=False,
                    )
                    if placement is None:
                        break
                    action = placement.rotation_index * 10 + placement.target_col
                else:
                    if args.policy == "candidate":
                        placements = placement_search.generate_all_placements(
                            observation.board.astype(int).tolist(),
                            observation.current_piece,
                        )
                        features, candidate_mask = candidate_batch(
                            observation.board,
                            observation.current_piece,
                            observation.next_piece,
                            placements,
                        )
                        action = agent.select_action(
                            features, candidate_mask, 0.0
                        )
                    else:
                        action = agent.select_action(
                            state_for(observation), mask, 0.0
                        )
                observation, last_reward, done, info = env.step(action)
                last_action = action
                if done:
                    image.set_data(observation.board)
                    if args.three_piece_clear:
                        result = (
                            "FULL CLEAR"
                            if info["puzzle_solved"]
                            else "PUZZLE MISSED"
                        )
                        axis.set_title(
                            f"Episode {episode}: {result} | "
                            f"lines {observation.lines} | "
                            f"scenario {env.scenario_seed}"
                        )
                    figure.canvas.draw_idle()
                    plt.pause(max(args.delay, 1.0))
                    break
    finally:
        plt.close(figure)
        env.done = True


if __name__ == "__main__":
    main()
