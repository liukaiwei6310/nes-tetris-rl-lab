"""Train the placement DQN in the standalone TetrisGYM-style environment."""

import argparse
import csv
from datetime import datetime, timezone
import json
import os
import platform
import random
import time
from collections import deque

import numpy as np
import torch

from placement_dqn import (
    NUM_ACTIONS,
    PlacementDQNAgent,
    PlacementReplayBuffer,
    encode_state,
    legal_action_mask,
)
from placement_search import generate_all_placements
from tetrisgym_env import TetrisGym
from evaluate_tetrisgym import evaluate_policy
from experiment_metadata import source_fingerprint


def state_for(observation):
    return encode_state(
        observation.board,
        observation.current_piece,
        observation.next_piece,
        observation.lines,
        observation.next_next_piece,
    )


def save_checkpoint(agent, path):
    temporary_path = f"{path}.tmp"
    try:
        agent.save(temporary_path)
        os.replace(temporary_path, path)
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent-name", default="tetrisgym_dqn")
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--epsilon-decay-steps",
        type=int,
        help="steps over which epsilon decays from 1.0 to 0.05",
    )
    parser.add_argument("--learning-starts", type=int, default=1_000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--checkpoint-freq", type=int, default=5_000)
    parser.add_argument("--checkpoint-root", default="checkpoints")
    parser.add_argument("--init-checkpoint")
    parser.add_argument(
        "--validation-seeds",
        type=int,
        nargs="*",
        default=[],
        help="fixed seeds used to select placement_best.pt at checkpoint intervals",
    )
    parser.add_argument("--validation-max-steps", type=int, default=500)
    parser.add_argument(
        "--reward-mode", choices=("clean", "none", "tetris"), default="clean"
    )
    parser.add_argument(
        "--elevation-limit",
        type=int,
        help="enable the seeded three-piece curriculum with this maximum column height",
    )
    parser.add_argument("--elevation-seed-attempts", type=int, default=128)
    parser.add_argument("--ideal-reward-weight", type=float, default=0.5)
    parser.add_argument("--elevation-penalty", type=float, default=1.0)
    parser.add_argument("--elevation-lookahead-width", type=int, default=3)
    parser.add_argument(
        "--three-piece-clear",
        action="store_true",
        help="train on randomized, verified three-piece puzzles that clear the board",
    )
    parser.add_argument("--puzzle-seed-attempts", type=int, default=256)
    parser.add_argument(
        "--puzzle-expert-probability",
        type=float,
        default=0.5,
        help="initial probability of taking a verified puzzle-solution action",
    )
    parser.add_argument(
        "--puzzle-expert-decay-steps",
        type=int,
        default=5_000,
        help="steps before verified-action guidance decays to zero",
    )
    args = parser.parse_args()
    if min(args.steps, args.learning_starts, args.batch_size, args.checkpoint_freq) < 1:
        parser.error(
            "steps, learning-starts, batch-size, and checkpoint-freq must be positive"
        )
    if args.epsilon_decay_steps is not None and args.epsilon_decay_steps < 1:
        parser.error("epsilon-decay-steps must be positive")
    if args.validation_max_steps < 1 or len(set(args.validation_seeds)) != len(
        args.validation_seeds
    ):
        parser.error("validation max steps must be positive and seeds must be unique")
    if args.seed in args.validation_seeds:
        parser.error("training seed must not overlap validation seeds")
    if args.elevation_limit is not None and not 1 <= args.elevation_limit <= 20:
        parser.error("elevation-limit must be between 1 and 20")
    if (
        args.elevation_seed_attempts < 1
        or args.puzzle_seed_attempts < 1
        or not 0.0 <= args.puzzle_expert_probability <= 1.0
        or args.puzzle_expert_decay_steps < 1
        or args.ideal_reward_weight < 0
        or args.elevation_penalty < 0
        or args.elevation_lookahead_width < 1
    ):
        parser.error(
            "curriculum attempts/width/decay must be positive, expert probability "
            "must be in [0, 1], and reward weights non-negative"
        )
    agent_dir = os.path.join(args.checkpoint_root, args.agent_name)
    os.makedirs(agent_dir, exist_ok=True)
    run_config = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "torch_version": torch.__version__,
        "source_fingerprint": source_fingerprint(),
        "arguments": vars(args),
    }
    with open(
        os.path.join(agent_dir, "run_config.json"), "w", encoding="utf-8"
    ) as config_file:
        json.dump(run_config, config_file, indent=2)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    env = TetrisGym(
        seed=args.seed,
        elevation_limit=args.elevation_limit,
        elevation_seed_attempts=args.elevation_seed_attempts,
        ideal_reward_weight=args.ideal_reward_weight,
        elevation_penalty=args.elevation_penalty,
        lookahead_width=args.elevation_lookahead_width,
        clear_puzzle=args.three_piece_clear,
        puzzle_seed_attempts=args.puzzle_seed_attempts,
        reward_mode=args.reward_mode,
    )
    agent = PlacementDQNAgent()
    if args.init_checkpoint:
        agent.load(args.init_checkpoint)
        print(f"[agent] initialized from {args.init_checkpoint}")
    replay = PlacementReplayBuffer(max(args.steps, 1_000))
    epsilon_decay_steps = args.epsilon_decay_steps or (
        5_000 if args.three_piece_clear else 20_000
    )
    recent_lines = deque(maxlen=20)
    recent_returns = deque(maxlen=20)
    recent_puzzle_solves = deque(maxlen=20)
    best_validation = None
    validation_env = (
        TetrisGym(
            max_steps=args.validation_max_steps,
            elevation_limit=args.elevation_limit,
            elevation_seed_attempts=args.elevation_seed_attempts,
            ideal_reward_weight=args.ideal_reward_weight,
            elevation_penalty=args.elevation_penalty,
            lookahead_width=args.elevation_lookahead_width,
            clear_puzzle=args.three_piece_clear,
            puzzle_seed_attempts=args.puzzle_seed_attempts,
            reward_mode=args.reward_mode,
        )
        if args.validation_seeds
        else None
    )
    episodes_path = os.path.join(agent_dir, "episodes.csv")
    with open(episodes_path, "w", newline="", encoding="utf-8") as episode_file:
        csv.writer(episode_file).writerow(
            ("episode", "step", "lines", "return", "placements", "top_out", "puzzle_solved")
        )
    observation = env.reset()
    episode_return = 0.0
    episode_start_step = 1
    episodes = 0
    episode_top_out = False
    training_started = time.perf_counter()
    environment_seconds = 0.0
    optimization_seconds = 0.0

    def validate_and_select():
        nonlocal best_validation
        if validation_env is None:
            return
        validation_lines = []
        validation_placements = []
        for validation_seed in args.validation_seeds:
            result = evaluate_policy(
                validation_env,
                lambda obs, legal: agent.select_action(
                    state_for(obs),
                    validation_env.get_valid_actions_mask(),
                    0.0,
                ),
                validation_seed,
                args.validation_max_steps,
            )
            validation_lines.append(result["lines"])
            validation_placements.append(result["placements"])
        validation_score = (
            float(np.mean(validation_lines)),
            float(np.mean(validation_placements)),
        )
        print(
            f"[validation] seeds={len(args.validation_seeds)} "
            f"avg_lines={validation_score[0]:.2f} "
            f"avg_placements={validation_score[1]:.1f}"
        )
        if best_validation is None or validation_score > best_validation:
            best_validation = validation_score
            save_checkpoint(agent, os.path.join(agent_dir, "placement_best.pt"))
            print("[validation] saved new best placement_best.pt")

    for step in range(1, args.steps + 1):
        mask = env.get_valid_actions_mask()
        state = state_for(observation)
        epsilon = max(0.05, 1.0 - step / epsilon_decay_steps)
        expert_probability = (
            args.puzzle_expert_probability
            * max(0.0, 1.0 - step / args.puzzle_expert_decay_steps)
            if args.three_piece_clear
            else 0.0
        )
        if (
            expert_probability
            and random.random() < expert_probability
            and mask[env.solution_actions[env.step_count]]
        ):
            action = env.solution_actions[env.step_count]
        else:
            action = agent.select_action(state, mask, epsilon)
        environment_started = time.perf_counter()
        next_observation, reward, done, info = env.step(action)
        environment_seconds += time.perf_counter() - environment_started
        episode_top_out = episode_top_out or bool(info["game_over"])
        next_mask = (
            env.get_valid_actions_mask()
            if not done
            else np.zeros(NUM_ACTIONS, dtype=bool)
        )
        replay.store(
            state,
            mask,
            action,
            reward,
            state_for(next_observation),
            next_mask,
            agent.gamma,
            done,
        )
        episode_return += reward
        observation = next_observation
        if len(replay) > args.learning_starts:
            optimization_started = time.perf_counter()
            agent.learn(replay.sample(args.batch_size))
            optimization_seconds += time.perf_counter() - optimization_started
        if step % 1_000 == 0:
            agent.update_target()
        if done:
            episodes += 1
            recent_lines.append(observation.lines)
            recent_returns.append(episode_return)
            with open(episodes_path, "a", newline="", encoding="utf-8") as episode_file:
                csv.writer(episode_file).writerow(
                    (
                        episodes,
                        step,
                        observation.lines,
                        episode_return,
                        step - episode_start_step + 1,
                        episode_top_out,
                        info.get("puzzle_solved"),
                    )
                )
            if args.three_piece_clear:
                recent_puzzle_solves.append(bool(info["puzzle_solved"]))
            observation = env.reset()
            episode_return = 0.0
            episode_start_step = step + 1
            episode_top_out = False
        if step % args.checkpoint_freq == 0:
            path = os.path.join(agent_dir, f"placement_step{step}.pt")
            save_checkpoint(agent, path)
            validate_and_select()
            elapsed = max(time.perf_counter() - training_started, 1e-9)
            print(
                f"[{args.agent_name}] steps={step} episodes={episodes} "
                f"avg_lines(20ep)={np.mean(recent_lines) if recent_lines else float('nan'):.2f} "
                f"avg_return(20ep)={np.mean(recent_returns) if recent_returns else float('nan'):.2f} "
                f"placements_per_second={step / elapsed:.1f} "
                f"env_time={environment_seconds / elapsed:.1%} "
                f"learn_time={optimization_seconds / elapsed:.1%}"
                + (
                    f" clear_rate(20ep)="
                    f"{np.mean(recent_puzzle_solves) * 100:.1f}%"
                    if recent_puzzle_solves
                    else ""
                )
            )

    final_path = os.path.join(agent_dir, "placement_final.pt")
    save_checkpoint(agent, final_path)
    if args.steps % args.checkpoint_freq:
        validate_and_select()
    with open(
        os.path.join(agent_dir, "run_summary.json"), "w", encoding="utf-8"
    ) as summary_file:
        json.dump(
            {
                "episodes_completed": episodes,
                "elapsed_seconds": time.perf_counter() - training_started,
                "placements_per_second": args.steps
                / max(time.perf_counter() - training_started, 1e-9),
                "environment_seconds": environment_seconds,
                "optimization_seconds": optimization_seconds,
                "best_validation_avg_lines": (
                    best_validation[0] if best_validation is not None else None
                ),
                "best_validation_avg_placements": (
                    best_validation[1] if best_validation is not None else None
                ),
                "final_checkpoint": final_path,
                "best_checkpoint": (
                    os.path.join(agent_dir, "placement_best.pt")
                    if best_validation is not None
                    else None
                ),
            },
            summary_file,
            indent=2,
        )
    print(f"Training complete. Checkpoint: {final_path}")


if __name__ == "__main__":
    main()
