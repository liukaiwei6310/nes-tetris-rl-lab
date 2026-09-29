"""Compare TetrisGYM policies on reproducible piece sequences."""

import argparse
import csv
from datetime import datetime, timezone
import json
import os
import platform
import random
import time

import numpy as np
import torch

from placement_dqn import PlacementDQNAgent, encode_state
from placement_search import best_placement, generate_all_placements, score_placement
from tetrisgym_env import TetrisGym
from experiment_metadata import source_fingerprint
from candidate_ranker import CandidateRanker, candidate_batch


def evaluate_policy(env, policy, seed, max_steps, compare_to_planner=False):
    observation = env.reset(seed=seed)
    total_reward = 0.0
    placements = 0
    last_info = {}
    agreement = {}
    policy_seconds = 0.0
    while not env.done and placements < max_steps:
        legal_actions = env.get_valid_action_ids()
        decision_started = time.perf_counter()
        action = policy(observation, legal_actions)
        policy_seconds += time.perf_counter() - decision_started
        if compare_to_planner:
            expert_action = planner_action(observation, legal_actions)
            board_heights = [
                int(20 - np.flatnonzero(column)[0]) if np.any(column) else 0
                for column in observation.board.T
            ]
            categories = {
                "height_low_lt7": max(board_heights) < 7,
                "height_medium_7_to_12": 7 <= max(board_heights) < 13,
                "height_high_gte13": max(board_heights) >= 13,
                "legal_actions_few_le8": len(legal_actions) <= 8,
                "legal_actions_medium_9_to16": 9 <= len(legal_actions) <= 16,
                "legal_actions_many_gt16": len(legal_actions) > 16,
                f"piece_{observation.current_piece}": True,
            }
            agrees = action == expert_action
            for category, selected in categories.items():
                if selected:
                    item = agreement.setdefault(category, {"count": 0, "agree": 0})
                    item["count"] += 1
                    item["agree"] += int(agrees)
        observation, reward, _, last_info = env.step(action)
        total_reward += reward
        placements += 1
    heights = [
        int(20 - np.flatnonzero(column)[0]) if np.any(column) else 0
        for column in observation.board.T
    ]
    holes = sum(
        int(np.count_nonzero(column[np.flatnonzero(column)[0] :] == 0))
        for column in observation.board.T
        if np.any(column)
    )
    return {
        "seed": seed,
        "scenario_seed": env.scenario_seed,
        "scenario_pieces": "".join(env.scenario_pieces),
        "lines": observation.lines,
        "score": env.score,
        "placements": placements,
        "policy_seconds": policy_seconds,
        "placements_per_second": (
            placements / policy_seconds if policy_seconds > 0 else 0.0
        ),
        "top_out": bool(last_info.get("game_over", False)),
        "return": total_reward,
        "max_height": max(heights),
        "aggregate_height": sum(heights),
        "holes": holes,
        "bumpiness": sum(
            abs(heights[index] - heights[index - 1])
            for index in range(1, len(heights))
        ),
        "planner_action_agreement": (
            sum(item["agree"] for item in agreement.values())
            / sum(item["count"] for item in agreement.values())
            if compare_to_planner and placements
            else None
        ),
        "planner_agreement_by_stratum": {
            category: {
                "count": item["count"],
                "accuracy": item["agree"] / item["count"],
            }
            for category, item in agreement.items()
        },
        "puzzle_solved": last_info.get("puzzle_solved"),
    }


def heuristic_action(observation, legal_actions):
    placements = generate_all_placements(
        observation.board.astype(int).tolist(), observation.current_piece
    )
    legal = set(legal_actions)
    placement = max(
        (p for p in placements if p.rotation_index * 10 + p.target_col in legal),
        key=score_placement,
    )
    return placement.rotation_index * 10 + placement.target_col


def planner_action(observation, legal_actions):
    placement = best_placement(
        observation.board.astype(int).tolist(),
        observation.current_piece,
        observation.next_piece,
        strategy_mode="adaptive",
        lookahead_width=4,
        rng_lookahead=False,
    )
    if placement is None:
        raise RuntimeError("planner received a board with no legal placement")
    action = placement.rotation_index * 10 + placement.target_col
    if action not in legal_actions:
        raise RuntimeError("planner selected an action the environment marked illegal")
    return action


def candidate_ranker_action(agent, observation, legal_actions):
    placements = generate_all_placements(
        observation.board.astype(int).tolist(), observation.current_piece
    )
    features, mask = candidate_batch(
        observation.board,
        observation.current_piece,
        observation.next_piece,
        placements,
    )
    legal_set = set(legal_actions)
    if not np.array_equal(
        mask,
        np.asarray([index in legal_set for index in range(40)], dtype=bool),
    ):
        raise RuntimeError("candidate ranker and evaluator legal actions disagree")
    return agent.select_action(features, mask, 0.0)


def paired_line_comparison(records, policy_name):
    planner_by_seed = {
        record["seed"]: record["lines"]
        for record in records
        if record["policy"] == "lookahead_planner"
    }
    policy_by_seed = {
        record["seed"]: record["lines"]
        for record in records
        if record["policy"] == policy_name
    }
    if not planner_by_seed or planner_by_seed.keys() != policy_by_seed.keys():
        raise ValueError(
            f"{policy_name!r} and lookahead_planner need matching evaluation seeds"
        )

    deltas = [
        policy_by_seed[seed] - planner_by_seed[seed]
        for seed in sorted(planner_by_seed)
    ]
    rng = np.random.default_rng(0)
    samples = rng.choice(deltas, size=(2_000, len(deltas)), replace=True).mean(axis=1)
    confidence_interval = np.percentile(samples, [2.5, 97.5])
    return {
        "wins": sum(delta > 0 for delta in deltas),
        "ties": sum(delta == 0 for delta in deltas),
        "losses": sum(delta < 0 for delta in deltas),
        "mean_line_delta": float(np.mean(deltas)),
        "median_line_delta": float(np.median(deltas)),
        "ci95_low": float(confidence_interval[0]),
        "ci95_high": float(confidence_interval[1]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--checkpoint", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument(
        "--candidate-checkpoint",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="evaluate a shared legal-afterstate candidate ranker",
    )
    parser.add_argument(
        "--output", default="artifacts\\eval\\tetrisgym_seeded_eval.csv"
    )
    parser.add_argument("--elevation-limit", type=int)
    parser.add_argument("--elevation-seed-attempts", type=int, default=128)
    parser.add_argument("--ideal-reward-weight", type=float, default=0.5)
    parser.add_argument("--elevation-penalty", type=float, default=1.0)
    parser.add_argument("--elevation-lookahead-width", type=int, default=3)
    parser.add_argument("--three-piece-clear", action="store_true")
    parser.add_argument("--puzzle-seed-attempts", type=int, default=256)
    parser.add_argument(
        "--reward-mode", choices=("clean", "none", "tetris"), default="clean"
    )
    args = parser.parse_args()
    if not args.seeds or args.max_steps < 1:
        parser.error("provide at least one seed and a positive max-step limit")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("evaluation seeds must be unique for paired comparisons")
    if args.elevation_limit is not None and not 1 <= args.elevation_limit <= 20:
        parser.error("elevation-limit must be between 1 and 20")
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

    checkpoints = []
    for spec in args.checkpoint:
        if "=" not in spec:
            parser.error(f"checkpoint must be NAME=PATH, got {spec!r}")
        name, path = spec.split("=", 1)
        if not name or not os.path.isfile(path):
            parser.error(f"invalid checkpoint name or missing file: {spec!r}")
        agent = PlacementDQNAgent(device="cpu")
        agent.load(path)
        checkpoints.append((name, agent))
    candidate_checkpoints = []
    for spec in args.candidate_checkpoint:
        if "=" not in spec:
            parser.error(f"candidate-checkpoint must be NAME=PATH, got {spec!r}")
        name, path = spec.split("=", 1)
        if not name or not os.path.isfile(path):
            parser.error(f"invalid candidate checkpoint name or missing file: {spec!r}")
        agent = CandidateRanker(device="cpu")
        agent.load(path)
        candidate_checkpoints.append((name, agent))
    names = [name for name, _ in checkpoints + candidate_checkpoints]
    if len(set(names)) != len(names):
        parser.error("checkpoint labels must be unique")
    learned_policy_names = set(names)

    env = TetrisGym(
        max_steps=args.max_steps,
        elevation_limit=args.elevation_limit,
        elevation_seed_attempts=args.elevation_seed_attempts,
        ideal_reward_weight=args.ideal_reward_weight,
        elevation_penalty=args.elevation_penalty,
        lookahead_width=args.elevation_lookahead_width,
        clear_puzzle=args.three_piece_clear,
        puzzle_seed_attempts=args.puzzle_seed_attempts,
        reward_mode=args.reward_mode,
    )
    records = []
    random_policy = lambda rng: (
        lambda observation, legal: rng.choice(legal)
    )
    policies = [
        ("random_legal", random_policy),
        ("heuristic", lambda: heuristic_action),
        ("lookahead_planner", lambda: planner_action),
    ]
    for name, agent in checkpoints:
        policies.append(
            (
                name,
                lambda agent=agent: lambda observation, legal: agent.select_action(
                    encode_state(
                        observation.board,
                        observation.current_piece,
                        observation.next_piece,
                        observation.lines,
                        observation.next_next_piece,
                    ),
                    env.get_valid_actions_mask(),
                    0.0,
                ),
            )
        )
    for name, agent in candidate_checkpoints:
        policies.append(
            (
                name,
                lambda agent=agent: (
                    lambda observation, legal: candidate_ranker_action(
                        agent, observation, legal
                    )
                ),
            )
        )

    for policy_name, factory in policies:
        for seed in args.seeds:
            if policy_name == "random_legal":
                policy = random_policy(random.Random(seed))
            else:
                policy = factory()
            result = evaluate_policy(
                env,
                policy,
                seed,
                args.max_steps,
                compare_to_planner=policy_name in learned_policy_names,
            )
            result["planner_agreement_by_stratum"] = json.dumps(
                result["planner_agreement_by_stratum"], sort_keys=True
            )
            result["policy"] = policy_name
            records.append(result)
            print(
                f"[{policy_name}] seed={seed} lines={result['lines']} "
                f"placements={result['placements']} score={result['score']}"
            )

    fields = (
        "policy",
        "seed",
        "scenario_seed",
        "scenario_pieces",
        "lines",
        "score",
        "placements",
        "policy_seconds",
        "placements_per_second",
        "top_out",
        "return",
        "max_height",
        "aggregate_height",
        "holes",
        "bumpiness",
        "planner_action_agreement",
        "planner_agreement_by_stratum",
        "puzzle_solved",
    )
    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    with open(f"{args.output}.meta.json", "w", encoding="utf-8") as metadata_file:
        json.dump(
            {
                "created_at": datetime.now(timezone.utc).isoformat(),
                "python_version": platform.python_version(),
                "numpy_version": np.__version__,
                "torch_version": torch.__version__,
                "source_fingerprint": source_fingerprint(),
                "arguments": vars(args),
            },
            metadata_file,
            indent=2,
        )

    print("\n=== Seeded evaluation summary ===")
    for policy_name in dict.fromkeys(record["policy"] for record in records):
        selected = [r for r in records if r["policy"] == policy_name]
        print(
            f"{policy_name:<20} games={len(selected):>3} "
            f"avg_lines={np.mean([r['lines'] for r in selected]):>6.2f} "
            f"max_lines={max(r['lines'] for r in selected):>4} "
            f"avg_score={np.mean([r['score'] for r in selected]):>7.1f} "
            f"avg_placements={np.mean([r['placements'] for r in selected]):>7.1f} "
            f"avg_policy_decisions_per_second="
            f"{np.mean([r['placements_per_second'] for r in selected]):>8.1f} "
            f"top_out_rate={np.mean([r['top_out'] for r in selected]) * 100:>5.1f}% "
            f"avg_height={np.mean([r['max_height'] for r in selected]):>5.2f} "
            f"avg_holes={np.mean([r['holes'] for r in selected]):>6.2f} "
            f"avg_bumpiness={np.mean([r['bumpiness'] for r in selected]):>5.2f}"
            + (
                f" full_clears={sum(bool(r['puzzle_solved']) for r in selected):>3}"
                f" rate={np.mean([bool(r['puzzle_solved']) for r in selected]) * 100:>5.1f}%"
                if args.three_piece_clear
                else ""
            )
        )
        if policy_name != "lookahead_planner":
            comparison = paired_line_comparison(records, policy_name)
            print(
                f"  vs planner by lines: "
                f"{comparison['wins']}W/"
                f"{comparison['ties']}T/"
                f"{comparison['losses']}L, "
                f"mean={comparison['mean_line_delta']:+.2f}, "
                f"median={comparison['median_line_delta']:+.2f}, "
                f"95% CI=[{comparison['ci95_low']:+.2f}, "
                f"{comparison['ci95_high']:+.2f}]"
            )
        if selected[0]["planner_action_agreement"] is not None:
            print(
                f"  planner action agreement="
                f"{np.mean([r['planner_action_agreement'] for r in selected]) * 100:.1f}% "
                "(see CSV for height/piece/legal-count strata)"
            )
    print(f"Per-seed results: {args.output}")


if __name__ == "__main__":
    main()
