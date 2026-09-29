"""Train a shared legal-placement scorer with iterative planner correction."""

import argparse
from datetime import datetime, timezone
import json
import os
import platform
import random
import time

import numpy as np
import torch
from torch import nn

from candidate_ranker import CandidateRanker, candidate_batch
from evaluate_tetrisgym import evaluate_policy, planner_action
from experiment_metadata import source_fingerprint
from placement_search import best_placement, generate_all_placements
from tetrisgym_env import TetrisGym


def collect_labels(steps, seed, ranker=None, epsilon=0.0):
    env = TetrisGym(seed=seed)
    observation = env.reset(seed=seed)
    features_data = np.zeros(
        (steps, 40, 37), dtype=np.float32
    )
    masks_data = np.zeros((steps, 40), dtype=bool)
    targets = np.zeros(steps, dtype=np.int64)
    collected = 0
    for _ in range(steps):
        placements = generate_all_placements(
            observation.board.astype(int).tolist(), observation.current_piece
        )
        if not placements:
            observation = env.reset()
            continue
        features, mask = candidate_batch(
            observation.board,
            observation.current_piece,
            observation.next_piece,
            placements,
        )
        teacher = best_placement(
            observation.board.astype(int).tolist(),
            observation.current_piece,
            observation.next_piece,
            strategy_mode="adaptive",
            lookahead_width=4,
            rng_lookahead=False,
        )
        if teacher is None:
            observation = env.reset()
            continue
        target = teacher.rotation_index * 10 + teacher.target_col
        if not mask[target]:
            raise RuntimeError("planner selected an illegal candidate action")
        features_data[collected] = features
        masks_data[collected] = mask
        targets[collected] = target
        collected += 1

        if ranker is None:
            action = planner_action(observation, env.get_valid_action_ids())
        else:
            action = ranker.select_action(features, mask, epsilon)
        observation, _, done, _ = env.step(action)
        if done:
            observation = env.reset()

    return (
        features_data[:collected],
        masks_data[:collected],
        targets[:collected],
    )


def train_epochs(ranker, features, masks, targets, epochs, batch_size):
    loss_fn = nn.CrossEntropyLoss()
    indices = np.arange(len(targets))
    for epoch in range(1, epochs + 1):
        np.random.shuffle(indices)
        weighted_loss = 0.0
        correct = 0
        count = 0
        for start in range(0, len(indices), batch_size):
            selected = indices[start : start + batch_size]
            feature_t = torch.as_tensor(
                features[selected], dtype=torch.float32, device=ranker.device
            )
            mask_t = torch.as_tensor(masks[selected], device=ranker.device)
            target_t = torch.as_tensor(
                targets[selected], dtype=torch.long, device=ranker.device
            )
            logits = ranker.network(feature_t).masked_fill(~mask_t, -torch.inf)
            loss = loss_fn(logits, target_t)
            ranker.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(ranker.network.parameters(), 10.0)
            ranker.optimizer.step()
            weighted_loss += float(loss.item()) * len(selected)
            correct += int((logits.argmax(dim=1) == target_t).sum().item())
            count += len(selected)
        print(
            f"[candidate] epoch={epoch}/{epochs} "
            f"loss={weighted_loss / count:.4f} "
            f"planner_choice_accuracy={correct / count:.3f}"
        )


def policy_for(ranker, env):
    def choose(observation, legal_actions):
        placements = generate_all_placements(
            observation.board.astype(int).tolist(), observation.current_piece
        )
        features, mask = candidate_batch(
            observation.board,
            observation.current_piece,
            observation.next_piece,
            placements,
        )
        if not np.array_equal(mask, env.get_valid_actions_mask()):
            raise RuntimeError("candidate scorer and environment legal masks disagree")
        return ranker.select_action(features, mask, 0.0)

    return choose


def save_checkpoint(ranker, path):
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    temporary = f"{path}.tmp"
    try:
        ranker.save(temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def write_diagnostics(
    path,
    args,
    started,
    initial_collection_seconds,
    history,
    best_iteration,
    best_score,
    validation_seeds,
):
    with open(path, "w", encoding="utf-8") as output:
        json.dump(
            {
                "created_at": datetime.now(timezone.utc).isoformat(),
                "python_version": platform.python_version(),
                "numpy_version": np.__version__,
                "torch_version": torch.__version__,
                "source_fingerprint": source_fingerprint(),
                "arguments": vars(args),
                "initial_collection_seconds": initial_collection_seconds,
                "total_seconds": time.perf_counter() - started,
                "best_iteration": best_iteration,
                "best_validation": best_score,
                "validation_seeds": validation_seeds,
                "history": history,
            },
            output,
            indent=2,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--initial-examples", type=int, default=10_000)
    parser.add_argument("--rollout-steps", type=int, default=3_000)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--rollout-epsilon", type=float, default=0.05)
    parser.add_argument("--validation-seed", type=int, default=10_000)
    parser.add_argument("--validation-games", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--out", default="artifacts\\checkpoints\\candidate_ranker.pt")
    parser.add_argument("--resume", help="Continue from a candidate-ranker checkpoint")
    parser.add_argument(
        "--time-limit-hours",
        type=float,
        help="Stop after the current complete iteration once this wall-clock budget expires",
    )
    parser.add_argument(
        "--max-training-examples",
        type=int,
        default=100_000,
        help="Retain only the most recent examples to bound memory (default: 100000)",
    )
    args = parser.parse_args()
    positive = (
        args.initial_examples,
        args.rollout_steps,
        args.iterations,
        args.epochs,
        args.batch_size,
        args.validation_games,
        args.max_steps,
        args.max_training_examples,
    )
    if min(positive) < 1:
        parser.error("all example counts, epochs, games, and step limits must be positive")
    if not 0 <= args.rollout_epsilon <= 1:
        parser.error("rollout-epsilon must be between 0 and 1")
    if args.time_limit_hours is not None and args.time_limit_hours <= 0:
        parser.error("time-limit-hours must be positive")
    training_seeds = set(range(args.seed, args.seed + args.iterations + 1))
    validation_seeds = set(
        range(args.validation_seed, args.validation_seed + args.validation_games)
    )
    if training_seeds & validation_seeds:
        parser.error("training/rollout and validation seeds must be disjoint")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    ranker = CandidateRanker(device="cpu")
    if args.resume:
        ranker.load(args.resume)
        print(f"[candidate] resumed checkpoint {args.resume}")
    started = time.perf_counter()

    data_started = time.perf_counter()
    print(
        f"[candidate] collecting {args.initial_examples} planner-labeled "
        "learner-visited states"
    )
    features, masks, targets = collect_labels(
        args.initial_examples,
        args.seed,
        ranker=ranker,
        epsilon=args.rollout_epsilon,
    )
    initial_collection_seconds = time.perf_counter() - data_started
    validation_env = TetrisGym(max_steps=args.max_steps)
    best_score = None
    best_iteration = None
    history = []
    validation_seeds = sorted(validation_seeds)

    baseline_started = time.perf_counter()
    baseline_rows = [
        evaluate_policy(
            validation_env,
            policy_for(ranker, validation_env),
            seed,
            args.max_steps,
            compare_to_planner=True,
        )
        for seed in validation_seeds
    ]
    best_score = (
        float(np.mean([row["lines"] for row in baseline_rows])),
        float(np.mean([row["placements"] for row in baseline_rows])),
    )
    baseline_result = {
        "iteration": "resume_baseline",
        "examples": len(targets),
        "validation_avg_lines": best_score[0],
        "validation_avg_placements": best_score[1],
        "validation_top_out_rate": float(
            np.mean([row["top_out"] for row in baseline_rows])
        ),
        "planner_agreement": float(
            np.mean([row["planner_action_agreement"] for row in baseline_rows])
        ),
        "validation_seconds": time.perf_counter() - baseline_started,
    }
    history.append(baseline_result)
    save_checkpoint(ranker, args.out)
    print(
        f"[candidate] resume baseline lines={best_score[0]:.2f} "
        f"placements={best_score[1]:.1f} "
        f"planner_agreement={baseline_result['planner_agreement']:.1%}"
    )
    latest_path = f"{args.out}.latest"
    diagnostics_path = f"{args.out}.diagnostics.json"
    write_diagnostics(
        diagnostics_path,
        args,
        started,
        initial_collection_seconds,
        history,
        best_iteration,
        best_score,
        validation_seeds,
    )

    for iteration in range(args.iterations + 1):
        iteration_started = time.perf_counter()
        train_started = time.perf_counter()
        train_epochs(
            ranker, features, masks, targets, args.epochs, args.batch_size
        )
        training_seconds = time.perf_counter() - train_started
        validation_started = time.perf_counter()
        per_seed = [
            evaluate_policy(
                validation_env,
                policy_for(ranker, validation_env),
                seed,
                args.max_steps,
                compare_to_planner=True,
            )
            for seed in validation_seeds
        ]
        validation_seconds = time.perf_counter() - validation_started
        average_lines = float(np.mean([row["lines"] for row in per_seed]))
        average_placements = float(np.mean([row["placements"] for row in per_seed]))
        result = {
            "iteration": iteration,
            "examples": len(targets),
            "validation_avg_lines": average_lines,
            "validation_avg_placements": average_placements,
            "validation_top_out_rate": float(
                np.mean([row["top_out"] for row in per_seed])
            ),
            "planner_agreement": float(
                np.mean([row["planner_action_agreement"] for row in per_seed])
            ),
            "training_seconds": training_seconds,
            "validation_seconds": validation_seconds,
        }
        history.append(result)
        score = (average_lines, average_placements)
        print(
            f"[candidate] iteration={iteration} examples={len(targets)} "
            f"lines={average_lines:.2f} placements={average_placements:.1f} "
            f"top_out_rate={result['validation_top_out_rate']:.1%} "
            f"planner_agreement={result['planner_agreement']:.1%}"
        )
        save_checkpoint(ranker, latest_path)
        if best_score is None or score > best_score:
            best_score = score
            best_iteration = iteration
            save_checkpoint(ranker, args.out)
            print(f"[candidate] saved best checkpoint {args.out}")

        result["iteration_seconds"] = time.perf_counter() - iteration_started
        write_diagnostics(
            diagnostics_path,
            args,
            started,
            initial_collection_seconds,
            history,
            best_iteration,
            best_score,
            validation_seeds,
        )
        if (
            args.time_limit_hours is not None
            and time.perf_counter() - started >= args.time_limit_hours * 3600
        ):
            print("[candidate] time limit reached; stopping after completed iteration")
            break

        if iteration == args.iterations:
            break
        rollout_started = time.perf_counter()
        new_data = collect_labels(
            args.rollout_steps,
            args.seed + iteration + 1,
            ranker=ranker,
            epsilon=args.rollout_epsilon,
        )
        features = np.concatenate((features, new_data[0]))
        masks = np.concatenate((masks, new_data[1]))
        targets = np.concatenate((targets, new_data[2]))
        if len(targets) > args.max_training_examples:
            features = features[-args.max_training_examples :]
            masks = masks[-args.max_training_examples :]
            targets = targets[-args.max_training_examples :]
        result["rollout_seconds"] = time.perf_counter() - rollout_started
        result["iteration_seconds"] = time.perf_counter() - iteration_started
        print(f"[candidate] added {len(new_data[2])} learner-visited states")
        if (
            args.time_limit_hours is not None
            and time.perf_counter() - started >= args.time_limit_hours * 3600
        ):
            print("[candidate] time limit reached; stopping after completed rollout")
            break

    write_diagnostics(
        diagnostics_path,
        args,
        started,
        initial_collection_seconds,
        history,
        best_iteration,
        best_score,
        validation_seeds,
    )
    print(f"[candidate] saved diagnostics to {diagnostics_path}")


if __name__ == "__main__":
    main()
