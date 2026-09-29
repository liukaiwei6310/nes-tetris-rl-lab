"""Iterative planner correction (DAgger) for the placement policy."""

import argparse
from datetime import datetime, timezone
import json
import os
import random
import platform
import time

import numpy as np
import torch
from torch import nn

from evaluate_tetrisgym import evaluate_policy
from experiment_metadata import source_fingerprint
from placement_dqn import PlacementDQNAgent, encode_state, placement_action
from placement_search import best_placement
from tetrisgym_env import TetrisGym
from train_tetrisgym_imitation import collect_examples, imitation_diagnostics


def collect_policy_states(agent, steps, seed, epsilon=0.05):
    """Follow the learner while recording the planner's label at each visit."""
    env = TetrisGym(seed=seed)
    observation = env.reset(seed=seed)
    states = []
    masks = []
    actions = []
    heights = []
    lines_cleared = []
    for _ in range(steps):
        mask = env.get_valid_actions_mask()
        expert = best_placement(
            observation.board.astype(int).tolist(),
            observation.current_piece,
            observation.next_piece,
            strategy_mode="adaptive",
            lookahead_width=4,
            rng_lookahead=False,
        )
        if expert is None:
            observation = env.reset()
            continue
        expert_action = placement_action(expert.rotation_index, expert.target_col)
        if not mask[expert_action]:
            raise RuntimeError("planner selected an action the environment marked illegal")

        states.append(
            encode_state(
                observation.board,
                observation.current_piece,
                observation.next_piece,
                observation.lines,
                observation.next_next_piece,
            )
        )
        masks.append(mask)
        actions.append(expert_action)
        heights.append(
            max(
                int(20 - np.flatnonzero(column)[0]) if np.any(column) else 0
                for column in observation.board.T
            )
        )
        lines_cleared.append(expert.lines_cleared)

        learner_action = agent.select_action(
            states[-1], mask, epsilon=epsilon
        )
        observation, _, done, _ = env.step(learner_action)
        if done:
            observation = env.reset()

    return (
        np.asarray(states, dtype=np.float32),
        np.asarray(masks, dtype=bool),
        np.asarray(actions, dtype=np.int64),
        {
            "max_height": np.asarray(heights, dtype=np.int16),
            "lines_cleared": np.asarray(lines_cleared, dtype=np.int8),
        },
    )


def train_epochs(
    agent, states, masks, actions, metadata, epochs, batch_size,
    high_stack_weight, line_clear_weight,
):
    loss_fn = nn.CrossEntropyLoss(reduction="none")
    weights = (
        1.0
        + high_stack_weight * (metadata["max_height"] >= 13)
        + line_clear_weight * (metadata["lines_cleared"] > 0)
    ).astype(np.float32)
    indices = np.arange(len(actions))
    for epoch in range(1, epochs + 1):
        np.random.shuffle(indices)
        loss_sum = 0.0
        correct = 0
        total = 0
        for start in range(0, len(indices), batch_size):
            selected = indices[start : start + batch_size]
            state_t = torch.as_tensor(states[selected], device=agent.device)
            masks_t = torch.as_tensor(masks[selected], device=agent.device)
            actions_t = torch.as_tensor(actions[selected], device=agent.device)
            weights_t = torch.as_tensor(weights[selected], device=agent.device)
            logits = agent.online_net(state_t).masked_fill(~masks_t, -torch.inf)
            loss = (loss_fn(logits, actions_t) * weights_t).mean()
            agent.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.online_net.parameters(), agent.grad_clip)
            agent.optimizer.step()
            loss_sum += float(loss.item()) * len(selected)
            correct += int((logits.argmax(dim=1) == actions_t).sum().item())
            total += len(selected)
        print(
            f"[dagger] epoch={epoch}/{epochs} "
            f"loss={loss_sum / total:.4f} train_accuracy={correct / total:.3f}"
        )
    agent.update_target()


def _combine_metadata(left, right):
    return {
        key: np.concatenate((left[key], right[key]))
        for key in ("max_height", "lines_cleared")
    }


def _save_agent(agent, path):
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    temporary = f"{path}.tmp"
    try:
        agent.save(temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--initial-examples", type=int, default=20_000)
    parser.add_argument("--rollout-steps", type=int, default=5_000)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--rollout-epsilon", type=float, default=0.05)
    parser.add_argument("--validation-seed", type=int, default=10_000)
    parser.add_argument("--validation-games", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--high-stack-weight", type=float, default=0.0)
    parser.add_argument("--line-clear-weight", type=float, default=0.0)
    parser.add_argument("--out", default="artifacts\\checkpoints\\planner_dagger.pt")
    args = parser.parse_args()

    positive = (
        args.initial_examples, args.rollout_steps, args.iterations,
        args.epochs, args.batch_size, args.validation_games, args.max_steps,
    )
    if min(positive) < 1:
        parser.error("example counts, iterations, epochs, batch size, and evaluation limits must be positive")
    if not 0.0 <= args.rollout_epsilon <= 1.0:
        parser.error("rollout-epsilon must be between 0 and 1")
    if min(args.high_stack_weight, args.line_clear_weight) < 0:
        parser.error("sample weights must be non-negative")
    training_seeds = set(range(args.seed, args.seed + args.iterations + 1))
    validation_seeds = set(
        range(args.validation_seed, args.validation_seed + args.validation_games)
    )
    if training_seeds & validation_seeds:
        parser.error("DAgger rollout and validation seeds must be disjoint")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    agent = PlacementDQNAgent(learning_rate=3e-4)
    started = time.perf_counter()
    initial_collection_started = time.perf_counter()
    print(f"[dagger] collecting {args.initial_examples} expert demonstrations")
    states, masks, actions, metadata = collect_examples(
        args.initial_examples, args.seed, "adaptive", 4, include_metadata=True
    )
    initial_collection_seconds = time.perf_counter() - initial_collection_started

    validation_seeds = sorted(validation_seeds)
    validation_env = TetrisGym(max_steps=args.max_steps)
    best_score = None
    best_iteration = None
    history = []

    for iteration in range(args.iterations + 1):
        iteration_started = time.perf_counter()
        training_started = time.perf_counter()
        train_epochs(
            agent,
            states,
            masks,
            actions,
            metadata,
            args.epochs,
            args.batch_size,
            args.high_stack_weight,
            args.line_clear_weight,
        )
        training_seconds = time.perf_counter() - training_started
        evaluation_started = time.perf_counter()
        per_seed = [
            evaluate_policy(
                validation_env,
                lambda observation, legal: agent.select_action(
                    encode_state(
                        observation.board,
                        observation.current_piece,
                        observation.next_piece,
                        observation.lines,
                        observation.next_next_piece,
                    ),
                    validation_env.get_valid_actions_mask(),
                    0.0,
                ),
                seed,
                args.max_steps,
            )
            for seed in validation_seeds
        ]
        evaluation_seconds = time.perf_counter() - evaluation_started
        average_lines = float(np.mean([row["lines"] for row in per_seed]))
        average_placements = float(np.mean([row["placements"] for row in per_seed]))
        result = {
            "iteration": iteration,
            "aggregated_examples": len(actions),
            "validation_avg_lines": average_lines,
            "validation_avg_placements": average_placements,
            "validation_top_out_rate": float(
                np.mean([row["top_out"] for row in per_seed])
            ),
            "training_seconds": training_seconds,
            "evaluation_seconds": evaluation_seconds,
        }
        history.append(result)
        print(
            f"[dagger] iteration={iteration} examples={len(actions)} "
            f"validation_lines={average_lines:.2f} "
            f"validation_placements={average_placements:.1f} "
            f"top_out_rate={result['validation_top_out_rate']:.1%}"
        )
        score = (average_lines, average_placements)
        if best_score is None or score > best_score:
            best_score = score
            best_iteration = iteration
            _save_agent(agent, args.out)
            print(f"[dagger] saved best checkpoint to {args.out}")

        if iteration == args.iterations:
            result["iteration_seconds"] = time.perf_counter() - iteration_started
            break
        rollout_started = time.perf_counter()
        added = collect_policy_states(
            agent,
            args.rollout_steps,
            args.seed + iteration + 1,
            args.rollout_epsilon,
        )
        states = np.concatenate((states, added[0]))
        masks = np.concatenate((masks, added[1]))
        actions = np.concatenate((actions, added[2]))
        metadata = _combine_metadata(metadata, added[3])
        result["rollout_seconds"] = time.perf_counter() - rollout_started
        result["iteration_seconds"] = time.perf_counter() - iteration_started
        print(
            f"[dagger] added {len(added[2])} planner labels from "
            f"learner-visited states"
        )

    diagnostics_path = f"{args.out}.diagnostics.json"
    with open(diagnostics_path, "w", encoding="utf-8") as output:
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
                "history": history,
                "validation_seeds": validation_seeds,
                "best_validation": best_score,
                "best_iteration": best_iteration,
                "final_imitation_diagnostics": imitation_diagnostics(
                    agent, states, masks, actions, metadata
                ),
            },
            output,
            indent=2,
        )
    print(f"[dagger] saved iteration history to {diagnostics_path}")


if __name__ == "__main__":
    main()
