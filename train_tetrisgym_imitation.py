"""Pretrain the shared placement network by imitating the board-state planner."""

import argparse
from datetime import datetime, timezone
import json
import os
import platform
import random
from collections import Counter

import numpy as np
import torch
from torch import nn

from placement_dqn import (
    PlacementDQNAgent,
    encode_state,
    legal_action_mask,
    placement_action,
)
from placement_search import best_placement
from tetrisgym_env import TetrisGym
from experiment_metadata import source_fingerprint


def collect_examples(
    steps, seed, strategy_mode, lookahead_width, include_metadata=False
):
    env = TetrisGym(seed=seed)
    states = []
    masks = []
    actions = []
    heights = []
    lines_cleared = []
    observation = env.reset(seed=seed)

    for _ in range(steps):
        placements = env.valid_actions
        mask = env.get_valid_actions_mask()
        expert = best_placement(
            observation.board.astype(int).tolist(),
            observation.current_piece,
            observation.next_piece,
            strategy_mode=strategy_mode,
            lookahead_width=lookahead_width,
            rng_lookahead=False,
        )
        if expert is None:
            observation = env.reset()
            continue
        action = placement_action(expert.rotation_index, expert.target_col)
        if not mask[action]:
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
        heights.append(
            max(
                int(20 - np.flatnonzero(column)[0]) if np.any(column) else 0
                for column in observation.board.T
            )
        )
        masks.append(mask)
        actions.append(action)
        lines_cleared.append(expert.lines_cleared)
        observation, _, done, _ = env.step(action)
        if done:
            observation = env.reset()

    samples = (
        np.asarray(states, dtype=np.float32),
        np.asarray(masks, dtype=bool),
        np.asarray(actions, dtype=np.int64),
    )
    if not include_metadata:
        return samples
    metadata = {
        "max_height": np.asarray(heights, dtype=np.int16),
        "lines_cleared": np.asarray(lines_cleared, dtype=np.int8),
    }
    return (*samples, metadata)


def imitation_diagnostics(agent, states, masks, actions, metadata):
    with torch.no_grad():
        states_t = torch.as_tensor(states, dtype=torch.float32, device=agent.device)
        masks_t = torch.as_tensor(masks, dtype=torch.bool, device=agent.device)
        predictions = (
            agent.online_net(states_t).masked_fill(~masks_t, -torch.inf).argmax(1)
        ).cpu().numpy()
    correct = predictions == actions
    piece_names = ("I", "J", "L", "O", "S", "T", "Z")
    current_piece = np.argmax(states[:, 200:207], axis=1)
    legal_count = masks.sum(axis=1)

    def accuracy_for(selected):
        count = int(np.count_nonzero(selected))
        return {
            "count": count,
            "accuracy": (
                float(np.mean(correct[selected])) if count else None
            ),
        }

    strata = {
        "height_low_lt7": accuracy_for(metadata["max_height"] < 7),
        "height_medium_7_to_12": accuracy_for(
            (metadata["max_height"] >= 7) & (metadata["max_height"] < 13)
        ),
        "height_high_gte13": accuracy_for(metadata["max_height"] >= 13),
        "legal_actions_few_le8": accuracy_for(legal_count <= 8),
        "legal_actions_medium_9_to16": accuracy_for(
            (legal_count >= 9) & (legal_count <= 16)
        ),
        "legal_actions_many_gt16": accuracy_for(legal_count > 16),
        "planner_line_clear": accuracy_for(metadata["lines_cleared"] > 0),
        "planner_no_line_clear": accuracy_for(metadata["lines_cleared"] == 0),
        "by_piece": {
            piece: accuracy_for(current_piece == index)
            for index, piece in enumerate(piece_names)
        },
    }
    return {
        "examples": len(actions),
        "accuracy": float(np.mean(correct)) if len(actions) else None,
        "strata": strata,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--strategy-mode", choices=("adaptive", "balanced", "survival", "tetris"), default="adaptive")
    parser.add_argument("--lookahead-width", type=int, default=4)
    parser.add_argument("--out", default="checkpoints\\tetrisgym_imitation\\placement_final.pt")
    parser.add_argument("--validation-steps", type=int, default=5_000)
    parser.add_argument("--validation-seed", type=int, default=10_000)
    parser.add_argument("--high-stack-weight", type=float, default=0.0)
    parser.add_argument("--line-clear-weight", type=float, default=0.0)
    args = parser.parse_args()
    if min(
        args.steps, args.epochs, args.batch_size, args.lookahead_width,
        args.validation_steps,
    ) < 1 or min(args.high_stack_weight, args.line_clear_weight) < 0:
        parser.error("steps, epochs, batch-size, and lookahead-width must be positive")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    print(
        f"Collecting {args.steps} planner examples "
        f"(strategy={args.strategy_mode}, lookahead_width={args.lookahead_width})..."
    )
    states, masks, actions, sample_metadata = collect_examples(
        args.steps, args.seed, args.strategy_mode, args.lookahead_width,
        include_metadata=True,
    )
    if len(actions) == 0:
        raise RuntimeError("planner produced no training examples")
    print(f"Collected {len(actions)} examples; action labels={dict(Counter(actions))}")
    validation_states, validation_masks, validation_actions, validation_metadata = (
        collect_examples(
            args.validation_steps,
            args.validation_seed,
            args.strategy_mode,
            args.lookahead_width,
            include_metadata=True,
        )
    )
    print(
        f"Collected {len(validation_actions)} independent validation examples "
        f"(seed={args.validation_seed})"
    )

    agent = PlacementDQNAgent(learning_rate=args.learning_rate)
    optimizer = agent.optimizer
    loss_fn = nn.CrossEntropyLoss(reduction="none")
    sample_weights = (
        1.0
        + args.high_stack_weight * (sample_metadata["max_height"] >= 13)
        + args.line_clear_weight * (sample_metadata["lines_cleared"] > 0)
    ).astype(np.float32)
    indices = np.arange(len(actions))
    for epoch in range(1, args.epochs + 1):
        np.random.shuffle(indices)
        total_loss = 0.0
        total_correct = 0
        total = 0
        for start in range(0, len(indices), args.batch_size):
            batch_indices = indices[start : start + args.batch_size]
            states_t = torch.as_tensor(states[batch_indices], device=agent.device)
            masks_t = torch.as_tensor(masks[batch_indices], device=agent.device)
            actions_t = torch.as_tensor(actions[batch_indices], device=agent.device)
            logits = agent.online_net(states_t).masked_fill(~masks_t, -torch.inf)
            weights_t = torch.as_tensor(
                sample_weights[batch_indices], device=agent.device
            )
            loss = (loss_fn(logits, actions_t) * weights_t).mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.online_net.parameters(), agent.grad_clip)
            optimizer.step()
            total_loss += loss.item() * len(batch_indices)
            total_correct += int((logits.argmax(dim=1) == actions_t).sum().item())
            total += len(batch_indices)
        validation = imitation_diagnostics(
            agent,
            validation_states,
            validation_masks,
            validation_actions,
            validation_metadata,
        )
        print(
            f"[imitation] epoch={epoch}/{args.epochs} "
            f"loss={total_loss / total:.4f} "
            f"train_accuracy={total_correct / total:.3f} "
            f"heldout_accuracy={validation['accuracy']:.3f}"
        )

    agent.update_target()
    output_dir = os.path.dirname(args.out)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    agent.save(args.out)
    print(f"Saved imitation checkpoint to {args.out}")
    diagnostics_path = f"{args.out}.diagnostics.json"
    with open(diagnostics_path, "w", encoding="utf-8") as diagnostics_file:
        json.dump(
            {
                "created_at": datetime.now(timezone.utc).isoformat(),
                "python_version": platform.python_version(),
                "numpy_version": np.__version__,
                "torch_version": torch.__version__,
                "source_fingerprint": source_fingerprint(),
                "arguments": vars(args),
                "train": imitation_diagnostics(
                    agent, states, masks, actions, sample_metadata
                ),
                "validation": imitation_diagnostics(
                    agent,
                    validation_states,
                    validation_masks,
                    validation_actions,
                    validation_metadata,
                ),
            },
            diagnostics_file,
            indent=2,
        )
    print(f"Saved train/held-out diagnostics to {diagnostics_path}")


if __name__ == "__main__":
    main()
