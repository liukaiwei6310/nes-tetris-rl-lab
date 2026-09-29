r"""
pretrain.py

Loads the dataset generate_imitation_data.py produced, and does
supervised behavior cloning: trains model.py's DuelingQNetwork to predict
the planner's recorded action from the state, treating its Q-value
outputs as classification logits (a standard, simple way to get a DQN's
network into a reasonable region before real RL fine-tuning -- the
network isn't learning correct Q-values yet, just "what would the expert
press here", which is exactly what a warm start needs).

Reuses agent.DQNAgent as-is (rather than building a separate network
wrapper) so the resulting checkpoint is saved in EXACTLY the format
agent.py/train.py/play.py already expect -- loadable with plain
DQNAgent.load(), no special-casing needed anywhere else in the project.

Usage (PowerShell):
    python pretrain.py --data imitation_data.npz --out checkpoints\imitation_pretrained.pt --steps 20000
"""

import argparse

import numpy as np
import torch
import torch.nn as nn

from replay_buffer import ReplayBuffer
from agent import DQNAgent


def load_buffer(npz_path):
    data = np.load(npz_path)
    frames = data["frames"]
    actions = data["actions"]
    rewards = data["rewards"]
    dones = data["dones"]
    size = len(frames)

    buffer = ReplayBuffer(capacity=size, frame_shape=frames.shape[1:])
    buffer.frames[:size] = frames
    buffer.actions[:size] = actions
    buffer.rewards[:size] = rewards
    buffer.dones[:size] = dones
    buffer.size = size
    buffer.pos = 0  # static full dataset; no further entries are appended
    buffer.frame_ids[:size] = np.arange(size, dtype=np.int64)
    buffer.total_stored = size
    return buffer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True, help="Path to the .npz from generate_imitation_data.py")
    parser.add_argument("--out", type=str, required=True, help="Checkpoint output path (.pt), loadable via DQNAgent.load()")
    parser.add_argument("--num-actions", type=int, default=6, help="Must match the env's action_space.n (SIMPLE_MOVEMENT -> 6)")
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--log-every", type=int, default=500)
    args = parser.parse_args()

    print(f"Loading {args.data} ...")
    buffer = load_buffer(args.data)
    print(f"Loaded {len(buffer)} frames.")

    dqn_agent = DQNAgent(num_actions=args.num_actions, lr=args.lr)
    # DQNAgent's own optimizer is fine to reuse directly -- same online_net,
    # same Adam, just a different loss function for this phase.
    optimizer = dqn_agent.optimizer
    loss_fn = nn.CrossEntropyLoss()

    running_loss = 0.0
    running_correct = 0
    running_count = 0

    for step in range(1, args.steps + 1):
        states, actions, _rewards, _next_states, _dones = buffer.sample(args.batch_size)

        states_t = torch.from_numpy(states).to(dqn_agent.device)
        actions_t = torch.from_numpy(actions).long().to(dqn_agent.device)

        logits = dqn_agent.online_net(states_t)
        loss = loss_fn(logits, actions_t)

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(dqn_agent.online_net.parameters(), dqn_agent.grad_clip)
        optimizer.step()

        running_loss += loss.item()
        running_correct += (logits.argmax(dim=1) == actions_t).sum().item()
        running_count += args.batch_size

        if step % args.log_every == 0:
            avg_loss = running_loss / args.log_every
            accuracy = running_correct / running_count
            print(f"[step {step}/{args.steps}] loss={avg_loss:.4f} action_match_accuracy={accuracy:.3f}")
            running_loss = 0.0
            running_correct = 0
            running_count = 0

    dqn_agent.update_target()  # keep target_net in sync before saving, matching train.py's convention
    dqn_agent.save(args.out)
    print(f"\nSaved pretrained checkpoint to {args.out}")
    print("This is loadable directly via play.py --checkpoint (to sanity-check it plays SOMETHING")
    print("reasonable, not randomly) or fine-tuned with train.py --init-checkpoint.")


if __name__ == "__main__":
    main()
