r"""
pretrain_v3.py

Behavior cloning on an imitation dataset (from generate_imitation_data_v2.py),
same overall flow as pretrain_v2.py, with two changes aimed at the problem
the v2 dataset has:

  * The labels are very lopsided: ~85% are NOOP/down, while the decisions that
    actually carry the planner's intent (rotate A/B, shift left/right) are
    ~15% combined. A plain cross-entropy model can hit ~85% "accuracy" by
    almost never rotating or shifting. So:
      1. The loss is class-weighted (inverse-frequency ** --class-weight-power,
         default 0.5 = square-root weighting; 0 turns it off; 1 = full
         inverse frequency).
      2. Logs report PER-ACTION RECALL, not just overall accuracy. Watch the
         A/B/right/left recall -- that is what tells you whether the network
         is learning the planner's placements.

Also unchanged from v2: optional periodic live demo with the in-progress
weights (cv2, not pyglet), --num-actions 6, saves via DQNAgent.save().
ReplayBuffer sampling is now fast (vectorized index scan), so long runs no
longer slow down as the buffer fills.

Usage (PowerShell, from the project folder):
  python pretrain_v3.py --data imitation_data_v2.npz --out checkpoints\imitation_pretrained_v3.pt --steps 40000 --rom "C:\Users\liuka\Downloads\Tetris (USA).nes" --demo-every 5000
"""

import argparse
from collections import deque

import cv2
import numpy as np
import torch
import torch.nn as nn

from agent import DQNAgent
from replay_buffer import ReplayBuffer
from wrappers import make_env

ACTION_NAMES = ["NOOP", "A", "B", "right", "left", "down"]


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
    buffer.pos = 0
    buffer.frame_ids[:size] = np.arange(size, dtype=np.int64)
    buffer.total_stored = size
    return buffer


def compute_class_weights(actions, num_actions, power):
    """Inverse-frequency ** power, normalized so the sample-weighted mean
    weight is 1 (keeps the loss scale comparable to unweighted training).
    Actions that never occur get weight 1."""
    counts = np.bincount(actions, minlength=num_actions).astype(np.float64)
    total = counts.sum()
    weights = np.ones(num_actions, dtype=np.float64)
    present = counts > 0
    if power > 0:
        weights[present] = (total / (present.sum() * counts[present])) ** power
    weights /= (weights * counts).sum() / total
    return weights.astype(np.float32), counts


def render_frame(env, window_name="Pretrain demo (in-progress checkpoint)", scale=3):
    frame = getattr(env.unwrapped, "screen", None)
    if frame is None:
        return
    bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    bgr = cv2.resize(bgr, (bgr.shape[1] * scale, bgr.shape[0] * scale), interpolation=cv2.INTER_NEAREST)
    cv2.imshow(window_name, bgr)
    cv2.waitKey(1)


def run_demo(demo_env, dqn_agent, epsilon, max_steps, pretrain_step):
    obs, info = demo_env.reset()
    frame_deque = deque([obs] * 4, maxlen=4)
    render_frame(demo_env)

    total_reward = 0.0
    t = 0
    for t in range(max_steps):
        state = np.stack(frame_deque, axis=0)
        action = dqn_agent.select_action(state, epsilon)
        obs, reward, terminated, truncated, info = demo_env.step(action)
        frame_deque.append(obs)
        total_reward += reward
        render_frame(demo_env)
        if terminated or truncated:
            break

    print(f"  [demo @ step {pretrain_step}] ran {t + 1} steps, total_reward={total_reward:.2f}, "
          f"lines={info.get('number_of_lines', 0)}, score={info.get('score', 0)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--num-actions", type=int, default=6)
    parser.add_argument("--steps", type=int, default=40_000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--log-every", type=int, default=1000)
    parser.add_argument("--class-weight-power", type=float, default=0.5,
                        help="0 = plain cross-entropy, 0.5 = sqrt inverse-frequency, 1 = full inverse-frequency")
    parser.add_argument("--rom", type=str, default=None,
                        help="If given, enables periodic gameplay demos with the in-progress checkpoint")
    parser.add_argument("--demo-every", type=int, default=5000)
    parser.add_argument("--demo-max-steps", type=int, default=1500)
    parser.add_argument("--demo-epsilon", type=float, default=0.05)
    args = parser.parse_args()

    print(f"Loading {args.data} ...")
    buffer = load_buffer(args.data)
    print(f"Loaded {len(buffer)} frames.")

    weights, counts = compute_class_weights(buffer.actions[: buffer.size], args.num_actions, args.class_weight_power)
    print("Class balance and loss weights:")
    for i in range(args.num_actions):
        name = ACTION_NAMES[i] if i < len(ACTION_NAMES) else str(i)
        print(f"  {i} {name:5s}: {int(counts[i]):7d} ({counts[i] / counts.sum():.1%})  weight={weights[i]:.2f}")

    dqn_agent = DQNAgent(num_actions=args.num_actions, lr=args.lr)
    optimizer = dqn_agent.optimizer
    loss_fn = nn.CrossEntropyLoss(weight=torch.from_numpy(weights).to(dqn_agent.device))

    demo_env = None
    if args.rom:
        demo_env = make_env(args.rom)
        print(f"Demos enabled: one live episode every {args.demo_every} steps.")
    else:
        print("No --rom given -- demos disabled, training will only print loss/recall.")

    running_loss = 0.0
    hits = np.zeros(args.num_actions, dtype=np.int64)
    seen = np.zeros(args.num_actions, dtype=np.int64)
    steps_in_window = 0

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

        preds = logits.argmax(dim=1).cpu().numpy()
        running_loss += loss.item()
        steps_in_window += 1
        for c in range(args.num_actions):
            mask = actions == c
            n_c = int(mask.sum())
            if n_c:
                seen[c] += n_c
                hits[c] += int((preds[mask] == c).sum())

        if step % args.log_every == 0:
            overall = hits.sum() / max(1, seen.sum())
            recall_str = "  ".join(
                f"{ACTION_NAMES[c] if c < len(ACTION_NAMES) else c}={hits[c] / seen[c]:.2f}" if seen[c] else
                f"{ACTION_NAMES[c] if c < len(ACTION_NAMES) else c}=n/a"
                for c in range(args.num_actions)
            )
            print(f"[step {step}/{args.steps}] loss={running_loss / steps_in_window:.4f} "
                  f"accuracy={overall:.3f} | recall: {recall_str}")
            running_loss = 0.0
            hits[:] = 0
            seen[:] = 0
            steps_in_window = 0

        if demo_env is not None and step % args.demo_every == 0:
            dqn_agent.online_net.eval()
            run_demo(demo_env, dqn_agent, args.demo_epsilon, args.demo_max_steps, step)
            dqn_agent.online_net.train()

    if demo_env is not None:
        demo_env.close()
        cv2.destroyAllWindows()

    dqn_agent.update_target()
    dqn_agent.save(args.out)
    print(f"\nSaved pretrained checkpoint to {args.out}")
    print("Warm-start RL from it with: python train.py --init-checkpoint <that path> --eps-start 0.1 ...")


if __name__ == "__main__":
    main()
