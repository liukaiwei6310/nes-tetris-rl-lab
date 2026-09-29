r"""
pretrain.py (v2)

Same behavior-cloning training as v1, plus: every --demo-every steps,
pauses briefly to run one short live episode with the CURRENT
(in-progress) online_net weights, rendered so you can actually watch the
checkpoint's behavior emerge over training instead of only reading
accuracy numbers.

Deliberately does NOT use render_mode="human" / env.render() -- that's
nes-py's built-in pyglet-based viewer, which PROJECT_HANDOFF.md already
documents as broken on this machine (Python 3.14 + Windows COM/ctypes:
NameError: name 'COMPointer' is not defined). Uses the same cv2-based
approach that's been reliable all session instead: grab the raw color
frame from env.unwrapped.screen and show it with cv2.imshow.

Usage (PowerShell):
    python pretrain.py --data imitation_data.npz --out checkpoints\imitation_pretrained.pt --steps 20000 --rom "C:\Users\liuka\Downloads\Tetris (USA).nes" --demo-every 2000
"""

import argparse

import cv2
import numpy as np
import torch
import torch.nn as nn

from wrappers import make_env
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
    buffer.pos = 0
    buffer.frame_ids[:size] = np.arange(size, dtype=np.int64)
    buffer.total_stored = size
    return buffer


def render_frame(env, window_name="Pretrain demo (in-progress checkpoint)", scale=3):
    frame = getattr(env.unwrapped, "screen", None)
    if frame is None:
        return
    bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    bgr = cv2.resize(bgr, (bgr.shape[1] * scale, bgr.shape[0] * scale), interpolation=cv2.INTER_NEAREST)
    cv2.imshow(window_name, bgr)
    cv2.waitKey(1)


def run_demo(demo_env, dqn_agent, epsilon, max_steps, pretrain_step):
    from collections import deque

    obs, info = demo_env.reset()
    frame_deque = deque([obs] * 4, maxlen=4)
    render_frame(demo_env)

    total_reward = 0.0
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
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--log-every", type=int, default=500)
    parser.add_argument("--rom", type=str, default=None,
                         help="If given, enables periodic gameplay demos with the in-progress checkpoint")
    parser.add_argument("--demo-every", type=int, default=2000, help="Run a demo every N training steps")
    parser.add_argument("--demo-max-steps", type=int, default=1500,
                         help="Cap per demo episode -- an early/bad checkpoint could otherwise loop or stall for a long time")
    parser.add_argument("--demo-epsilon", type=float, default=0.05)
    args = parser.parse_args()

    print(f"Loading {args.data} ...")
    buffer = load_buffer(args.data)
    print(f"Loaded {len(buffer)} frames.")

    dqn_agent = DQNAgent(num_actions=args.num_actions, lr=args.lr)
    optimizer = dqn_agent.optimizer
    loss_fn = nn.CrossEntropyLoss()

    demo_env = None
    if args.rom:
        demo_env = make_env(args.rom)
        print(f"Demos enabled: will show a live episode every {args.demo_every} steps.")
    else:
        print("No --rom given -- demos disabled, training will only print loss/accuracy.")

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
    print("Loadable via play.py --checkpoint, or as a starting point for train.py once it supports")
    print("resuming from a checkpoint instead of always initializing randomly.")


if __name__ == "__main__":
    main()
