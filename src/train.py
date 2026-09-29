r"""
Train a Double/Dueling DQN agent to play NES Tetris.

Each run is a named agent: checkpoints go in checkpoints/<agent-name>/
instead of overwriting a single shared file, and the run's full config
(hyperparameters + reward weights) is recorded in the agent registry so
later you can list, compare, or load any past agent by name.

Example (PowerShell):
    python train.py --agent-name aggressive --rom "C:\roms\tetris.nes" `
        --steps 2000000 --w-height 1.0

    python train.py --agent-name cautious --rom "C:\roms\tetris.nes" `
        --steps 2000000 --w-height 2.0 --game-over-penalty 10

Requires a legally-obtained NES Tetris ROM file; none is included here.
"""

import argparse
import csv
import os
import time
from collections import deque

import numpy as np

from wrappers import make_env
from replay_buffer import ReplayBuffer
from agent import DQNAgent
import agent_registry


def linear_epsilon(step, start, end, decay_steps):
    frac = min(1.0, step / max(1, decay_steps))
    return start + frac * (end - start)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent-name", type=str, required=True, help="Unique name for this agent; its checkpoints live under checkpoint-root/<agent-name>/")
    parser.add_argument("--rom", type=str, required=True, help="Path to NES Tetris ROM (.nes)")
    parser.add_argument("--steps", type=int, default=2_000_000)
    parser.add_argument("--buffer-size", type=int, default=200_000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--eps-start", type=float, default=1.0)
    parser.add_argument("--eps-end", type=float, default=0.05)
    parser.add_argument("--eps-decay-steps", type=int, default=500_000)
    parser.add_argument("--learning-starts", type=int, default=20_000)
    parser.add_argument("--train-freq", type=int, default=4)
    parser.add_argument("--target-update-freq", type=int, default=10_000)
    parser.add_argument("--checkpoint-root", type=str, default="checkpoints", help="Parent directory holding every agent's subfolder + the shared registry.json")
    parser.add_argument("--checkpoint-freq", type=int, default=50_000)
    parser.add_argument("--log-freq", type=int, default=1_000)
    parser.add_argument("--frame-skip", type=int, default=4)
    parser.add_argument("--w-score", type=float, default=0.001, help="Reward weight on score delta")
    parser.add_argument("--w-lines", type=float, default=1.0, help="Reward weight on lines-cleared delta")
    parser.add_argument("--w-height", type=float, default=0.5, help="Reward penalty weight on board-height increase")
    parser.add_argument("--w-holes", type=float, default=0.05, help="Reward penalty weight on hole-count increase (holes = empty cells with a filled cell above them, read from RAM)")
    parser.add_argument("--w-bumpiness", type=float, default=0.02, help="Reward penalty weight on bumpiness increase (jaggedness of the column-height profile, read from RAM)")
    parser.add_argument("--game-over-penalty", type=float, default=5.0)
    parser.add_argument("--strategy-mode", choices=["none", "clean", "tetris"], default="clean", help="Dense board-quality bias: clean favors survival; tetris also encourages a capped right-side I-piece well")
    parser.add_argument("--strategy-bias", type=float, default=0.15, help="Strength of the strategy-mode reward difference; use 0 to disable it without changing the mode")
    parser.add_argument("--render", action="store_true", help="Open a live game window while training. Much slower (every frame is drawn to screen) -- use for watching/debugging, not for real training runs.")
    parser.add_argument("--render-every", type=int, default=1, help="Only render every Nth step when --render is set, to trade visual smoothness for speed")
    parser.add_argument("--init-checkpoint", type=str, default=None, help="Optional DQN checkpoint to load before fine-tuning")
    args = parser.parse_args()

    agent_dir = agent_registry.agent_dir(args.checkpoint_root, args.agent_name)
    os.makedirs(agent_dir, exist_ok=True)

    config = vars(args).copy()
    config["started_at"] = time.time()
    agent_registry.register_agent(args.checkpoint_root, args.agent_name, config)
    print(f"[agent] registered '{args.agent_name}' -> {agent_dir}")

    metrics_path = os.path.join(agent_dir, "metrics.csv")
    metrics_file = open(metrics_path, "w", newline="")
    metrics_writer = csv.writer(metrics_file)
    metrics_writer.writerow(["step", "episodes", "epsilon", "avg_reward", "avg_lines", "loss", "sps"])
    metrics_file.flush()

    env = make_env(
        args.rom,
        render_mode="human" if args.render else None,
        skip=args.frame_skip,
        w_score=args.w_score,
        w_lines=args.w_lines,
        w_height=args.w_height,
        w_holes=args.w_holes,
        w_bumpiness=args.w_bumpiness,
        game_over_penalty=args.game_over_penalty,
        strategy_mode=args.strategy_mode,
        strategy_bias=args.strategy_bias,
    )
    num_actions = env.action_space.n

    buffer = ReplayBuffer(capacity=args.buffer_size)
    dqn_agent = DQNAgent(num_actions=num_actions, lr=args.lr, gamma=args.gamma)
    if args.init_checkpoint:
        dqn_agent.load(args.init_checkpoint)
        print(f"[agent] initialized from {args.init_checkpoint}")

    obs, info = env.reset()
    frame_deque = deque([obs] * 4, maxlen=4)

    episode_reward = 0.0
    episode_lines = 0
    episode_count = 0
    recent_rewards = deque(maxlen=20)
    recent_lines = deque(maxlen=20)
    start_time = time.time()

    for step in range(1, args.steps + 1):
        epsilon = linear_epsilon(step, args.eps_start, args.eps_end, args.eps_decay_steps)

        state = np.stack(frame_deque, axis=0)
        action = dqn_agent.select_action(state, epsilon)

        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        if args.render and step % args.render_every == 0:
            env.render()

        buffer.store(obs, action, reward, done)

        obs = next_obs
        frame_deque.append(obs)
        episode_reward += reward
        episode_lines = info.get("number_of_lines", episode_lines)

        if done:
            recent_rewards.append(episode_reward)
            recent_lines.append(episode_lines)
            episode_count += 1
            episode_reward = 0.0
            episode_lines = 0
            obs, info = env.reset()
            frame_deque = deque([obs] * 4, maxlen=4)

        if step > args.learning_starts and step % args.train_freq == 0:
            batch = buffer.sample(args.batch_size)
            loss = dqn_agent.learn(batch)
        else:
            loss = None

        if step % args.target_update_freq == 0:
            dqn_agent.update_target()

        if step % args.checkpoint_freq == 0:
            ckpt_path = os.path.join(agent_dir, f"dqn_step{step}.pt")
            dqn_agent.save(ckpt_path)
            print(f"[checkpoint] '{args.agent_name}' saved {ckpt_path}")

        if step % args.log_freq == 0:
            elapsed = time.time() - start_time
            sps = step / elapsed
            avg_r = np.mean(recent_rewards) if recent_rewards else float("nan")
            avg_l = np.mean(recent_lines) if recent_lines else float("nan")
            loss_str = f"{loss:.4f}" if loss is not None else "n/a"
            print(
                f"[{args.agent_name}] step={step} episodes={episode_count} eps={epsilon:.3f} "
                f"avg_reward(20ep)={avg_r:.2f} avg_lines(20ep)={avg_l:.1f} "
                f"loss={loss_str} sps={sps:.1f}"
            )
            metrics_writer.writerow([step, episode_count, epsilon, avg_r, avg_l, loss if loss is not None else "", sps])
            metrics_file.flush()

    final_path = os.path.join(agent_dir, "dqn_final.pt")
    dqn_agent.save(final_path)
    config["finished_at"] = time.time()
    agent_registry.register_agent(args.checkpoint_root, args.agent_name, config)
    print(f"Training complete for '{args.agent_name}'. Final checkpoint: {final_path}")
    metrics_file.close()
    env.close()


if __name__ == "__main__":
    main()
