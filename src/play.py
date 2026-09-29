r"""
Watch a trained agent play NES Tetris, or compare several agents
head-to-head.

Load a single agent by name (uses its own config's reward weights,
looked up from the registry, just for display -- gameplay itself
doesn't depend on reward shaping at inference time):

    python play.py --agent-name aggressive --rom "C:\roms\tetris.nes"

Or by raw checkpoint path if you're not using the registry:

    python play.py --checkpoint "checkpoints\aggressive\dqn_final.pt" --rom "C:\roms\tetris.nes"

Compare multiple saved agents over N episodes each (no rendering, just
a results table -- drop --render to speed this up, or add it to watch):

    python play.py --compare aggressive cautious balanced --rom "C:\roms\tetris.nes" --episodes 10
"""

import argparse
from collections import deque

import numpy as np

from wrappers import make_env
from agent import DQNAgent
import agent_registry


def run_episodes(env, dqn_agent, episodes, epsilon, render):
    results = []
    for ep in range(episodes):
        obs, info = env.reset()
        frame_deque = deque([obs] * 4, maxlen=4)
        total_reward = 0.0
        done = False
        while not done:
            state = np.stack(frame_deque, axis=0)
            action = dqn_agent.select_action(state, epsilon)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            frame_deque.append(obs)
            total_reward += reward
            if render:
                env.render()
        results.append(
            {
                "reward": total_reward,
                "lines": info.get("number_of_lines", 0),
                "score": info.get("score", 0),
            }
        )
    return results


def resolve_checkpoint_path(args, agent_name):
    if agent_name is None:
        return args.checkpoint
    return agent_registry.resolve_checkpoint(args.checkpoint_root, agent_name, which=args.which)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rom", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, default=None, help="Raw checkpoint path (alternative to --agent-name)")
    parser.add_argument("--agent-name", type=str, default=None, help="Load this agent's checkpoint from the registry")
    parser.add_argument("--compare", type=str, nargs="+", default=None, help="Two or more agent names to run head-to-head")
    parser.add_argument("--checkpoint-root", type=str, default="checkpoints")
    parser.add_argument("--which", type=str, default="latest", choices=["final", "latest"], help="Which checkpoint to load when using --agent-name/--compare (defaults to the newest step checkpoint)")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--epsilon", type=float, default=0.01, help="Small epsilon avoids action loops")
    parser.add_argument("--render", action="store_true", help="Render gameplay (slower; usually off for --compare)")
    args = parser.parse_args()

    if args.compare:
        if len(args.compare) < 2:
            raise SystemExit("--compare needs at least two agent names")

        env = make_env(args.rom, render_mode="human" if args.render else None)
        num_actions = env.action_space.n

        summary = {}
        for name in args.compare:
            ckpt_path = agent_registry.resolve_checkpoint(args.checkpoint_root, name, which=args.which)
            dqn_agent = DQNAgent(num_actions=num_actions)
            dqn_agent.load(ckpt_path)
            print(f"\n=== Running {args.episodes} episodes for '{name}' ({ckpt_path}) ===")
            results = run_episodes(env, dqn_agent, args.episodes, args.epsilon, args.render)
            summary[name] = {
                "avg_reward": float(np.mean([r["reward"] for r in results])),
                "avg_lines": float(np.mean([r["lines"] for r in results])),
                "avg_score": float(np.mean([r["score"] for r in results])),
                "max_lines": max(r["lines"] for r in results),
                "max_score": max(r["score"] for r in results),
            }
        env.close()

        print("\n=== Comparison (averaged over {} episodes) ===".format(args.episodes))
        header = f"{'agent':<20}{'avg_reward':>12}{'avg_lines':>12}{'avg_score':>12}{'max_lines':>12}{'max_score':>12}"
        print(header)
        for name, s in sorted(summary.items(), key=lambda kv: kv[1]["avg_score"], reverse=True):
            print(
                f"{name:<20}{s['avg_reward']:>12.2f}{s['avg_lines']:>12.1f}"
                f"{s['avg_score']:>12.1f}{s['max_lines']:>12}{s['max_score']:>12}"
            )
        return

    if args.agent_name is None and args.checkpoint is None:
        raise SystemExit("Provide --agent-name, --checkpoint, or --compare")

    ckpt_path = resolve_checkpoint_path(args, args.agent_name)

    env = make_env(args.rom, render_mode="human")
    num_actions = env.action_space.n

    dqn_agent = DQNAgent(num_actions=num_actions)
    dqn_agent.load(ckpt_path)

    label = args.agent_name or ckpt_path
    results = run_episodes(env, dqn_agent, args.episodes, args.epsilon, render=True)
    for i, r in enumerate(results):
        print(f"[{label}] Episode {i + 1}: reward={r['reward']:.2f} lines={r['lines']} score={r['score']}")

    env.close()


if __name__ == "__main__":
    main()
