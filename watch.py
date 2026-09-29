r"""Open a live window and watch a saved Tetris DQN play.

Examples (PowerShell):
    python watch.py --rom "C:\path\to\Tetris (USA).nes"
    python watch.py --agent-name real_run_2 --rom "C:\path\to\Tetris (USA).nes" --episodes 10

The default agent is the most recently updated entry in checkpoints/registry.json.
Press Ctrl+C in the terminal to stop; close the game window when finished.
"""

import argparse
from collections import deque

import numpy as np

from agent import DQNAgent
import agent_registry
from wrappers import make_env


def newest_registered_agent(checkpoint_root):
    agents = agent_registry.list_agents(checkpoint_root)
    if not agents:
        raise FileNotFoundError(
            f"No registered agents in {checkpoint_root}. Pass --agent-name after training one."
        )
    return max(agents, key=lambda name: agents[name].get("updated_at", 0))


def main():
    parser = argparse.ArgumentParser(description="Watch a saved NES Tetris DQN play in a live window.")
    parser.add_argument("--rom", required=True, help="Path to a legally obtained NES Tetris ROM")
    parser.add_argument("--agent-name", help="Registered agent to watch; defaults to the newest registered agent")
    parser.add_argument("--checkpoint", help="Raw checkpoint path; takes precedence over --agent-name")
    parser.add_argument("--checkpoint-root", default="checkpoints")
    parser.add_argument("--which", default="latest", choices=["latest", "final"], help="Checkpoint to use for a named agent")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--epsilon", type=float, default=0.01, help="Small exploration rate; use 0 for fully greedy play")
    parser.add_argument("--frame-skip", type=int, default=4)
    args = parser.parse_args()

    agent_name = args.agent_name or newest_registered_agent(args.checkpoint_root)
    checkpoint = args.checkpoint or agent_registry.resolve_checkpoint(
        args.checkpoint_root, agent_name, which=args.which
    )

    env = make_env(args.rom, render_mode="human", skip=args.frame_skip)
    dqn_agent = DQNAgent(num_actions=env.action_space.n)
    dqn_agent.load(checkpoint)
    print(f"Watching '{agent_name}' from {checkpoint}. Press Ctrl+C to stop.")

    try:
        for episode in range(1, args.episodes + 1):
            obs, info = env.reset()
            frames = deque([obs] * 4, maxlen=4)
            total_reward = 0.0
            while True:
                action = dqn_agent.select_action(np.stack(frames, axis=0), args.epsilon)
                obs, reward, terminated, truncated, info = env.step(action)
                frames.append(obs)
                total_reward += reward
                env.render()
                if terminated or truncated:
                    break
            print(
                f"Episode {episode}/{args.episodes}: score={info.get('score', 0)} "
                f"lines={info.get('number_of_lines', 0)} reward={total_reward:.2f}"
            )
    except KeyboardInterrupt:
        print("\nStopped watching.")
    finally:
        env.close()


if __name__ == "__main__":
    main()
