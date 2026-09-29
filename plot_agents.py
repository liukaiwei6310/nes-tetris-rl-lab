r"""
Graphs training curves for one or more agents so you can visually
compare attempts against each other, instead of reading numbers off
the console.

Reads each agent's checkpoints/<agent-name>/metrics.csv (written
automatically by train.py every --log-freq steps) and plots:
    - avg reward (last 20 episodes) vs training step
    - avg lines cleared (last 20 episodes) vs training step
    - epsilon (exploration rate) vs training step
one line per agent, all on shared step axes so you can see which
agent is ahead of which at any point in training.

Usage (PowerShell):
    # Compare specific agents:
    python plot_agents.py --agents aggressive cautious lines_focused

    # Compare every agent ever trained (reads the registry):
    python plot_agents.py --all

    # Save to a file instead of popping up a window (e.g. over SSH/no display):
    python plot_agents.py --all --save training_comparison.png

Note: avg_lines will show as a flat line for any agent trained against
a ROM whose info dict doesn't report number_of_lines correctly (see
verify_rom.py) -- that's a data problem, not a plotting problem.
"""

import argparse
import csv
import os

import matplotlib.pyplot as plt

import agent_registry


def load_metrics(checkpoint_root, agent_name):
    path = os.path.join(agent_registry.agent_dir(checkpoint_root, agent_name), "metrics.csv")
    if not os.path.exists(path):
        print(f"[warn] no metrics.csv for agent '{agent_name}' at {path} -- skipping")
        return None

    steps, rewards, lines, epsilons = [], [], [], []
    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                steps.append(int(row["step"]))
                rewards.append(float(row["avg_reward"]))
                lines.append(float(row["avg_lines"]))
                epsilons.append(float(row["epsilon"]))
            except (ValueError, KeyError):
                continue

    if not steps:
        print(f"[warn] metrics.csv for agent '{agent_name}' has no usable rows -- skipping")
        return None

    return {"steps": steps, "rewards": rewards, "lines": lines, "epsilons": epsilons}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agents", type=str, nargs="+", default=None, help="Agent names to compare")
    parser.add_argument("--all", action="store_true", help="Plot every agent found in the registry")
    parser.add_argument("--checkpoint-root", type=str, default="checkpoints")
    parser.add_argument("--save", type=str, default=None, help="Save the figure to this path instead of (or in addition to) showing it interactively")
    parser.add_argument("--no-show", action="store_true", help="Skip the interactive window (useful when only --save is wanted)")
    args = parser.parse_args()

    if not args.agents and not args.all:
        raise SystemExit("Provide --agents NAME [NAME ...] or --all")

    if args.all:
        registry = agent_registry.list_agents(args.checkpoint_root)
        agent_names = sorted(registry.keys())
        if not agent_names:
            raise SystemExit(f"No agents found in {args.checkpoint_root}\\registry.json")
    else:
        agent_names = args.agents

    data = {}
    for name in agent_names:
        metrics = load_metrics(args.checkpoint_root, name)
        if metrics is not None:
            data[name] = metrics

    if not data:
        raise SystemExit("No usable metrics found for any requested agent")

    fig, (ax_reward, ax_lines, ax_eps) = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    fig.suptitle("Training comparison across agents")

    for name, m in data.items():
        ax_reward.plot(m["steps"], m["rewards"], label=name)
        ax_lines.plot(m["steps"], m["lines"], label=name)
        ax_eps.plot(m["steps"], m["epsilons"], label=name)

    ax_reward.set_ylabel("avg reward (last 20 ep)")
    ax_reward.legend(loc="best")
    ax_reward.grid(True, alpha=0.3)

    ax_lines.set_ylabel("avg lines cleared (last 20 ep)")
    ax_lines.grid(True, alpha=0.3)

    ax_eps.set_ylabel("epsilon (exploration rate)")
    ax_eps.set_xlabel("training step")
    ax_eps.grid(True, alpha=0.3)

    fig.tight_layout()

    if args.save:
        fig.savefig(args.save, dpi=150)
        print(f"Saved figure to {args.save}")

    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
