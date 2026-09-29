r"""
Trains a whole population of agents in one command, each with its own
name and hyperparameters/reward weights, so you end up with several
saved agents to compare or pick from afterward via play.py --compare.

Config file format (JSON, list of agent specs):
[
  {"agent_name": "aggressive", "w_height": 1.0, "steps": 1000000},
  {"agent_name": "cautious",   "w_height": 2.0, "game_over_penalty": 10, "steps": 1000000},
  {"agent_name": "lines_focused", "w_lines": 2.0, "steps": 1000000}
]
Any key here maps directly to a train.py CLI flag (with underscores
converted to hyphens); --rom and --checkpoint-root are supplied once
for the whole population rather than repeated per agent.

Example (PowerShell):
    python src\train_population.py --config configs\agents_config_example.json `
        --rom "C:\roms\tetris.nes"

Runs sequentially by default (safest for a single GPU). Pass
--parallel N to run up to N agents concurrently as separate processes
-- only do this if your hardware (VRAM/CPU) can actually support N
simultaneous training runs.
"""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor


def build_command(python_exe, rom, checkpoint_root, spec):
    if "agent_name" not in spec:
        raise ValueError(f"Agent spec missing required 'agent_name': {spec}")

    cmd = [
        python_exe,
        os.path.join("src", "train.py"),
        "--rom",
        rom,
        "--checkpoint-root",
        checkpoint_root,
    ]
    for key, value in spec.items():
        flag = "--" + key.replace("_", "-")
        cmd.append(flag)
        cmd.append(str(value))
    return cmd


def run_one(cmd, log_prefix):
    print(f"[launch] {' '.join(cmd)}")
    result = subprocess.run(cmd)
    status = "OK" if result.returncode == 0 else f"FAILED (exit {result.returncode})"
    print(f"[{log_prefix}] {status}")
    return result.returncode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="JSON file listing agent specs")
    parser.add_argument("--rom", type=str, required=True)
    parser.add_argument("--checkpoint-root", type=str, default="checkpoints")
    parser.add_argument("--parallel", type=int, default=1, help="Max concurrent training runs (default 1 = sequential)")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        specs = json.load(f)

    if not isinstance(specs, list) or not specs:
        raise SystemExit("Config must be a non-empty JSON list of agent specs")

    commands = [
        (build_command(sys.executable, args.rom, args.checkpoint_root, spec), spec["agent_name"])
        for spec in specs
    ]

    if args.parallel <= 1:
        for cmd, name in commands:
            run_one(cmd, name)
    else:
        with ThreadPoolExecutor(max_workers=args.parallel) as pool:
            futures = [pool.submit(run_one, cmd, name) for cmd, name in commands]
            for f in futures:
                f.result()

    print(f"\nAll {len(commands)} training runs finished. Compare them with:")
    names = " ".join(spec["agent_name"] for spec in specs)
    print(f'  python src\\play.py --compare {names} --rom "{args.rom}"')


if __name__ == "__main__":
    main()
