"""
Tracks named agents so training can save many of them side by side
instead of one shared checkpoint being overwritten each run.

Layout on disk:
    checkpoints/
        registry.json                 <- index of every agent
        <agent_name>/
            config.json                <- hyperparams/reward weights used
            dqn_step<N>.pt              <- periodic checkpoints
            dqn_final.pt                <- last checkpoint of the run

registry.json maps agent_name -> {config, checkpoint_dir, created_at,
updated_at}. It's plain JSON so it's easy to inspect by hand.
"""

import json
import os
import time


def _registry_path(checkpoint_root):
    return os.path.join(checkpoint_root, "registry.json")


def _load_registry(checkpoint_root):
    path = _registry_path(checkpoint_root)
    if not os.path.exists(path):
        return {}
    with open(path, "r") as f:
        return json.load(f)


def _save_registry(checkpoint_root, registry):
    os.makedirs(checkpoint_root, exist_ok=True)
    path = _registry_path(checkpoint_root)
    with open(path, "w") as f:
        json.dump(registry, f, indent=2)


def agent_dir(checkpoint_root, agent_name):
    return os.path.join(checkpoint_root, agent_name)


def register_agent(checkpoint_root, agent_name, config):
    """Creates/updates the agent's entry and its config.json. Safe to
    call again on the same name (e.g. resuming a run) -- overwrites the
    stored config with the latest one used."""
    a_dir = agent_dir(checkpoint_root, agent_name)
    os.makedirs(a_dir, exist_ok=True)

    with open(os.path.join(a_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    registry = _load_registry(checkpoint_root)
    now = time.time()
    entry = registry.get(agent_name, {"created_at": now})
    entry["config"] = config
    entry["checkpoint_dir"] = a_dir
    entry["updated_at"] = now
    registry[agent_name] = entry
    _save_registry(checkpoint_root, registry)


def list_agents(checkpoint_root):
    """Returns {agent_name: entry} for every registered agent."""
    return _load_registry(checkpoint_root)


def get_config(checkpoint_root, agent_name):
    registry = _load_registry(checkpoint_root)
    if agent_name not in registry:
        raise KeyError(f"No agent named '{agent_name}' in {_registry_path(checkpoint_root)}")
    return registry[agent_name]["config"]


def resolve_checkpoint(checkpoint_root, agent_name, which="final"):
    """which='final' prefers dqn_final.pt, falling back to the
    highest-step checkpoint if training was interrupted before it was
    written. which='latest' always picks the highest-step checkpoint."""
    a_dir = agent_dir(checkpoint_root, agent_name)
    if not os.path.isdir(a_dir):
        raise FileNotFoundError(f"No checkpoint directory for agent '{agent_name}' at {a_dir}")

    final_path = os.path.join(a_dir, "dqn_final.pt")
    if which == "final" and os.path.exists(final_path):
        return final_path

    step_files = [f for f in os.listdir(a_dir) if f.startswith("dqn_step") and f.endswith(".pt")]
    if not step_files:
        if os.path.exists(final_path):
            return final_path
        raise FileNotFoundError(f"No checkpoints found for agent '{agent_name}' in {a_dir}")

    def step_num(fname):
        return int(fname[len("dqn_step"):-len(".pt")])

    step_files.sort(key=step_num)
    return os.path.join(a_dir, step_files[-1])
