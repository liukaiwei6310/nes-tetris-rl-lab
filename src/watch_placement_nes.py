"""Watch a placement-DQN checkpoint play NES Tetris."""

import argparse
import json
from collections import deque

from placement_dqn import (
    PlacementDQNAgent,
    build_placement_inputs,
    legal_action_mask,
)
from train_placement_dqn import find_action, piece_letter, read_board, state_for
from wrappers import make_env
import placement_search


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rom", required=True)
    parser.add_argument("--policy", choices=("planner", "dqn"), default="planner")
    parser.add_argument("--checkpoint")
    parser.add_argument(
        "--rotation-table", default="configs\\rotation_table.json"
    )
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--max-macro-steps", type=int, default=1200)
    parser.add_argument("--max-spawn-wait", type=int, default=120)
    parser.add_argument("--lookahead-width", type=int, default=4)
    args = parser.parse_args()
    if min(
        args.episodes,
        args.max_macro_steps,
        args.max_spawn_wait,
        args.lookahead_width,
    ) < 1:
        parser.error("episodes, step limits, and lookahead-width must be positive")
    if args.policy == "dqn" and not args.checkpoint:
        parser.error("--checkpoint is required when --policy=dqn")

    with open(args.rotation_table, encoding="utf-8") as table_file:
        rotation_table = {
            key: value
            for key, value in json.load(table_file).items()
            if not key.startswith("_")
        }

    actions = {
        "noop": find_action(["NOOP"]),
        "A": find_action(["A"]),
        "B": find_action(["B"]),
        "right": find_action(["right"]),
        "left": find_action(["left"]),
        "down": find_action(["down"]),
    }
    env = make_env(args.rom, render_mode="human", skip=1)
    agent = None
    if args.policy == "dqn":
        agent = PlacementDQNAgent(device="cpu")
        agent.load(args.checkpoint)
        print(f"[watch] policy=dqn checkpoint={args.checkpoint}")
    else:
        print(f"[watch] policy=planner lookahead_width={args.lookahead_width}")

    def reset_to_piece():
        observation, info = env.reset()
        while piece_letter(info.get("current_piece")) is None:
            observation, _, terminated, truncated, info = env.step(actions["noop"])
            env.render()
            if terminated or truncated:
                observation, info = env.reset()
        return observation, info

    try:
        for episode in range(1, args.episodes + 1):
            observation, info = reset_to_piece()
            board = read_board(env)
            placements_made = 0

            while True:
                piece = piece_letter(info.get("current_piece"))
                candidates = placement_search.generate_all_placements(
                    board.astype(int).tolist(), piece
                )
                mask = legal_action_mask(candidates)
                if not mask.any():
                    print(f"[episode {episode}] top-out: no legal placement for {piece}")
                    break

                if args.policy == "planner":
                    placement = placement_search.best_placement(
                        board.astype(int).tolist(),
                        piece,
                        piece_letter(info.get("next_piece")),
                        strategy_mode="adaptive",
                        lookahead_width=args.lookahead_width,
                        rng_lookahead=False,
                    )
                    if placement is None:
                        print(f"[episode {episode}] planner found no legal move")
                        break
                    action = placement.rotation_index * 10 + placement.target_col
                else:
                    state = state_for(env, board, info)
                    action = agent.select_action(state, mask, epsilon=0.0)
                rotation, target_col = divmod(action, 10)
                input_names = build_placement_inputs(
                    piece, rotation, target_col, rotation_table
                )
                controls = deque(actions[name] for name in input_names)
                controls.append(actions["down"])
                before = board.copy()
                locked_code = info.get("current_piece")
                done = False
                locked = False

                for _ in range(args.max_macro_steps):
                    command = controls.popleft() if controls else actions["down"]
                    observation, _, terminated, truncated, info = env.step(command)
                    env.render()
                    done = terminated or truncated
                    board = read_board(env)
                    if not (board == before).all():
                        locked = True
                        break
                    if done:
                        break

                if done:
                    print(f"[episode {episode}] game over after {placements_made} placements")
                    break
                if not locked:
                    raise RuntimeError(
                        f"{piece} did not lock within {args.max_macro_steps} decisions"
                    )

                placements_made += 1
                print(
                    f"[episode {episode}] placement={placements_made} "
                    f"piece={piece} rotation={rotation} column={target_col}"
                )
                saw_none = False
                spawned = False
                for _ in range(args.max_spawn_wait):
                    code = info.get("current_piece")
                    if code is None:
                        saw_none = True
                    elif saw_none or code != locked_code:
                        spawned = True
                        break
                    observation, _, terminated, truncated, info = env.step(
                        actions["noop"]
                    )
                    env.render()
                    if terminated or truncated:
                        break
                if not spawned and piece_letter(info.get("current_piece")) is not None:
                    spawned = True
                if not spawned:
                    print(f"[episode {episode}] no next piece detected; ending episode")
                    break

            print(
                f"[episode {episode}] finished: placements={placements_made}, "
                f"lines={info.get('number_of_lines', 0)}, score={info.get('score', 0)}"
            )
    finally:
        env.close()


if __name__ == "__main__":
    main()
