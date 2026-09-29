"""Watch a candidate-afterstate scorer control NES Tetris."""

import argparse
from collections import deque
import json
import os
import time

import numpy as np

from candidate_ranker import CandidateRanker, candidate_batch
from placement_dqn import build_placement_inputs
from placement_search import best_placement, generate_all_placements
from train_placement_dqn import (
    audit_placement,
    find_action,
    piece_letter,
    read_board,
    rotation_index_from_code,
)
from wrappers import make_env


def render(env, delay):
    env.render()
    if delay:
        time.sleep(delay)


def reset_to_active_piece(env, actions, delay, max_wait=240):
    observation, info = env.reset()
    for _ in range(max_wait):
        if piece_letter(info.get("current_piece")) is not None:
            return observation, info
        observation, _, terminated, truncated, info = env.step(actions["noop"])
        render(env, delay)
        if terminated or truncated:
            observation, info = env.reset()
    raise RuntimeError("NES environment did not spawn a controllable piece")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rom", required=True, help="Path to your legally obtained NES ROM")
    parser.add_argument("--checkpoint")
    parser.add_argument(
        "--rotation-table", default="configs\\rotation_table.json"
    )
    parser.add_argument("--policy", choices=("candidate", "planner"), default="candidate")
    parser.add_argument("--pieces", type=int, default=100)
    parser.add_argument("--delay", type=float, default=0.025)
    parser.add_argument("--max-piece-frames", type=int, default=1200)
    parser.add_argument("--max-spawn-wait", type=int, default=60)
    args = parser.parse_args()
    if not os.path.isfile(args.rom):
        parser.error(f"ROM file does not exist: {args.rom}")
    if not os.path.isfile(args.rotation_table):
        parser.error(f"rotation table does not exist: {args.rotation_table}")
    if args.pieces < 1 or args.delay < 0 or args.max_piece_frames < 1:
        parser.error("pieces/frame limit must be positive and delay non-negative")
    if args.max_spawn_wait < 1:
        parser.error("max-spawn-wait must be positive")

    with open(args.rotation_table, encoding="utf-8") as table_file:
        rotation_table = {
            key: value
            for key, value in json.load(table_file).items()
            if not key.startswith("_")
        }

    ranker = None
    if args.policy == "candidate":
        if not args.checkpoint or not os.path.isfile(args.checkpoint):
            parser.error(f"candidate checkpoint does not exist: {args.checkpoint}")
        ranker = CandidateRanker(device="cpu")
        ranker.load(args.checkpoint)
    env = make_env(args.rom, render_mode="human", skip=1)
    actions = {
        "noop": find_action(["NOOP"]),
        "A": find_action(["A"]),
        "B": find_action(["B"]),
        "right": find_action(["right"]),
        "left": find_action(["left"]),
        "down": find_action(["down"]),
    }
    placed = 0
    successful_audits = 0
    mismatches = 0
    try:
        observation, info = reset_to_active_piece(env, actions, args.delay)
        board = read_board(env)
        render(env, args.delay)
        while placed < args.pieces:
            current_code = info.get("current_piece")
            piece = piece_letter(current_code)
            next_piece = piece_letter(info.get("next_piece"))
            if piece is None:
                raise RuntimeError("NES environment reported no active piece")
            placements = generate_all_placements(
                board.astype(int).tolist(), piece
            )
            if not placements:
                print(f"[NES] no legal placements for piece {piece}; resetting")
                observation, info = reset_to_active_piece(
                    env, actions, args.delay
                )
                board = read_board(env)
                continue

            if args.policy == "candidate":
                features, mask = candidate_batch(
                    board, piece, next_piece, placements
                )
                action = ranker.select_action(features, mask, 0.0)
            else:
                selected = best_placement(
                    board.astype(int).tolist(),
                    piece,
                    next_piece,
                    strategy_mode="adaptive",
                    lookahead_width=4,
                    rng_lookahead=False,
                )
                if selected is None:
                    raise RuntimeError("planner found no legal NES placement")
                action = selected.rotation_index * 10 + selected.target_col
            rotation_index, target_col = divmod(action, 10)
            planned = next(
                (
                    placement
                    for placement in placements
                    if placement.rotation_index == rotation_index
                    and placement.target_col == target_col
                ),
                None,
            )
            if planned is None:
                raise RuntimeError("candidate scorer returned an illegal NES placement")

            before = board.copy()
            inputs = build_placement_inputs(
                piece, rotation_index, target_col, rotation_table
            )
            input_queue = deque(actions[name] for name in inputs)
            input_queue.append(actions["down"])
            locked = False
            terminated = truncated = False
            latest_info = info
            for _ in range(args.max_piece_frames):
                command = input_queue.popleft() if input_queue else actions["down"]
                observation, _, terminated, truncated, latest_info = env.step(command)
                render(env, args.delay)
                after = read_board(env)
                if not np.array_equal(before, after):
                    board = after
                    locked = True
                    break
                if terminated or truncated:
                    break
            if not locked:
                if terminated or truncated:
                    print(f"[NES] game over at {placed} placements; resetting")
                    observation, info = reset_to_active_piece(
                        env, actions, args.delay
                    )
                    board = read_board(env)
                    continue
                raise RuntimeError(
                    f"piece {current_code} did not lock within "
                    f"{args.max_piece_frames} emulator frames"
                )

            result = audit_placement(
                piece, rotation_index, target_col, before, board
            )
            if result == "ok":
                successful_audits += 1
            elif result not in {"ambiguous"}:
                mismatches += 1
            print(
                f"[NES] piece={placed + 1}/{args.pieces} {piece} "
                f"rotation={rotation_index} column={target_col} "
                f"lines={latest_info.get('number_of_lines', 0)} "
                f"audit={result}"
            )
            placed += 1

            locked_code = latest_info.get("current_piece")
            saw_inactive = piece_letter(locked_code) is None
            info = latest_info
            for _ in range(args.max_spawn_wait):
                current_code = info.get("current_piece")
                if piece_letter(current_code) is None:
                    saw_inactive = True
                elif saw_inactive or current_code != locked_code:
                    break
                observation, _, terminated, truncated, info = env.step(
                    actions["noop"]
                )
                render(env, args.delay)
                if terminated or truncated:
                    break
            if terminated or truncated or piece_letter(info.get("current_piece")) is None:
                print(f"[NES] game over after {placed} placements; resetting")
                observation, info = reset_to_active_piece(
                    env, actions, args.delay
                )
                board = read_board(env)
                continue
            board = read_board(env)

        print(
            f"[NES] finished: {placed} placements, "
            f"{successful_audits} exact audits, {mismatches} mismatches"
        )
    finally:
        env.close()


if __name__ == "__main__":
    main()
