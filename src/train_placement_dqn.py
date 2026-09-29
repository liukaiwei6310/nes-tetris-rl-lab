"""Train a Double DQN on one board-state action per locked tetromino."""

import argparse
import csv
from datetime import datetime, timezone
import json
import os
import time
from collections import deque

import numpy as np

import board_reader
import placement_search
from calibrate_rotation import match_rotation_index, normalize
from placement_dqn import (
    NUM_ACTIONS,
    PlacementDQNAgent,
    PlacementReplayBuffer,
    build_placement_inputs,
    encode_state,
    legal_action_mask,
)
from wrappers import make_env
from experiment_metadata import source_fingerprint


def piece_letter(code):
    return None if code is None else code[0]


def find_action(combo):
    from gym_tetris.actions import SIMPLE_MOVEMENT

    for index, movement in enumerate(SIMPLE_MOVEMENT):
        if movement == combo:
            return index
    raise ValueError(f"Couldn't find button combination {combo!r}")


def read_board(env):
    return np.asarray(board_reader.read_board(env.unwrapped.ram), dtype=bool)


PIECE_CODE_ROTATIONS = {
    "Ih": 0,
    "Iv": 1,
    "Ju": 0,
    "Jr": 1,
    "Jd": 2,
    "Jl": 3,
    "Lu": 0,
    "Lr": 1,
    "Ld": 2,
    "Ll": 3,
    "O": 0,
    "Sh": 0,
    "Sv": 1,
    "Td": 0,
    "Tl": 1,
    "Tu": 2,
    "Tr": 3,
    "Zh": 0,
    "Zv": 1,
}


def rotation_index_from_code(code):
    if code is None:
        return None
    try:
        return PIECE_CODE_ROTATIONS[code]
    except KeyError as exc:
        raise ValueError(f"unknown NES piece orientation code: {code!r}") from exc


def audit_placement(piece, rotation, target_col, before, after):
    if int(after.sum()) != int(before.sum()) + 4:
        return "ambiguous"
    diff = np.argwhere(after & ~before)
    if len(diff) != 4:
        return "ambiguous"
    actual_rotation = match_rotation_index(piece, normalize(diff.tolist()))
    actual_col = int(diff[:, 1].min())
    if actual_rotation != rotation:
        return "rotation_mismatch"
    if actual_col != target_col:
        return "column_mismatch"
    return "ok"


def state_for(env, board, info):
    return encode_state(
        board.astype(np.float32),
        piece_letter(info.get("current_piece")),
        piece_letter(info.get("next_piece")),
        info.get("number_of_lines", 0),
        piece_letter(info.get("next_next_piece")),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rom", required=True)
    parser.add_argument(
        "--rotation-table", default="configs\\rotation_table.json"
    )
    parser.add_argument("--agent-name", default="placement_dqn")
    parser.add_argument("--steps", type=int, default=100_000, help="piece placements")
    parser.add_argument("--buffer-size", type=int, default=100_000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-starts", type=int, default=1_000)
    parser.add_argument("--train-freq", type=int, default=1)
    parser.add_argument("--target-update-freq", type=int, default=1_000)
    parser.add_argument("--checkpoint-freq", type=int, default=5_000)
    parser.add_argument("--log-freq", type=int, default=100)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-end", type=float, default=0.05)
    parser.add_argument("--epsilon-decay-steps", type=int, default=20_000)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--max-macro-steps", type=int, default=1_200)
    parser.add_argument("--max-spawn-wait", type=int, default=120)
    parser.add_argument("--game-over-penalty", type=float, default=5.0)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--render-every", type=int, default=1)
    parser.add_argument("--checkpoint-root", default="checkpoints")
    parser.add_argument("--init-checkpoint")
    args = parser.parse_args()

    positive_options = (
        "steps",
        "batch_size",
        "learning_starts",
        "train_freq",
        "target_update_freq",
        "checkpoint_freq",
        "log_freq",
        "epsilon_decay_steps",
        "max_macro_steps",
        "max_spawn_wait",
        "render_every",
    )
    if any(getattr(args, option) < 1 for option in positive_options):
        parser.error("step counts, frequencies, and batch size must be positive")

    with open(args.rotation_table, encoding="utf-8") as table_file:
        rotation_table = {
            key: value
            for key, value in json.load(table_file).items()
            if not key.startswith("_")
        }

    agent_dir = os.path.join(args.checkpoint_root, args.agent_name)
    os.makedirs(agent_dir, exist_ok=True)
    with open(os.path.join(agent_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "created_at": datetime.now(timezone.utc).isoformat(),
                "source_fingerprint": source_fingerprint(),
                "arguments": vars(args),
            },
            f,
            indent=2,
        )

    metrics_path = os.path.join(agent_dir, "metrics.csv")
    env = make_env(args.rom, render_mode="human" if args.render else None, skip=1)
    try:
        actions = {
            "noop": find_action(["NOOP"]),
            "A": find_action(["A"]),
            "B": find_action(["B"]),
            "right": find_action(["right"]),
            "left": find_action(["left"]),
            "down": find_action(["down"]),
        }
        agent = PlacementDQNAgent(
            learning_rate=args.learning_rate,
            gamma=args.gamma,
        )
        if args.init_checkpoint:
            agent.load(args.init_checkpoint)
            print(f"[agent] initialized from {args.init_checkpoint}")
        replay = PlacementReplayBuffer(args.buffer_size)
        recent_returns = deque(maxlen=20)
        recent_lines = deque(maxlen=20)
        audit_counts = {"ok": 0, "ambiguous": 0, "mismatch": 0, "terminal": 0}
        episodes = 0
        episode_return = 0.0
        global_steps = 0
        losses = deque(maxlen=100)
        started = time.time()

        obs, info = env.reset()
        while piece_letter(info.get("current_piece")) is None:
            obs, reward, terminated, truncated, info = env.step(actions["noop"])
            if terminated or truncated:
                obs, info = env.reset()
        board = read_board(env)

        with open(metrics_path, "w", newline="", encoding="utf-8") as metrics_file:
            writer = csv.writer(metrics_file)
            writer.writerow(
                [
                    "placement",
                    "episodes",
                    "epsilon",
                    "avg_return_20",
                    "avg_lines_20",
                    "loss",
                    "placements_per_second",
                    "audit_ok",
                    "audit_ambiguous",
                    "audit_mismatch",
                    "audit_terminal",
                ]
            )
            metrics_file.flush()

            while global_steps < args.steps:
                piece = piece_letter(info.get("current_piece"))
                preview = piece_letter(info.get("next_piece"))
                if piece is None:
                    raise RuntimeError("environment reported no active piece")
                candidates = placement_search.generate_all_placements(
                    board.astype(int).tolist(), piece
                )
                mask = legal_action_mask(candidates)
                if not np.any(mask):
                    print(
                        f"[top-out] {piece} has no legal placements; "
                        "resetting episode"
                    )
                    episodes += 1
                    recent_returns.append(
                        episode_return - args.game_over_penalty
                    )
                    recent_lines.append(info.get("number_of_lines", 0))
                    episode_return = 0.0
                    obs, info = env.reset()
                    while piece_letter(info.get("current_piece")) is None:
                        obs, reward, terminated, truncated, info = env.step(
                            actions["noop"]
                        )
                        if terminated or truncated:
                            obs, info = env.reset()
                    board = read_board(env)
                    continue

                state = state_for(env, board, info)
                epsilon = args.epsilon_end + (
                    args.epsilon_start - args.epsilon_end
                ) * max(0.0, 1.0 - global_steps / args.epsilon_decay_steps)
                action = agent.select_action(state, mask, epsilon)
                rotation_index, target_col = divmod(action, 10)
                if not mask[action]:
                    raise RuntimeError("agent selected a masked illegal placement")

                before = board.copy()
                input_names = build_placement_inputs(
                    piece, rotation_index, target_col, rotation_table
                )
                entry = rotation_table[piece][str(rotation_index)]
                lateral_inputs = input_names[2 * entry["taps"] :]
                input_queue = deque(actions[name] for name in lateral_inputs)
                input_queue.append(actions["down"])
                discounted_reward = 0.0
                elapsed = 0
                done = False
                audit = None
                audit_board = None

                if entry["button"] is not None:
                    for _ in range(4):
                        current_code = info.get("current_piece")
                        if current_code is not None and rotation_index_from_code(
                            current_code
                        ) == rotation_index:
                            break
                        for command in (
                            actions[entry["button"]],
                            actions["noop"],
                        ):
                            obs, reward, terminated, truncated, info = env.step(
                                command
                            )
                            discounted_reward += (args.gamma**elapsed) * reward
                            elapsed += 1
                            done = terminated or truncated
                            if args.render and not done:
                                env.render()
                            after = read_board(env)
                            if not np.array_equal(before, after):
                                audit = audit_placement(
                                    piece, rotation_index, target_col, before, after
                                )
                                audit_board = after.copy()
                                board = after
                                break
                            if done:
                                break
                        if done or audit is not None:
                            break
                    actual_rotation = rotation_index_from_code(
                        info.get("current_piece")
                    )
                    if (
                        not done
                        and audit is None
                        and actual_rotation != rotation_index
                    ):
                        print(
                            f"[rotation-warning] piece={piece} planned="
                            f"{rotation_index} actual={actual_rotation}; "
                            "placement will be excluded if audit disagrees"
                        )

                for _ in range(args.max_macro_steps):
                    if done or audit is not None:
                        break
                    command = (
                        input_queue.popleft()
                        if input_queue
                        else actions["down"]
                    )
                    obs, reward, terminated, truncated, info = env.step(command)
                    discounted_reward += (args.gamma**elapsed) * reward
                    elapsed += 1
                    done = terminated or truncated

                    if args.render and global_steps % args.render_every == 0:
                        env.render()
                    after = read_board(env)
                    if not np.array_equal(before, after):
                        audit = audit_placement(
                            piece, rotation_index, target_col, before, after
                        )
                        audit_board = after.copy()
                        board = after
                        break
                    if done:
                        break
                else:
                    raise RuntimeError(
                        f"placement did not lock within {args.max_macro_steps} decisions"
                    )

                if not done and audit is not None:
                    locked_piece_code = info.get("current_piece")
                    spawn_wait = 0
                    saw_none = piece_letter(info.get("current_piece")) is None
                    while True:
                        current_code = info.get("current_piece")
                        current_letter = piece_letter(current_code)
                        if current_letter is None:
                            saw_none = True
                        elif saw_none or current_code != locked_piece_code:
                            break
                        if spawn_wait >= args.max_spawn_wait:
                            if current_letter is not None:
                                # The ROM can keep the same orientation code
                                # across a lock when the next piece matches it.
                                break
                            print(
                                "[top-out] no active piece appeared within "
                                f"{args.max_spawn_wait} frames after lock; "
                                "ending episode"
                            )
                            discounted_reward -= (
                                args.gamma**elapsed
                            ) * args.game_over_penalty
                            done = True
                            break
                        obs, reward, terminated, truncated, info = env.step(
                            actions["noop"]
                        )
                        discounted_reward += (args.gamma**elapsed) * reward
                        elapsed += 1
                        spawn_wait += 1
                        done = terminated or truncated
                        if done:
                            break

                next_state = None
                next_mask = np.zeros(NUM_ACTIONS, dtype=bool)
                if not done:
                    board = read_board(env)
                    next_piece = piece_letter(info.get("current_piece"))
                    if next_piece is None:
                        raise RuntimeError("piece-spawn wait ended without a piece")
                    next_candidates = placement_search.generate_all_placements(
                        board.astype(int).tolist(), next_piece
                    )
                    next_mask = legal_action_mask(next_candidates)
                    if not np.any(next_mask):
                        print(
                            f"[top-out] {next_piece} has no legal placements; "
                            "ending episode"
                        )
                        discounted_reward -= (
                            args.gamma**elapsed
                        ) * args.game_over_penalty
                        done = True
                    else:
                        next_state = state_for(env, board, info)

                if audit in ("ok", "ambiguous") or (audit is None and done):
                    if audit == "ok":
                        audit_counts["ok"] += 1
                    elif audit == "ambiguous":
                        audit_counts["ambiguous"] += 1
                    else:
                        audit_counts["terminal"] += 1
                    replay.store(
                        state,
                        mask,
                        action,
                        discounted_reward,
                        state if done else next_state,
                        next_mask,
                        args.gamma**elapsed,
                        done,
                    )
                else:
                    audit_counts["mismatch"] += 1
                    actual_diff = np.argwhere(audit_board & ~before)
                    if len(actual_diff) == 4:
                        actual_rotation = match_rotation_index(
                            piece, normalize(actual_diff.tolist())
                        )
                        actual_col = int(actual_diff[:, 1].min())
                        actual_position = f"{actual_rotation}/{actual_col}"
                    else:
                        actual_position = "unreadable"
                    print(
                        f"[audit-mismatch] piece={piece} planned="
                        f"{rotation_index}/{target_col} actual={actual_position} "
                        f"result={audit}"
                    )

                episode_return += discounted_reward
                global_steps += 1

                if len(replay) > args.learning_starts and global_steps % args.train_freq == 0:
                    losses.append(agent.learn(replay.sample(args.batch_size)))
                if global_steps % args.target_update_freq == 0:
                    agent.update_target()

                if done:
                    episodes += 1
                    recent_returns.append(episode_return)
                    recent_lines.append(info.get("number_of_lines", 0))
                    episode_return = 0.0
                    obs, info = env.reset()
                    while piece_letter(info.get("current_piece")) is None:
                        obs, reward, terminated, truncated, info = env.step(
                            actions["noop"]
                        )
                        if terminated or truncated:
                            obs, info = env.reset()
                    board = read_board(env)

                if global_steps % args.checkpoint_freq == 0:
                    agent.save(
                        os.path.join(agent_dir, f"placement_step{global_steps}.pt")
                    )
                if global_steps % args.log_freq == 0:
                    elapsed_seconds = max(time.time() - started, 1e-9)
                    avg_return = (
                        float(np.mean(recent_returns))
                        if recent_returns
                        else float("nan")
                    )
                    avg_lines = (
                        float(np.mean(recent_lines))
                        if recent_lines
                        else float("nan")
                    )
                    loss = float(np.mean(losses)) if losses else float("nan")
                    print(
                        f"[{args.agent_name}] placements={global_steps} "
                        f"episodes={episodes} eps={epsilon:.3f} "
                        f"avg_return(20ep)={avg_return:.2f} "
                        f"avg_lines(20ep)={avg_lines:.2f} loss={loss:.4f} "
                        f"placements_per_sec={global_steps / elapsed_seconds:.2f} "
                        f"audit={audit_counts}"
                    )
                    writer.writerow(
                        [
                            global_steps,
                            episodes,
                            epsilon,
                            avg_return,
                            avg_lines,
                            loss,
                            global_steps / elapsed_seconds,
                            audit_counts["ok"],
                            audit_counts["ambiguous"],
                            audit_counts["mismatch"],
                            audit_counts["terminal"],
                        ]
                    )
                    metrics_file.flush()

        agent.save(os.path.join(agent_dir, "placement_final.pt"))
        print(f"Training complete. Checkpoint: {agent_dir}\\placement_final.pt")
    finally:
        env.close()


if __name__ == "__main__":
    main()
