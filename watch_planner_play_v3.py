r"""
watch_planner_play.py (v3)

v2's diagnostics revealed the real bug: 'down' was being held continuously
across many frames, but the board never changed at all across 74
consecutive down-presses even though current_piece had definitely already
spawned and was stable. That's the same signature as the left/right DAS
issue found earlier in calibrate_piece_columns.py -- holding a direction
continuously only registers the FIRST frame's input, then nothing, unless
you release and re-press. Apparently 'down' has the same edge-triggered
behavior. Fix: tap 'down' with a NOOP release frame between each press,
exactly like right/left already do.

Also still true from v2:
  - ROTATION IS DELIBERATELY DISABLED (see prior version's reasoning).
    Only default spawn-orientation placements are made.
  - PIECE_SPAWN_COLUMN verified via build_column_table.py (100% agreement).
  - Diagnostics (ASCII board + current_piece/next_piece trace) still fire
    on any remaining stall, so if this fix is incomplete, that'll show up
    directly rather than silently failing again.

Usage (PowerShell):
    python watch_planner_play.py --rom "C:\Users\liuka\Downloads\Tetris (USA).nes" --pieces 20
"""

import argparse

import cv2
import numpy as np

from wrappers import GymCompatEnv
import board_reader
import placement_search


PIECE_SPAWN_COLUMN = {
    "I": 3,
    "J": 4,
    "L": 4,
    "O": 4,
    "S": 4,
    "T": 4,
    "Z": 4,
}


def piece_letter(piece_code):
    if piece_code is None:
        return None
    return piece_code[0]


def build_raw_env(rom_path):
    import gym_tetris
    from gym_tetris.actions import SIMPLE_MOVEMENT
    from nes_py.wrappers import JoypadSpace

    try:
        env = gym_tetris.make("TetrisA-v0", rom_path=rom_path)
    except TypeError:
        env = gym_tetris.make("TetrisA-v0")

    env = JoypadSpace(env, SIMPLE_MOVEMENT)
    env = GymCompatEnv(env)
    return env, SIMPLE_MOVEMENT


def find_action(movement_list, combo):
    for i, c in enumerate(movement_list):
        if c == combo:
            return i
    raise ValueError(f"Couldn't find action {combo} in {movement_list}")


def read_board(env):
    return board_reader.read_board(env.unwrapped.ram)


def ascii_board(board):
    return "\n".join("".join("#" if cell else "." for cell in row) for row in board)


def generate_no_rotation(board, piece_letter_):
    all_candidates = placement_search.generate_all_placements(board, piece_letter_)
    return [p for p in all_candidates if p.rotation_index == 0]


def best_no_rotation(board, piece_letter_, next_letter=None):
    candidates = generate_no_rotation(board, piece_letter_)
    if not candidates:
        return None
    if next_letter is None:
        return max(candidates, key=placement_search.score_placement)

    best, best_score = None, float("-inf")
    for cand in candidates:
        follow_ups = generate_no_rotation(cand.resulting_board, next_letter)
        lookahead = max((placement_search.score_placement(f) for f in follow_ups), default=float("-inf"))
        combined = placement_search.score_placement(cand) + 0.7 * lookahead
        if combined > best_score:
            best_score = combined
            best = cand
    return best


def render(env, scale=3):
    frame = getattr(env.unwrapped, "screen", None)
    if frame is None:
        return
    bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    bgr = cv2.resize(bgr, (bgr.shape[1] * scale, bgr.shape[0] * scale), interpolation=cv2.INTER_NEAREST)
    cv2.imshow("Planner (rotation disabled)", bgr)
    cv2.waitKey(1)


def tap(env, action, noop_action):
    """One discrete press-then-release, matching what calibrate_piece_columns.py
    already proved necessary for right/left. Returns the last step's tuple."""
    result = env.step(action)
    render(env)
    result2 = env.step(noop_action)
    render(env)
    return result2  # obs, reward, terminated, truncated, info -- state right after the release frame


def execute_placement(env, target_col, spawn_col, right_action, left_action, noop_action):
    delta = target_col - spawn_col
    direction_action = right_action if delta > 0 else left_action
    for _ in range(abs(delta)):
        tap(env, direction_action, noop_action)


def drop_until_locked(env, prev_board, down_action, noop_action, max_taps=40):
    """v3: tap 'down' (press+release) instead of holding it, since holding
    turned out to only register the first frame (same DAS-style issue
    already fixed for left/right). max_taps is in TAPS now, not raw frames
    -- each tap is 2 env steps, so 40 taps = up to 80 frames, same budget
    as before, just actually applied correctly this time."""
    trace = []
    for step in range(max_taps):
        obs, reward, terminated, truncated, info = tap(env, down_action, noop_action)
        trace.append((step, info.get("current_piece"), info.get("next_piece")))
        if terminated or truncated:
            return None, info, True
        new_board = read_board(env)
        if not np.array_equal(new_board, prev_board):
            return new_board, info, False

    print("\n--- STALL DIAGNOSTICS (v3, down now tapped not held) ---")
    print("prev_board:")
    print(ascii_board(prev_board))
    print(f"\ncurrent_piece/next_piece trace over {max_taps} down-taps:")
    for step, cur, nxt in trace:
        print(f"  tap={step:3d} current_piece={cur!r} next_piece={nxt!r}")
    print("\nboard at give-up:")
    print(ascii_board(read_board(env)))
    print("--- END DIAGNOSTICS ---\n")
    return None, None, False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rom", type=str, required=True)
    parser.add_argument("--pieces", type=int, default=200)
    args = parser.parse_args()

    env, movement_list = build_raw_env(args.rom)
    right_action = find_action(movement_list, ["right"])
    left_action = find_action(movement_list, ["left"])
    down_action = find_action(movement_list, ["down"])
    noop_action = find_action(movement_list, ["NOOP"])

    obs, info = env.reset()
    board = read_board(env)
    render(env)

    placed = 0

    while placed < args.pieces:
        piece_code = info.get("current_piece")
        next_code = info.get("next_piece")
        letter = piece_letter(piece_code)
        next_letter = piece_letter(next_code)

        if letter not in PIECE_SPAWN_COLUMN:
            print(f"[piece {placed}] unknown piece letter '{letter}' from code '{piece_code}' -- stopping")
            break

        placement = best_no_rotation(board, letter, next_letter)
        if placement is None:
            print(f"[piece {placed}] no legal no-rotation placement found for '{letter}' -- board likely topped out")
        else:
            spawn_col = PIECE_SPAWN_COLUMN[letter]
            print(f"[piece {placed}] {piece_code} (next={next_code}) spawn_col={spawn_col} -> target_col={placement.target_col} "
                  f"delta={placement.target_col - spawn_col} lines_cleared={placement.lines_cleared}")
            execute_placement(env, placement.target_col, spawn_col, right_action, left_action, noop_action)

        new_board, latest_info, died = drop_until_locked(env, board, down_action, noop_action)

        if died:
            print(f"[piece {placed}] game over, resetting. Total pieces placed this life: {placed}")
            obs, info = env.reset()
            board = read_board(env)
            continue

        if new_board is None:
            print(f"[piece {placed}] anomaly: piece never locked -- stopping so the diagnostics above can be reviewed")
            break

        board = new_board
        info = latest_info
        placed += 1

    env.close()
    cv2.destroyAllWindows()
    print(f"\nDone. Placed {placed} pieces (rotation disabled -- this only tests spawn-column + tap execution).")


if __name__ == "__main__":
    main()
