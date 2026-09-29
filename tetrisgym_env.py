"""Self-contained placement-action TetrisGYM-style environment.

The environment uses the same 40 `(rotation, column)` action encoding as the
placement DQN, but executes placements directly on a NumPy board. No NES ROM,
emulator, or button calibration is required.
"""

from dataclasses import dataclass
import random

import numpy as np

import placement_search


PIECES = ("I", "J", "L", "O", "S", "Z", "T")


@dataclass(frozen=True)
class TetrisObservation:
    board: np.ndarray
    current_piece: str
    next_piece: str
    lines: int
    next_next_piece: str | None


class TetrisGym:
    """Gym-like Tetris environment with one legal placement per step."""

    action_size = 40

    def __init__(
        self,
        width=10,
        height=20,
        max_steps=None,
        seed=None,
        elevation_limit=None,
        elevation_seed_attempts=128,
        ideal_reward_weight=0.5,
        elevation_penalty=1.0,
        lookahead_width=3,
        clear_puzzle=False,
        puzzle_seed_attempts=256,
        reward_mode="clean",
        shaping_gamma=0.99,
    ):
        if (width, height) != (10, 20):
            raise ValueError("the placement model currently requires a 10x20 board")
        if elevation_limit is not None and not 1 <= elevation_limit <= height:
            raise ValueError("elevation_limit must be between 1 and board height")
        if elevation_seed_attempts < 1:
            raise ValueError("elevation_seed_attempts must be positive")
        if ideal_reward_weight < 0 or elevation_penalty < 0:
            raise ValueError("reward weights must be non-negative")
        if lookahead_width < 1:
            raise ValueError("lookahead_width must be positive")
        if puzzle_seed_attempts < 1:
            raise ValueError("puzzle_seed_attempts must be positive")
        if reward_mode not in {"clean", "none", "tetris"}:
            raise ValueError("reward_mode must be clean, none, or tetris")
        if not 0.0 <= shaping_gamma <= 1.0:
            raise ValueError("shaping_gamma must be between 0 and 1")
        if clear_puzzle and max_steps is not None and max_steps < 3:
            raise ValueError("clear-puzzle episodes require at least three steps")
        self.clear_puzzle = clear_puzzle
        self.reward_mode = reward_mode
        self.shaping_gamma = float(shaping_gamma)
        self.max_steps = 3 if clear_puzzle else max_steps
        self.elevation_limit = (
            min(elevation_limit, 7)
            if clear_puzzle and elevation_limit is not None
            else 7
            if clear_puzzle
            else elevation_limit
        )
        self.elevation_seed_attempts = elevation_seed_attempts
        self.puzzle_seed_attempts = puzzle_seed_attempts
        self.ideal_reward_weight = float(ideal_reward_weight)
        self.elevation_penalty = float(elevation_penalty)
        self.lookahead_width = lookahead_width
        self.rng = random.Random(seed)
        self.reset()

    def reset(self, seed=None):
        if seed is not None:
            self.rng.seed(seed)
        self.scenario_seed = None
        self.solution_actions = None
        self.elevation_feasible = self.elevation_limit is None
        if self.clear_puzzle:
            (
                self.scenario_seed,
                self.board,
                pieces,
                self.solution_actions,
            ) = self._sample_clear_puzzle()
            self.elevation_feasible = True
        elif self.elevation_limit is not None:
            self.scenario_seed, pieces, self.rng = self._sample_elevation_scenario()
            self.elevation_feasible = True
        else:
            pieces = tuple(self.rng.choice(PIECES) for _ in range(3))
        self.scenario_pieces = pieces
        if not self.clear_puzzle:
            self.board = np.zeros((20, 10), dtype=np.int8)
        self.lines = 0
        self.score = 0
        self.step_count = 0
        self.done = False
        self.current_piece, self.next_piece, self.next_next_piece = pieces
        self._previous_quality = self._board_quality()
        self._refresh_valid_actions()
        return self._observation()

    def _sample_clear_puzzle(self):
        for _ in range(self.puzzle_seed_attempts):
            candidate_seed = self.rng.getrandbits(32)
            candidate_rng = random.Random(candidate_seed)
            pieces = tuple(candidate_rng.choice(PIECES) for _ in range(3))
            solution = _generate_clear_puzzle(
                candidate_rng, pieces, self.elevation_limit
            )
            if solution is not None:
                board, actions = solution
                return candidate_seed, np.asarray(board, dtype=np.int8), pieces, actions
        raise RuntimeError(
            "could not generate a solvable three-piece clear puzzle in "
            f"{self.puzzle_seed_attempts} attempts"
        )

    def _sample_elevation_scenario(self):
        for _ in range(self.elevation_seed_attempts):
            candidate_seed = self.rng.getrandbits(32)
            candidate_rng = random.Random(candidate_seed)
            pieces = tuple(candidate_rng.choice(PIECES) for _ in range(3))
            if _has_safe_sequence(
                [[0] * 10 for _ in range(20)],
                pieces,
                self.elevation_limit,
            ):
                return candidate_seed, pieces, candidate_rng
        raise RuntimeError(
            "could not find a three-piece sequence under elevation "
            f"{self.elevation_limit} in {self.elevation_seed_attempts} seed attempts"
        )

    def _board_quality(self):
        if self.reward_mode == "none":
            return 0.0
        heights = []
        holes = 0
        for column in self.board.T:
            occupied = np.flatnonzero(column)
            if len(occupied) == 0:
                heights.append(0)
                continue
            top = int(occupied[0])
            heights.append(20 - top)
            holes += int(np.count_nonzero(column[top:] == 0))
        aggregate_height = sum(heights)
        bumpiness = sum(
            abs(heights[index] - heights[index - 1])
            for index in range(1, len(heights))
        )
        closed_pockets = sum(
            1
            for row in range(19)
            for column in range(1, 9)
            if not self.board[row, column]
            and self.board[row + 1, column]
            and self.board[row, column - 1]
            and self.board[row, column + 1]
        )
        quality = (
            -0.08 * aggregate_height
            -1.5 * holes
            -0.12 * bumpiness
            -1.0 * closed_pockets
        )
        if self.reward_mode == "tetris":
            quality += 0.5 * placement_search._right_well_ready_rows(
                self.board.astype(int).tolist()
            )
        return quality

    def _refresh_valid_actions(self):
        placements = placement_search.generate_all_placements(
            self.board.tolist(), self.current_piece
        )
        self.valid_actions = {
            placement_search_action(p.rotation_index, p.target_col)
            for p in placements
        }

    def _observation(self):
        return TetrisObservation(
            self.board.copy(),
            self.current_piece,
            self.next_piece,
            self.lines,
            self.next_next_piece,
        )

    def get_valid_action_ids(self):
        return sorted(self.valid_actions)

    def get_valid_actions_mask(self):
        mask = np.zeros(self.action_size, dtype=bool)
        mask[self.get_valid_action_ids()] = True
        return mask

    def step(self, action_id):
        if self.done:
            raise RuntimeError("cannot step a finished episode; call reset()")
        if action_id not in self.valid_actions:
            raise ValueError(f"illegal placement action: {action_id}")

        rotation, column = divmod(action_id, 10)
        placement = next(
            p
            for p in placement_search.generate_all_placements(
                self.board.tolist(), self.current_piece
            )
            if p.rotation_index == rotation and p.target_col == column
        )
        ideal_action = None
        ideal_score = None
        action_score = None
        if self.elevation_limit is not None and not self.clear_puzzle:
            ideal_action, ideal_score, action_score = self._ideal_action_value(
                action_id,
                self.board.tolist(),
                (
                    self.current_piece,
                    self.next_piece,
                    self.next_next_piece,
                ),
            )
        previous_lines = self.lines
        self.board = np.asarray(placement.resulting_board, dtype=np.int8)
        self.lines += placement.lines_cleared
        self.score += {0: 0, 1: 2, 2: 5, 3: 15, 4: 60}[
            placement.lines_cleared
        ]
        self.step_count += 1

        self.current_piece = self.next_piece
        self.next_piece = self.next_next_piece
        self.next_next_piece = (
            None if self.clear_puzzle else self.rng.choice(PIECES)
        )
        horizon_reached = (
            self.max_steps is not None and self.step_count >= self.max_steps
        )
        if self.clear_puzzle and horizon_reached:
            self.done = True
            game_over = False
            self.valid_actions = set()
        else:
            self._refresh_valid_actions()
            game_over = not self.valid_actions
            self.done = game_over or horizon_reached
        quality = self._board_quality()
        next_potential = 0.0 if self.done else quality
        reward = (
            8.0 * placement.lines_cleared
            + self.shaping_gamma * next_potential
            - self._previous_quality
            - (8.0 if game_over else 0.0)
        )
        if self.elevation_limit is not None and not self.clear_puzzle:
            if self.ideal_reward_weight:
                reward += self.ideal_reward_weight * (
                    1.0 if action_id == ideal_action else -1.0
                )
            excess = max(0, _max_elevation(self.board.tolist()) - self.elevation_limit)
            reward -= self.elevation_penalty * excess
        solution_action = None
        puzzle_solved = None
        if self.clear_puzzle:
            solution_action = self.solution_actions[self.step_count - 1]
            reward += 6.0 if action_id == solution_action else -2.0
            reward += 25.0 * placement.lines_cleared
            puzzle_solved = self.done and not np.any(self.board)
            if puzzle_solved:
                reward += 40.0
            elif self.done:
                reward -= 20.0
        self._previous_quality = quality
        info = {
            "lines_cleared": placement.lines_cleared,
            "lines_delta": self.lines - previous_lines,
            "score": self.score,
            "game_over": game_over,
            "rotation": rotation,
            "target_col": column,
            "valid_action_mask": self.get_valid_actions_mask(),
            "max_elevation": _max_elevation(self.board.tolist()),
            "elevation_limit": self.elevation_limit,
            "scenario_seed": self.scenario_seed,
            "scenario_pieces": self.scenario_pieces,
            "elevation_feasible": self.elevation_feasible,
            "ideal_action": ideal_action,
            "ideal_score": ideal_score,
            "action_score": action_score,
            "solution_action": solution_action,
            "puzzle_solved": puzzle_solved,
            "puzzle_step": self.step_count if self.clear_puzzle else None,
        }
        return self._observation(), reward, self.done, info

    def _ideal_action_value(self, action_id, board, sequence):
        """Compare the chosen move against a bounded three-piece planner."""
        candidates = placement_search.generate_all_placements(
            board, sequence[0]
        )
        scored = [
            (
                candidate,
                placement_search.score_placement(
                    candidate, strategy_mode="survival"
                ),
            )
            for candidate in candidates
        ]
        safe = [
            (candidate, score)
            for candidate, score in scored
            if _max_elevation(candidate.resulting_board) <= self.elevation_limit
        ]
        ranked = sorted(safe or scored, key=lambda item: item[1], reverse=True)
        shortlist = ranked[: self.lookahead_width]
        shortlisted_ids = {id(candidate) for candidate, _ in shortlist}
        shortlist.extend(
            item
            for item in ranked[self.lookahead_width :]
            if item[0].lines_cleared and id(item[0]) not in shortlisted_ids
        )

        values = {}
        for candidate, current_score in shortlist:
            future = _best_bounded_continuation(
                candidate.resulting_board,
                sequence[1:],
                self.elevation_limit if safe else None,
                self.lookahead_width,
            )
            if future is not None:
                values[
                    placement_search_action(
                        candidate.rotation_index, candidate.target_col
                    )
                ] = current_score + 0.7 * future
        feasible = [
            (action, value)
            for action, value in values.items()
            if np.isfinite(value)
        ]
        if not feasible:
            for candidate, current_score in shortlist:
                future = _best_bounded_continuation(
                    candidate.resulting_board,
                    sequence[1:],
                    None,
                    self.lookahead_width,
                )
                values[
                    placement_search_action(
                        candidate.rotation_index, candidate.target_col
                    )
                ] = current_score + (
                    0.7 * future if future is not None else -1000.0
                )
            feasible = list(values.items())
        ideal_action, ideal_score = max(feasible, key=lambda item: item[1])
        return ideal_action, ideal_score, values.get(action_id)


def _max_elevation(board):
    return max(placement_search._column_heights(board), default=0)


def _has_safe_sequence(board, pieces, elevation_limit):
    """Exhaustively verify the short (three-piece) seed constraint."""
    if not pieces:
        return True
    for placement in placement_search.generate_all_placements(board, pieces[0]):
        if _max_elevation(placement.resulting_board) <= elevation_limit:
            if _has_safe_sequence(
                placement.resulting_board, pieces[1:], elevation_limit
            ):
                return True
    return False


def _two_row_piece_placements(piece):
    placements = []
    for rotation, cells in enumerate(placement_search.PIECE_SHAPES[piece]):
        piece_height = max(row for row, _ in cells) + 1
        piece_width = max(column for _, column in cells) + 1
        for row_offset in range(3 - piece_height):
            for column_offset in range(11 - piece_width):
                cells_on_board = frozenset(
                    (18 + row_offset + row, column_offset + column)
                    for row, column in cells
                )
                placements.append(
                    (rotation * 10 + column_offset, cells_on_board)
                )
    return placements


def _generate_clear_puzzle(rng, pieces, elevation_limit, layout_attempts=32):
    """Build a two-row board with a verified three-placement full clear."""
    options = {piece: _two_row_piece_placements(piece) for piece in set(pieces)}
    for _ in range(layout_attempts):
        occupied_targets = set()
        actions = []
        for piece in pieces:
            available = [
                (action, cells)
                for action, cells in options[piece]
                if occupied_targets.isdisjoint(cells)
            ]
            if not available:
                break
            action, cells = rng.choice(available)
            actions.append(action)
            occupied_targets.update(cells)
        if len(actions) != len(pieces):
            continue

        initial_board = [[0] * 10 for _ in range(20)]
        for row in (18, 19):
            for column in range(10):
                if (row, column) not in occupied_targets:
                    initial_board[row][column] = 1
        if _max_elevation(initial_board) > elevation_limit:
            continue

        board = initial_board
        cleared_lines = 0
        for piece, action in zip(pieces, actions):
            rotation, column = divmod(action, 10)
            placement = next(
                (
                    candidate
                    for candidate in placement_search.generate_all_placements(
                        board, piece
                    )
                    if (candidate.rotation_index, candidate.target_col)
                    == (rotation, column)
                ),
                None,
            )
            if placement is None:
                break
            board = placement.resulting_board
            cleared_lines += placement.lines_cleared
            if _max_elevation(board) > elevation_limit:
                break
        else:
            if cleared_lines == 2 and not any(map(any, board)):
                return initial_board, actions
    return None


def _best_bounded_continuation(board, pieces, elevation_limit, width):
    if not pieces:
        return 0.0
    placements = [
        placement
        for placement in placement_search.generate_all_placements(board, pieces[0])
        if elevation_limit is None
        or _max_elevation(placement.resulting_board) <= elevation_limit
    ]
    if not placements:
        return None
    ranked = sorted(
        placements,
        key=lambda placement: placement_search.score_placement(
            placement, strategy_mode="survival"
        ),
        reverse=True,
    )
    selected = ranked[:width]
    selected_ids = {id(placement) for placement in selected}
    selected.extend(
        placement
        for placement in ranked[width:]
        if placement.lines_cleared and id(placement) not in selected_ids
    )
    best = None
    for placement in selected:
        future = _best_bounded_continuation(
            placement.resulting_board,
            pieces[1:],
            elevation_limit,
            width,
        )
        if future is None:
            continue
        value = placement_search.score_placement(
            placement, strategy_mode="survival"
        ) + 0.7 * future
        best = value if best is None else max(best, value)
    return best


def placement_search_action(rotation, column):
    if not 0 <= rotation < 4 or not 0 <= column < 10:
        raise ValueError("invalid placement action")
    return rotation * 10 + column


TetrisGymEnv = TetrisGym
