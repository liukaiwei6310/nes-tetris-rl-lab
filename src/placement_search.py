"""
placement_search.py

A hand-coded move-search planner over the RAM-derived board state from
board_reader.py. This is NOT meant to replace the DQN agent or become a
standalone bot — its only job is to act as an "expert" that can generate
high-quality (state, action) trajectories for an imitation-learning warm
start, per the "heuristic-guided imitation warm start" item in the
project's next-steps list.

Pipeline this module is meant to slot into:

    1. generate_imitation_data.py runs the real env (via wrappers.py),
       calls best_placement() every time a new piece spawns, converts the
       chosen (rotation, target_col) into a concrete button-press sequence,
       and logs (stacked_frames, action) pairs to a dataset on disk.
    2. pretrain.py does supervised behavior cloning: trains model.py's
       Dueling CNN Q-network (or just its shared conv trunk) to imitate
       the logged actions from those frames.
    3. train.py then takes over with real Double DQN fine-tuning,
       initialized from the pretrained weights instead of random init.

The heuristic planner itself never touches the neural network — it's a
data-generation tool, not the learning system. Keeping the ML system
(the CNN + DQN update rule) as the actual policy is the point; this file
just gives that system a better starting point than random exploration.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


# ---------------------------------------------------------------------------
# Board conventions (must match board_reader.py):
#   - grid is row-major, 20 rows x 10 cols
#   - grid[r][c] == 1 means filled, 0 means empty
#   - row 0 is the TOP of the visible playfield, row 19 is the floor
# ---------------------------------------------------------------------------

BOARD_ROWS = 20
BOARD_COLS = 10

# Standard tetromino rotation states, expressed as (row, col) offsets from
# an arbitrary anchor cell. These are simplified 4-state rotations (no wall
# kicks) matching classic NES Tetris behavior closely enough for planning
# purposes -- exact kick tables can be added later if placements near walls
# turn out to be systematically wrong versus what the real ROM allows.
PIECE_SHAPES: dict[str, list[list[tuple[int, int]]]] = {
    "I": [
        [(0, 0), (0, 1), (0, 2), (0, 3)],
        [(0, 0), (1, 0), (2, 0), (3, 0)],
    ],
    "O": [
        [(0, 0), (0, 1), (1, 0), (1, 1)],
    ],
    "T": [
        [(0, 0), (0, 1), (0, 2), (1, 1)],
        [(0, 1), (1, 0), (1, 1), (2, 1)],
        [(1, 0), (1, 1), (1, 2), (0, 1)],
        [(0, 0), (1, 0), (2, 0), (1, 1)],
    ],
    "S": [
        [(0, 1), (0, 2), (1, 0), (1, 1)],
        [(0, 0), (1, 0), (1, 1), (2, 1)],
    ],
    "Z": [
        [(0, 0), (0, 1), (1, 1), (1, 2)],
        [(0, 1), (1, 0), (1, 1), (2, 0)],
    ],
    "J": [
        [(0, 0), (1, 0), (1, 1), (1, 2)],
        [(0, 0), (0, 1), (1, 0), (2, 0)],
        [(0, 0), (0, 1), (0, 2), (1, 2)],
        [(0, 1), (1, 1), (2, 0), (2, 1)],
    ],
    "L": [
        [(0, 2), (1, 0), (1, 1), (1, 2)],
        [(0, 0), (1, 0), (2, 0), (2, 1)],
        [(0, 0), (0, 1), (0, 2), (1, 0)],
        [(0, 0), (0, 1), (1, 1), (2, 1)],
    ],
}


@dataclass
class Placement:
    piece: str
    rotation_index: int
    target_col: int  # leftmost column the piece's bounding box lands in
    landing_row: int  # row offset the piece settles at
    resulting_board: list[list[int]]
    lines_cleared: int
    landing_height: float = 0.0
    eroded_piece_cells: int = 0
    adjacent_contacts: int = 0


def _piece_width(cells: list[tuple[int, int]]) -> int:
    return max(c for _, c in cells) + 1


def _piece_height(cells: list[tuple[int, int]]) -> int:
    return max(r for r, c in cells) + 1


def _fits(board: list[list[int]], cells: list[tuple[int, int]], row_off: int, col_off: int) -> bool:
    for r, c in cells:
        rr, cc = r + row_off, c + col_off
        if rr < 0 or rr >= BOARD_ROWS or cc < 0 or cc >= BOARD_COLS:
            return False
        if board[rr][cc]:
            return False
    return True


def _drop_row(board: list[list[int]], cells: list[tuple[int, int]], col_off: int) -> Optional[int]:
    """Return the deepest row_off where the piece still fits, or None if it
    can't even be placed at the top (board topped out for this piece)."""
    row_off = 0
    if not _fits(board, cells, row_off, col_off):
        return None
    while _fits(board, cells, row_off + 1, col_off):
        row_off += 1
    return row_off


def _place(board: list[list[int]], cells: list[tuple[int, int]], row_off: int, col_off: int) -> list[list[int]]:
    new_board = [row[:] for row in board]
    for r, c in cells:
        new_board[r + row_off][c + col_off] = 1
    return new_board


def _clear_lines(board: list[list[int]]) -> tuple[list[list[int]], int]:
    remaining = [row for row in board if not all(row)]
    cleared = BOARD_ROWS - len(remaining)
    new_board = [[0] * BOARD_COLS for _ in range(cleared)] + remaining
    return new_board, cleared


def _adjacent_contacts(
    board: list[list[int]],
    cells: list[tuple[int, int]],
    row_off: int,
    col_off: int,
) -> int:
    contacts = 0
    for r, c in cells:
        rr, cc = r + row_off, c + col_off
        for nr, nc in ((rr - 1, cc), (rr + 1, cc), (rr, cc - 1), (rr, cc + 1)):
            if 0 <= nr < BOARD_ROWS and 0 <= nc < BOARD_COLS and board[nr][nc]:
                contacts += 1
    return contacts


def generate_all_placements(board: list[list[int]], piece: str) -> list[Placement]:
    """Enumerate every legal (rotation, column) placement of `piece` on
    `board`, dropped straight down (no soft-drop finesse / no T-spins)."""
    placements: list[Placement] = []
    for rot_idx, cells in enumerate(PIECE_SHAPES[piece]):
        width = _piece_width(cells)
        for col_off in range(0, BOARD_COLS - width + 1):
            row_off = _drop_row(board, cells, col_off)
            if row_off is None:
                continue
            placed = _place(board, cells, row_off, col_off)
            full_rows = [r for r, row in enumerate(placed) if all(row)]
            eroded_piece_cells = len(full_rows) * sum(
                1
                for r, c in cells
                if r + row_off in full_rows
            )
            landing_height = BOARD_ROWS - (
                row_off
                + (min(r for r, _ in cells) + max(r for r, _ in cells)) / 2
                + 0.5
            )
            cleared_board, n_cleared = _clear_lines(placed)
            placements.append(
                Placement(
                    piece=piece,
                    rotation_index=rot_idx,
                    target_col=col_off,
                    landing_row=row_off,
                    resulting_board=cleared_board,
                    lines_cleared=n_cleared,
                    landing_height=landing_height,
                    eroded_piece_cells=eroded_piece_cells,
                    adjacent_contacts=_adjacent_contacts(
                        board, cells, row_off, col_off
                    ),
                )
            )
    return placements


# ---------------------------------------------------------------------------
# Heuristic evaluation uses Dellacherie's afterstate features. The separate
# reward wrapper remains responsible for shaping the DQN's button-level
# learning signal.
# ---------------------------------------------------------------------------

def _column_heights(board: list[list[int]]) -> list[int]:
    heights = []
    for c in range(BOARD_COLS):
        h = 0
        for r in range(BOARD_ROWS):
            if board[r][c]:
                h = BOARD_ROWS - r
                break
        heights.append(h)
    return heights


def _holes(board: list[list[int]], heights: list[int]) -> int:
    holes = 0
    for c in range(BOARD_COLS):
        col_top = BOARD_ROWS - heights[c]
        for r in range(col_top + 1, BOARD_ROWS):
            if not board[r][c]:
                holes += 1
    return holes


def _near_complete_rows(board: list[list[int]]) -> int:
    score = 0
    for row in board:
        empty_cells = row.count(0)
        if empty_cells == 1:
            score += 1
        elif empty_cells == 2:
            score += 0.25
    return score


def _right_well_score(heights: list[int]) -> int:
    depth = max(0, heights[-2] - heights[-1])
    return min(depth, 4) - 2 * max(0, depth - 4)


def _right_well_ready_rows(board: list[list[int]]) -> int:
    """Count bottom-up rows filled except for the rightmost well.

    The four-line readiness idea is inspired by StackRabbit; see
    THIRD_PARTY_NOTICES.md. This feature's implementation is project-specific.
    """
    ready_rows = 0
    for row in reversed(board):
        if row[:-1] == [1] * (BOARD_COLS - 1) and row[-1] == 0:
            ready_rows += 1
        else:
            break
    return min(ready_rows, 4)


def _resolve_strategy_mode(
    board: list[list[int]], strategy_mode: str, danger_height: int
) -> str:
    if strategy_mode == "adaptive":
        return "survival" if max(_column_heights(board)) >= danger_height else "tetris"
    if strategy_mode not in {"balanced", "survival", "tetris"}:
        raise ValueError(
            "strategy_mode must be 'adaptive', 'balanced', 'survival', or 'tetris'"
        )
    return strategy_mode


# These six published Dellacherie/El-Tetris coefficients match the values in
# yanyongyu/python-tetris (MIT); see THIRD_PARTY_NOTICES.md. The board features,
# additional terms, and search implementation here are project-specific.
DEFAULT_WEIGHTS = {
    "landing_height": -4.5001588,
    "eroded_piece_cells": 3.4181268,
    "row_transitions": -3.2178883,
    "column_transitions": -9.3486953,
    "holes": -7.8992654,
    "cumulative_wells": -3.3855972,
    "closed_pockets": -12.0,
    "adjacent_contacts": 0.5,
    "right_well_ready_rows": 0.0,
}

# Empirical NES randomizer transition counts, represented as counts out of 64
# and indexed by the previous piece. The table matches StackRabbit's published
# lookup table; its upstream comment credits Adrien Wu and HydrantDude.
# Source and attribution details: THIRD_PARTY_NOTICES.md.
NES_PIECE_ORDER = ("T", "J", "Z", "O", "S", "L", "I")
NES_PIECE_TRANSITIONS = {
    "T": (2, 10, 12, 10, 10, 10, 10),
    "J": (12, 2, 10, 10, 10, 10, 10),
    "Z": (10, 12, 2, 10, 10, 10, 10),
    "O": (10, 10, 10, 4, 10, 10, 10),
    "S": (10, 10, 10, 10, 4, 10, 10),
    "L": (12, 10, 10, 10, 10, 2, 10),
    "I": (10, 10, 10, 10, 12, 10, 2),
}


def next_piece_probabilities(previous_piece: str) -> dict[str, float]:
    """Return empirical NES randomizer probabilities conditioned on a piece."""
    if previous_piece not in NES_PIECE_TRANSITIONS:
        raise ValueError(f"unknown NES piece: {previous_piece!r}")
    counts = NES_PIECE_TRANSITIONS[previous_piece]
    return {
        piece: count / 64
        for piece, count in zip(NES_PIECE_ORDER, counts)
    }


def _transition_features(board: list[list[int]]) -> tuple[int, int]:
    top = next(
        (r for r, row in enumerate(board) if any(row)),
        BOARD_ROWS,
    )
    row_transitions = 0
    for row in board[top:]:
        previous = 1
        for cell in row:
            if cell != previous:
                row_transitions += 1
            previous = cell
        if previous == 0:
            row_transitions += 1

    column_transitions = 0
    for c in range(BOARD_COLS):
        previous = 0
        for r in range(top, BOARD_ROWS):
            cell = board[r][c]
            if cell != previous:
                column_transitions += 1
            previous = cell
        if previous == 0:
            column_transitions += 1
    return row_transitions, column_transitions


def _cumulative_wells(board: list[list[int]]) -> int:
    total = 0
    for c in range(BOARD_COLS):
        depth = 0
        for r in range(BOARD_ROWS):
            left_filled = c == 0 or board[r][c - 1]
            right_filled = c == BOARD_COLS - 1 or board[r][c + 1]
            if not board[r][c] and left_filled and right_filled:
                depth += 1
                total += depth
            else:
                depth = 0
    return total


def _closed_pockets(board: list[list[int]]) -> int:
    full_mask = (1 << BOARD_COLS) - 1
    open_rows = [
        full_mask
        ^ sum((1 << c) for c, filled in enumerate(row) if filled)
        for row in board
    ]
    reachable = [0] * BOARD_ROWS
    reachable[0] = open_rows[0]

    changed = True
    while changed:
        changed = False
        for r in range(BOARD_ROWS):
            adjacent_rows = 0
            if r > 0:
                adjacent_rows |= reachable[r - 1]
            if r + 1 < BOARD_ROWS:
                adjacent_rows |= reachable[r + 1]
            horizontal = reachable[r] | (reachable[r] << 1) | (reachable[r] >> 1)
            expanded = (horizontal | adjacent_rows) & open_rows[r] & full_mask
            if expanded != reachable[r]:
                reachable[r] = expanded
                changed = True

    return sum((open_rows[r] & ~reachable[r]).bit_count() for r in range(BOARD_ROWS))


def placement_features(placement: Placement) -> dict[str, float]:
    """Calculate Dellacherie features for a post-placement board."""
    heights = _column_heights(placement.resulting_board)
    holes = _holes(placement.resulting_board, heights)
    row_transitions, column_transitions = _transition_features(
        placement.resulting_board
    )
    return {
        "landing_height": placement.landing_height,
        "eroded_piece_cells": placement.eroded_piece_cells,
        "row_transitions": row_transitions,
        "column_transitions": column_transitions,
        "holes": holes,
        "cumulative_wells": _cumulative_wells(placement.resulting_board),
        "closed_pockets": _closed_pockets(placement.resulting_board),
        "adjacent_contacts": placement.adjacent_contacts,
        "right_well_ready_rows": _right_well_ready_rows(
            placement.resulting_board
        ),
    }


def score_placement(
    placement: Placement,
    weights: Optional[dict] = None,
    strategy_mode: str = "balanced",
) -> float:
    w = DEFAULT_WEIGHTS if weights is None else weights
    heights = _column_heights(placement.resulting_board)
    features = placement_features(placement)
    score = sum(w[name] * value for name, value in features.items())
    if strategy_mode not in {"balanced", "survival", "tetris"}:
        raise ValueError("strategy_mode must be 'balanced', 'survival', or 'tetris'")

    score += 0.15 * _near_complete_rows(placement.resulting_board)
    if strategy_mode == "survival":
        max_height = max(heights)
        score -= 0.75 * max_height + 0.3 * max(0, max_height - 12) ** 2
        score -= 0.5 * _holes(placement.resulting_board, heights)
        if placement.lines_cleared:
            score += placement.lines_cleared
    elif strategy_mode == "tetris":
        if placement.lines_cleared == 4:
            score += 8
        score += 0.5 * _right_well_score(heights)
        score += 0.75 * _right_well_ready_rows(placement.resulting_board)
    return score


def _ranked_shortlist(
    placements: list[Placement],
    weights: Optional[dict],
    strategy_mode: str,
    width: int,
) -> list[tuple[Placement, float]]:
    scored = [
        (placement, score_placement(placement, weights, strategy_mode))
        for placement in placements
    ]
    scored.sort(key=lambda item: item[1], reverse=True)
    shortlist = scored[:width]
    shortlisted_ids = {id(placement) for placement, _ in shortlist}
    shortlist.extend(
        item
        for item in scored[width:]
        if item[0].lines_cleared and id(item[0]) not in shortlisted_ids
    )
    return shortlist


def _expected_future_score(
    board: list[list[int]],
    previous_piece: str,
    weights: Optional[dict],
    strategy_mode: str,
) -> float:
    expected_score = 0.0
    for future_piece, probability in next_piece_probabilities(previous_piece).items():
        placements = generate_all_placements(board, future_piece)
        if placements:
            best_score = max(
                _rollout_score(placement, weights, strategy_mode)
                for placement in placements
            )
        else:
            best_score = -1000.0
        expected_score += probability * best_score
    return expected_score


def _rollout_score(
    placement: Placement,
    weights: Optional[dict],
    strategy_mode: str,
) -> float:
    """Use a cheap afterstate estimate at the final stochastic search ply."""
    board = placement.resulting_board
    heights = _column_heights(board)
    holes = _holes(board, heights)
    row_transitions, column_transitions = _transition_features(board)
    features = {
        "landing_height": placement.landing_height,
        "eroded_piece_cells": placement.eroded_piece_cells,
        "row_transitions": row_transitions,
        "column_transitions": column_transitions,
        "holes": holes,
        "cumulative_wells": _cumulative_wells(board),
        "adjacent_contacts": placement.adjacent_contacts,
        "right_well_ready_rows": _right_well_ready_rows(board),
    }
    active_weights = DEFAULT_WEIGHTS if weights is None else weights
    score = sum(active_weights[name] * value for name, value in features.items())
    score += 0.15 * _near_complete_rows(board)
    if strategy_mode == "survival":
        max_height = max(heights)
        score -= 0.75 * max_height + 0.3 * max(0, max_height - 12) ** 2
        score -= 0.5 * holes
        if placement.lines_cleared:
            score += placement.lines_cleared
    elif strategy_mode == "tetris":
        if placement.lines_cleared == 4:
            score += 8
        score += 0.5 * _right_well_score(heights)
        score += 0.75 * _right_well_ready_rows(board)
    return score


def best_placement(
    board: list[list[int]],
    piece: str,
    next_piece: Optional[str] = None,
    weights: Optional[dict] = None,
    strategy_mode: str = "adaptive",
    danger_height: int = 12,
    lookahead_width: int = 4,
    rng_lookahead: bool = True,
) -> Optional[Placement]:
    """Choose a placement with bounded search over observed and likely pieces.

    When a preview is available, the search considers shortlisted placements
    for the current and preview pieces, then estimates the next ply using the
    classic NES randomizer's conditional piece probabilities. Set
    ``rng_lookahead=False`` to stop after the known preview.
    """
    candidates = generate_all_placements(board, piece)
    if not candidates:
        return None  # board topped out for this piece
    mode = _resolve_strategy_mode(board, strategy_mode, danger_height)
    if lookahead_width < 1:
        raise ValueError("lookahead_width must be at least 1")

    if next_piece is None:
        return max(candidates, key=lambda p: score_placement(p, weights, mode))

    ranked_candidates = _ranked_shortlist(
        candidates, weights, mode, lookahead_width
    )
    future_cache: dict[tuple[tuple[int, ...], ...], float] = {}

    best = None
    best_score = float("-inf")
    for cand, current_score in ranked_candidates:
        follow_ups = generate_all_placements(cand.resulting_board, next_piece)
        if not follow_ups:
            continue
        ranked_follow_ups = _ranked_shortlist(
            follow_ups, weights, mode, min(2, lookahead_width)
        )
        best_follow_up_score = float("-inf")
        for follow_up, follow_up_score in ranked_follow_ups:
            if rng_lookahead:
                board_key = tuple(tuple(row) for row in follow_up.resulting_board)
                if board_key not in future_cache:
                    future_cache[board_key] = _expected_future_score(
                        follow_up.resulting_board,
                        next_piece,
                        weights,
                        mode,
                    )
                continuation = future_cache[board_key]
                combined_follow_up = follow_up_score + 0.7 * continuation
            else:
                combined_follow_up = follow_up_score
            best_follow_up_score = max(best_follow_up_score, combined_follow_up)

        combined = current_score + 0.7 * best_follow_up_score
        if combined > best_score:
            best_score = combined
            best = cand
    return best if best is not None else ranked_candidates[0][0]


# ---------------------------------------------------------------------------
# Converting a chosen Placement into a button-press action sequence is
# deliberately left out of this file: it depends on wrappers.py's action
# space definition (which discrete actions map to rotate/left/right/down),
# and on however nes-py exposes the piece's *current* rotation/column so
# you know the delta to the target. That glue code belongs in
# generate_imitation_data.py, not here, so this module stays a pure,
# testable board-planning function with no env/action-space coupling.
# ---------------------------------------------------------------------------
