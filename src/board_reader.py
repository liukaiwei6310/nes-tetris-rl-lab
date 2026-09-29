"""
Reads the actual Tetris playfield grid straight out of NES RAM (rather
than relying on gym-tetris's info dict, which only exposes a single
board_height scalar) and computes the classic Tetris heuristics used
in most hand-crafted and RL Tetris agents: column heights, hole count,
bumpiness, and aggregate height.

RAM layout (confirmed against two independent sources -- a technical
writeup on NES Tetris internals and an existing gym-retro Tetris bot):
    - Playfield starts at CPU address 0x0400
    - Row-major, 10 columns x 20 visible rows (some extra rows above
      row 0 exist for spawn/rotation checks, but are not part of what's
      shown on screen)
    - Each byte is a tile/sprite index; 0xEF means the cell is empty,
      any other value means it's occupied by a locked piece
"""

import numpy as np

PLAYFIELD_RAM_START = 0x0400
PLAYFIELD_ROWS = 20
PLAYFIELD_COLS = 10
EMPTY_TILE = 0xEF


def read_board(ram):
    """Returns a (20, 10) boolean array from raw NES RAM (nes-py's
    `.ram` property): True = occupied, False = empty."""
    size = PLAYFIELD_ROWS * PLAYFIELD_COLS
    raw = ram[PLAYFIELD_RAM_START : PLAYFIELD_RAM_START + size]
    grid = raw.reshape(PLAYFIELD_ROWS, PLAYFIELD_COLS)
    return grid != EMPTY_TILE


def column_heights(board):
    """For each column, how many rows from the top the highest occupied
    cell is (0 = column is empty, 20 = filled all the way to the top)."""
    heights = np.zeros(PLAYFIELD_COLS, dtype=np.int32)
    for col in range(PLAYFIELD_COLS):
        occupied_rows = np.nonzero(board[:, col])[0]
        if len(occupied_rows) > 0:
            heights[col] = PLAYFIELD_ROWS - occupied_rows[0]
    return heights


def count_holes(board):
    """A hole is an empty cell with at least one occupied cell somewhere
    above it in the same column."""
    holes = 0
    for col in range(PLAYFIELD_COLS):
        occupied_rows = np.nonzero(board[:, col])[0]
        if len(occupied_rows) == 0:
            continue
        top = occupied_rows[0]
        holes += int(np.sum(~board[top:, col]))
    return holes


def bumpiness(heights):
    """Sum of absolute differences between adjacent column heights --
    a jagged surface has high bumpiness, a flat one has low bumpiness."""
    return int(np.sum(np.abs(np.diff(heights))))


def aggregate_height(heights):
    return int(np.sum(heights))


def right_well_depth(heights):
    """Depth of a one-column well at the right wall, capped by its neighbor.

    A shallow right-side well is a useful NES Tetris pattern: it leaves a
    place to drop a vertical I piece for a four-line clear.  This is only a
    feature for reward shaping, not a hard-coded action policy.
    """
    if len(heights) < 2:
        return 0
    return max(0, int(heights[-2] - heights[-1]))


def tetris_well_score(heights, target_depth=4):
    """Prefer a right well up to ``target_depth`` and penalize deeper wells."""
    depth = right_well_depth(heights)
    return min(depth, target_depth) - max(0, depth - target_depth)


def board_metrics(ram):
    """Convenience: returns a dict of all heuristics computed from one
    RAM snapshot."""
    board = read_board(ram)
    heights = column_heights(board)
    return {
        "heights": heights,
        "aggregate_height": aggregate_height(heights),
        "holes": count_holes(board),
        "bumpiness": bumpiness(heights),
        "max_height": int(np.max(heights)) if len(heights) else 0,
        "right_well_depth": right_well_depth(heights),
        "tetris_well_score": tetris_well_score(heights),
    }


def render_board_ascii(board):
    """Debug helper: renders the boolean board as text, '#' = occupied,
    '.' = empty. Useful for eyeballing correctness against the actual
    on-screen game."""
    lines = []
    for row in board:
        lines.append("".join("#" if cell else "." for cell in row))
    return "\n".join(lines)
