"""Shared neural scorer for legal Tetris placement afterstates."""

from __future__ import annotations

import random

import numpy as np
import torch
from torch import nn

import placement_search
from placement_dqn import NUM_ACTIONS, PIECE_ORDER, placement_action


HEIGHT_FEATURES = 10
METRIC_FEATURES = 13
PIECE_FEATURES = len(PIECE_ORDER) * 2
RANKER_FEATURE_SIZE = HEIGHT_FEATURES + METRIC_FEATURES + PIECE_FEATURES


class CandidateScoringNetwork(nn.Module):
    def __init__(self, input_size=RANKER_FEATURE_SIZE):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, candidates):
        return self.layers(candidates).squeeze(-1)


def candidate_features(placement, current_piece, next_piece):
    """Encode a resulting board and compact placement/preview features."""
    board = placement.resulting_board
    heights = placement_search._column_heights(board)
    holes = placement_search._holes(board, heights)
    row_transitions, column_transitions = placement_search._transition_features(
        board
    )
    metrics = np.asarray(
        [
            sum(heights) / 200.0,
            max(heights, default=0) / 20.0,
            holes / 200.0,
            sum(
                abs(heights[index] - heights[index - 1])
                for index in range(1, len(heights))
            )
            / 180.0,
            row_transitions / 200.0,
            column_transitions / 200.0,
            placement_search._cumulative_wells(board) / 200.0,
            placement_search._near_complete_rows(board) / 20.0,
            placement.landing_height / 20.0,
            placement.eroded_piece_cells / 16.0,
            placement.adjacent_contacts / 4.0,
            placement_search._right_well_ready_rows(board) / 4.0,
            placement.lines_cleared / 4.0,
        ],
        dtype=np.float32,
    )
    piece_bits = np.zeros(PIECE_FEATURES, dtype=np.float32)
    piece_bits[PIECE_ORDER.index(current_piece)] = 1.0
    if next_piece is not None:
        piece_bits[len(PIECE_ORDER) + PIECE_ORDER.index(next_piece)] = 1.0
    return np.concatenate(
        (np.asarray(heights, dtype=np.float32) / 20.0, metrics, piece_bits)
    )


def candidate_batch(board, current_piece, next_piece, placements):
    features = np.zeros(
        (NUM_ACTIONS, RANKER_FEATURE_SIZE), dtype=np.float32
    )
    mask = np.zeros(NUM_ACTIONS, dtype=bool)
    for placement in placements:
        action = placement_action(
            placement.rotation_index, placement.target_col
        )
        features[action] = candidate_features(
            placement, current_piece, next_piece
        )
        mask[action] = True
    return features, mask


class CandidateRanker:
    def __init__(self, device=None, learning_rate=3e-4):
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.network = CandidateScoringNetwork().to(self.device)
        self.optimizer = torch.optim.Adam(
            self.network.parameters(), lr=learning_rate
        )

    def action_values(self, features, mask):
        if features.shape != (NUM_ACTIONS, RANKER_FEATURE_SIZE):
            raise ValueError("candidate feature batch has an invalid shape")
        if mask.shape != (NUM_ACTIONS,) or not np.any(mask):
            raise ValueError("candidate mask must contain at least one legal action")
        with torch.no_grad():
            inputs = torch.as_tensor(
                features, dtype=torch.float32, device=self.device
            )
            values = self.network(inputs).cpu().numpy()
        return np.where(mask, values, -np.inf)

    def select_action(self, features, mask, epsilon=0.0):
        legal = np.flatnonzero(mask)
        if not len(legal):
            raise ValueError("cannot select from an empty candidate set")
        if random.random() < epsilon:
            return int(random.choice(legal.tolist()))
        return int(self.action_values(features, mask).argmax())

    def save(self, path):
        torch.save(
            {
                "feature_size": RANKER_FEATURE_SIZE,
                "network_state_dict": self.network.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
            },
            path,
        )

    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        if checkpoint.get("feature_size") != RANKER_FEATURE_SIZE:
            raise ValueError("checkpoint does not match candidate-ranker features")
        self.network.load_state_dict(checkpoint["network_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
