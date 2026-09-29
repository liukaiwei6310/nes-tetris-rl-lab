"""Board-state Double DQN for choosing one legal Tetris placement per turn."""

from __future__ import annotations

import random

import numpy as np
import torch
from torch import nn

from placement_search import BOARD_COLS, BOARD_ROWS, PIECE_SHAPES

PIECE_ORDER = ("I", "J", "L", "O", "S", "T", "Z")
MAX_ROTATIONS = 4
NUM_ACTIONS = MAX_ROTATIONS * BOARD_COLS
LEGACY_STATE_SIZE = BOARD_ROWS * BOARD_COLS + 2 * len(PIECE_ORDER) + 1
STATE_SIZE = BOARD_ROWS * BOARD_COLS + 3 * len(PIECE_ORDER) + 1


def encode_state(
    board, current_piece, next_piece, lines=0, next_next_piece=None
) -> np.ndarray:
    """Encode board, current piece, two previews, and line count."""
    board_array = np.asarray(board, dtype=np.float32)
    if board_array.shape != (BOARD_ROWS, BOARD_COLS):
        raise ValueError(
            f"board must have shape {(BOARD_ROWS, BOARD_COLS)}, "
            f"got {board_array.shape}"
        )

    state = np.zeros(STATE_SIZE, dtype=np.float32)
    state[: BOARD_ROWS * BOARD_COLS] = board_array.reshape(-1)
    offset = BOARD_ROWS * BOARD_COLS
    for piece_offset, piece in enumerate(
        (current_piece, next_piece, next_next_piece)
    ):
        if piece is not None:
            try:
                state[offset + PIECE_ORDER.index(piece)] = 1.0
            except ValueError as exc:
                raise ValueError(f"unknown tetromino: {piece!r}") from exc
        offset += len(PIECE_ORDER)
    state[offset] = max(0, int(lines)) / 200.0
    return state


def placement_action(rotation_index: int, target_col: int) -> int:
    if not 0 <= rotation_index < MAX_ROTATIONS:
        raise ValueError(f"invalid rotation index: {rotation_index}")
    if not 0 <= target_col < BOARD_COLS:
        raise ValueError(f"invalid target column: {target_col}")
    return rotation_index * BOARD_COLS + target_col


def legal_action_mask(placements) -> np.ndarray:
    mask = np.zeros(NUM_ACTIONS, dtype=bool)
    for placement in placements:
        mask[placement_action(placement.rotation_index, placement.target_col)] = True
    return mask


class PlacementQNetwork(nn.Module):
    def __init__(self, state_size=STATE_SIZE, num_actions=NUM_ACTIONS):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(state_size, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, num_actions),
        )

    def forward(self, states):
        return self.layers(states)


class PlacementReplayBuffer:
    def __init__(self, capacity=100_000):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.states = np.zeros((capacity, STATE_SIZE), dtype=np.float32)
        self.masks = np.zeros((capacity, NUM_ACTIONS), dtype=bool)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, STATE_SIZE), dtype=np.float32)
        self.next_masks = np.zeros((capacity, NUM_ACTIONS), dtype=bool)
        self.discounts = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=bool)
        self.size = 0
        self.position = 0

    def store(self, state, mask, action, reward, next_state, next_mask, discount, done):
        if not mask[action]:
            raise ValueError("cannot store an action that was illegal in its state")
        if not done and not np.any(next_mask):
            raise ValueError("non-terminal transition must have a legal next action")
        i = self.position
        self.states[i] = state
        self.masks[i] = mask
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_states[i] = next_state
        self.next_masks[i] = next_mask
        self.discounts[i] = discount
        self.dones[i] = done
        self.position = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        if self.size == 0:
            raise ValueError("cannot sample an empty placement replay buffer")
        indices = np.random.randint(0, self.size, size=batch_size)
        return (
            self.states[indices],
            self.masks[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_states[indices],
            self.next_masks[indices],
            self.discounts[indices],
            self.dones[indices],
        )

    def __len__(self):
        return self.size


class PlacementDQNAgent:
    def __init__(
        self,
        device=None,
        learning_rate=1e-4,
        gamma=0.99,
        grad_clip=10.0,
    ):
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.gamma = gamma
        self.grad_clip = grad_clip
        self.online_net = PlacementQNetwork().to(self.device)
        self.target_net = PlacementQNetwork().to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()
        self.optimizer = torch.optim.Adam(
            self.online_net.parameters(), lr=learning_rate
        )
        self.loss_fn = nn.SmoothL1Loss()
    def select_action(self, state, legal_mask, epsilon):
        legal = np.flatnonzero(legal_mask)
        if not len(legal):
            raise ValueError("cannot choose an action with no legal placements")
        if random.random() < epsilon:
            return int(random.choice(legal.tolist()))
        with torch.no_grad():
            state_tensor = torch.as_tensor(
                state, dtype=torch.float32, device=self.device
            ).unsqueeze(0)
            q_values = self.online_net(state_tensor)[0]
            mask_tensor = torch.as_tensor(legal_mask, device=self.device)
            q_values = q_values.masked_fill(~mask_tensor, -torch.inf)
            return int(q_values.argmax().item())

    def learn(self, batch):
        (
            states,
            masks,
            actions,
            rewards,
            next_states,
            next_masks,
            discounts,
            dones,
        ) = batch
        states_t = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        masks_t = torch.as_tensor(masks, dtype=torch.bool, device=self.device)
        actions_t = torch.as_tensor(actions, dtype=torch.long, device=self.device)
        rewards_t = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        next_states_t = torch.as_tensor(
            next_states, dtype=torch.float32, device=self.device
        )
        next_masks_t = torch.as_tensor(
            next_masks, dtype=torch.bool, device=self.device
        )
        discounts_t = torch.as_tensor(
            discounts, dtype=torch.float32, device=self.device
        )
        dones_t = torch.as_tensor(dones, dtype=torch.float32, device=self.device)

        q_values = self.online_net(states_t)
        chosen_q = q_values.masked_fill(~masks_t, -torch.inf).gather(
            1, actions_t.unsqueeze(1)
        ).squeeze(1)

        with torch.no_grad():
            online_next = self.online_net(next_states_t)
            online_next = online_next.masked_fill(~next_masks_t, -torch.inf)
            next_actions = online_next.argmax(dim=1)
            target_next = self.target_net(next_states_t).gather(
                1, next_actions.unsqueeze(1)
            ).squeeze(1)
            targets = rewards_t + discounts_t * target_next * (1.0 - dones_t)

        loss = self.loss_fn(chosen_q, targets)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_net.parameters(), self.grad_clip)
        self.optimizer.step()
        return float(loss.item())

    def update_target(self):
        self.target_net.load_state_dict(self.online_net.state_dict())

    def save(self, path):
        torch.save(
            {
                "state_size": STATE_SIZE,
                "num_actions": NUM_ACTIONS,
                "online_state_dict": self.online_net.state_dict(),
                "target_state_dict": self.target_net.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
            },
            path,
        )

    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        if checkpoint.get("num_actions") != NUM_ACTIONS:
            raise ValueError("checkpoint does not match placement-DQN architecture")
        checkpoint_size = checkpoint.get("state_size")
        online_state = checkpoint["online_state_dict"]
        target_state = checkpoint["target_state_dict"]
        if checkpoint_size == LEGACY_STATE_SIZE:
            online_state = _expand_legacy_preview_weights(online_state)
            target_state = _expand_legacy_preview_weights(target_state)
        elif checkpoint_size != STATE_SIZE:
            raise ValueError("checkpoint does not match placement-DQN architecture")
        self.online_net.load_state_dict(online_state)
        self.target_net.load_state_dict(target_state)
        if (
            checkpoint_size == STATE_SIZE
            and "optimizer_state_dict" in checkpoint
        ):
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])


def _expand_legacy_preview_weights(state_dict):
    """Preserve old two-piece checkpoints while adding a zeroed third preview."""
    expanded = dict(state_dict)
    key = "layers.0.weight"
    old_weights = state_dict[key]
    new_weights = old_weights.new_zeros((old_weights.shape[0], STATE_SIZE))
    new_weights[:, : BOARD_ROWS * BOARD_COLS + 2 * len(PIECE_ORDER)] = (
        old_weights[:, : BOARD_ROWS * BOARD_COLS + 2 * len(PIECE_ORDER)]
    )
    new_weights[:, -1] = old_weights[:, -1]
    expanded[key] = new_weights
    return expanded


def piece_spawn_column(piece: str) -> int:
    if piece == "I":
        return 3
    if piece not in PIECE_SHAPES:
        raise ValueError(f"unknown tetromino: {piece!r}")
    return 4


def build_placement_inputs(piece, rotation_index, target_col, rotation_table):
    """Return tap/release button names that steer spawn orientation to a placement."""
    try:
        entry = rotation_table[piece][str(rotation_index)]
    except KeyError as exc:
        raise ValueError(
            f"rotation table has no entry for {piece} rotation {rotation_index}"
        ) from exc

    inputs = []
    if entry["button"] is not None:
        for _ in range(entry["taps"]):
            inputs.extend((entry["button"], "noop"))
    shift = target_col - entry["leftmost_col_at_zero_shift"]
    lateral = "right" if shift > 0 else "left"
    for _ in range(abs(shift)):
        inputs.extend((lateral, "noop"))
    return inputs
