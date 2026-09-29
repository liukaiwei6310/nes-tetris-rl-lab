"""Memory-efficient replay storage for 84x84 frames.

Each entry holds the observation *before* its action. A monotonically
increasing frame id lets the buffer distinguish adjacent frames from entries
that only happen to be adjacent after the circular buffer wraps.

Change vs. previous version: _sampleable_indices() is now vectorized with
numpy. The old version looped over every written entry in pure Python on
every sample() call (O(buffer size) Python iterations every train step),
which made training slow down steadily as the buffer filled. Behavior is
identical; only the speed changes.
"""

import numpy as np


class ReplayBuffer:
    def __init__(self, capacity, frame_shape=(84, 84), stack_size=4):
        self.capacity = capacity
        self.stack_size = stack_size
        self.frames = np.zeros((capacity, *frame_shape), dtype=np.uint8)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=bool)
        self.frame_ids = np.full(capacity, -1, dtype=np.int64)
        self.pos = 0
        self.size = 0
        self.total_stored = 0

    def store(self, frame, action, reward, done):
        """Store the observation before ``action`` and its transition data."""
        idx = self.pos
        self.frames[idx] = frame
        self.actions[idx] = action
        self.rewards[idx] = reward
        self.dones[idx] = done
        self.frame_ids[idx] = self.total_stored
        self.total_stored += 1
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def mark_last_done(self):
        """End the latest trajectory when a caller deliberately resets an env."""
        if not self.size:
            raise ValueError("Buffer is empty")
        self.dones[(self.pos - 1) % self.capacity] = True

    def _get_stack(self, end_idx):
        """Return a stack ending at ``end_idx`` without crossing a reset or wrap."""
        if self.frame_ids[end_idx] < 0:
            raise ValueError("Requested an unwritten replay entry")
        frames = [self.frames[end_idx]]
        cur = end_idx
        for _ in range(self.stack_size - 1):
            prev = (cur - 1) % self.capacity
            if self.dones[prev] or self.frame_ids[prev] != self.frame_ids[cur] - 1:
                break
            cur = prev
            frames.append(self.frames[cur])
        while len(frames) < self.stack_size:
            frames.append(frames[-1])
        frames.reverse()
        return np.stack(frames, axis=0)

    def __len__(self):
        return self.size

    def _sampleable_indices(self):
        """Transitions with a real next observation, plus terminal transitions.

        An entry is sampleable if it has been written AND either it is a
        terminal transition, or the next slot in the ring holds the frame
        with id + 1 (i.e. a genuine next observation, not a wrap artifact).
        """
        written = self.frame_ids >= 0
        next_ids = np.roll(self.frame_ids, -1)  # next_ids[i] == frame_ids[(i + 1) % capacity]
        has_real_next = next_ids == (self.frame_ids + 1)
        valid = written & (self.dones | has_real_next)
        return np.flatnonzero(valid).astype(np.int64)

    def sample(self, batch_size):
        candidates = self._sampleable_indices()
        if not len(candidates):
            raise ValueError("Not enough consecutive replay entries to sample")
        idxs = np.random.choice(candidates, size=batch_size, replace=len(candidates) < batch_size)

        states = np.zeros((batch_size, self.stack_size, *self.frames.shape[1:]), dtype=np.uint8)
        next_states = np.zeros_like(states)
        actions = self.actions[idxs]
        rewards = self.rewards[idxs]
        dones = self.dones[idxs]

        for i, idx in enumerate(idxs):
            states[i] = self._get_stack(idx)
            if dones[i]:
                next_states[i] = states[i]
            else:
                next_states[i] = self._get_stack((idx + 1) % self.capacity)

        return states, actions, rewards, next_states, dones

    def get_latest_stack(self):
        """Convenience helper for action selection during rollout: the
        stack ending at the most recently stored frame."""
        if self.size == 0:
            raise ValueError("Buffer is empty")
        return self._get_stack((self.pos - 1) % self.capacity)
