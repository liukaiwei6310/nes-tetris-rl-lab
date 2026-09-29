import unittest

import numpy as np

from replay_buffer import ReplayBuffer


def frame(value):
    return np.full((2, 2), value, dtype=np.uint8)


class ReplayBufferTests(unittest.TestCase):
    def test_stack_pads_at_episode_start(self):
        buffer = ReplayBuffer(8, frame_shape=(2, 2), stack_size=4)
        buffer.store(frame(1), 0, 0.0, False)
        buffer.store(frame(2), 0, 0.0, True)
        buffer.store(frame(3), 0, 0.0, False)
        self.assertEqual(buffer._get_stack(2)[:, 0, 0].tolist(), [3, 3, 3, 3])

    def test_wrap_keeps_only_consecutive_frames(self):
        buffer = ReplayBuffer(4, frame_shape=(2, 2), stack_size=4)
        for value in range(6):
            buffer.store(frame(value), 0, 0.0, False)
        self.assertEqual(buffer._get_stack(1)[:, 0, 0].tolist(), [2, 3, 4, 5])
        self.assertNotIn(1, buffer._sampleable_indices().tolist())

    def test_forced_boundary_prevents_cross_reset_stack(self):
        buffer = ReplayBuffer(8, frame_shape=(2, 2), stack_size=4)
        buffer.store(frame(7), 0, 0.0, False)
        buffer.mark_last_done()
        buffer.store(frame(9), 0, 0.0, False)
        self.assertEqual(buffer._get_stack(1)[:, 0, 0].tolist(), [9, 9, 9, 9])


if __name__ == "__main__":
    unittest.main()
