import unittest

import numpy as np

from placement_dqn import placement_action
from train_tetrisgym_imitation import collect_examples


class TetrisGymImitationTests(unittest.TestCase):
    def test_collection_is_seeded_and_labels_are_legal(self):
        first = collect_examples(30, 17, "adaptive", 2)
        second = collect_examples(30, 17, "adaptive", 2)
        for left, right in zip(first, second):
            np.testing.assert_array_equal(left, right)
        states, masks, actions = first
        self.assertEqual(states.shape[0], 30)
        self.assertEqual(masks.shape, (30, 40))
        self.assertTrue(np.all(masks[np.arange(30), actions]))

    def test_action_encoding_matches_label_shape(self):
        _, masks, actions = collect_examples(10, 3, "balanced", 1)
        for mask, action in zip(masks, actions):
            rotation, column = divmod(int(action), 10)
            self.assertEqual(action, placement_action(rotation, column))
            self.assertTrue(mask[action])


if __name__ == "__main__":
    unittest.main()
