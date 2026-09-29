import unittest

import numpy as np

from placement_dqn import PlacementDQNAgent
from train_tetrisgym_dagger import collect_policy_states


class TetrisGymDaggerTests(unittest.TestCase):
    def test_policy_rollouts_collect_legal_planner_labels(self):
        agent = PlacementDQNAgent(device="cpu")

        states, masks, actions, metadata = collect_policy_states(
            agent, steps=24, seed=47, epsilon=0.0
        )

        self.assertEqual(states.shape[0], 24)
        self.assertEqual(masks.shape, (24, 40))
        self.assertTrue(np.all(masks[np.arange(24), actions]))
        self.assertEqual(metadata["max_height"].shape, (24,))
        self.assertEqual(metadata["lines_cleared"].shape, (24,))

    def test_policy_rollout_collection_is_reproducible_for_same_seed(self):
        agent = PlacementDQNAgent(device="cpu")
        first = collect_policy_states(agent, steps=12, seed=23, epsilon=0.0)
        second = collect_policy_states(agent, steps=12, seed=23, epsilon=0.0)

        for first_array, second_array in zip(first[:3], second[:3]):
            np.testing.assert_array_equal(first_array, second_array)


if __name__ == "__main__":
    unittest.main()
