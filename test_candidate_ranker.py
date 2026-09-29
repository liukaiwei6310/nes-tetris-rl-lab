import os
import tempfile
import unittest

import numpy as np

from candidate_ranker import (
    CandidateRanker,
    RANKER_FEATURE_SIZE,
    candidate_batch,
)
from evaluate_tetrisgym import candidate_ranker_action
from placement_search import generate_all_placements
from tetrisgym_env import TetrisGym


class CandidateRankerTests(unittest.TestCase):
    def test_candidate_batch_matches_environment_legal_actions(self):
        env = TetrisGym()
        observation = env.reset(seed=31)
        placements = generate_all_placements(
            observation.board.astype(int).tolist(), observation.current_piece
        )

        features, mask = candidate_batch(
            observation.board,
            observation.current_piece,
            observation.next_piece,
            placements,
        )

        self.assertEqual(features.shape, (40, RANKER_FEATURE_SIZE))
        np.testing.assert_array_equal(
            mask, env.get_valid_actions_mask()
        )
        self.assertGreater(mask.sum(), 0)
        self.assertTrue(np.all(np.isfinite(features[mask])))

    def test_action_selection_and_evaluator_return_legal_candidate(self):
        env = TetrisGym()
        observation = env.reset(seed=43)
        placements = generate_all_placements(
            observation.board.astype(int).tolist(), observation.current_piece
        )
        features, mask = candidate_batch(
            observation.board,
            observation.current_piece,
            observation.next_piece,
            placements,
        )
        agent = CandidateRanker(device="cpu")

        action = agent.select_action(features, mask)
        evaluated_action = candidate_ranker_action(
            agent, observation, env.get_valid_action_ids()
        )

        self.assertTrue(mask[action])
        self.assertIn(evaluated_action, env.get_valid_action_ids())

    def test_checkpoint_round_trip_preserves_scores(self):
        env = TetrisGym()
        observation = env.reset(seed=59)
        placements = generate_all_placements(
            observation.board.astype(int).tolist(), observation.current_piece
        )
        features, mask = candidate_batch(
            observation.board,
            observation.current_piece,
            observation.next_piece,
            placements,
        )
        agent = CandidateRanker(device="cpu")
        expected = agent.action_values(features, mask)

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = os.path.join(directory, "candidate.pt")
            agent.save(checkpoint)
            restored = CandidateRanker(device="cpu")
            restored.load(checkpoint)

        np.testing.assert_array_equal(
            expected, restored.action_values(features, mask)
        )


if __name__ == "__main__":
    unittest.main()
