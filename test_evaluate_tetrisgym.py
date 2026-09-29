import unittest

from evaluate_tetrisgym import evaluate_policy, paired_line_comparison
from tetrisgym_env import TetrisGym


class TetrisGymEvaluationTests(unittest.TestCase):
    def test_paired_line_comparison_uses_matching_seeds(self):
        records = [
            {"policy": "lookahead_planner", "seed": 1, "lines": 10},
            {"policy": "lookahead_planner", "seed": 2, "lines": 8},
            {"policy": "candidate", "seed": 1, "lines": 11},
            {"policy": "candidate", "seed": 2, "lines": 8},
        ]

        comparison = paired_line_comparison(records, "candidate")

        self.assertEqual(comparison["wins"], 1)
        self.assertEqual(comparison["ties"], 1)
        self.assertEqual(comparison["losses"], 0)
        self.assertEqual(comparison["mean_line_delta"], 0.5)
        self.assertEqual(comparison["median_line_delta"], 0.5)
        self.assertAlmostEqual(comparison["ci95_low"], 0.0)
        self.assertAlmostEqual(comparison["ci95_high"], 1.0)

    def test_paired_line_comparison_rejects_different_seed_sets(self):
        records = [
            {"policy": "lookahead_planner", "seed": 1, "lines": 10},
            {"policy": "candidate", "seed": 2, "lines": 11},
        ]

        with self.assertRaises(ValueError):
            paired_line_comparison(records, "candidate")

    def test_evaluation_records_survival_and_board_quality(self):
        env = TetrisGym()
        result = evaluate_policy(
            env,
            lambda observation, legal: legal[0],
            seed=12,
            max_steps=1,
        )

        self.assertEqual(result["placements"], 1)
        self.assertFalse(result["top_out"])
        self.assertGreaterEqual(result["max_height"], 0)
        self.assertGreaterEqual(result["holes"], 0)
        self.assertGreaterEqual(result["bumpiness"], 0)

    def test_evaluation_can_measure_planner_agreement_by_state_stratum(self):
        result = evaluate_policy(
            TetrisGym(),
            lambda observation, legal: legal[0],
            seed=12,
            max_steps=1,
            compare_to_planner=True,
        )

        self.assertIsNotNone(result["planner_action_agreement"])
        self.assertIn("height_low_lt7", result["planner_agreement_by_stratum"])
        self.assertTrue(
            any(
                category.startswith("piece_")
                for category in result["planner_agreement_by_stratum"]
            )
        )


if __name__ == "__main__":
    unittest.main()
