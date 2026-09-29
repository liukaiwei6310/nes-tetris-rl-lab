import unittest

import numpy as np

import board_reader


class BoardStrategyTests(unittest.TestCase):
    def test_right_well_scores_up_to_four_cells(self):
        self.assertEqual(board_reader.right_well_depth(np.array([4, 0])), 4)
        self.assertEqual(board_reader.tetris_well_score(np.array([4, 0])), 4)

    def test_deeper_well_is_penalized(self):
        self.assertEqual(board_reader.tetris_well_score(np.array([7, 0])), 1)

    def test_flat_board_has_no_well_bonus(self):
        self.assertEqual(board_reader.tetris_well_score(np.array([3, 3])), 0)


if __name__ == "__main__":
    unittest.main()
