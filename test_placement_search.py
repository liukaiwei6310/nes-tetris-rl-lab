import unittest

from placement_search import (
    DEFAULT_WEIGHTS,
    Placement,
    _resolve_strategy_mode,
    _adjacent_contacts,
    _closed_pockets,
    _right_well_ready_rows,
    generate_all_placements,
    next_piece_probabilities,
    placement_features,
    score_placement,
)


def make_placement(board, lines_cleared=0):
    return Placement(
        piece="I",
        rotation_index=0,
        target_col=0,
        landing_row=0,
        resulting_board=board,
        lines_cleared=lines_cleared,
    )


class PlacementSearchTests(unittest.TestCase):
    def test_adaptive_mode_switches_at_danger_height(self):
        low_board = [[0] * 10 for _ in range(20)]
        high_board = [[0] * 10 for _ in range(20)]
        for row in range(8, 20):
            high_board[row][0] = 1

        self.assertEqual(_resolve_strategy_mode(low_board, "adaptive", 12), "tetris")
        self.assertEqual(_resolve_strategy_mode(high_board, "adaptive", 12), "survival")

    def test_near_complete_row_gets_a_small_bonus(self):
        empty_board = [[0] * 10 for _ in range(20)]
        nearly_full_board = [[0] * 10 for _ in range(20)]
        nearly_full_board[-1] = [1] * 9 + [0]
        weights = {name: 0 for name in DEFAULT_WEIGHTS}

        self.assertGreater(
            score_placement(
                make_placement(nearly_full_board),
                weights=weights,
            ),
            score_placement(
                make_placement(empty_board),
                weights=weights,
            ),
        )

    def test_survival_mode_penalizes_dangerous_stack_height(self):
        low_board = [[0] * 10 for _ in range(20)]
        high_board = [[0] * 10 for _ in range(20)]
        for row in range(8, 20):
            high_board[row][0] = 1

        self.assertLess(
            score_placement(make_placement(high_board), strategy_mode="survival"),
            score_placement(make_placement(low_board), strategy_mode="survival"),
        )

    def test_tetris_mode_rewards_four_line_clears(self):
        board = [[0] * 10 for _ in range(20)]

        self.assertGreater(
            score_placement(make_placement(board, 4), strategy_mode="tetris"),
            score_placement(make_placement(board, 3), strategy_mode="tetris"),
        )

    def test_right_well_readiness_recognizes_four_rows(self):
        board = [[0] * 10 for _ in range(20)]
        for row in board[-4:]:
            row[:-1] = [1] * 9

        self.assertEqual(_right_well_ready_rows(board), 4)
        self.assertEqual(_right_well_ready_rows([[0] * 10 for _ in range(20)]), 0)

    def test_tetris_mode_rewards_actual_well_readiness(self):
        unready = [[0] * 10 for _ in range(20)]
        ready = [row[:] for row in unready]
        for row in ready[-4:]:
            row[:-1] = [1] * 9
        weights = {name: 0 for name in DEFAULT_WEIGHTS}

        self.assertGreater(
            score_placement(
                make_placement(ready), weights=weights, strategy_mode="tetris"
            ),
            score_placement(
                make_placement(unready), weights=weights, strategy_mode="tetris"
            ),
        )

    def test_dellacherie_features_count_eroded_piece_cells(self):
        board = [[0] * 10 for _ in range(20)]
        board[-1] = [1] * 6 + [0] * 4

        placements = generate_all_placements(board, "I")
        clearing = next(p for p in placements if p.lines_cleared == 1)

        features = placement_features(clearing)
        self.assertEqual(features["eroded_piece_cells"], 4)
        self.assertEqual(features["holes"], 0)

    def test_transition_and_well_features_detect_gaps(self):
        board = [[0] * 10 for _ in range(20)]
        board[-1][4] = 1
        board[-1][6] = 1
        board[-2][4] = 1
        board[-2][6] = 1

        features = placement_features(make_placement(board))
        self.assertGreater(features["row_transitions"], 0)
        self.assertGreater(features["column_transitions"], 0)
        self.assertGreater(features["cumulative_wells"], 0)

    def test_closed_pockets_counts_empty_cells_sealed_from_top(self):
        board = [[0] * 10 for _ in range(20)]
        for r in range(10, 13):
            for c in range(3, 6):
                if (r, c) != (11, 4):
                    board[r][c] = 1

        self.assertEqual(_closed_pockets(board), 1)

    def test_closed_pockets_does_not_count_open_cavities(self):
        board = [[0] * 10 for _ in range(20)]
        board[11][4] = 1
        board[12][3] = 1
        board[12][5] = 1

        self.assertEqual(_closed_pockets(board), 0)

    def test_adjacent_contacts_only_count_existing_stack_blocks(self):
        board = [[0] * 10 for _ in range(20)]
        board[19][1] = 1

        self.assertEqual(_adjacent_contacts(board, [(0, 0)], 19, 2), 1)
        self.assertEqual(_adjacent_contacts(board, [(0, 0)], 19, 3), 0)

    def test_generated_placement_records_stack_contacts(self):
        board = [[0] * 10 for _ in range(20)]
        board[19][4] = 1

        placement = next(
            candidate
            for candidate in generate_all_placements(board, "I")
            if candidate.rotation_index == 1 and candidate.target_col == 3
        )

        self.assertEqual(placement.adjacent_contacts, 1)
        self.assertEqual(placement_features(placement)["adjacent_contacts"], 1)

    def test_new_contact_feature_improves_score(self):
        board = [[0] * 10 for _ in range(20)]
        weights = {name: 0 for name in DEFAULT_WEIGHTS}
        weights["adjacent_contacts"] = 1
        touching = make_placement(board)
        touching.adjacent_contacts = 2

        self.assertGreater(
            score_placement(touching, weights=weights),
            score_placement(make_placement(board), weights=weights),
        )

    def test_closed_pocket_feature_lowers_score(self):
        board = [[0] * 10 for _ in range(20)]
        weights = {name: 0 for name in DEFAULT_WEIGHTS}
        weights["closed_pockets"] = -1
        pocketed = [[0] * 10 for _ in range(20)]
        for r in range(10, 13):
            for c in range(3, 6):
                if (r, c) != (11, 4):
                    pocketed[r][c] = 1

        self.assertLess(
            score_placement(make_placement(pocketed), weights=weights),
            score_placement(make_placement(board), weights=weights),
        )

    def test_lookahead_width_must_be_positive(self):
        from placement_search import best_placement

        with self.assertRaises(ValueError):
            best_placement([[0] * 10 for _ in range(20)], "I", "T", lookahead_width=0)

    def test_nes_piece_probabilities_match_transition_table(self):
        probabilities = next_piece_probabilities("T")

        self.assertAlmostEqual(sum(probabilities.values()), 1.0)
        self.assertAlmostEqual(probabilities["Z"], 12 / 64)
        self.assertAlmostEqual(probabilities["T"], 2 / 64)

    def test_nes_piece_probabilities_reject_unknown_piece(self):
        with self.assertRaises(ValueError):
            next_piece_probabilities("X")

    def test_unknown_strategy_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            _resolve_strategy_mode([[0] * 10 for _ in range(20)], "mystery", 12)


if __name__ == "__main__":
    unittest.main()
