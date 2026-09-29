import unittest

import numpy as np

from placement_search import generate_all_placements
from tetrisgym_env import TetrisGym, _has_safe_sequence, _max_elevation


class TetrisGymTests(unittest.TestCase):
    def test_reward_ablation_modes_expose_clean_none_and_tetris_potentials(self):
        clean = TetrisGym(reward_mode="clean")
        none = TetrisGym(reward_mode="none")
        tetris = TetrisGym(reward_mode="tetris")
        ready_board = np.zeros((20, 10), dtype=np.int8)
        ready_board[-4:, :-1] = 1
        clean.board = ready_board.copy()
        none.board = ready_board.copy()
        tetris.board = ready_board.copy()

        self.assertEqual(none._board_quality(), 0.0)
        self.assertNotEqual(clean._board_quality(), none._board_quality())
        self.assertAlmostEqual(
            tetris._board_quality() - clean._board_quality(), 2.0
        )
        with self.assertRaises(ValueError):
            TetrisGym(reward_mode="unknown")

    def test_clean_reward_uses_discounted_potential_difference(self):
        env = TetrisGym(reward_mode="clean", shaping_gamma=0.9)
        observation = env.reset(seed=31)
        before_potential = env._board_quality()
        action = env.get_valid_action_ids()[0]

        next_observation, reward, done, info = env.step(action)

        self.assertFalse(done)
        self.assertAlmostEqual(
            reward,
            8.0 * info["lines_cleared"]
            + 0.9 * env._board_quality()
            - before_potential,
        )
        self.assertEqual(next_observation.lines, info["lines_cleared"])

    def test_terminal_potential_is_zero_in_discounted_shaping(self):
        env = TetrisGym(reward_mode="clean", shaping_gamma=0.9, max_steps=1)
        env.reset(seed=31)
        before_potential = env._board_quality()
        action = env.get_valid_action_ids()[0]

        _, reward, done, info = env.step(action)

        self.assertTrue(done)
        self.assertAlmostEqual(
            reward,
            8.0 * info["lines_cleared"]
            - before_potential
            - (8.0 if info["game_over"] else 0.0),
        )

    def test_reset_exposes_board_pieces_and_legal_mask(self):
        env = TetrisGym(seed=3)
        observation = env.reset()
        self.assertEqual(observation.board.shape, (20, 10))
        self.assertEqual(len(env.get_valid_action_ids()), int(env.get_valid_actions_mask().sum()))
        self.assertTrue(np.any(env.get_valid_actions_mask()))

    def test_reset_seed_reproduces_piece_sequence(self):
        env = TetrisGym(seed=3)
        first = env.reset(seed=42)
        sequence = [(first.current_piece, first.next_piece)]
        for _ in range(5):
            observation, _, done, _ = env.step(env.get_valid_action_ids()[0])
            sequence.append((observation.current_piece, observation.next_piece))
            if done:
                break

        replay = env.reset(seed=42)
        replay_sequence = [(replay.current_piece, replay.next_piece)]
        for _ in range(len(sequence) - 1):
            replay, _, done, _ = env.step(env.get_valid_action_ids()[0])
            replay_sequence.append((replay.current_piece, replay.next_piece))
            if done:
                break
        self.assertEqual(sequence, replay_sequence)

    def test_elevation_curriculum_reproduces_a_feasible_three_piece_seed(self):
        env = TetrisGym(seed=3, elevation_limit=8)
        observation = env.reset(seed=42)
        first_seed = env.scenario_seed
        first_pieces = env.scenario_pieces

        self.assertIsNotNone(first_seed)
        self.assertEqual(
            (observation.current_piece, observation.next_piece, observation.next_next_piece),
            first_pieces,
        )
        self.assertTrue(env.elevation_feasible)
        self.assertTrue(
            _has_safe_sequence([[0] * 10 for _ in range(20)], first_pieces, 8)
        )

        replay = env.reset(seed=42)
        self.assertEqual(env.scenario_seed, first_seed)
        self.assertEqual(env.scenario_pieces, first_pieces)
        self.assertEqual(replay.current_piece, observation.current_piece)
        self.assertEqual(replay.next_piece, observation.next_piece)
        self.assertEqual(replay.next_next_piece, observation.next_next_piece)

    def test_elevation_curriculum_rejects_invalid_limits(self):
        with self.assertRaises(ValueError):
            TetrisGym(elevation_limit=21)
        with self.assertRaises(ValueError):
            TetrisGym(elevation_limit=8, elevation_seed_attempts=0)

    def test_three_piece_puzzle_is_reproducible_and_has_a_verified_full_clear(self):
        env = TetrisGym(seed=17, clear_puzzle=True)
        observation = env.reset(seed=23)
        scenario_seed = env.scenario_seed
        initial_board = env.board.copy()
        initial_pieces = env.scenario_pieces
        solution_actions = tuple(env.solution_actions)

        self.assertEqual(env.max_steps, 3)
        self.assertEqual(int(initial_board.sum()), 8)
        self.assertLessEqual(_max_elevation(initial_board.tolist()), 7)
        self.assertEqual(
            (
                observation.current_piece,
                observation.next_piece,
                observation.next_next_piece,
            ),
            initial_pieces,
        )

        total_lines = 0
        for expected_action in solution_actions:
            observation, _, done, info = env.step(expected_action)
            self.assertEqual(info["solution_action"], expected_action)
            total_lines += info["lines_cleared"]
        self.assertTrue(done)
        self.assertEqual(total_lines, 2)
        self.assertFalse(np.any(env.board))
        self.assertTrue(info["puzzle_solved"])
        self.assertFalse(info["game_over"])
        self.assertEqual(observation.next_next_piece, None)

        replay = env.reset(seed=23)
        self.assertEqual(env.scenario_seed, scenario_seed)
        self.assertEqual(env.scenario_pieces, initial_pieces)
        self.assertEqual(tuple(env.solution_actions), solution_actions)
        np.testing.assert_array_equal(env.board, initial_board)
        self.assertEqual(replay.next_next_piece, initial_pieces[2])

    def test_clear_puzzle_curriculum_generates_different_trial_seeds(self):
        env = TetrisGym(seed=19, clear_puzzle=True)
        seeds = set()
        scenarios = set()
        for trial_seed in range(10):
            env.reset(seed=trial_seed)
            seeds.add(env.scenario_seed)
            scenarios.add((env.scenario_pieces, tuple(env.solution_actions)))

        self.assertEqual(len(seeds), 10)
        self.assertGreater(len(scenarios), 1)

    def test_clear_puzzle_rejects_episode_limits_shorter_than_three(self):
        with self.assertRaises(ValueError):
            TetrisGym(clear_puzzle=True, max_steps=2)

    def test_ideal_placement_receives_better_reward_than_a_lower_ranked_action(self):
        env = TetrisGym(
            seed=13,
            elevation_limit=8,
            ideal_reward_weight=100.0,
        )
        observation = env.reset(seed=42)
        actions = env.get_valid_action_ids()
        probe_action = actions[0]
        _, _, _, probe_info = env.step(probe_action)
        ideal_action = probe_info["ideal_action"]
        other_action = next(action for action in actions if action != ideal_action)

        ideal_env = TetrisGym(
            seed=13,
            elevation_limit=8,
            ideal_reward_weight=100.0,
        )
        ideal_env.reset(seed=42)
        _, ideal_reward, _, ideal_info = ideal_env.step(ideal_action)

        other_env = TetrisGym(
            seed=13,
            elevation_limit=8,
            ideal_reward_weight=100.0,
        )
        other_env.reset(seed=42)
        _, other_reward, _, other_info = other_env.step(other_action)

        self.assertEqual(ideal_info["ideal_action"], ideal_action)
        self.assertEqual(other_info["ideal_action"], ideal_action)
        self.assertTrue(np.isfinite(ideal_info["ideal_score"]))
        self.assertGreater(ideal_reward, other_reward)

    def test_elevation_limit_is_reported_and_safe_placement_stays_below_it(self):
        env = TetrisGym(seed=17, elevation_limit=8)
        observation = env.reset(seed=3)
        placements = {
            placement.rotation_index * 10 + placement.target_col: placement
            for placement in generate_all_placements(
                observation.board.astype(int).tolist(), observation.current_piece
            )
        }
        safe_action = next(
            action
            for action in env.get_valid_action_ids()
            if _max_elevation(placements[action].resulting_board) <= 8
        )
        _, _, _, info = env.step(safe_action)

        self.assertLessEqual(info["max_elevation"], info["elevation_limit"])
        self.assertEqual(info["elevation_limit"], 8)
        self.assertTrue(info["elevation_feasible"])

    def test_crossing_elevation_limit_adds_configured_penalty(self):
        rewards = []
        infos = []
        for penalty in (0.0, 2.0):
            env = TetrisGym(
                seed=5,
                elevation_limit=4,
                ideal_reward_weight=0.0,
                elevation_penalty=penalty,
            )
            env.board[-4:, :2] = 1
            env.current_piece = "O"
            env.next_piece = "I"
            env.next_next_piece = "T"
            env._refresh_valid_actions()
            env._previous_quality = env._board_quality()

            self.assertIn(0, env.get_valid_action_ids())
            _, reward, _, info = env.step(0)
            rewards.append(reward)
            infos.append(info)

        self.assertEqual(infos[0]["max_elevation"], 6)
        self.assertEqual(infos[0]["elevation_limit"], 4)
        self.assertAlmostEqual(rewards[0] - rewards[1], 4.0)

    def test_legal_step_advances_piece_and_returns_transition(self):
        env = TetrisGym(seed=4)
        observation = env.reset()
        action = env.get_valid_action_ids()[0]
        next_observation, reward, done, info = env.step(action)
        self.assertEqual(next_observation.board.shape, (20, 10))
        self.assertIn("lines_cleared", info)
        self.assertIsInstance(reward, float)
        self.assertIsInstance(done, bool)

    def test_illegal_action_is_rejected(self):
        env = TetrisGym(seed=5)
        env.reset()
        illegal = next(i for i in range(env.action_size) if i not in env.valid_actions)
        with self.assertRaises(ValueError):
            env.step(illegal)

    def test_line_clear_reward_is_positive(self):
        env = TetrisGym(seed=6)
        env.reset()
        env.board[-1] = 1
        env.board[-1, 6:] = 0
        env.current_piece = "I"
        env.next_piece = "O"
        env._refresh_valid_actions()
        action = next(
            action
            for action in env.get_valid_action_ids()
            if divmod(action, 10) == (0, 6)
        )
        _, reward, _, info = env.step(action)
        self.assertEqual(info["lines_cleared"], 1)
        self.assertGreater(reward, 0)


if __name__ == "__main__":
    unittest.main()
