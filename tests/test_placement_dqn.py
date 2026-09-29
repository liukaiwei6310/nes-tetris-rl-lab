import json
import os
import tempfile
import unittest

import numpy as np
import torch

from placement_dqn import (
    NUM_ACTIONS,
    STATE_SIZE,
    PlacementDQNAgent,
    PlacementReplayBuffer,
    build_placement_inputs,
    encode_state,
    legal_action_mask,
    placement_action,
)
from placement_search import generate_all_placements
from train_placement_dqn import rotation_index_from_code


class PlacementDQNTests(unittest.TestCase):
    def test_state_contains_board_piece_preview_and_line_count(self):
        board = np.zeros((20, 10), dtype=bool)
        board[19, 3] = True

        state = encode_state(board, "I", "T", 40, "J")

        self.assertEqual(state.shape, (STATE_SIZE,))
        self.assertEqual(state[193], 1)
        self.assertEqual(state[200], 1)
        self.assertEqual(state[207 + 5], 1)
        self.assertEqual(state[214 + 1], 1)
        self.assertAlmostEqual(state[-1], 0.2)

    def test_state_rejects_wrong_board_shape_and_piece_name(self):
        with self.assertRaises(ValueError):
            encode_state(np.zeros((10, 20)), "I", "T")
        with self.assertRaises(ValueError):
            encode_state(np.zeros((20, 10)), "X", "T")

    def test_legal_action_mask_matches_placement_generator(self):
        board = np.zeros((20, 10), dtype=np.int8)
        placements = generate_all_placements(board.tolist(), "I")
        mask = legal_action_mask(placements)

        self.assertEqual(mask.shape, (NUM_ACTIONS,))
        self.assertTrue(mask[placement_action(0, 3)])
        self.assertTrue(mask[placement_action(1, 9)])
        self.assertFalse(mask[placement_action(0, 9)])

    def test_calibrated_inputs_rotate_release_and_shift(self):
        with open("configs/rotation_table.json", encoding="utf-8") as table_file:
            table = {
                key: value
                for key, value in json.load(table_file).items()
                if not key.startswith("_")
            }

        inputs = build_placement_inputs("I", 1, 2, table)

        self.assertEqual(inputs, ["A", "noop", "left", "noop", "left", "noop", "left", "noop"])

    def test_missing_calibration_entry_is_reported(self):
        with self.assertRaises(ValueError):
            build_placement_inputs("I", 3, 2, {"I": {}})

    def test_emulator_orientation_codes_map_to_planner_rotations(self):
        self.assertEqual(rotation_index_from_code("Td"), 0)
        self.assertEqual(rotation_index_from_code("Jd"), 2)
        self.assertEqual(rotation_index_from_code("Lu"), 0)
        self.assertEqual(rotation_index_from_code("Sv"), 1)
        self.assertIsNone(rotation_index_from_code(None))

    def test_replay_rejects_illegal_action(self):
        replay = PlacementReplayBuffer(capacity=2)
        state = np.zeros(STATE_SIZE, dtype=np.float32)
        mask = np.zeros(NUM_ACTIONS, dtype=bool)
        next_mask = mask.copy()
        mask[2] = True
        next_mask[3] = True

        with self.assertRaises(ValueError):
            replay.store(state, mask, 1, 0.0, state, next_mask, 0.99, False)

    def test_masked_policy_only_selects_legal_actions(self):
        agent = PlacementDQNAgent(device="cpu")
        mask = np.zeros(NUM_ACTIONS, dtype=bool)
        mask[7] = True
        mask[26] = True

        for _ in range(10):
            self.assertIn(
                agent.select_action(np.zeros(STATE_SIZE, dtype=np.float32), mask, 0),
                (7, 26),
            )

    def test_terminal_transition_learns_with_empty_next_mask(self):
        agent = PlacementDQNAgent(device="cpu")
        replay = PlacementReplayBuffer(capacity=2)
        state = np.zeros(STATE_SIZE, dtype=np.float32)
        mask = np.zeros(NUM_ACTIONS, dtype=bool)
        mask[0] = True
        replay.store(
            state,
            mask,
            0,
            -1.0,
            state,
            np.zeros(NUM_ACTIONS, dtype=bool),
            0.99**6,
            True,
        )

        loss = agent.learn(replay.sample(1))

        self.assertTrue(np.isfinite(loss))

    def test_two_preview_checkpoint_loads_with_zeroed_third_preview(self):
        agent = PlacementDQNAgent(device="cpu")
        online = agent.online_net.state_dict()
        target = agent.target_net.state_dict()
        old_state_size = 20 * 10 + 2 * 7 + 1
        online["layers.0.weight"] = online["layers.0.weight"][
            :, :old_state_size
        ].clone()
        target["layers.0.weight"] = target["layers.0.weight"][
            :, :old_state_size
        ].clone()
        checkpoint = {
            "state_size": old_state_size,
            "num_actions": NUM_ACTIONS,
            "online_state_dict": online,
            "target_state_dict": target,
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = os.path.join(temp_dir, "legacy.pt")
            torch.save(checkpoint, checkpoint_path)
            agent.load(checkpoint_path)

        first_layer = agent.online_net.layers[0].weight.detach().cpu().numpy()
        self.assertTrue(np.all(first_layer[:, 214:221] == 0))


if __name__ == "__main__":
    unittest.main()
