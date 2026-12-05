import unittest

import numpy as np
import torch

from game_config import CHASER_MEMORY_TICKS
from learning.tempo_value_weighting import (
    _observation_from_prediction,
    build_tempo_value_weights,
    map_value_differences,
)


class TempoValueWeightingTests(unittest.TestCase):
    def test_value_differences_map_monotonically_into_requested_bounds(self):
        weights, scale = map_value_differences([0.0, 1.0, 2.0, 100.0])

        self.assertGreater(scale, 0)
        self.assertTrue(np.all(np.diff(weights) >= 0))
        self.assertEqual(float(weights.min()), 0.75)
        self.assertEqual(float(weights.max()), 1.25)

    def test_all_zero_value_differences_use_neutral_weights(self):
        weights, scale = map_value_differences([0.0, 0.0, 0.0])

        self.assertEqual(scale, 0.0)
        np.testing.assert_array_equal(weights, [1.0, 1.0, 1.0])

    def test_negative_value_difference_is_rejected(self):
        with self.assertRaises(ValueError):
            map_value_differences([0.0, -1.0])

    def test_metadata_records_selected_reference_variant(self):
        class ZeroModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = torch.nn.Parameter(torch.zeros(1))

            def forward(self, inputs):
                return self.anchor.expand(len(inputs), 700)

        class EmptyQAgent:
            q = {}

            @staticmethod
            def key(observation):
                return observation

        observation = ((1, 1), (), (("patrol", (5, 4), 0, 1, None, 0),), 0)
        record = {"level": 0, "obs": observation, "next_obs": observation}
        _, metadata = build_tempo_value_weights(
            [record],
            torch.zeros((1, 920)),
            ZeroModel(),
            {0: EmptyQAgent()},
            reference_model_variant="uniform_ce_all_e30_game2",
        )

        self.assertEqual(metadata["reference_model"], "uniform_ce_all_e30_game2")

    def test_prediction_decoder_builds_q_learning_observation(self):
        prediction = np.zeros(700, dtype=np.float32)
        prediction[100 + 23] = 4.0
        prediction[5] = 1.0
        prediction[200 + 44] = 3.0
        prediction[300 + 44] = -1.0
        prediction[500 + 88] = 2.0
        prediction[600 + 55] = 0.5 / CHASER_MEMORY_TICKS + 0.1

        player, coins, enemies, phase = _observation_from_prediction(
            prediction, level=1, phase=7, patrol_order=(0,)
        )

        self.assertEqual(player, (2, 3))
        self.assertEqual(coins, ((0, 5),))
        self.assertEqual(enemies[0], ("patrol", (4, 4), 0, -1, None, 0))
        self.assertEqual(enemies[1][0:2], ("chaser", (8, 8)))
        self.assertEqual(enemies[1][4], (5, 5))
        self.assertEqual(phase, 7)


if __name__ == "__main__":
    unittest.main()
