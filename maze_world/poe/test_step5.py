"""Focused tests for the large-map PoE rule-reward path."""

import unittest
from pathlib import Path
from unittest.mock import patch

from poe.big_levels import register

LEVEL_INDICES = register()

from environment import MazeEnv
from game_config import env_kwargs
from poe.evaluate_generalization import _resolve_poe_parameters
from poe.simulator import PoEWorldSimulator

FIT_REPORT = "poe/results/step3_base_local_eval.json"
EXPERT_FILE = "poe/experts/batch02.py"


class TestStep5PlannerParameterOverrides(unittest.TestCase):
    def test_explicit_overrides_are_reportable_without_mutating_the_frozen_values(self):
        tuned = {"alpha": 0.05, "beta": 0.5, "alpha_c": 0.1}

        parameters, source, overrides = _resolve_poe_parameters(
            tuned, alpha=0.05, beta=0.5, alpha_c=0.05)

        self.assertEqual(parameters, {"alpha": 0.05, "beta": 0.5, "alpha_c": 0.05})
        self.assertEqual(overrides, {"alpha": 0.05, "beta": 0.5, "alpha_c": 0.05})
        self.assertIn("explicit", source)
        self.assertEqual(tuned["alpha_c"], 0.1)

    def test_no_overrides_keeps_the_step4_parameters_frozen(self):
        tuned = {"alpha": 0.05, "beta": 0.5, "alpha_c": 0.1}

        parameters, source, overrides = _resolve_poe_parameters(tuned)

        self.assertEqual(parameters, tuned)
        self.assertEqual(overrides, {})
        self.assertIn("frozen", source)

    def test_negative_override_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "non-negative"):
            _resolve_poe_parameters(
                {"alpha": 0.05, "beta": 0.5, "alpha_c": 0.1},
                alpha_c=-0.05,
            )


@unittest.skipUnless(
    Path(FIT_REPORT).exists() and Path(EXPERT_FILE).exists(),
    "PoE fit report or expert file is missing",
)
class TestStep5RuleReward(unittest.TestCase):
    def test_big_map_uses_rules_without_loading_the_fixed_size_reward_head(self):
        with patch(
            "poe.simulator.load_reward_model",
            side_effect=AssertionError("rule-reward mode must not load the 10x10 head"),
        ):
            simulator = PoEWorldSimulator(
                fit_report=FIT_REPORT,
                expert_file=EXPERT_FILE,
                coin_reward=2.0,
                seed=1,
                rule_based_reward=True,
            )

        self.assertIsNone(simulator.reward_model)
        env = MazeEnv(LEVEL_INDICES["Big15"], seed=74000, **env_kwargs("v2"))
        steps = simulator.expand(env)
        self.assertEqual(len(steps), 5)
        self.assertAlmostEqual(steps[0].reward, -0.07)
        self.assertAlmostEqual(steps[1].reward, -0.02)
        self.assertAlmostEqual(steps[2].reward, -0.07)
        self.assertAlmostEqual(steps[3].reward, -0.02)
        self.assertAlmostEqual(steps[4].reward, -0.02)
        self.assertEqual(env._clone_count, 0)

    def test_rule_reward_includes_coin_reward_for_predicted_next_cell(self):
        simulator = PoEWorldSimulator(
            fit_report=FIT_REPORT,
            expert_file=EXPERT_FILE,
            coin_reward=2.0,
            seed=1,
            rule_based_reward=True,
        )
        env = MazeEnv(LEVEL_INDICES["Big15"], seed=74000, **env_kwargs("v2"))
        env.player = (1, 6)
        env.coins_remaining.add((1, 7))

        right_step = simulator.expand(env)[3]

        self.assertEqual(right_step.player, (1, 7))
        self.assertAlmostEqual(right_step.reward, 1.98)
        self.assertNotIn((1, 7), right_step.coins)


if __name__ == "__main__":
    unittest.main(verbosity=2)
