"""Focused tests for the large-map PoE rule-reward path."""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from poe.big_levels import register

LEVEL_INDICES = register()

from environment import MazeEnv
from game_config import env_kwargs
from poe.evaluate_generalization import _resolve_poe_parameters
from poe.experts import batch03
from poe.simulator import PoEWorldSimulator

FIT_REPORT = "poe/results/step3_base_local_eval.json"
EXPERT_FILE = "poe/experts/batch02.py"


class _GridScene:
    def __init__(self, player, chaser, patrols=(), tick=2):
        self.player = SimpleNamespace(pos=player)
        self.chasers = [chaser]
        self.patrols = [SimpleNamespace(pos=cell) for cell in patrols]
        self.tick = tick

    def step_cell(self, cell, action):
        deltas = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1), 4: (0, 0)}
        dr, dc = deltas[action]
        return cell[0] + dr, cell[1] + dc

    def neighbors(self, cell):
        row, col = cell
        return [(row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)]

    def distance(self, first, second):
        return self.manhattan(first, second)

    @staticmethod
    def manhattan(first, second):
        return abs(first[0] - second[0]) + abs(first[1] - second[1])


class TestBatch03ChaserExperts(unittest.TestCase):
    def test_detected_target_uses_player_cell_after_action(self):
        chaser = SimpleNamespace(pos=(2, 7), memory_left=0, last_seen=None)
        scene = _GridScene(player=(2, 1), chaser=chaser)

        candidates = batch03.chaser_detected_target_phase_candidates(scene, chaser, 3)

        self.assertEqual(candidates, [(2, 6)])

    def test_untracked_chaser_stays_when_player_is_outside_detection_range(self):
        chaser = SimpleNamespace(pos=(2, 8), memory_left=0, last_seen=None)
        scene = _GridScene(player=(2, 1), chaser=chaser)

        prediction = batch03.chaser_untracked_stay_phase_candidate(scene, chaser, 3)

        self.assertEqual(prediction, chaser.pos)
        self.assertIsNone(batch03.chaser_detected_target_phase_candidates(scene, chaser, 3))

    def test_player_collision_before_chaser_move_predicts_stay(self):
        chaser = SimpleNamespace(pos=(2, 7), memory_left=0, last_seen=None)
        scene = _GridScene(player=(2, 1), chaser=chaser, patrols=[(2, 2)])

        self.assertEqual(
            batch03.chaser_untracked_stay_phase_candidate(scene, chaser, 3),
            chaser.pos,
        )
        self.assertIsNone(
            batch03.chaser_detected_target_phase_candidates(scene, chaser, 3)
        )

    def test_new_rules_abstain_when_chaser_has_active_memory(self):
        chaser = SimpleNamespace(pos=(2, 7), memory_left=2, last_seen=(2, 1))
        scene = _GridScene(player=(2, 1), chaser=chaser)

        self.assertIsNone(
            batch03.chaser_untracked_stay_phase_candidate(scene, chaser, 3)
        )
        self.assertIsNone(
            batch03.chaser_detected_target_phase_candidates(scene, chaser, 3)
        )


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
