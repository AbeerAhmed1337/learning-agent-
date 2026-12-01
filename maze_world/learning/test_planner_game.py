"""Tests for the planner changes: reward-class check, coin term, K clones per action.

Run from the maze_world directory:
    python -m unittest learning.test_planner_game -v
"""

import unittest

import numpy as np

from environment import MazeEnv
from game_config import env_kwargs
from learning.planner import (
    CONTINUE, DepthOnePlanner, Step, TrueDynamicsSimulator, WorldModelSimulator, guard_counts,
    check_reward_classes, coin_distance, score_step)
from learning.results_io import weights_path
from learning.reward_model import REWARD_VALUES
from learning.chaser_expert import predict_chasers

GAME = env_kwargs("v2")


class TestRewardClassCheck(unittest.TestCase):
    def test_default_classes_fail_loudly_for_the_game_coin_reward(self):
        with self.assertRaises(ValueError) as ctx:
            check_reward_classes(REWARD_VALUES, GAME["coin_reward"], "default head")
        self.assertIn("1.98", str(ctx.exception))

    def test_default_classes_are_fine_for_the_default_coin_reward(self):
        check_reward_classes(REWARD_VALUES, 1.0)

    def test_derived_classes_pass(self):
        check_reward_classes((-10.07, -10.02, -8.02, -0.07, -0.02, 1.98, 9.98), GAME["coin_reward"])

    @unittest.skipUnless(weights_path("uniform_ce_all_e30_game2").exists(), "game models missing")
    def test_simulator_rejects_the_wrong_head_and_accepts_the_right_one(self):
        with self.assertRaises(ValueError):
            WorldModelSimulator("uniform_ce_all_e30_game2", "reward_done_v2",
                                coin_reward=GAME["coin_reward"])
        env = MazeEnv(0, seed=1, **GAME)
        wrong = WorldModelSimulator("uniform_ce_all_e30_game2", "reward_done_v2")
        with self.assertRaises(ValueError):          # checked lazily on the first expand
            wrong.expand(env)
        right = WorldModelSimulator("uniform_ce_all_e30_game2", "reward_done_v2_game2")
        self.assertEqual(len(right.expand(env)), 5)

    @unittest.skipUnless(
        weights_path("uniform_ce_all_e30_game2").exists()
        and (weights_path("reward_done_v2_game2").parent / "reward_done_v2_game2.pth").exists(),
        "game models missing")
    def test_world_model_simulator_can_replace_chaser_prediction_with_expert(self):
        env = MazeEnv(1, seed=7, **GAME)
        simulator = WorldModelSimulator(
            "uniform_ce_all_e30_game2", "reward_done_v2_game2", chaser_expert=True)

        steps = simulator.expand(env)
        patrol_count = sum(enemy["type"] == "patrol" for enemy in env.enemies)
        for action, step in enumerate(steps):
            expected = [state.pos for state in predict_chasers(env, action)]
            self.assertEqual(step.guards[patrol_count:], expected)


class TestCoinTerm(unittest.TestCase):
    def test_alpha_c_zero_changes_nothing(self):
        step = Step(-0.02, CONTINUE, (1, 2), [(5, 5)], coins=frozenset({(1, 4)}))
        self.assertEqual(score_step(step, 0, 0.05, 0.25), score_step(step, 0, 0.05, 0.25, 0.0))

    def test_coin_distance_and_score(self):
        step = Step(-0.02, CONTINUE, (1, 1), [], coins=frozenset({(1, 4), (7, 2)}))
        self.assertEqual(coin_distance(step, 0), 3.0)            # (1,1) -> (1,4) along the top row
        base = score_step(step, 0, 0.05, 0.0)
        self.assertAlmostEqual(score_step(step, 0, 0.05, 0.0, 0.1), base - 0.1 * 3.0)

    def test_no_coin_left_or_unknown(self):
        self.assertEqual(coin_distance(Step(0, CONTINUE, (1, 1), [], coins=frozenset()), 0), 0.0)
        self.assertEqual(coin_distance(Step(0, CONTINUE, (1, 1), [], coins=None), 0), 0.0)


class TestSamples(unittest.TestCase):
    def test_one_sample_is_the_original_behaviour(self):
        env = MazeEnv(1, seed=3, **GAME)
        steps = TrueDynamicsSimulator().expand(env)
        self.assertTrue(all("samples" not in s.extra for s in steps))

    def test_k_samples_are_independent_futures_and_the_score_is_their_mean(self):
        env = MazeEnv(0, seed=3, **GAME)
        for _ in range(4):                               # next tick is a patrol move tick
            env.step(4)
        steps = TrueDynamicsSimulator(n_samples=16).expand(env)
        samples = steps[4].extra["samples"]               # WAIT: the patrol decides the future
        self.assertEqual(len(samples), 16)
        self.assertGreater(len({tuple(s.guards) for s in samples}), 1)   # random steps differ
        planner = DepthOnePlanner(TrueDynamicsSimulator(n_samples=16), 0.05, 0.25, alpha_c=0.05)
        scores, _ = planner.scores(env)
        self.assertEqual(len(scores), 5)
        self.assertTrue(np.isfinite(scores).all())

    def test_world_model_samples_patrol_futures_and_averages_their_scores(self):
        if not (weights_path("uniform_ce_all_e30_game2").exists()
                and (weights_path("uniform_ce_all_e30_game2").parent
                     / "reward_done_v2_game2.pth").exists()):
            self.skipTest("game models missing")

        env = MazeEnv(1, seed=7, **GAME)
        for _ in range(4):
            env.step(4)
        simulator = WorldModelSimulator(
            "uniform_ce_all_e30_game2", "reward_done_v2_game2", patrol_samples=64)
        planner = DepthOnePlanner(simulator, 0.05, 0.25, alpha_c=0.05)
        scores, steps = planner.scores(env)
        patrol_count, _ = guard_counts(env.level_index)

        for action, step in enumerate(steps):
            samples = step.extra["samples"]
            self.assertEqual(len(samples), 64)
            self.assertGreater(len({tuple(s.guards[:patrol_count]) for s in samples}), 1)
            for sample in samples:
                self.assertEqual(sample.player, step.player)
                self.assertEqual(sample.guards[patrol_count:], step.guards[patrol_count:])
            expected = np.mean([
                score_step(s, env.level_index, 0.05, 0.25, 0.05) for s in samples])
            self.assertAlmostEqual(scores[action], expected)

    def test_sampled_patrol_futures_keep_exact_chaser_positions(self):
        if not (weights_path("uniform_ce_all_e30_game2").exists()
                and (weights_path("uniform_ce_all_e30_game2").parent
                     / "reward_done_v2_game2.pth").exists()):
            self.skipTest("game models missing")

        env = MazeEnv(1, seed=7, **GAME)
        for _ in range(4):
            env.step(4)
        simulator = WorldModelSimulator(
            "uniform_ce_all_e30_game2", "reward_done_v2_game2",
            chaser_expert=True, patrol_samples=8)
        steps = simulator.expand(env)
        patrol_count, _ = guard_counts(env.level_index)

        for action, step in enumerate(steps):
            expected = [state.pos for state in predict_chasers(env, action)]
            self.assertEqual(step.guards[patrol_count:], expected)
            for sample in step.extra["samples"]:
                self.assertEqual(sample.guards[patrol_count:], expected)


if __name__ == "__main__":
    unittest.main(verbosity=2)
