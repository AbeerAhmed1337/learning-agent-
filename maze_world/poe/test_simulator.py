import unittest

import numpy as np

from environment import MazeEnv
from game_config import env_kwargs
from learning.planner import DepthOnePlanner, score_step
from learning.results_io import RESULTS_DIR
from learning.reward_model import weights_file
from poe.objects import level_map
from poe.simulator import PoEWorldSimulator

FIT_REPORT = RESULTS_DIR.parent / "poe" / "results" / "step3_base_local_eval.json"
EXPERT_FILE = RESULTS_DIR.parent / "poe" / "experts" / "batch02.py"
MODELS_AVAILABLE = (
    FIT_REPORT.exists()
    and EXPERT_FILE.exists()
    and weights_file("reward_done_v2_game2").exists()
)


@unittest.skipUnless(MODELS_AVAILABLE, "PoE or reward model files are missing")
class TestPoEWorldSimulator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.simulator = PoEWorldSimulator(seed=7)

    def test_expands_all_actions_with_eight_local_guard_samples_without_cloning(self):
        for level in (0, 1, 2):
            with self.subTest(level=level):
                env = MazeEnv(level, seed=12000, **env_kwargs("v2"))
                planner = DepthOnePlanner(
                    self.simulator, alpha=0.05, beta=0.25, seed=0, alpha_c=0.05)

                scores, steps = planner.scores(env)

                self.assertEqual(len(steps), 5)
                self.assertTrue(np.isfinite(scores).all())
                self.assertEqual(env._clone_count, 0)
                lm = level_map(env.level_index)
                start_by_kind = {
                    "patrol": [enemy["pos"] for enemy in env.enemies
                               if enemy["type"] == "patrol"],
                    "chaser": [enemy["pos"] for enemy in env.enemies
                               if enemy["type"] == "chaser"],
                }
                for action, step in enumerate(steps):
                    self.assertEqual(step.player, lm.step_cell(env.player, action))
                    samples = step.extra["samples"]
                    self.assertEqual(len(samples), 8)
                    self.assertAlmostEqual(step.extra["player_probability"], 1.0, places=5)
                    for sample in samples:
                        self.assertEqual(len(sample.guards), len(env.enemies))
                        for kind, positions in (
                            ("patrol", sample.guards[:len(start_by_kind["patrol"])]),
                            ("chaser", sample.guards[len(start_by_kind["patrol"]):]),
                        ):
                            for start, predicted in zip(start_by_kind[kind], positions):
                                self.assertIn(predicted, {start, *lm.neighbors(start)})
                    expected_score = np.mean([
                        score_step(candidate, env.level_index, 0.05, 0.25, 0.05)
                        for candidate in samples
                    ])
                    self.assertAlmostEqual(scores[action], expected_score)


if __name__ == "__main__":
    unittest.main(verbosity=2)
