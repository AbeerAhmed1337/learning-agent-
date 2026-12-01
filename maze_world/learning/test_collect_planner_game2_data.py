import unittest
from unittest.mock import patch

from environment import MazeEnv
from game_config import env_kwargs
from learning.collect_planner_game2_data import collect_episode


GAME = env_kwargs("v2")


class TestPlannerVisitedDataCollection(unittest.TestCase):
    def test_branches_all_actions_near_the_chaser_and_keeps_real_transition(self):
        env = MazeEnv(1, max_steps=1, seed=7, **GAME)
        records, stats = collect_episode(
            env, lambda _: 4, level=1, episode=1, seed=7, near_distance=100,
            branch_records=True)

        branch_records = [record for record in records if record["scenario"] == "branch"]
        actual_records = [record for record in records if record["scenario"] != "branch"]
        self.assertEqual(len(branch_records), 5)
        self.assertEqual({record["action"] for record in branch_records}, set(range(5)))
        self.assertEqual(len(actual_records), 1)
        self.assertEqual(actual_records[0]["source"], "planner_baseline")
        self.assertEqual(stats["branched_states"], 1)
        self.assertTrue(all(record["episode_outcome"] == actual_records[0]["outcome"]
                            for record in records))

    def test_does_not_branch_when_chaser_is_outside_the_threshold(self):
        env = MazeEnv(1, max_steps=1, seed=9, **GAME)
        with patch("learning.collect_planner_game2_data.chaser_state",
                   return_value={"distance": 4}):
            records, stats = collect_episode(
                env, lambda _: 4, level=1, episode=1, seed=9, near_distance=3,
                branch_records=True)

        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["source"], "planner_baseline")
        self.assertEqual(stats["branched_states"], 0)


if __name__ == "__main__":
    unittest.main()
