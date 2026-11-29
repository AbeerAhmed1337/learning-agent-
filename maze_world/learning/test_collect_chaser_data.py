import unittest

from environment import MazeEnv
from learning.collect_chaser_data import (
    choose_action,
    collect_targeted,
    valid_actions,
)
import random


class TestCollectChaserData(unittest.TestCase):
    def test_levels_two_and_three_have_a_chaser(self):
        records = collect_targeted((1, 2), 2, 20000)
        self.assertTrue(records)
        self.assertTrue(all("chaser" in r["chaser_situation"] or
                            r["chaser_situation"] in ("tracking", "tracking_move_tick",
                                                      "tracking_critical")
                            for r in records))

    def test_wait_mode_returns_wait(self):
        env = MazeEnv(1, seed=20000)
        rng = random.Random(1)
        self.assertEqual(choose_action(env, rng, "wait"), 4)

    def test_valid_actions_never_enter_a_wall(self):
        for level in (1, 2):
            env = MazeEnv(level, seed=20000)
            layout = env.level["layout"]
            for action in valid_actions(env):
                if action == 4:
                    continue
                dr, dc = ((-1, 0), (1, 0), (0, -1), (0, 1))[action]
                row, col = env.player
                candidate = (row + dr, col + dc)
                self.assertNotEqual(layout[candidate[0]][candidate[1]], "#")


if __name__ == "__main__":
    unittest.main()
