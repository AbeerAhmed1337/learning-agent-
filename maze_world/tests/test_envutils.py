from pathlib import Path
import sys
import unittest

import numpy as np

# Add the project module directory so this file also runs directly from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env_utils import (
    CH_COIN, CH_PATROL, CH_PATROL_DIR, CH_PATROL_TARGET, CH_PLAYER, CH_WALL,
    NUM_CHANNELS, collect_transitions, encode_observation, encode_state,
    is_critical,
)
from environment import MazeEnv
from game_config import LEVELS, TICK_PERIOD


class TestClone(unittest.TestCase):
    def test_clone_follows_original_exactly(self):
        for level in range(3):
            env = MazeEnv(level, seed=5)
            for _ in range(7):                      # move away from the start state first
                env.step(4)
            twin = env.clone()
            rng = np.random.default_rng(0)
            for _ in range(150):
                a = int(rng.integers(5))
                r1 = env.step(a)
                r2 = twin.step(a)
                self.assertEqual(r1[:4], r2[:4])
                if r1[2] or r1[3]:
                    break

    def test_clone_is_independent(self):
        env = MazeEnv(1, seed=3)
        twin = env.clone()
        for _ in range(20):
            if twin.terminated or twin.truncated:
                break
            twin.step(3)
        self.assertEqual(env.steps, 0)
        self.assertEqual(env.player, (1, 1))
        self.assertEqual(len(env.coins_remaining), len(LEVELS[1]["coins"]))


class TestEncoder(unittest.TestCase):
    def test_shapes_and_aux(self):
        for level in range(3):
            grid, aux = encode_state(MazeEnv(level))
            self.assertEqual(grid.shape, (NUM_CHANNELS, 10, 10))
            self.assertEqual(aux.shape, (TICK_PERIOD,))
            self.assertEqual(aux.sum(), 1.0)

    def test_channel_contents(self):
        env = MazeEnv(2, seed=11)
        grid, _ = encode_state(env)
        walls = sum(row.count("#") for row in env.level["layout"])
        self.assertEqual(grid[CH_WALL].sum(), walls)
        self.assertEqual(grid[CH_COIN].sum(), len(env.coins_remaining))
        self.assertEqual(grid[CH_PLAYER][env.player], 1.0)
        self.assertEqual(grid[CH_PLAYER].sum(), 1.0)
        patrols = [e for e in env.enemies if e["type"] == "patrol"]
        self.assertEqual(grid[CH_PATROL].sum(), len(patrols))
        self.assertEqual(grid[CH_PATROL_TARGET].sum(), len(patrols))
        for e in patrols:
            self.assertEqual(grid[CH_PATROL_DIR][e["pos"]], float(e["direction"]))
            n = len(e["path"])
            target = e["path"][(e["path_index"] + e["direction"]) % n]
            self.assertEqual(grid[CH_PATROL_TARGET][target], 1.0)

    def test_encoding_distinguishes_states_that_behave_differently(self):
        # Same positions, opposite patrol direction -> different future -> different encoding.
        env_a = MazeEnv(0, seed=1)
        env_b = env_a.clone()
        env_b.enemies[0]["direction"] *= -1
        ga, _ = encode_state(env_a)
        gb, _ = encode_state(env_b)
        self.assertFalse(np.array_equal(ga, gb))

    def test_encode_from_observation_matches_encode_from_env(self):
        env = MazeEnv(1, seed=9)
        for _ in range(12):
            env.step(3)
        g1, a1 = encode_state(env)
        g2, a2 = encode_observation(env._observation(), env.level_index)
        self.assertTrue(np.array_equal(g1, g2))
        self.assertTrue(np.array_equal(a1, a2))


class TestCritical(unittest.TestCase):
    def test_guard_within_two_cells_is_critical(self):
        env = MazeEnv(0, seed=1)
        env.enemies[0]["pos"] = (1, 3)           # player at (1,1): distance 2
        self.assertTrue(is_critical(env, []))

    def test_far_guard_is_not_critical(self):
        env = MazeEnv(0, seed=1)
        env.enemies[0]["pos"] = (7, 7)
        self.assertFalse(is_critical(env, []))

    def test_detection_event_is_critical(self):
        env = MazeEnv(0, seed=1)
        env.enemies[0]["pos"] = (7, 7)
        self.assertTrue(is_critical(env, ["chaser_detected"]))

    def test_walking_into_a_guard_is_caught_and_critical(self):
        env = MazeEnv(0, seed=1)
        env.enemies[0]["pos"] = (1, 2)
        _, _, terminated, _, info = env.step(3)  # RIGHT
        self.assertTrue(terminated)
        self.assertEqual(info["outcome"], "caught")
        self.assertTrue(is_critical(env, info["events"]))


class TestCollection(unittest.TestCase):
    def test_collection_is_reproducible(self):
        a = collect_transitions([0, 1], 3, base_seed=7)
        b = collect_transitions([0, 1], 3, base_seed=7)
        self.assertEqual(len(a), len(b))
        self.assertEqual([r["obs"] for r in a], [r["obs"] for r in b])
        self.assertEqual([r["reward"] for r in a], [r["reward"] for r in b])

    def test_transitions_chain_within_an_episode(self):
        records = collect_transitions([1], 4, base_seed=2)
        for prev, cur in zip(records, records[1:]):
            if prev["episode"] == cur["episode"]:
                self.assertEqual(prev["next_obs"], cur["obs"])

    def test_every_episode_ends(self):
        records = collect_transitions([0, 1, 2], 3, base_seed=0)
        by_ep = {}
        for r in records:
            by_ep[r["episode"]] = r
        for last in by_ep.values():
            self.assertTrue(last["terminated"] or last["truncated"])


if __name__ == "__main__":
    unittest.main()