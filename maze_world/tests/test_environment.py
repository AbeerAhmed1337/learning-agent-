import unittest

from environment import MazeEnv
from game_config import RANDOM_SEED


class TestMazeEnv(unittest.TestCase):
    def test_default_seed_is_reproducible(self):
        env_a = MazeEnv(0)
        env_b = MazeEnv(0)
        self.assertEqual(env_a.initial_seed, RANDOM_SEED)
        self.assertEqual(env_b.initial_seed, RANDOM_SEED)
        self.assertEqual(env_a._observation(), env_b._observation())

    def test_reset_is_reproducible(self):
        env_a = MazeEnv(0)
        env_b = MazeEnv(0)
        obs_a, _ = env_a.reset(seed=123)
        obs_b, _ = env_b.reset(seed=123)
        self.assertEqual(obs_a, obs_b)

    def test_all_three_levels_load(self):
        for level_index in range(3):
            env = MazeEnv(level_index)
            self.assertIsNotNone(env.reset()[0])

    def test_invalid_action_raises(self):
        env = MazeEnv(0)
        with self.assertRaises(ValueError):
            env.step(9)

    def test_step_returns_five_values(self):
        env = MazeEnv(0)
        result = env.step(3)
        self.assertEqual(len(result), 5)

    def test_wall_does_not_move_player(self):
        env = MazeEnv(0)
        env.reset(seed=1)
        # At (1,1), up is a wall.
        start = env.player
        env.step(0)
        self.assertEqual(env.player, start)

    def test_step_after_episode_end_raises(self):
        env = MazeEnv(0, max_steps=1)
        env.step(0)
        with self.assertRaises(RuntimeError):
            env.step(0)


if __name__ == "__main__":
    unittest.main()
