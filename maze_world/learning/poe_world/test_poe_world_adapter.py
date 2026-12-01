import unittest

from environment import MazeEnv
from game_config import DEFAULT_MAX_STEPS, LEVELS, env_kwargs
from .adapter import observation_to_state, state_to_observation


class ObservationAdapterTests(unittest.TestCase):
    def test_round_trip_preserves_v2_observations_on_all_levels(self):
        for level_index in range(len(LEVELS)):
            env = MazeEnv(level_index, seed=13, **env_kwargs("v2"))
            observation, info = env.reset(seed=13)

            state = observation_to_state(
                observation, level_index, steps=info["steps"], max_steps=env.max_steps)

            self.assertEqual(state_to_observation(state), observation)
            self.assertEqual(state.level_index, level_index)
            self.assertEqual(state.layout, tuple(LEVELS[level_index]["layout"]))
            self.assertEqual(state.steps_remaining, DEFAULT_MAX_STEPS)

    def test_preserves_patrol_and_chaser_bookkeeping(self):
        observation = (
            (1, 1),
            ((1, 7), (3, 4)),
            (
                ("patrol", (3, 2), 2, -1, None, 0),
                ("chaser", (7, 7), 0, 1, (2, 2), 7),
            ),
            11,
        )

        state = observation_to_state(observation, level_index=1, steps=11)

        self.assertEqual(state.enemies[0].path_index, 2)
        self.assertEqual(state.enemies[0].direction, -1)
        self.assertIsNone(state.enemies[0].last_seen)
        self.assertEqual(state.enemies[1].last_seen, (2, 2))
        self.assertEqual(state.enemies[1].memory_left, 7)
        self.assertEqual(state_to_observation(state), observation)

    def test_rejects_inconsistent_absolute_step_and_tick_phase(self):
        observation = ((1, 1), (), (), 2)

        with self.assertRaisesRegex(ValueError, "tick_phase"):
            observation_to_state(observation, level_index=0, steps=1)

    def test_rejects_invalid_level_and_time_context(self):
        observation = ((1, 1), (), (), 0)

        with self.assertRaisesRegex(ValueError, "level_index"):
            observation_to_state(observation, level_index=3, steps=0)
        with self.assertRaisesRegex(ValueError, "steps must be non-negative"):
            observation_to_state(observation, level_index=0, steps=-1)
        with self.assertRaisesRegex(ValueError, "max_steps must be positive"):
            observation_to_state(observation, level_index=0, steps=0, max_steps=0)


if __name__ == "__main__":
    unittest.main()
