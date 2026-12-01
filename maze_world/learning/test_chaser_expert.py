import random

import pytest

from environment import MazeEnv
from game_config import NUM_ACTIONS
from learning.chaser_expert import ChaserState, predict_chasers


def _actual_chasers(env, action):
    sim = env.clone()
    sim.step(action)
    return tuple(
        ChaserState(enemy["pos"], enemy["last_seen"], enemy["memory_left"])
        for enemy in sim.enemies
        if enemy["type"] == "chaser"
    )


@pytest.mark.parametrize("patrol_random_p", [0.0, 0.2])
@pytest.mark.parametrize("level", [1, 2])
def test_expert_matches_environment_for_all_actions(patrol_random_p, level):
    for seed in range(8):
        env = MazeEnv(level, seed=seed, patrol_random_p=patrol_random_p)
        rng = random.Random(seed)

        for _ in range(100):
            if env.terminated or env.truncated:
                break
            for action in range(NUM_ACTIONS):
                before = env._observation()
                assert predict_chasers(env, action) == _actual_chasers(env, action)
                assert env._observation() == before

            env.step(rng.randrange(NUM_ACTIONS))


def test_expert_returns_empty_tuple_when_level_has_no_chaser():
    env = MazeEnv(0, seed=0)
    assert predict_chasers(env, 4) == ()


def test_expert_rejects_finished_episodes():
    env = MazeEnv(1, max_steps=1, seed=0)
    env.step(4)
    with pytest.raises(RuntimeError, match="Episode is finished"):
        predict_chasers(env, 4)
