"""Tests for Maze World mechanics and reproducibility.

Run with either:
    python test_environment.py
    pytest test_environment.py
"""

import random

from environment import MazeEnv, manhattan
from game_config import (
    CHASER_MOVE_EVERY,
    LEVELS,
    NUM_ACTIONS,
    PATROL_MOVE_EVERY,
    RIGHT,
    WAIT,
)


def rollout(level, seed, action_seed, max_ticks=200):
    """Play a random action sequence and return the full transition log."""
    env = MazeEnv(level, seed=seed)
    obs, _ = env.reset(seed=seed)
    picker = random.Random(action_seed)
    log = [obs]
    for _ in range(max_ticks):
        obs, reward, terminated, truncated, info = env.step(
            picker.randrange(NUM_ACTIONS)
        )
        log.append((obs, reward, terminated, truncated, info["outcome"]))
        if terminated or truncated:
            break
    return log


# ----------------------------------------------------------------------
# Reset and reproducibility
# ----------------------------------------------------------------------

def test_same_seed_gives_same_initial_state():
    for level in range(len(LEVELS)):
        for seed in range(20):
            a, _ = MazeEnv(level, seed=seed).reset(seed=seed)
            b, _ = MazeEnv(level, seed=seed).reset(seed=seed)
            assert a == b


def test_same_seed_same_actions_same_trajectory():
    for level in range(len(LEVELS)):
        for seed in (0, 1, 7, 42):
            assert rollout(level, seed, action_seed=123) == rollout(
                level, seed, action_seed=123
            )


def test_reset_after_play_matches_fresh_env():
    for level in range(len(LEVELS)):
        env = MazeEnv(level, seed=7)
        fresh, _ = MazeEnv(level, seed=7).reset(seed=7)
        for action in (RIGHT, RIGHT, WAIT, WAIT, WAIT):
            if env.terminated or env.truncated:
                break
            env.step(action)
        obs, info = env.reset(seed=7)
        assert obs == fresh
        assert info["steps"] == 0
        assert info["coins_collected"] == 0
        assert info["outcome"] == "playing"


def test_different_seeds_change_patrol_setup():
    starts = {
        MazeEnv(0, seed=s).reset(seed=s)[0][2] for s in range(30)
    }
    assert len(starts) > 1


def test_seed_is_recorded_when_not_supplied():
    env = MazeEnv(0)
    assert isinstance(env.initial_seed, int)
    replay, _ = MazeEnv(0, seed=env.initial_seed).reset(seed=env.initial_seed)
    assert replay == env.reset(seed=env.initial_seed)[0]


def test_patrols_never_spawn_on_player_or_other_enemy():
    for level in range(len(LEVELS)):
        for seed in range(50):
            env = MazeEnv(level, seed=seed)
            positions = [e["pos"] for e in env.enemies]
            assert env.player not in positions
            assert len(set(positions)) == len(positions)


# ----------------------------------------------------------------------
# Fixed clock, patrol and WAIT
# ----------------------------------------------------------------------

def test_wait_keeps_player_in_place_without_wall_penalty():
    env = MazeEnv(0, seed=3)
    start = env.player
    _, reward, _, _, info = env.step(WAIT)
    assert env.player == start
    assert reward == -0.02          # only the per-tick cost
    assert "wait" in info["events"]


def test_patrol_moves_on_fixed_clock_even_if_player_waits():
    env = MazeEnv(0, seed=3)
    patrol = env.enemies[0]
    previous = patrol["pos"]
    moved_ticks = []
    for _ in range(PATROL_MOVE_EVERY * 8):
        _, _, terminated, truncated, info = env.step(WAIT)
        if terminated or truncated:
            break
        if patrol["pos"] != previous:
            moved_ticks.append(info["steps"])
        previous = patrol["pos"]
    assert moved_ticks, "patrol never moved while the player waited"
    assert all(t % PATROL_MOVE_EVERY == 0 for t in moved_ticks)


def test_patrol_follows_its_route_in_a_loop():
    env = MazeEnv(0, seed=3)
    patrol = env.enemies[0]
    route = set(patrol["path"])
    visited = set()
    for _ in range(PATROL_MOVE_EVERY * 40):
        _, _, terminated, truncated, _ = env.step(WAIT)
        if terminated or truncated:
            break
        visited.add(patrol["pos"])
    assert route <= visited


def test_chaser_detects_and_pursues_player():
    env = MazeEnv(1, seed=5)
    chaser = next(e for e in env.enemies if e["type"] == "chaser")
    spawn = chaser["pos"]
    env.player = (7, 2)             # within detection range of (7, 7)
    _, _, _, _, info = env.step(WAIT)
    assert chaser["last_seen"] == (7, 2)
    assert "chaser_detected" in info["events"]
    for _ in range(CHASER_MOVE_EVERY * 2):
        if env.terminated:
            break
        env.step(WAIT)
    assert chaser["pos"] != spawn


def test_chaser_forgets_player_after_memory_expires():
    env = MazeEnv(1, seed=5)
    chaser = next(e for e in env.enemies if e["type"] == "chaser")
    env.player = (7, 2)
    env.step(WAIT)
    assert chaser["last_seen"] is not None
    env.player = (1, 1)             # far outside detection range
    for _ in range(40):
        if env.terminated or env.truncated:
            break
        env.step(WAIT)
    assert chaser["last_seen"] is None
    assert chaser["memory_left"] == 0


# ----------------------------------------------------------------------
# Rewards, success and failure conditions
# ----------------------------------------------------------------------

def test_walking_into_wall_is_penalised():
    env = MazeEnv(0, seed=1)
    _, reward, _, _, info = env.step(0)     # up from (1, 1) is a wall
    assert env.player == (1, 1)
    assert reward == -0.02 + -0.05
    assert "wall_bump" in info["events"]


def test_walking_into_an_enemy_is_caught():
    env = MazeEnv(0, seed=1)
    env.player = (5, 3)
    env.enemies[0]["pos"] = (5, 4)
    _, reward, terminated, _, info = env.step(RIGHT)
    assert terminated and info["outcome"] == "caught"
    assert reward < -9


def test_reaching_exit_gives_success():
    env = MazeEnv(0, seed=1)
    env.player = (8, 7)
    _, reward, terminated, _, info = env.step(RIGHT)
    assert terminated and info["outcome"] == "success"
    assert reward > 9


def test_timeout_truncates_episode():
    env = MazeEnv(0, max_steps=10, seed=1)
    env.enemies = []                # make sure nothing catches the player
    for _ in range(10):
        _, _, terminated, truncated, info = env.step(WAIT)
    assert truncated and not terminated
    assert info["outcome"] == "timeout"


def test_step_after_episode_end_raises():
    env = MazeEnv(0, max_steps=1, seed=1)
    env.enemies = []
    env.step(WAIT)
    try:
        env.step(WAIT)
    except RuntimeError:
        return
    raise AssertionError("expected RuntimeError")


def test_invalid_action_raises():
    env = MazeEnv(0, seed=1)
    for bad in (-1, 5, 99):
        try:
            env.step(bad)
        except ValueError:
            continue
        raise AssertionError(f"action {bad} should be rejected")


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as exc:    # noqa: BLE001
            failed += 1
            print(f"FAIL  {name}: {exc!r}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    raise SystemExit(1 if failed else 0)