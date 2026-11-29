"""Record 'golden' v1 trajectories (observations, rewards, terminated, truncated).

Records the v1 game (MazeEnv with default arguments); the golden data was recorded before
any v2 change to environment.py / game_config.py:
    python record_golden_v1.py <maze_world dir> <output .pkl>
Seeds 0-29 on each of the 3 levels, fixed seeded random action sequence per (level, seed).
"""

import os
import pickle
import random
import sys

SEEDS = list(range(30))
LEVELS = (0, 1, 2)


def trajectory(env_cls, level, seed, max_steps=300):
    """One episode with a fixed random action sequence; returns a plain dict."""
    env = env_cls(level, seed=seed)
    obs, _ = env.reset(seed=seed)
    actions_rng = random.Random(100_000 * level + seed)
    out = {"obs0": obs, "actions": [], "obs": [], "rewards": [], "terminated": [], "truncated": []}
    for _ in range(max_steps):
        action = actions_rng.randrange(5)
        obs, reward, terminated, truncated, _ = env.step(action)
        out["actions"].append(action)
        out["obs"].append(obs)
        out["rewards"].append(reward)
        out["terminated"].append(terminated)
        out["truncated"].append(truncated)
        if terminated or truncated:
            break
    return out


def record(env_cls):
    return {(level, seed): trajectory(env_cls, level, seed) for level in LEVELS for seed in SEEDS}


if __name__ == "__main__":
    root, target = sys.argv[1], sys.argv[2]
    sys.path.insert(0, root)
    from environment import MazeEnv
    data = record(MazeEnv)
    if os.path.exists(target):
        raise SystemExit(f"{target} exists; refusing to overwrite")
    with open(target, "wb") as f:
        pickle.dump(data, f)
    print("recorded", len(data), "episodes,", sum(len(v["actions"]) for v in data.values()), "steps")
