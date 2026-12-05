"""env_utils.py - utilities between the game and the AI components.

Provides:
    encode_observation / encode_state   state -> fixed-size numeric arrays
    is_critical                         the "critical transition" definition
    collect_transitions                 run a policy, log (s, a, r, s', ...) records
    save_transitions / load_transitions
    summarize                           dataset statistics (critical fraction etc.)

Requires MazeEnv.clone() (see the snippet in the chat) only for planners;
nothing in this file calls clone().
"""

import pickle

import numpy as np

from environment import MazeEnv, manhattan
from game_config import CHASER_MEMORY_TICKS, LEVELS, NUM_ACTIONS, TICK_PERIOD

# A transition is critical if, AFTER it, a guard is within this many cells
# (Manhattan) of the player, a chaser has just detected the player, or the
# player was caught.
CRITICAL_DISTANCE = 2

# ----------------------------------------------------------------------
# State encoding
# ----------------------------------------------------------------------
# The encoding is a stack of 10x10 grids plus a small vector. It contains
# EVERYTHING the dynamics depend on (including hidden variables such as a
# patrol's direction and target waypoint), so a model can predict the next
# state from it alone (Markov property).
CHANNELS = [
    "wall",            # static: 1 on wall cells
    "exit",            # static: 1 on the exit cell
    "coin",            # 1 on cells that still hold a coin
    "player",          # 1 on the player's cell
    "patrol",          # count of patrol guards on the cell
    "patrol_dir",      # +1 / -1: walking direction of the patrol on that cell
    "patrol_target",   # 1 on the waypoint each patrol is currently walking to
    "chaser",          # count of chasers on the cell
    "chaser_target",   # memory_left / CHASER_MEMORY_TICKS on the chaser's last_seen cell
]
(CH_WALL, CH_EXIT, CH_COIN, CH_PLAYER, CH_PATROL, CH_PATROL_DIR,
 CH_PATROL_TARGET, CH_CHASER, CH_CHASER_TARGET) = range(len(CHANNELS))
NUM_CHANNELS = len(CHANNELS)


def encode_observation(obs, level_index):
    """Encode an env observation tuple into (grid, aux).

    grid: float32 array (NUM_CHANNELS, rows, cols)
    aux:  float32 one-hot of tick_phase, length TICK_PERIOD

    Works from the observation tuple + level index only (no env needed), so
    logged observations can be encoded later at training time.
    """
    level = LEVELS[level_index]
    layout = level["layout"]
    rows, cols = len(layout), len(layout[0])
    player, coins, enemy_states, phase = obs

    grid = np.zeros((NUM_CHANNELS, rows, cols), dtype=np.float32)

    for r, line in enumerate(layout):
        for c, ch in enumerate(line):
            if ch == "#":
                grid[CH_WALL, r, c] = 1.0

    er, ec = level["exit"]
    grid[CH_EXIT, er, ec] = 1.0

    for r, c in coins:
        grid[CH_COIN, r, c] = 1.0

    grid[CH_PLAYER, player[0], player[1]] = 1.0

    # Enemy states are in the same order as level["enemies"].
    for definition, state in zip(level["enemies"], enemy_states):
        etype, pos, path_index, direction, last_seen, memory_left = state
        r, c = pos
        if etype == "patrol":
            grid[CH_PATROL, r, c] += 1.0
            grid[CH_PATROL_DIR, r, c] += float(direction)
            path = definition["path"]
            tr, tc = path[(path_index + direction) % len(path)]
            grid[CH_PATROL_TARGET, tr, tc] = 1.0
        else:
            grid[CH_CHASER, r, c] += 1.0
            if last_seen is not None:
                grid[CH_CHASER_TARGET, last_seen[0], last_seen[1]] = (
                    memory_left / CHASER_MEMORY_TICKS
                )

    aux = np.zeros(TICK_PERIOD, dtype=np.float32)
    aux[phase] = 1.0
    return grid, aux


def encode_state(env):
    """Encode the current state of a MazeEnv."""
    return encode_observation(env._observation(), env.level_index)


def flatten_state(grid, aux):
    """Single 1-D vector, for MLPs."""
    return np.concatenate([grid.ravel(), aux])


# ----------------------------------------------------------------------
# Critical transitions
# ----------------------------------------------------------------------

def is_critical(env, events):
    """Is the transition that just happened critical?

    Call right after env.step(), passing the env and info["events"].
    """
    if "chaser_detected" in events or "player_caught" in events:
        return True
    return any(
        manhattan(e["pos"], env.player) <= CRITICAL_DISTANCE for e in env.enemies
    )


# ----------------------------------------------------------------------
# Transition collection
# ----------------------------------------------------------------------

def random_policy(rng):
    """Uniformly random actions. rng is a numpy Generator."""
    def policy(env):
        return int(rng.integers(NUM_ACTIONS))
    return policy


def collect_transitions(levels, episodes_per_level, policy=None, base_seed=0,
                        max_steps=None, env_kwargs=None):
    """Run `policy(env) -> action` and log every transition.

    env_kwargs: optional extra MazeEnv keyword arguments (e.g. the v2 game).

    Episode k uses env seed base_seed + k, so the whole dataset is
    reproducible. Observations are stored as raw tuples (small); encode them
    later with encode_observation().
    """
    if policy is None:
        policy = random_policy(np.random.default_rng(base_seed))

    records = []
    episode_id = 0
    for level_index in levels:
        kwargs = dict(env_kwargs or {})
        if max_steps is not None:
            kwargs["max_steps"] = max_steps
        env = MazeEnv(level_index, seed=base_seed, **kwargs)
        for _ in range(episodes_per_level):
            seed = base_seed + episode_id
            obs, _ = env.reset(seed=seed)
            t = 0
            done = False
            while not done:
                action = policy(env)
                next_obs, reward, terminated, truncated, info = env.step(action)
                records.append({
                    "level": level_index,
                    "episode": episode_id,
                    "t": t,
                    "seed": seed,
                    "obs": obs,
                    "action": action,
                    "reward": reward,
                    "next_obs": next_obs,
                    "terminated": terminated,
                    "truncated": truncated,
                    "critical": is_critical(env, info["events"]),
                    "outcome": info["outcome"],
                    "events": info["events"],
                })
                obs = next_obs
                done = terminated or truncated
                t += 1
            episode_id += 1
    return records


def save_transitions(records, path):
    with open(path, "wb") as f:
        pickle.dump(records, f)


def load_transitions(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def summarize(records):
    """Dataset statistics: size, critical fraction, episode outcomes."""
    out = {"transitions": len(records),
           "critical_fraction": sum(r["critical"] for r in records) / max(1, len(records)),
           "by_level": {}}
    for level in sorted({r["level"] for r in records}):
        rows = [r for r in records if r["level"] == level]
        finals = [r for r in rows if r["terminated"] or r["truncated"]]
        outcomes = {}
        for r in finals:
            outcomes[r["outcome"]] = outcomes.get(r["outcome"], 0) + 1
        out["by_level"][level] = {
            "transitions": len(rows),
            "critical_fraction": sum(r["critical"] for r in rows) / len(rows),
            "episodes": len(finals),
            "outcomes": outcomes,
        }
    return out