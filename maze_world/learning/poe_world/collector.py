"""Reproducible V2 trajectory collection for PoE-World experiments.

Run from ``maze_world`` with ``python -m learning.poe_world.collector``.
The collector never edits environment rules and refuses to overwrite datasets.
"""

import argparse
from collections import Counter, deque
import json
import os
from pathlib import Path
import pickle
import tempfile

import numpy as np

from environment import MazeEnv
from game_config import (
    ACTIONS,
    DEFAULT_MAX_STEPS,
    LEVELS,
    NUM_ACTIONS,
    TICK_PERIOD,
    UP,
    DOWN,
    LEFT,
    RIGHT,
    WAIT,
    PATROL_MOVE_EVERY,
    env_kwargs,
)

ENV_VERSION = "v2"
DEFAULT_BASE_SEED = 80_000
Q_EXPLORATION_EPSILON = 0.2
POLICIES = ("random", "q_greedy", "q_epsilon", "coin_exit", "wall_bump", "guard_seek", "wait")
DEFAULT_POLICIES = POLICIES
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "data" / "poe_v2_trajectories.pkl"
MOVEMENT_ACTIONS = (UP, DOWN, LEFT, RIGHT)


def load_q_agents(levels, directory=None):
    """Load the existing V2 Q agents for the requested levels."""
    from learning.q_learning import QAgent

    agent_dir = Path(directory) if directory is not None else PROJECT_ROOT / "results_v2"
    agents = {}
    for level_index in levels:
        path = agent_dir / f"q_learning_v2_level{level_index + 1}_best_agent.pkl"
        if not path.is_file():
            raise FileNotFoundError(f"V2 Q agent not found: {path}")
        agent = QAgent.load(str(path))
        if agent.level_index != level_index:
            raise ValueError(
                f"{path} contains a level-{agent.level_index + 1} agent, "
                f"expected level {level_index + 1}"
            )
        agents[level_index] = agent
    return agents


def _bfs_action(env, goals):
    """Return a shortest-path first action to any goal using the level's walls."""
    start = tuple(env.player)
    goal_set = {tuple(goal) for goal in goals}
    if start in goal_set:
        return WAIT

    queue = deque([start])
    first_action = {}
    visited = {start}
    layout = env.level["layout"]
    while queue:
        row, col = queue.popleft()
        for action in MOVEMENT_ACTIONS:
            dr, dc = ACTIONS[action]
            nxt = (row + dr, col + dc)
            if (
                nxt in visited
                or nxt[0] < 0
                or nxt[0] >= len(layout)
                or nxt[1] < 0
                or nxt[1] >= len(layout[nxt[0]])
                or layout[nxt[0]][nxt[1]] == "#"
            ):
                continue
            visited.add(nxt)
            first_action[nxt] = action if (row, col) == start else first_action[(row, col)]
            if nxt in goal_set:
                return first_action[nxt]
            queue.append(nxt)
    return WAIT


def _select_action(policy, env, rng, q_agent=None):
    if policy == "random":
        return int(rng.integers(NUM_ACTIONS))
    if policy == "q_greedy":
        if q_agent is None:
            raise ValueError("q_greedy requires a Q agent for this level")
        return int(q_agent(env))
    if policy == "q_epsilon":
        if q_agent is None:
            raise ValueError("q_epsilon requires a Q agent for this level")
        if rng.random() < Q_EXPLORATION_EPSILON:
            return int(rng.integers(NUM_ACTIONS))
        return int(q_agent(env))
    if policy == "coin_exit":
        goals = env.coins_remaining or (tuple(env.level["exit"]),)
        return _bfs_action(env, goals)
    if policy == "wall_bump":
        if env.steps % 5 == 0:
            row, col = env.player
            layout = env.level["layout"]
            blocked = []
            for action in MOVEMENT_ACTIONS:
                dr, dc = ACTIONS[action]
                nr, nc = row + dr, col + dc
                if (
                    nr < 0 or nr >= len(layout)
                    or nc < 0 or nc >= len(layout[nr])
                    or layout[nr][nc] == "#"
                ):
                    blocked.append(action)
            if blocked:
                return blocked[0]
        goals = env.coins_remaining or (tuple(env.level["exit"]),)
        return _bfs_action(env, goals)
    if policy == "guard_seek":
        return _bfs_action(env, [enemy["pos"] for enemy in env.enemies])
    if policy == "wait":
        return WAIT
    raise ValueError(f"unknown collection policy: {policy!r}")


def _patrol_tags(env, obs, next_obs, steps_after):
    tags = set()
    for enemy_index, (before, after) in enumerate(zip(obs[2], next_obs[2])):
        if before[0] != "patrol":
            continue
        if before[1] != after[1]:
            tags.add("patrol_movement")
            if steps_after % PATROL_MOVE_EVERY == 0:
                tags.add("patrol_scheduled_movement")
                definition = env.level["enemies"][enemy_index]
                path = definition["path"]
                target_index = (before[2] + before[3]) % len(path)
                route = env._shortest_path(before[1], tuple(path[target_index]))
                expected = route[1] if len(route) > 1 else before[1]
                tags.add(
                    "patrol_on_route_step" if after[1] == expected
                    else "patrol_off_route_step"
                )
        if before[2] != after[2]:
            tags.add("patrol_waypoint_change")
    return tags


def _event_tags(env, obs, next_obs, events, steps_after):
    tags = _patrol_tags(env, obs, next_obs, steps_after)
    event_set = set(events)
    direct_tags = {
        "wall_bump": "wall_collision",
        "coin_collected": "coin_collection",
        "player_caught": "player_enemy_collision",
        "exit_reached": "exit",
        "timeout": "timeout",
        "chaser_detected": "chaser_detection",
    }
    tags.update(tag for event, tag in direct_tags.items() if event in event_set)

    for before, after in zip(obs[2], next_obs[2]):
        if before[0] != "chaser":
            continue
        if before[1] != after[1]:
            tags.add("chaser_movement")
        if before[5] > after[5]:
            tags.add("chaser_memory_countdown")
    return tuple(sorted(tags))


def collect_episode(
    level_index,
    episode_id,
    seed,
    policy,
    max_steps=DEFAULT_MAX_STEPS,
    policy_seed=None,
    q_agent=None,
):
    """Collect one labeled trajectory from the actual V2 MazeEnv."""
    if not 0 <= level_index < len(LEVELS):
        raise ValueError(f"level_index must be between 0 and {len(LEVELS) - 1}")
    if policy not in POLICIES:
        raise ValueError(f"unknown collection policy: {policy!r}")
    if max_steps <= 0:
        raise ValueError("max_steps must be positive")
    if policy in ("q_greedy", "q_epsilon") and q_agent is None:
        raise ValueError(f"{policy} requires a Q agent for this level")

    policy_seed = seed if policy_seed is None else policy_seed
    rng = np.random.default_rng(policy_seed)
    env = MazeEnv(
        level_index,
        max_steps=max_steps,
        seed=seed,
        **env_kwargs(ENV_VERSION),
    )
    obs, _ = env.reset(seed=seed)
    records = []
    done = False

    while not done:
        steps_before = env.steps
        action = _select_action(policy, env, rng, q_agent)
        next_obs, reward, terminated, truncated, info = env.step(action)
        records.append({
            "env_version": ENV_VERSION,
            "level": level_index,
            "episode": episode_id,
            "seed": seed,
            "policy_seed": policy_seed,
            "policy": policy,
            "t": steps_before,
            "steps_before": steps_before,
            "steps_after": info["steps"],
            "obs": obs,
            "action": action,
            "next_obs": next_obs,
            "reward": reward,
            "terminated": terminated,
            "truncated": truncated,
            "outcome": info["outcome"],
            "events": tuple(info["events"]),
            "event_tags": _event_tags(env, obs, next_obs, info["events"], info["steps"]),
        })
        obs = next_obs
        done = terminated or truncated

    return records


def summarize_records(records):
    """Return stable coverage and outcome counts for a collected record list."""
    outcomes = Counter(
        record["outcome"] for record in records
        if record["terminated"] or record["truncated"]
    )
    event_counts = Counter(
        event for record in records for event in record["events"]
    )
    tag_counts = Counter(
        tag for record in records for tag in record["event_tags"]
    )
    by_level = Counter(record["level"] for record in records)
    by_policy = Counter(record["policy"] for record in records)
    return {
        "transition_count": len(records),
        "episode_count": sum(outcomes.values()),
        "outcomes": dict(sorted(outcomes.items())),
        "events": dict(sorted(event_counts.items())),
        "event_tags": dict(sorted(tag_counts.items())),
        "transitions_by_level": {
            str(level): by_level[level] for level in sorted(by_level)
        },
        "transitions_by_policy": dict(sorted(by_policy.items())),
    }


def collect_dataset(
    levels=(0, 1, 2),
    episodes_per_policy=10,
    policies=DEFAULT_POLICIES,
    base_seed=DEFAULT_BASE_SEED,
    max_steps=DEFAULT_MAX_STEPS,
    q_agents=None,
):
    """Collect a reproducible mix of policies on each selected V2 level."""
    levels = tuple(levels)
    policies = tuple(policies)
    if not levels or len(set(levels)) != len(levels):
        raise ValueError("levels must be a non-empty sequence without duplicates")
    if any(not isinstance(level, int) or isinstance(level, bool) for level in levels):
        raise ValueError("level indices must be integers")
    if any(not 0 <= level < len(LEVELS) for level in levels):
        raise ValueError(f"level indices must be between 0 and {len(LEVELS) - 1}")
    if episodes_per_policy <= 0:
        raise ValueError("episodes_per_policy must be positive")
    if not policies or len(set(policies)) != len(policies):
        raise ValueError("policies must be a non-empty sequence without duplicates")
    if any(policy not in POLICIES for policy in policies):
        raise ValueError(f"policies must be selected from {POLICIES}")
    if max_steps <= 0:
        raise ValueError("max_steps must be positive")

    q_agents = q_agents or {}
    if any(policy in ("q_greedy", "q_epsilon") for policy in policies):
        missing = [level for level in levels if level not in q_agents]
        if missing:
            raise ValueError(f"Q agents are required for levels {missing}")

    records = []
    episode_id = 0
    for policy in policies:
        for level_index in levels:
            for _ in range(episodes_per_policy):
                seed = base_seed + episode_id
                policy_seed = base_seed + 1_000_000 + episode_id
                records.extend(collect_episode(
                    level_index=level_index,
                    episode_id=episode_id,
                    seed=seed,
                    policy=policy,
                    max_steps=max_steps,
                    policy_seed=policy_seed,
                    q_agent=q_agents.get(level_index),
                ))
                episode_id += 1

    metadata = {
        "schema_version": 1,
        "environment_version": ENV_VERSION,
        "environment_config": {
            **env_kwargs(ENV_VERSION),
            "max_steps": max_steps,
            "tick_period": TICK_PERIOD,
        },
        "levels": {
            str(level): {
                "index": level,
                "name": LEVELS[level]["name"],
                "layout": list(LEVELS[level]["layout"]),
            }
            for level in levels
        },
        "collection": {
            "base_seed": base_seed,
            "episodes_per_policy_per_level": episodes_per_policy,
            "policies": list(policies),
            "reset_seed_formula": "base_seed + global_episode_id",
            "policy_seed_formula": "base_seed + 1000000 + global_episode_id",
            "q_epsilon": Q_EXPLORATION_EPSILON,
        },
        "coverage": summarize_records(records),
        "patrol_random_step_note": (
            "patrol_off_route_step is direct evidence of a stochastic patrol move. "
            "A random move that coincides with the route step cannot be distinguished "
            "without changing MazeEnv to expose its internal random draw."
        ),
    }
    return records, metadata


def save_dataset(records, metadata, output):
    """Write a pickle dataset and JSON sidecar, refusing to overwrite either."""
    output = Path(output)
    metadata_path = output.with_suffix(".meta.json")
    if output.exists() or metadata_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite dataset or metadata: {output}, {metadata_path}"
        )
    output.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=".poe-write-", dir=output.parent) as temp_dir:
        temp_dir = Path(temp_dir)
        temp_data = temp_dir / output.name
        temp_metadata = temp_dir / metadata_path.name
        with temp_data.open("wb") as stream:
            pickle.dump(records, stream, protocol=pickle.HIGHEST_PROTOCOL)
        with temp_metadata.open("w", encoding="utf-8") as stream:
            json.dump(metadata, stream, indent=2, sort_keys=True)
            stream.write("\n")

        os.rename(temp_data, output)
        try:
            os.rename(temp_metadata, metadata_path)
        except OSError:
            output.unlink()
            raise
    return output, metadata_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--levels", nargs="+", type=int, default=(0, 1, 2))
    parser.add_argument("--episodes-per-policy", type=int, default=10)
    parser.add_argument("--base-seed", type=int, default=DEFAULT_BASE_SEED)
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    parser.add_argument("--policies", nargs="+", choices=POLICIES, default=DEFAULT_POLICIES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    q_agents = (
        load_q_agents(args.levels)
        if any(policy in ("q_greedy", "q_epsilon") for policy in args.policies)
        else {}
    )
    records, metadata = collect_dataset(
        levels=args.levels,
        episodes_per_policy=args.episodes_per_policy,
        policies=args.policies,
        base_seed=args.base_seed,
        max_steps=args.max_steps,
        q_agents=q_agents,
    )
    output, metadata_path = save_dataset(records, metadata, args.output)
    print(json.dumps(metadata["coverage"], indent=2, sort_keys=True))
    print(f"Saved {len(records)} transitions to {output}")
    print(f"Saved metadata to {metadata_path}")


if __name__ == "__main__":
    main()
