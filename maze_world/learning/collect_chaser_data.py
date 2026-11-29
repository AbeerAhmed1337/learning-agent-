"""Collect a reproducible, chaser-focused training-data supplement.

Run from maze_world:
    ..\\.venv\\Scripts\\python.exe -m learning.collect_chaser_data

The default output is a separate mixed dataset:
    results? No: transitions_chaser_mix.pkl
It combines transitions_uniform.pkl with targeted episodes for Levels 2 and 3.
Existing transition files are never overwritten.
"""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path
import random

from environment import MazeEnv, manhattan
from env_utils import is_critical, save_transitions
from game_config import ACTIONS, CHASER_MOVE_EVERY, NUM_ACTIONS, WAIT
from learning.results_io import MAZE_ROOT
from version_args import add_version_args, resolve_env_kwargs


TARGET_LEVELS = (1, 2)
MODES = ("approach", "flee", "wait", "orbit", "phase_mix")


def chaser_state(obs):
    player = obs[0]
    for enemy in obs[2]:
        if enemy[0] == "chaser":
            pos, last_seen, memory_left = enemy[1], enemy[4], enemy[5]
            distance = manhattan(player, pos)
            return {
                "pos": pos,
                "distance": distance,
                "last_seen": last_seen,
                "memory_left": memory_left,
            }
    return None


def valid_actions(env):
    layout = env.level["layout"]
    actions = []
    for action in range(NUM_ACTIONS):
        if action == WAIT:
            actions.append(action)
            continue
        dr, dc = ACTIONS[action]
        row, col = env.player
        candidate = (row + dr, col + dc)
        if 0 <= candidate[0] < len(layout) and 0 <= candidate[1] < len(layout[0]):
            if layout[candidate[0]][candidate[1]] != "#":
                actions.append(action)
    return actions


def shortest_distance(layout, start, goal):
    if start == goal:
        return 0
    queue = deque([(start, 0)])
    seen = {start}
    while queue:
        pos, distance = queue.popleft()
        for dr, dc in ACTIONS.values():
            if dr == dc == 0:
                continue
            nxt = (pos[0] + dr, pos[1] + dc)
            if not (0 <= nxt[0] < len(layout) and 0 <= nxt[1] < len(layout[0])):
                continue
            if layout[nxt[0]][nxt[1]] == "#" or nxt in seen:
                continue
            if nxt == goal:
                return distance + 1
            seen.add(nxt)
            queue.append((nxt, distance + 1))
    return 10_000


def choose_action(env, rng, mode):
    state = chaser_state(env._observation())
    actions = valid_actions(env)
    if state is None:
        return int(rng.choice(actions))

    if mode == "wait":
        return WAIT

    if mode == "phase_mix":
        phase = env.steps % 24
        if phase < 8:
            mode = "approach"
        elif phase < 16:
            mode = "wait"
        else:
            mode = "flee"

    target = state["last_seen"] or state["pos"]
    scores = []
    layout = env.level["layout"]
    for action in actions:
        if action == WAIT:
            next_pos = env.player
        else:
            dr, dc = ACTIONS[action]
            next_pos = (env.player[0] + dr, env.player[1] + dc)
        distance = shortest_distance(layout, next_pos, target)
        scores.append((distance, action))

    if mode == "approach":
        best = min(score for score, _ in scores)
        choices = [action for score, action in scores if score == best]
    elif mode == "flee":
        best = max(score for score, _ in scores)
        choices = [action for score, action in scores if score == best]
    elif mode == "orbit":
        row_delta = state["pos"][0] - env.player[0]
        col_delta = state["pos"][1] - env.player[1]
        desired = []
        if abs(row_delta) >= abs(col_delta):
            desired = [3 if col_delta >= 0 else 2, 2 if col_delta >= 0 else 3]
        else:
            desired = [1 if row_delta >= 0 else 0, 0 if row_delta >= 0 else 1]
        choices = [action for action in desired if action in actions]
        if not choices:
            choices = actions
    else:
        choices = actions
    return int(rng.choice(choices))


def situation(obs, next_obs, events, env):
    before = chaser_state(obs)
    after = chaser_state(next_obs)
    if before is None or after is None:
        return "no_chaser"
    if "player_caught" in events:
        return "chaser_caught"
    if "chaser_detected" in events:
        return "chaser_detected"
    if after["memory_left"] > 0:
        if after["distance"] <= 2:
            return "tracking_critical"
        if env.steps % CHASER_MOVE_EVERY == 0:
            return "tracking_move_tick"
        return "tracking"
    if before["memory_left"] > 0 and after["memory_left"] == 0:
        return "target_forgotten"
    if after["distance"] <= 2:
        return "chaser_proximity"
    if env.steps % CHASER_MOVE_EVERY == 0:
        return "chaser_move_tick"
    return "chaser_routine"


def collect_targeted(levels, episodes_per_level, base_seed, env_kwargs=None):
    records = []
    episode_id = 0
    rng = random.Random(base_seed)
    for level_index in levels:
        env = MazeEnv(level_index, seed=base_seed, **(env_kwargs or {}))
        for episode_in_level in range(episodes_per_level):
            seed = base_seed + episode_id
            obs, _ = env.reset(seed=seed)
            mode = MODES[episode_in_level % len(MODES)]
            done = False
            t = 0
            while not done:
                action = choose_action(env, rng, mode)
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
                    "targeted": True,
                    "target_mode": mode,
                    "chaser_situation": situation(obs, next_obs, info["events"], env),
                    "chaser_distance_before": chaser_state(obs)["distance"] if chaser_state(obs) else None,
                    "chaser_distance_after": chaser_state(next_obs)["distance"] if chaser_state(next_obs) else None,
                })
                obs = next_obs
                done = terminated or truncated
                t += 1
            episode_id += 1
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes-per-level", type=int, default=300)
    parser.add_argument("--base-seed", type=int, default=20000)
    parser.add_argument("--base-data", default="transitions_uniform.pkl")
    parser.add_argument("--out", default="transitions_chaser_mix.pkl")
    add_version_args(parser, default="v1")
    args = parser.parse_args()
    kwargs, version = resolve_env_kwargs(args)

    base_path = Path(args.base_data)
    if not base_path.is_absolute():
        base_path = MAZE_ROOT / base_path
    out_path = MAZE_ROOT / args.out
    meta_path = out_path.with_suffix(".meta.json")
    if out_path.exists() or meta_path.exists():
        raise SystemExit(f"{out_path.name} or {meta_path.name} already exists; choose a new --out name")
    if not base_path.exists():
        raise SystemExit(f"base data not found: {base_path}")

    import pickle
    with base_path.open("rb") as handle:
        base_records = pickle.load(handle)
    if version["version"] != "v1" or kwargs:
        print("WARNING: --base-data was collected on the game version it was made with "
              "(transitions_uniform.pkl is v1); the targeted episodes use the version below, "
              f"so the mixed file combines two versions: {version}")
    targeted = collect_targeted(TARGET_LEVELS, args.episodes_per_level, args.base_seed,
                                env_kwargs=kwargs)
    mixed = base_records + targeted
    save_transitions(mixed, out_path)
    # The pickle has no place for metadata, so the game version of the targeted episodes
    # goes into a small JSON next to it.
    import json
    meta_path.write_text(json.dumps({
        "targeted_game_version": version, "base_data": str(base_path.name),
        "episodes_per_level": args.episodes_per_level, "base_seed": args.base_seed,
        "targeted_levels": list(TARGET_LEVELS)}, indent=2))

    from collections import Counter
    situations = Counter(r["chaser_situation"] for r in targeted)
    print(f"Base transitions: {len(base_records)}")
    print(f"Targeted transitions: {len(targeted)}")
    print(f"Mixed transitions: {len(mixed)}")
    print("Targeted situations:", dict(sorted(situations.items())))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
