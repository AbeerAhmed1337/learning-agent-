"""Collect planner-visited game2 transitions without changing the existing datasets.

Run from the maze_world directory:
    python -m learning.collect_planner_game2_data

The script writes a planner augmentation, a merged training file, and a separate
planner-visited evaluation file. Existing files are never overwritten.
"""

import argparse
from collections import Counter
from datetime import date
import json
from pathlib import Path

from env_utils import save_transitions
from environment import MazeEnv
from game_config import NUM_ACTIONS, env_kwargs
from learning.collect_chaser_data import chaser_state
from learning.collect_game2_data import add_fields, base_record, set_episode_outcome
from learning.planner import DepthOnePlanner, WorldModelSimulator
from learning.results_io import MAZE_ROOT
from learning.run_planner_game import load_params


DEFAULT_WORLD = "uniform_ce_all_e30_game2"
DEFAULT_REWARD = "reward_done_v2_game2"
CHASER_LEVELS = (1, 2)
BRANCH_DUPLICATE_CAP = 3


def data_path(name):
    path = Path(name)
    return path if path.is_absolute() else MAZE_ROOT / path


def extract_seed_ranges(value):
    ranges = []
    if isinstance(value, dict):
        for key in ("seed_range", "seeds"):
            pair = value.get(key)
            if (isinstance(pair, list) and len(pair) == 2
                    and all(isinstance(seed, int) for seed in pair)):
                ranges.append((pair[0], pair[1]))
        for child in value.values():
            ranges.extend(extract_seed_ranges(child))
    elif isinstance(value, list):
        for child in value:
            ranges.extend(extract_seed_ranges(child))
    return ranges


def validate_seed_ranges(train_seed, train_episodes, eval_seed, eval_episodes,
                         base_train_meta, base_eval_meta):
    new_train = (train_seed, train_seed + train_episodes - 1)
    new_eval = (eval_seed, eval_seed + eval_episodes - 1)
    if max(new_train[0], new_eval[0]) <= min(new_train[1], new_eval[1]):
        raise ValueError(f"planner training seeds {new_train} overlap evaluation seeds {new_eval}")

    existing = extract_seed_ranges(base_train_meta) + extract_seed_ranges(base_eval_meta)
    for label, proposed in (("planner training", new_train), ("planner evaluation", new_eval)):
        for old in existing:
            if max(proposed[0], old[0]) <= min(proposed[1], old[1]):
                raise ValueError(f"{label} seeds {proposed} overlap existing dataset seeds {old}")


def transition_key(record):
    return (record["level"], record["obs"], record["action"], record["next_obs"])


def collect_episode(env, planner, level, episode, seed, near_distance,
                    branch_records=False, branch_counts=None):
    obs, _ = env.reset(seed=seed)
    records = []
    stats = {"actual_transitions": 0, "near_chaser_states": 0,
             "branched_states": 0, "branch_transitions": 0,
             "branch_duplicates_skipped": 0}
    branch_counts = branch_counts if branch_counts is not None else Counter()
    t = 0

    while True:
        state = chaser_state(obs) if level in CHASER_LEVELS else None
        is_near = state is not None and state["distance"] <= near_distance
        if is_near:
            stats["near_chaser_states"] += 1

        if branch_records and is_near:
            stats["branched_states"] += 1
            for action in range(NUM_ACTIONS):
                branch_env = env.clone()
                step = branch_env.step(action)
                branch = add_fields(
                    base_record(level, episode, t, seed, obs, action, step, branch_env),
                    "planner_counterfactual", "branch")
                key = transition_key(branch)
                if branch_counts[key] >= BRANCH_DUPLICATE_CAP:
                    stats["branch_duplicates_skipped"] += 1
                    continue
                branch_counts[key] += 1
                records.append(branch)
                stats["branch_transitions"] += 1

        action = planner(env)
        step = env.step(action)
        actual = add_fields(
            base_record(level, episode, t, seed, obs, action, step, env),
            "planner_baseline", "planner_visited")
        records.append(actual)
        branch_counts[transition_key(actual)] += 1
        stats["actual_transitions"] += 1

        obs = step[0]
        t += 1
        if step[2] or step[3]:
            set_episode_outcome(records, step[4]["outcome"])
            return records, stats


def collect_phase(planner, kwargs, episodes_per_level, base_seed, near_distance,
                 episode_base, branch_records):
    records = []
    totals = Counter()
    outcomes = Counter()
    seeds_by_level = {}
    branch_counts = Counter()

    for level in CHASER_LEVELS:
        env = MazeEnv(level, seed=base_seed, **kwargs)
        seeds_by_level[str(level + 1)] = [base_seed, base_seed + episodes_per_level - 1]
        for index in range(episodes_per_level):
            episode = episode_base + level * 1_000_000 + index
            episode_records, episode_stats = collect_episode(
                env, planner, level, episode, base_seed + index, near_distance,
                branch_records=branch_records, branch_counts=branch_counts)
            records.extend(episode_records)
            totals.update(episode_stats)
            outcomes[episode_records[-1]["episode_outcome"]] += 1

    return records, {
        "episodes_per_level": episodes_per_level,
        "seed_ranges_by_level": seeds_by_level,
        "transitions": len(records),
        "actual_transitions": totals["actual_transitions"],
        "near_chaser_states": totals["near_chaser_states"],
        "branched_states": totals["branched_states"],
        "branch_transitions": totals["branch_transitions"],
        "branch_duplicates_skipped": totals["branch_duplicates_skipped"],
        "episode_outcomes": dict(outcomes),
    }


def summarize_records(records):
    by_level = {}
    for level in sorted({record["level"] for record in records}):
        rows = [record for record in records if record["level"] == level]
        actual = [record for record in rows if record["scenario"] != "branch"]
        episodes = {
            (record["level"], record["episode"], record["episode_outcome"])
            for record in actual
        }
        by_level[str(level + 1)] = {
            "transitions": len(rows),
            "actual_transitions": len(actual),
            "branch_transitions": len(rows) - len(actual),
            "episodes": len(episodes),
            "episode_outcomes": dict(Counter(outcome for _, _, outcome in episodes)),
            "critical_transitions": sum(bool(record["critical"]) for record in rows),
        }
    return {
        "transitions": len(records),
        "source_counts": dict(Counter(record["source"] for record in records)),
        "scenario_counts": dict(Counter(record["scenario"] for record in records)),
        "critical_transitions": sum(bool(record["critical"]) for record in records),
        "by_level": by_level,
    }


def save_dataset(path, records, kind, game, details):
    save_transitions(records, path)
    meta = {
        "file": path.name,
        "kind": kind,
        "date": date.today().isoformat(),
        "game": {"patrol_random_p": game["patrol_random_p"],
                 "coin_reward": game["coin_reward"]},
        "collection": details,
        "report": summarize_records(records),
    }
    path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--base-train", default="transitions_game2_train.pkl")
    parser.add_argument("--out-augment", default="transitions_game2_planner_aug.pkl")
    parser.add_argument("--out-merged", default="transitions_game2_planner_augmented_train.pkl")
    parser.add_argument("--out-eval", default="transitions_game2_planner_eval.pkl")
    parser.add_argument("--train-episodes", type=int, default=200,
                        help="planner episodes per chaser level for training augmentation")
    parser.add_argument("--eval-episodes", type=int, default=100,
                        help="planner episodes per chaser level for held-out visitation data")
    parser.add_argument("--train-seed", type=int, default=20_000)
    parser.add_argument("--eval-seed", type=int, default=11_000)
    parser.add_argument("--near-distance", type=int, default=3,
                        help="Manhattan distance at which to branch all five actions")
    parser.add_argument("--world", default=DEFAULT_WORLD)
    parser.add_argument("--reward", default=DEFAULT_REWARD)
    args = parser.parse_args()

    if args.train_episodes < 1 or args.eval_episodes < 1:
        parser.error("--train-episodes and --eval-episodes must be positive")
    if args.near_distance < 0:
        parser.error("--near-distance must be non-negative")

    base_train_path = data_path(args.base_train)
    if not base_train_path.exists():
        raise FileNotFoundError(f"base training data not found: {base_train_path}")
    base_train_meta_path = base_train_path.with_suffix(".meta.json")
    base_train_meta = (json.loads(base_train_meta_path.read_text())
                       if base_train_meta_path.exists() else {})
    eval_meta_path = data_path("transitions_game2_eval.pkl").with_suffix(".meta.json")
    base_eval_meta = json.loads(eval_meta_path.read_text()) if eval_meta_path.exists() else {}
    validate_seed_ranges(args.train_seed, args.train_episodes, args.eval_seed,
                         args.eval_episodes, base_train_meta, base_eval_meta)

    output_paths = [data_path(name) for name in
                    (args.out_augment, args.out_merged, args.out_eval)]
    if len({path.resolve() for path in output_paths}) != len(output_paths):
        parser.error("augmentation, merged training, and evaluation output paths must differ")
    for path in output_paths:
        if path.exists() or path.with_suffix(".meta.json").exists():
            raise SystemExit(f"{path.name} or its .meta.json already exists; not overwriting")

    game = env_kwargs("v2")
    params, _ = load_params()
    world_params = params["world_model"]
    simulator = WorldModelSimulator(
        args.world, args.reward, detector="rule", coin_reward=game["coin_reward"])
    planner = DepthOnePlanner(
        simulator, world_params["alpha"], world_params["beta"],
        seed=0, alpha_c=world_params["alpha_c"])
    print("Baseline planner:", args.world, "+", args.reward,
          "| detector=rule | parameters=", world_params)
    print("Collecting training episodes on seeds "
          f"{args.train_seed}-{args.train_seed + args.train_episodes - 1}; "
          "all actions are branched only near the chaser.")
    augmentation, train_stats = collect_phase(
        planner, game, args.train_episodes, args.train_seed, args.near_distance,
        episode_base=300_000, branch_records=True)
    print("Training augmentation:", train_stats)

    print("Collecting held-out planner visits on seeds "
          f"{args.eval_seed}-{args.eval_seed + args.eval_episodes - 1}; "
          "recording only actions actually taken.")
    eval_records, eval_stats = collect_phase(
        planner, game, args.eval_episodes, args.eval_seed, args.near_distance,
        episode_base=400_000, branch_records=False)
    print("Planner-visited evaluation:", eval_stats)

    from env_utils import load_transitions

    base_records = load_transitions(base_train_path)
    merged_records = base_records + augmentation
    print(f"Merging {len(base_records):,} existing training transitions with "
          f"{len(augmentation):,} planner augmentation transitions "
          f"({len(merged_records):,} total).")

    common = {
        "planner": "world-model baseline with detector=rule; no exact chaser expert and "
                   "no sampled patrol futures",
        "world_model": args.world,
        "reward_head": args.reward,
        "planner_parameters": world_params,
        "near_chaser_manhattan_distance": args.near_distance,
        "training_collection": train_stats,
        "held_out_collection": eval_stats,
        "training_seeds": train_stats["seed_ranges_by_level"],
        "held_out_seeds": eval_stats["seed_ranges_by_level"],
        "base_training_file": base_train_path.name,
        "base_training_transitions": len(base_records),
    }
    save_dataset(output_paths[0], augmentation, "planner training augmentation", game, common)
    save_dataset(output_paths[1], merged_records, "merged training", game, {
        **common,
        "augmentation_file": output_paths[0].name,
        "augmentation_transitions": len(augmentation),
    })
    save_dataset(output_paths[2], eval_records, "held-out planner-visited evaluation", game, {
        **common,
        "never_use_for_training": True,
        "evaluation_file": output_paths[2].name,
    })
    print("Saved:")
    for path in output_paths:
        print(f"  {path.name} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
