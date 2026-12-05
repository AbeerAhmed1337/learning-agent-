"""Tabular Q-learning on the v2 game (coin reward 2.0, patrol random-step probability 0.2).

Reuses q_learning.train / steps_to_threshold, evaluate.evaluate and plots.plot_learning_curves
with the partner's default hyperparameters; nothing in q_learning.py is changed. Seeds as in v1:
training seeds < 5,000, best agent chosen on validation seeds 5,000-5,029 (same score as
q_learning.run_experiment), final greedy evaluation on seeds 10,000-10,099.

All output goes to results_v2/ with a _v2 suffix; existing v2 files are never overwritten
(unless --overwrite); v1 files are only read.

    python -m learning.run_q_learning_v2 --levels 1 2          # full runs, Levels 1 and 2
    python -m learning.run_q_learning_v2 --levels 3            # Level 3 last
    python -m learning.run_q_learning_v2 --levels 1 2 3 --episodes-scale 0.002 \
        --agent-seeds 2 --test-seeds 10 --out-dir <scratch dir>        # smoke test
"""

import argparse
import os
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np

from evaluate import evaluate
from game_config import LEVELS
from learning.astar_agent import AStarAgent, RandomAgent
from learning.plots import plot_learning_curves, save_json
from learning.q_learning import QAgent, steps_to_threshold, train
from version_args import add_version_args, resolve_env_kwargs

EPISODES_V2 = {0: 9_000, 1: 90_000, 2: 240_000}
V1_AGENT_DIRS = (os.path.join(PROJECT_ROOT, "results"),
                 os.path.join(PROJECT_ROOT, "learning", "results"))


class CountingQ:
    """Greedy Q agent that counts decisions taken in states missing from the Q-table (the
    agent then falls back to action 0, see QAgent.__call__). Does not change behaviour."""

    def __init__(self, agent):
        self.agent, self.decisions, self.unseen = agent, 0, 0

    def __call__(self, env):
        self.decisions += 1
        if self.agent.key(env._observation()) not in self.agent.q:
            self.unseen += 1
        return self.agent(env)


def evaluate_q(agent, level, seeds, env_kwargs):
    counter = CountingQ(agent)
    result = evaluate(counter, levels=(level,), seeds=seeds, env_kwargs=env_kwargs)["by_level"][level]
    result["decisions"], result["unseen_state_decisions"] = counter.decisions, counter.unseen
    return result


def find_v1_agent(level):
    name = f"q_learning_level{level + 1}_best_agent.pkl"
    for folder in V1_AGENT_DIRS:
        path = os.path.join(folder, name)
        if os.path.exists(path):
            return path
    return None


def format_hms(seconds):
    seconds = int(round(seconds))
    return f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def make_progress(level, seed, total, every, t0):
    """Progress callback for q_learning.train: prints one line every `every` episodes,
    overwritten with a carriage return. It only reads the history (training is unchanged).
    The remaining-time estimate is elapsed * remaining / done; early episodes are slower
    than late ones (high exploration), so it tends to be too pessimistic."""
    state = {"width": 0}

    def progress(episode, history):
        if episode % every and episode != total:
            return
        elapsed = time.perf_counter() - t0
        remaining = elapsed * (total - episode) / episode
        val = (f" | val success {history['eval_success'][-1]:.2f} "
               f"(ep {history['eval_episode'][-1]})" if history["eval_success"] else "")
        line = (f"  L{level + 1} seed {seed}: {episode}/{total} ({100 * episode / total:.0f}%) | "
                f"elapsed {format_hms(elapsed)} | ETA {format_hms(remaining)}{val}")
        state["width"] = max(state["width"], len(line))
        print("\r" + line.ljust(state["width"]), end="", flush=True)

    def clear():
        if state["width"]:
            print("\r" + " " * state["width"] + "\r", end="", flush=True)

    progress.clear = clear
    return progress


def guard_new(path, overwrite):
    if os.path.exists(path) and not overwrite:
        raise SystemExit(f"{path} exists; refusing to overwrite (use --overwrite for v2 files)")


def run_level(level, episodes, agent_seeds, test_seeds, out_dir, overwrite, env_kwargs, version,
              progress_every=None):
    name = f"q_learning_v2_level{level + 1}"
    paths = {k: os.path.join(out_dir, f"{name}{s}") for k, s in
             (("json", ".json"), ("agent", "_best_agent.pkl"), ("curve", "_learning_curve.png"))}
    for p in paths.values():
        guard_new(p, overwrite)

    print(f"\n=== Level {level + 1} ({LEVELS[level]['name']}), {episodes} episodes x "
          f"{len(agent_seeds)} seeds, {version} ===", flush=True)
    extras = {}
    extras["astar"] = evaluate(AStarAgent(), levels=(level,), seeds=test_seeds,
                               env_kwargs=env_kwargs)["by_level"][level]
    extras["random"] = evaluate(RandomAgent(0), levels=(level,), seeds=test_seeds,
                                env_kwargs=env_kwargs)["by_level"][level]
    v1_path = find_v1_agent(level)
    if v1_path:
        extras["v1_trained_q_on_v2"] = evaluate_q(QAgent.load(v1_path), level, test_seeds, env_kwargs)
        extras["v1_trained_q_on_v2"]["agent_file"] = v1_path
    for key, res in extras.items():
        print(f"  [{key}] success {res['success_rate']:.2f} caught {res['caught_rate']:.2f} "
              f"timeout {res['timeout_rate']:.2f} return {res['mean_reward']:.2f}", flush=True)

    histories, runs, best_agent, best_val = [], [], None, -float("inf")
    eval_every = max(1, episodes // 30)             # same rule as q_learning.run_experiment
    for seed in agent_seeds:
        t0 = time.perf_counter()
        progress = (make_progress(level, seed, episodes, progress_every, t0)
                    if progress_every else None)
        agent, history = train(level, episodes, agent_seed=seed, eval_every=eval_every,
                               env_kwargs=env_kwargs, progress=progress)
        if progress:
            progress.clear()                     # the final line below stays in the scroll-back
        history["train_seconds"] = time.perf_counter() - t0
        test = evaluate_q(agent, level, test_seeds, env_kwargs)
        history["test"] = test
        histories.append(history)
        run = {"agent_seed": seed, "test": test, "q_table_size": history["q_table_size"],
               "train_seconds": history["train_seconds"],
               "steps_to_90pct_success": steps_to_threshold(history),
               "final_validation_success": history["eval_success"][-1]}
        runs.append(run)
        val_score = history["eval_success"][-1] + 1e-3 * history["eval_reward"][-1]
        if val_score > best_val:
            best_agent, best_val, best_seed = agent, val_score, seed
        print(f"  seed {seed}: test success {test['success_rate']:.2f} caught "
              f"{test['caught_rate']:.2f} timeout {test['timeout_rate']:.2f} return "
              f"{test['mean_reward']:.2f} coins {test['mean_coins']:.2f} steps "
              f"{test['mean_steps']:.0f} | Q {history['q_table_size']} | unseen "
              f"{test['unseen_state_decisions']}/{test['decisions']} | 90% at "
              f"{run['steps_to_90pct_success']} | {history['train_seconds']:.0f}s", flush=True)

    def mean(key):
        return float(np.mean([r["test"][key] for r in runs]))

    summary = {
        "level": level + 1, "level_name": LEVELS[level]["name"], "episodes": episodes,
        **version, "test_seeds": [test_seeds[0], test_seeds[-1]],
        "validation_seeds": [5_000, 5_029], "best_agent_seed": best_seed,
        "mean_over_agent_seeds": {k: mean(k) for k in (
            "success_rate", "caught_rate", "timeout_rate", "mean_reward", "mean_coins",
            "mean_steps")},
        "std_success_over_agent_seeds": float(np.std([r["test"]["success_rate"] for r in runs])),
        "per_agent_seed": runs, "extra_rows": extras,
    }
    save_json({"summary": summary, "histories": histories}, paths["json"])
    best_agent.save(paths["agent"])
    plot_learning_curves(
        histories, paths["curve"],
        f"Q-learning v2 on {LEVELS[level]['name']} ({len(agent_seeds)} training seeds)",
        reference=extras["astar"]["success_rate"], smooth=max(10, episodes // 60))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--levels", type=int, nargs="+", default=[1, 2, 3],
                        help="levels to run, 1-based (default: 1 2 3)")
    parser.add_argument("--episodes-scale", type=float, default=1.0,
                        help="multiplies the default episodes per level (9000/90000/240000)")
    parser.add_argument("--agent-seeds", type=int, default=3)
    parser.add_argument("--test-seeds", type=int, default=100,
                        help="number of final evaluation seeds, starting at 10,000")
    parser.add_argument("--out-dir", default=os.path.join(PROJECT_ROOT, "results_v2"))
    parser.add_argument("--progress-every", type=int, default=None, metavar="N",
                        help="print a progress line every N episodes (default: 2%% of the episodes)")
    parser.add_argument("--quiet", action="store_true", help="no progress line while training")
    add_version_args(parser, default="v2")
    parser.add_argument("--overwrite", action="store_true",
                        help="allow overwriting existing v2 files (never v1 files)")
    args = parser.parse_args()
    env_kwargs, version = resolve_env_kwargs(args)

    out_dir = os.path.abspath(args.out_dir)
    v1_folders = {os.path.normcase(os.path.abspath(f)) for f in V1_AGENT_DIRS}
    if os.path.normcase(out_dir) in v1_folders:
        raise SystemExit("refusing to write into a v1 results folder")
    os.makedirs(out_dir, exist_ok=True)
    test_seeds = list(range(10_000, 10_000 + args.test_seeds))
    summary_path = os.path.join(out_dir, "q_learning_v2_summary.json")
    import json
    levels_summary = {}
    if os.path.exists(summary_path):                 # Levels are run separately: merge per level
        with open(summary_path) as f:
            levels_summary = json.load(f).get("levels", {})

    for level_1 in args.levels:
        level = level_1 - 1
        episodes = max(1, int(round(EPISODES_V2[level] * args.episodes_scale)))
        progress_every = None if args.quiet else (
            args.progress_every or max(1, round(0.02 * episodes)))
        levels_summary[str(level_1)] = run_level(
            level, episodes, list(range(args.agent_seeds)), test_seeds, out_dir, args.overwrite,
            env_kwargs, version, progress_every=progress_every)
        save_json({**version, "levels": levels_summary}, summary_path)
    print("\nsaved", summary_path)


if __name__ == "__main__":
    main()
