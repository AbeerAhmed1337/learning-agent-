"""Part A: evaluate the depth-1 planner with three simulators, plus A* and random.

Uses the shared evaluate.py harness, eval seeds 10000+ (the SAME seeds for every
configuration), 100 episodes per level. alpha and beta are read from the frozen search
result (results/planner_alpha_beta_search.json) unless given on the command line.

Run from the maze_world directory:
    python -m learning.run_planner_depth1
Writes results/planner_depth1.json; refuses to overwrite it.

Q-learning: the partner's trained agent results/q_learning_level1_best_agent.pkl is loaded
with QAgent.load (q_learning.py is not modified) and acts greedily (QAgent.__call__ never
explores). "level1" means level INDEX 0 ("The Courtyard"; the pickle stores level=0). It is
evaluated on that level only, through the same evaluate() harness and the same seeds; the
other levels are reported as "not available". Caveat: that pickle is the best of the
partner's 5 training seeds, chosen by its score on seeds 10000-10049, which overlap these
evaluation seeds, so its number is selected on (part of) the evaluation episodes.

Paired comparisons match episodes by (level, seed). Only the initial state (patrol start
waypoints and directions) is shared: once two agents choose different actions the episodes
diverge, so "paired" controls the starting conditions, not the whole trajectory.
"""

import argparse
import json
import time
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np

from evaluate import aggregate, evaluate, format_table
from learning.astar_agent import AStarAgent, RandomAgent
from learning.evaluate_world_model import _sign_test_p
from learning.planner import (
    DepthOnePlanner, LoggedAgent, TrueDynamicsSimulator, WorldModelSimulator)
from learning.results_io import RESULTS_DIR

EVAL_START = 10_000


def build_configs(alpha, beta):
    def planner(sim):
        return DepthOnePlanner(sim, alpha, beta, seed=0)

    return {
        "random": RandomAgent(seed=0),
        "astar": AStarAgent(),
        "true_dynamics": planner(TrueDynamicsSimulator()),
        "uniform_wm+rule": planner(WorldModelSimulator("uniform_ce_all_e30", detector="rule")),
        "uniform_wm+v2_or_rule": planner(
            WorldModelSimulator("uniform_ce_all_e30", detector="v2_or_rule")),
        "weighted_wm+rule": planner(WorldModelSimulator("critical3_ce_all_e30", detector="rule")),
        "weighted_wm+v2_or_rule": planner(
            WorldModelSimulator("critical3_ce_all_e30", detector="v2_or_rule")),
    }


def summarize_logs(episodes):
    """Where agents die, how often they dither, per level and overall."""
    out = {}
    for scope, rows in [("overall", episodes)] + [
            (f"level_{l}", [e for e in episodes if e["level"] == l]) for l in (0, 1, 2)]:
        caught = [e for e in rows if e["outcome"] == "caught"]
        timeouts = [e for e in rows if e["outcome"] == "timeout"]

        def mean(key, subset):
            vals = [e[key] for e in subset if e.get(key) is not None]
            return float(np.mean(vals)) if vals else None

        out[scope] = {
            "n": len(rows),
            "killed_by": dict(Counter(e["killed_by"] for e in caught)),
            "timeout_episodes": len(timeouts),
            "timeout_mean_distinct_cells": mean("distinct_cells", timeouts),
            "timeout_mean_back_and_forth": mean("back_and_forth", timeouts),
            "timeout_mean_waits": mean("waits", timeouts),
            "timeout_mean_max_visits_one_cell": mean("max_visits_one_cell", timeouts),
            "all_mean_back_and_forth": mean("back_and_forth", rows),
            "all_mean_waits": mean("waits", rows),
            "mean_tie_fraction": mean("tie_fraction", rows),
        }
    return out


def paired(eps_a, eps_b, scopes=None, min_seed=None):
    """Per (level, seed) comparison of agent A against agent B."""
    b_by = {(e["level"], e["seed"]): e for e in eps_b}
    out = {}
    for scope, levels in scopes or (("overall", (0, 1, 2)), ("level_0", (0,)),
                                    ("level_1", (1,)), ("level_2", (2,))):
        pairs = [(a, b_by[(a["level"], a["seed"])]) for a in eps_a
                 if a["level"] in levels and (min_seed is None or a["seed"] >= min_seed)]
        sa = [a["outcome"] == "success" for a, _ in pairs]
        sb = [b["outcome"] == "success" for _, b in pairs]
        only_a = sum(x and not y for x, y in zip(sa, sb))
        only_b = sum(y and not x for x, y in zip(sa, sb))
        diff = np.array([a["reward"] - b["reward"] for a, b in pairs])
        wins, losses = int((diff > 1e-9).sum()), int((diff < -1e-9).sum())
        out[scope] = {
            "n": len(pairs),
            "success_both": sum(x and y for x, y in zip(sa, sb)),
            "success_only_a": only_a, "success_only_b": only_b,
            "success_neither": sum(not x and not y for x, y in zip(sa, sb)),
            "success_sign_test_p": _sign_test_p(only_a, only_b),
            "return_mean_diff_a_minus_b": float(diff.mean()),
            "return_a_higher": wins, "return_b_higher": losses,
            "return_equal": len(diff) - wins - losses,
            "return_sign_test_p": _sign_test_p(wins, losses),
        }
    return out


CLEAN_MIN_SEED = 10_050     # seeds 10050-10099 were not used to select the Q-learning agent


def clean_q_comparison(results, q_result):
    """Level-0 results of every agent on the full seed set and on the clean subset."""
    agents = dict(results)
    if q_result is not None:
        agents["q_learning"] = q_result
    out = {"seed_range_clean": None, "agents": {}, "paired_clean": {}}
    for name, res in agents.items():
        eps = [e for e in res["episodes"] if e["level"] == 0]
        clean = [e for e in eps if e["seed"] >= CLEAN_MIN_SEED]
        if not clean:
            continue
        out["seed_range_clean"] = [CLEAN_MIN_SEED, max(e["seed"] for e in clean)]
        out["agents"][name] = {"full": aggregate(eps), "clean": aggregate(clean)}
    for a, b in [("uniform_wm+rule", "weighted_wm+rule"),
                 ("uniform_wm+v2_or_rule", "weighted_wm+v2_or_rule"),
                 ("uniform_wm+rule", "true_dynamics"), ("uniform_wm+v2_or_rule", "true_dynamics"),
                 ("weighted_wm+rule", "true_dynamics"), ("weighted_wm+v2_or_rule", "true_dynamics"),
                 ("q_learning", "true_dynamics"), ("q_learning", "astar")]:
        if a in agents and b in agents:
            out["paired_clean"][f"{a} vs {b}"] = paired(
                agents[a]["episodes"], agents[b]["episodes"],
                scopes=(("level_0_clean", (0,)),), min_seed=CLEAN_MIN_SEED)
    return out


def print_clean_q_comparison(clean):
    if not clean["agents"]:
        print("\n(clean Q-learning comparison skipped: evaluation seeds do not reach 10050+)")
        return
    lo, hi = clean["seed_range_clean"]
    print(f"\n=== CLEAN Q-LEARNING COMPARISON, level 0 (The Courtyard) ===\n"
          f"clean = seeds {lo}-{hi}, NOT used by the partner to select the best Q-learning agent;\n"
          f"full  = all level-0 seeds (10000+), partly used for that selection.")
    print(f"{'agent':<26}{'subset':<8}{'n':>4}{'success':>9}{'caught':>8}{'timeout':>9}"
          f"{'return':>9}{'steps':>8}{'ms/step':>9}")
    for name, d in clean["agents"].items():
        for label in ("full", "clean"):
            m = d[label]
            print(f"{name:<26}{label:<8}{m['episodes']:>4}{m['success_rate']:>9.2f}"
                  f"{m['caught_rate']:>8.2f}{m['timeout_rate']:>9.2f}{m['mean_reward']:>9.2f}"
                  f"{m['mean_steps']:>8.1f}{m['mean_decision_ms']:>9.3f}")
    print("Paired (clean seeds, level 0): success only-A / only-B (sign-test p); return diff A-B")
    for key, scopes in clean["paired_clean"].items():
        d = scopes["level_0_clean"]
        print(f"  {key:<50} only-A {d['success_only_a']} only-B {d['success_only_b']} "
              f"(p={d['success_sign_test_p']:.3f}); return diff {d['return_mean_diff_a_minus_b']:+.2f} "
              f"(A> {d['return_a_higher']}, B> {d['return_b_higher']}, p={d['return_sign_test_p']:.3f})")


Q_AGENT_PATH = RESULTS_DIR / "q_learning_level1_best_agent.pkl"


def load_q_agent():
    """Greedy Q-learning agent from the partner's pickle (no changes to q_learning.py)."""
    from learning.q_learning import QAgent
    return QAgent.load(Q_AGENT_PATH)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--beta", type=float, default=None)
    parser.add_argument("--search-file", default=str(RESULTS_DIR / "planner_alpha_beta_search.json"))
    parser.add_argument("--episodes", type=int, default=100, help="per level")
    parser.add_argument("--only", nargs="*", default=None, help="subset of configuration names")
    parser.add_argument("--out", default=str(RESULTS_DIR / "planner_depth1.json"))
    args = parser.parse_args()

    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} already exists; not overwriting")

    if args.alpha is None or args.beta is None:
        chosen = json.loads(Path(args.search_file).read_text())["chosen"]
        alpha, beta = chosen["alpha"], chosen["beta"]
    else:
        alpha, beta = args.alpha, args.beta
    print(f"Frozen planner parameters: alpha={alpha}, beta={beta}")

    seeds = list(range(EVAL_START, EVAL_START + args.episodes))
    configs = build_configs(alpha, beta)
    if args.only:
        configs = {k: v for k, v in configs.items() if k in args.only}

    results, logs = {}, {}
    for name, agent in configs.items():
        logged = LoggedAgent(agent, name)
        t0 = time.perf_counter()
        res = evaluate(logged, seeds=seeds)
        for e in res["episodes"]:
            e.update(logged.log[(e["level"], e["seed"])])
            e["config"] = name
        res["wall_seconds"] = time.perf_counter() - t0
        res["log_summary"] = summarize_logs(res["episodes"])
        results[name] = res
        print(f"{name}: done in {res['wall_seconds']:.0f}s")

    q_result = None
    if args.only is None or "q_learning" in args.only:
        q_agent = load_q_agent()
        q_level = q_agent.level_index
        logged = LoggedAgent(q_agent, "q_learning")
        t0 = time.perf_counter()
        q_result = evaluate(logged, levels=(q_level,), seeds=seeds)
        for e in q_result["episodes"]:
            e.update(logged.log[(e["level"], e["seed"])])
            e["config"] = "q_learning"
        q_result["wall_seconds"] = time.perf_counter() - t0
        q_result["log_summary"] = summarize_logs(q_result["episodes"])
        print(f"q_learning (level index {q_level}, greedy): done in {q_result['wall_seconds']:.0f}s")

    print("\n" + format_table({k: v for k, v in results.items()}))
    if q_result is not None:
        print("\nQ-learning (partner's best agent, greedy), level index 0 only:")
        print(format_table({"q_learning": q_result}))
        print("  Q-learning on levels 2 and 3 (indices 1, 2): not available (agent trained for "
              "Level 1 only)")
    print("\n(level column above is 1-based, as in evaluate.format_table)")
    print("\nOVERALL: " + "; ".join(
        f"{k}: success {v['overall']['success_rate']:.2f} caught {v['overall']['caught_rate']:.2f} "
        f"timeout {v['overall']['timeout_rate']:.2f} return {v['overall']['mean_reward']:.2f} "
        f"steps {v['overall']['mean_steps']:.0f} ms/step {v['overall']['mean_decision_ms']:.2f}"
        for k, v in results.items()))
    print("\nWHERE AGENTS DIE (caught episodes by enemy type), and dithering in timeout episodes")
    for name, res in results.items():
        for scope, s in res["log_summary"].items():
            print(f"  {name:<24}{scope:<9} killed_by={s['killed_by']} timeouts={s['timeout_episodes']} "
                  f"timeout_distinct_cells={s['timeout_mean_distinct_cells']} "
                  f"timeout_back_and_forth={s['timeout_mean_back_and_forth']} "
                  f"tie_fraction={s['mean_tie_fraction']}")

    comparisons = {}
    pairs = [("uniform_wm+rule", "weighted_wm+rule"),
             ("uniform_wm+v2_or_rule", "weighted_wm+v2_or_rule"),
             ("uniform_wm+rule", "true_dynamics"), ("uniform_wm+v2_or_rule", "true_dynamics"),
             ("weighted_wm+rule", "true_dynamics"), ("weighted_wm+v2_or_rule", "true_dynamics")]
    for a, b in pairs:
        if a in results and b in results:
            comparisons[f"{a} vs {b}"] = paired(results[a]["episodes"], results[b]["episodes"])
    if q_result is not None:
        for b in ("true_dynamics", "astar"):
            if b in results:
                comparisons[f"q_learning vs {b}"] = paired(
                    q_result["episodes"], results[b]["episodes"], scopes=(("level_0", (0,)),))
    print("\nPAIRED COMPARISONS by (level, seed): A vs B (success: only A / only B, p; "
          "return: mean A-B, A higher / B higher, p)")
    for key, scopes in comparisons.items():
        for scope, d in scopes.items():
            print(f"  {key:<52}{scope:<9} success only-A {d['success_only_a']} only-B "
                  f"{d['success_only_b']} (p={d['success_sign_test_p']:.3f}); return diff "
                  f"{d['return_mean_diff_a_minus_b']:+.2f}, A> {d['return_a_higher']} B> "
                  f"{d['return_b_higher']} (p={d['return_sign_test_p']:.3f})")

    clean = clean_q_comparison(results, q_result)
    print_clean_q_comparison(clean)

    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({
        "date": date.today().isoformat(),
        "depth": 1,
        "alpha": alpha, "beta": beta,
        "eval_seeds": [seeds[0], seeds[-1]], "episodes_per_level": args.episodes,
        "harness": "evaluate.evaluate (shared), same seeds for every configuration",
        "q_learning": None if q_result is None else {
            "source": "results/q_learning_level1_best_agent.pkl (partner's best of 5 seeds, "
                      "selected on seeds 10000-10049; greedy)",
            "level_index": 0,
            "available_levels": [0],
            "not_available_levels": {"1": "not available", "2": "not available"},
            "by_level": {str(l): m for l, m in q_result["by_level"].items()},
            "log_summary": q_result["log_summary"], "wall_seconds": q_result["wall_seconds"],
            "episodes": q_result["episodes"]},
        "results": {k: {"overall": v["overall"],
                        "by_level": {str(l): m for l, m in v["by_level"].items()},
                        "log_summary": v["log_summary"], "wall_seconds": v["wall_seconds"],
                        "episodes": v["episodes"]} for k, v in results.items()},
        "paired_comparisons": comparisons,
        "clean_q_learning_comparison_level0": clean,
        "notes": ["one model seed per world model / reward model",
                  "paired = same initial state per (level, seed); trajectories diverge",
                  "terminal scoring: exit = +10 and caught = -10 REPLACE the predicted reward; "
                  "true dynamics excludes the -5 timeout reward from its score"],
    }, indent=2) + "\n")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
