"""Experiment 6: evaluate the leave-one-level-out models on the unseen level.

Held-out level = --holdout-level (default 2, "The Gauntlet"). Compared on that level only:
    holdout : world model + reward model trained WITHOUT the held-out level
    full    : uniform_ce_all_e30 + reward_done_v2 (trained on all three levels)
    baseline: "nothing moves" (prediction tasks), true dynamics / A* / random (planning)

Parts
  1. one-step accuracy (player, patrol, chaser) on the held-out level's records of
     transitions_eval.pkl (the chaser only if the level has one),
     for all / critical / non-critical transitions (metrics of evaluate_world_model.py)
  2. multi-step accuracy k = 1..10 with learning/rollout.py (as learning/multistep_error.py)
  3. depth-1 planner on the held-out level, seeds 10000-10099, frozen alpha / beta from
     results/planner_alpha_beta_search.json, detector "rule"
  4. results/generalization_holdout<L>.json and results/generalization_holdout<L>.png,
     L = the held-out level index (level 2 writes ..._holdout2, level 0 ..._holdout0)

Run from the maze_world directory (after python -m learning.train_holdout --holdout-level L):
    python -m learning.generalization_holdout --holdout-level 0
Variant names default to uniform_ce_all_e30_holdout<L> and reward_done_v2_holdout<L>.
Refuses to overwrite existing outputs.
"""

import argparse
import json
import time
from datetime import date
from pathlib import Path

import numpy as np
import torch

from evaluate import evaluate
from game_config import LEVELS
from learning.astar_agent import AStarAgent, RandomAgent
from learning.evaluate_world_model import (
    EVAL_PATH, SPLITS, guard_channel_report, load_eval_records)
from learning.multistep_error import MAX_K, first_k_at_or_below, remaining_steps, run_variant
from learning.planner import (
    DepthOnePlanner, LoggedAgent, TrueDynamicsSimulator, WorldModelSimulator)
from learning.results_io import RESULTS_DIR, results_path, seed_range, weights_path
from learning.run_planner_depth1 import paired, summarize_logs
from learning.viewer_agents import load_alpha_beta
from learning.world_model import WorldModel, build_dataset

HOLDOUT_LEVEL = 2                      # set from --holdout-level in main()
CHANNELS = ("player", "patrol", "chaser")   # chaser dropped in main() for a level without one


def level_counts(level):
    enemies = LEVELS[level]["enemies"]
    return (sum(e["type"] == "patrol" for e in enemies),
            sum(e["type"] == "chaser" for e in enemies))


def fold_notes(level, search, training_info, reward_variant):
    """Level-dependent caveats saved in the JSON (computed from the level configs)."""
    others = [i for i in range(len(LEVELS)) if i != level]
    same_layout = [i for i in others if LEVELS[i]["layout"] == LEVELS[level]["layout"]]
    patrols, chasers = level_counts(level)
    train_patrols = max(level_counts(i)[0] for i in others)
    train_chasers = max(level_counts(i)[1] for i in others)
    notes = {
        "alpha_beta_tuning": "alpha and beta were tuned on validation seeds "
                             f"{search.get('validation_seeds')} of ALL levels, level {level} "
                             "included, using the TRUE-dynamics planner. The held-out models were "
                             f"not involved, but the planner parameters have seen level {level}.",
        "seeds": "one model seed per model; paired comparisons share only the initial state",
        "rollout_actions": "recorded actions come from a random policy",
    }
    if same_layout:
        notes["fold_type"] = "unseen enemy configuration on a seen layout"
        notes["layout"] = (
            f"level {level} has the SAME wall layout as level(s) {same_layout}, which stay in "
            "training. This fold therefore tests an unseen enemy configuration (patrol count, "
            "routes, coins) on a seen layout, not an unseen map. Part of any held-out accuracy "
            "can come from the shared layout.")
    else:
        notes["fold_type"] = "unseen map"
        notes["layout"] = (
            f"level {level} has a DIFFERENT wall layout from levels {others} (those two are "
            f"identical to each other: {LEVELS[others[0]]['layout'] == LEVELS[others[-1]]['layout']}). "
            "This fold therefore tests an UNSEEN MAP, while holdout 2 tests an unseen enemy "
            "configuration on a seen layout. The two folds do not have the same kind of "
            "difficulty and should not be compared as if they did.")
    if patrols > train_patrols:
        notes["patrol_count"] = (
            f"level {level} has {patrols} patrols; the training levels have at most "
            f"{train_patrols}. The held-out world model never saw that many patrol cells, "
            "patrol targets or directions in one state.")
    else:
        notes["patrol_count"] = (f"level {level} has {patrols} patrol(s); training levels have "
                                 f"at most {train_patrols}.")
    notes["chaser"] = (
        f"level {level} has {chasers} chaser(s); training levels have at most {train_chasers}. "
        + ("There is no chaser here, so chaser accuracy is not applicable and is omitted."
           if chasers == 0 else
           "The chaser appears in training, but possibly at other positions."))
    exits = (training_info.get(reward_variant) or {}).get("termination_label_counts_exit")
    if exits is not None:
        notes["reward_model_exit_examples"] = (
            f"the held-out reward model was trained with only {exits} reached_exit examples "
            "(the class weight is capped at 20), so its exit predictions are weakly supported. "
            "The planner's exit decision does not use that head (exit = predicted player on the "
            "exit cell), but the predicted reward values do.")
    return notes
EVAL_START = 10_000


def one_step_block(models, X, Y, records):
    """{model: report} plus the compact numbers for the held-out level."""
    reports = {name: guard_channel_report(m, X, Y, records) for name, m in models.items()}
    compact = {}
    for ch in CHANNELS:
        compact[ch] = {}
        for split in SPLITS:
            row = {}
            for name, rep in reports.items():
                d = rep[ch][f"level_{HOLDOUT_LEVEL}"][split]
                row[name] = {"n": d["n"], "correct": d["model_correct"],
                             "accuracy": d["model_accuracy"]}
                row["baseline"] = {"n": d["n"], "correct": d["baseline_correct"],
                                   "accuracy": d["baseline_accuracy"]}
            compact[ch][split] = row
    return reports, compact


def planner_block(args, alpha, beta, seeds):
    full_sim = WorldModelSimulator("uniform_ce_all_e30", reward_variant="reward_done_v2",
                                   detector="rule")
    holdout_sim = WorldModelSimulator(args.world_variant, reward_variant=args.reward_variant,
                                      detector="rule")
    agents = {
        "random": RandomAgent(seed=0),
        "astar": AStarAgent(),
        "true_dynamics": DepthOnePlanner(TrueDynamicsSimulator(), alpha, beta, seed=0),
        "full_wm+rule": DepthOnePlanner(full_sim, alpha, beta, seed=0),
        "holdout_wm+rule": DepthOnePlanner(holdout_sim, alpha, beta, seed=0),
    }
    results = {}
    for name, agent in agents.items():
        logged = LoggedAgent(agent, name)
        t0 = time.perf_counter()
        res = evaluate(logged, levels=(HOLDOUT_LEVEL,), seeds=seeds)
        for e in res["episodes"]:
            e.update(logged.log[(e["level"], e["seed"])])
            e["config"] = name
        res["wall_seconds"] = time.perf_counter() - t0
        res["log_summary"] = summarize_logs(res["episodes"])
        results[name] = res
        m = res["by_level"][HOLDOUT_LEVEL]
        print(f"  {name:<16} success {m['success_rate']:.2f} caught {m['caught_rate']:.2f} "
              f"timeout {m['timeout_rate']:.2f} return {m['mean_reward']:7.2f} "
              f"steps {m['mean_steps']:6.1f} ms/step {m['mean_decision_ms']:.3f} "
              f"killed_by {res['log_summary'][f'level_{HOLDOUT_LEVEL}']['killed_by']}")
    scope = ((f"level_{HOLDOUT_LEVEL}", (HOLDOUT_LEVEL,)),)
    comparisons = {}
    for a, b in (("holdout_wm+rule", "full_wm+rule"), ("holdout_wm+rule", "true_dynamics"),
                 ("full_wm+rule", "true_dynamics")):
        comparisons[f"{a} vs {b}"] = paired(results[a]["episodes"], results[b]["episodes"],
                                            scopes=scope)
    return results, comparisons


def make_plot(path, one_step, multistep, planner, k_labels):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(15, 13))
    grid = fig.add_gridspec(3, 3)
    colors = {"holdout": "tab:red", "full": "tab:blue", "baseline": "0.4"}

    for col, split in enumerate(SPLITS):
        ax = fig.add_subplot(grid[0, col])
        width = 0.26
        for j, key in enumerate(("holdout", "full", "baseline")):
            vals = [one_step[ch][split][key]["accuracy"] for ch in CHANNELS]
            vals = [np.nan if v is None else v * 100 for v in vals]
            ax.bar(np.arange(len(CHANNELS)) + (j - 1) * width, vals, width, color=colors[key],
                   label={"holdout": f"holdout (no level {HOLDOUT_LEVEL})", "full": "full (all levels)",
                          "baseline": "nothing moves"}[key])
        n = one_step["player"][split]["holdout"]["n"]
        ax.set_title(f"one-step accuracy, level {HOLDOUT_LEVEL}, {split} (n={n})")
        ax.set_xticks(range(len(CHANNELS)))
        ax.set_xticklabels(CHANNELS)
        ax.set_ylim(0, 102)
        ax.grid(axis="y", alpha=0.3)
        if col == 0:
            ax.set_ylabel("exact-match accuracy (%)")
            ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)

    ks = list(range(1, MAX_K + 1))
    for col, ch in enumerate(CHANNELS):
        ax = fig.add_subplot(grid[1, col])
        for key, label in (("holdout", "holdout"), ("full", "full")):
            per_k = multistep[key][ch][f"level_{HOLDOUT_LEVEL}"]
            ax.plot(ks, [per_k[k]["model_accuracy"] * 100 for k in ks], marker="o",
                    color=colors[key], label=label)
        base = multistep["full"][ch][f"level_{HOLDOUT_LEVEL}"]
        ax.plot(ks, [base[k]["baseline_accuracy"] * 100 for k in ks], "k--", label="nothing moves")
        ax.set_title(f"multi-step {ch}, level {HOLDOUT_LEVEL}")
        ax.set_xlabel("steps ahead k")
        ax.set_ylim(0, 102)
        ax.grid(alpha=0.3)
        if col == 0:
            ax.set_ylabel("exact-match accuracy (%)")
            ax.legend(fontsize=8, loc="lower left")

    names = list(planner)
    ax = fig.add_subplot(grid[2, 0:2])
    bottom = np.zeros(len(names))
    for key, color in (("success_rate", "tab:green"), ("caught_rate", "tab:red"),
                       ("timeout_rate", "tab:orange")):
        vals = np.array([planner[n]["by_level"][HOLDOUT_LEVEL][key] * 100 for n in names])
        ax.bar(names, vals, bottom=bottom, color=color, label=key.replace("_rate", ""))
        bottom += vals
    ax.set_ylabel("episodes (%)")
    ax.set_title(f"planner outcomes on level {HOLDOUT_LEVEL} (seeds 10000-10099, depth 1)")
    ax.legend(fontsize=8)
    ax = fig.add_subplot(grid[2, 2])
    ax.bar(names, [planner[n]["by_level"][HOLDOUT_LEVEL]["mean_reward"] for n in names],
           color="tab:purple")
    ax.set_title(f"mean return on level {HOLDOUT_LEVEL}")
    ax.tick_params(axis="x", rotation=30)
    ax.grid(axis="y", alpha=0.3)
    fig.suptitle(f"Experiment 6: leave-one-level-out (held-out level {HOLDOUT_LEVEL}, "
                 f"{LEVELS[HOLDOUT_LEVEL]['name']})")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout-level", type=int, default=2, choices=(0, 1, 2),
                        help="held-out level index (default 2 = The Gauntlet)")
    parser.add_argument("--world-variant", default=None,
                        help="default: uniform_ce_all_e30_holdout<level>")
    parser.add_argument("--reward-variant", default=None,
                        help="default: reward_done_v2_holdout<level>")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--beta", type=float, default=None)
    parser.add_argument("--out-prefix", default=None,
                        help="default: results/generalization_holdout<level>")
    args = parser.parse_args()

    global HOLDOUT_LEVEL, CHANNELS
    HOLDOUT_LEVEL = args.holdout_level
    args.world_variant = args.world_variant or f"uniform_ce_all_e30_holdout{HOLDOUT_LEVEL}"
    args.reward_variant = args.reward_variant or f"reward_done_v2_holdout{HOLDOUT_LEVEL}"
    args.out_prefix = args.out_prefix or str(RESULTS_DIR / f"generalization_holdout{HOLDOUT_LEVEL}")
    if level_counts(HOLDOUT_LEVEL)[1] == 0:
        CHANNELS = ("player", "patrol")             # no chaser on this level
        print(f"Level {HOLDOUT_LEVEL} has no chaser: chaser accuracy is not applicable.")

    json_path, png_path = Path(args.out_prefix + ".json"), Path(args.out_prefix + ".png")
    for p in (json_path, png_path):
        if p.exists():
            raise SystemExit(f"{p} already exists; not overwriting")

    alpha, beta = load_alpha_beta(args.alpha, args.beta)
    all_records = load_eval_records()
    records = [r for r in all_records if r["level"] == HOLDOUT_LEVEL]
    X, Y = build_dataset(records)
    print(f"Level-{HOLDOUT_LEVEL} eval records: {len(records)} of {len(all_records)} "
          f"({EVAL_PATH}); alpha={alpha}, beta={beta}")

    models = {}
    for key, variant in (("holdout", args.world_variant), ("full", "uniform_ce_all_e30")):
        m = WorldModel(hidden_size=256)
        m.load_state_dict(torch.load(weights_path(variant)))
        m.eval()
        models[key] = m

    # ---- 1. one-step -----------------------------------------------------------
    reports, one_step = one_step_block(models, X, Y, records)
    print(f"\n== ONE-STEP accuracy on level {HOLDOUT_LEVEL} (holdout | full | no-change "
          "baseline), % (correct/n) ==")
    for ch in CHANNELS:
        for split in SPLITS:
            row = one_step[ch][split]
            fmt = lambda d: ("n/a" if d["accuracy"] is None else
                             f"{d['accuracy'] * 100:6.2f} ({d['correct']}/{d['n']})")
            drop = None if row["holdout"]["accuracy"] is None else (
                row["full"]["accuracy"] - row["holdout"]["accuracy"]) * 100
            print(f"  {ch:<7}{split:<13}holdout {fmt(row['holdout']):<18} full {fmt(row['full']):<18}"
                  f" baseline {fmt(row['baseline']):<18} drop full->holdout "
                  f"{'n/a' if drop is None else f'{drop:+.2f} points'}")

    # ---- 2. multi-step -----------------------------------------------------------
    remaining = remaining_steps(records)
    multistep = {"holdout": run_variant(args.world_variant, X, Y, records, remaining, None),
                 "full": run_variant("uniform_ce_all_e30", X, Y, records, remaining, None)}
    print(f"\n== MULTI-STEP accuracy on level {HOLDOUT_LEVEL}: % MODEL / BASELINE (n) ==")
    scope = f"level_{HOLDOUT_LEVEL}"
    for key in ("holdout", "full"):
        print(f"-- {key} --")
        print(f"{'k':>3}" + "".join(f"{c:>30}" for c in CHANNELS))
        for k in range(1, MAX_K + 1):
            cells = []
            for c in CHANNELS:
                d = multistep[key][c][scope][k]
                cells.append(f"{d['model_accuracy'] * 100:6.2f} / {d['baseline_accuracy'] * 100:6.2f}"
                             f" ({d['n']})".rjust(30))
            print(f"{k:>3}" + "".join(cells))
    crossover = {key: {c: first_k_at_or_below(multistep[key][c][scope]) for c in CHANNELS}
                 for key in multistep}
    print("First k with accuracy at or below the baseline (None = never within 10):", crossover)

    # ---- 3. planner ---------------------------------------------------------------
    seeds = list(range(EVAL_START, EVAL_START + args.episodes))
    print(f"\n== PLANNER on level {HOLDOUT_LEVEL}, seeds {seeds[0]}-{seeds[-1]} ==")
    planner, comparisons = planner_block(args, alpha, beta, seeds)
    print("\nPAIRED (by seed; only the initial state is shared): success only-A / only-B (p); "
          "return diff A-B")
    for key, scopes in comparisons.items():
        d = scopes[scope]
        print(f"  {key:<36} only-A {d['success_only_a']} only-B {d['success_only_b']} "
              f"(p={d['success_sign_test_p']:.3f}); return diff {d['return_mean_diff_a_minus_b']:+.2f} "
              f"(A> {d['return_a_higher']}, B> {d['return_b_higher']}, p={d['return_sign_test_p']:.3f})")

    # ---- 4. save ---------------------------------------------------------------------
    search = json.loads((RESULTS_DIR / "planner_alpha_beta_search.json").read_text()) \
        if (RESULTS_DIR / "planner_alpha_beta_search.json").exists() else {}
    training_info = {}
    for variant in (args.world_variant, args.reward_variant):
        p = results_path(variant)
        if p.exists():
            t = json.loads(p.read_text())
            training_info[variant] = {
                "training_wall_clock_seconds": t.get("training", {}).get("training_wall_clock_seconds"),
                "train_transitions": t.get("dataset", {}).get("train_transitions"),
                "train_levels": t.get("dataset", {}).get("train_levels"),
                "final_train_loss": t.get("training", {}).get("final_train_loss"),
                "termination_label_counts_exit": (
                    t.get("hyperparameters", {}).get("sample_weights", {}).get("termination", {})
                    .get("reached_exit", {}).get("count")
                    if isinstance(t.get("hyperparameters", {}).get("sample_weights"), dict)
                    else None)}
    json_path.parent.mkdir(exist_ok=True)
    json_path.write_text(json.dumps({
        "date": date.today().isoformat(),
        "holdout_level": HOLDOUT_LEVEL,
        "holdout_level_name": LEVELS[HOLDOUT_LEVEL]["name"],
        "models": {"holdout_world_model": args.world_variant,
                   "holdout_reward_model": args.reward_variant,
                   "full_world_model": "uniform_ce_all_e30", "full_reward_model": "reward_done_v2"},
        "training": training_info,
        "eval_file": EVAL_PATH, "eval_seed_range": seed_range(records),
        "eval_transitions_holdout_level": len(records),
        "one_step": {"compact": one_step, "full_reports": reports},
        "multistep": {"max_k": MAX_K,
                      "start_points_per_k": {str(k): int((remaining >= k).sum())
                                             for k in range(1, MAX_K + 1)},
                      "first_k_at_or_below_baseline": crossover,
                      "results": {m: {c: {str(k): d for k, d in
                                          multistep[m][c][scope].items()} for c in CHANNELS}
                                  for m in multistep}},
        "planner": {
            "alpha": alpha, "beta": beta, "detector": "rule", "depth": 1,
            "eval_seeds": [seeds[0], seeds[-1]], "episodes": args.episodes,
            "results": {n: {"by_level": {str(l): m for l, m in r["by_level"].items()},
                            "log_summary": r["log_summary"], "wall_seconds": r["wall_seconds"],
                            "episodes": r["episodes"]} for n, r in planner.items()},
            "paired_comparisons": comparisons},
        "fold_type": fold_notes(HOLDOUT_LEVEL, search, training_info, args.reward_variant)["fold_type"],
        "caveats": fold_notes(HOLDOUT_LEVEL, search, training_info, args.reward_variant),
    }, indent=2) + "\n")
    make_plot(png_path, one_step, multistep, planner, None)
    print(f"\nSaved {json_path}\nSaved {png_path}")


if __name__ == "__main__":
    main()
