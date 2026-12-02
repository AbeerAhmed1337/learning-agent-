"""poe/beta_sweep.py - Phase 1 Step 5: beta sweep for two PoE chaser models.

Question: does the planner's use of imagined guard futures (beta) change how much the chaser model
matters? Only the world model differs between the two arms; every planner parameter except beta is
the same:

  models   poe_batch03_plus_batch04  experts poe/experts/batch03_plus_batch04.py, fit
                                     poe/results/batch03_plus_batch04_train_fit.json
           poe_batch02               experts poe/experts/batch02.py, fit
                                     poe/results/step3_base_local_eval.json
  beta     0, 0.25, 0.5
  alpha    0.05 for both        alpha_c  0.05 for both   (identical; NOT each model's own tuned values)
  other    guard samples 8, PoE sampling seed 0, reward head reward_done_v2_game2, tie-break seed 0

Seeds (registered in poe/PLAN.md, "Phase 1 Step 5"): planner seeds 15,000-15,099 on each of the
three 10x10 training levels. Label: ANALYSIS SWEEP, neither validation nor test. Nothing is selected
or tuned from it, and no frozen parameter changes. Any other seed range is a scratch run and its
output must not go under poe/results/. The registered sweep is run once (--confirm-test-run).

Run from maze_world/:
    python -m poe.beta_sweep --confirm-test-run --out poe/results/phase1_beta_sweep.json
"""

import argparse
import json
import time
from datetime import date
from pathlib import Path

from evaluate import evaluate
from game_config import env_kwargs
from learning.planner import DepthOnePlanner
from learning.run_planner_depth1 import paired
from poe.simulator import DEFAULT_REWARD, PoEWorldSimulator

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "poe_batch03_plus_batch04": {
        "experts": "poe/experts/batch03_plus_batch04.py",
        "fit_report": "poe/results/batch03_plus_batch04_train_fit.json",
    },
    "poe_batch02": {
        "experts": "poe/experts/batch02.py",
        "fit_report": "poe/results/step3_base_local_eval.json",
    },
}
LEVELS = {"Courtyard": 0, "Warrens": 1, "Gauntlet": 2}
BETAS = (0.0, 0.25, 0.5)
ALPHA, ALPHA_C = 0.05, 0.05
SEED_START, EPISODES = 15000, 100
METRICS = ("success_rate", "caught_rate", "timeout_rate", "mean_reward")


def cell(result):
    return {
        "overall": {k: result["overall"][k] for k in METRICS},
        "by_level": {name: {k: result["by_level"][index][k] for k in METRICS}
                     for name, index in LEVELS.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--confirm-test-run", action="store_true",
                        help="required for the registered seeds (run once)")
    parser.add_argument("--planner-seed-start", type=int, default=SEED_START)
    parser.add_argument("--episodes", type=int, default=EPISODES, help="per level")
    parser.add_argument("--guard-samples", type=int, default=8)
    parser.add_argument("--sampling-seed", type=int, default=0)
    args = parser.parse_args()

    registered = (args.planner_seed_start, args.episodes) == (SEED_START, EPISODES)
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} already exists; choose a new name")
    if registered and not args.confirm_test_run:
        raise SystemExit("these are the registered sweep seeds; add --confirm-test-run to run "
                         "them (once)")
    if not registered and out.resolve().is_relative_to((ROOT / "poe" / "results").resolve()):
        raise SystemExit("a run with non-registered seeds is a scratch run; write its output "
                         "outside poe/results/")

    kwargs = env_kwargs("v2")
    seeds = list(range(args.planner_seed_start, args.planner_seed_start + args.episodes))
    runs, episodes = {}, {}
    started = time.perf_counter()
    for name, spec in MODELS.items():
        for beta in BETAS:
            t0 = time.perf_counter()
            simulator = PoEWorldSimulator(
                expert_file=spec["experts"], fit_report=spec["fit_report"],
                reward_variant=DEFAULT_REWARD, guard_samples=args.guard_samples,
                coin_reward=kwargs["coin_reward"], seed=args.sampling_seed)
            planner = DepthOnePlanner(simulator, ALPHA, beta, seed=0, alpha_c=ALPHA_C)
            result = evaluate(planner, levels=list(LEVELS.values()), seeds=seeds,
                              env_kwargs=kwargs)
            key = f"{name}|beta={beta}"
            runs[key] = {"model": name, "beta": beta, **cell(result),
                         "seconds": time.perf_counter() - t0}
            episodes[key] = result["episodes"]
            o = runs[key]["overall"]
            print(f"{name:<26} beta={beta:<5} success={o['success_rate']:.3f} "
                  f"caught={o['caught_rate']:.3f} timeout={o['timeout_rate']:.3f} "
                  f"return={o['mean_reward']:.2f} ({runs[key]['seconds']:.1f}s)", flush=True)

    scopes = (("overall", tuple(LEVELS.values())),
              *[(n, (i,)) for n, i in LEVELS.items()])
    combined, base = "poe_batch03_plus_batch04", "poe_batch02"
    paired_models = {f"beta={b}": paired(episodes[f"{combined}|beta={b}"],
                                         episodes[f"{base}|beta={b}"], scopes=scopes)
                     for b in BETAS}
    paired_betas = {f"{m}: beta={b} vs beta=0": paired(episodes[f"{m}|beta={b}"],
                                                       episodes[f"{m}|beta=0.0"], scopes=scopes)
                    for m in MODELS for b in BETAS if b != 0.0}

    report = {
        "date": date.today().isoformat(),
        "protocol": ("ANALYSIS SWEEP on registered seeds (Phase 1 Step 5 in poe/PLAN.md), run "
                     "once; neither validation nor test; nothing selected or tuned from it"
                     if registered else "SCRATCH RUN with non-registered seeds; not a result"),
        "levels": LEVELS,
        "game": kwargs,
        "planner_seeds_per_level": [seeds[0], seeds[-1]],
        "episodes_per_level": args.episodes,
        "same_seeds_for_all_cells": True,
        "betas": list(BETAS),
        "fixed_planner_parameters": {"alpha": ALPHA, "alpha_c": ALPHA_C,
                                     "identical_for_both_models": True},
        "models": MODELS,
        "reward_head": DEFAULT_REWARD,
        "poe_sampling": {"guard_samples_per_action": args.guard_samples,
                         "seed": args.sampling_seed,
                         "environment_clones_used_for_poe_guards": False},
        "weights_refit": False,
        "runs": runs,
        "paired_combined_vs_batch02_by_beta": paired_models,
        "paired_beta_vs_beta0_by_model": paired_betas,
        "total_seconds": time.perf_counter() - started,
        "notes": [
            "only the world model differs between the two arms; alpha, alpha_c, guard samples, "
            "sampling seed, reward head and seeds are identical.",
            "paired comparisons share the initial state per (level, seed); trajectories diverge.",
            "each level has few distinct start configurations, so episodes are not independent.",
            "one expert fit per model and one PoE sampling seed.",
        ],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("saved", out)


if __name__ == "__main__":
    main()
