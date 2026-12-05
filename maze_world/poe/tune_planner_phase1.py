"""poe/tune_planner_phase1.py - Phase 1 planner-parameter selection on VALIDATION seeds only.

Selects (alpha, beta, alpha_c) for a PoE model on the 10x10 training levels using the
pre-registered rule of the Phase 1 protocol in poe/PLAN.md:
    highest overall success, then smaller alpha_c, then smaller beta.
(Mean return is NOT a tie-break; the Step 4 rule in poe/tune_planner.py used it.)

Safety: the script refuses any seed outside the Phase 1 validation range 12,100-12,199, so it
cannot be run on a test range by mistake. Test seeds (14,000-14,099, 81,000-81,099, 82,000+) are
never touched here. It reuses the evaluation helpers of poe/tune_planner.py unchanged.

Run from maze_world/:
    python -m poe.tune_planner_phase1 \
        --experts poe/experts/batch03_plus_batch04.py \
        --fit-report poe/results/batch03_plus_batch04_train_fit.json \
        --out poe/results/phase1_batch03_plus_batch04_tuning.json
"""

import argparse
import itertools
import json
import time
from datetime import date
from pathlib import Path

from evaluate import evaluate
from game_config import env_kwargs
from learning.planner import DepthOnePlanner
from poe.simulator import (
    DEFAULT_GUARD_SAMPLES,
    DEFAULT_REWARD,
    PoEWorldSimulator,
)
from poe.tune_planner import METRICS, parse_floats

VALIDATION_RANGE = (12100, 12199)
RULE = "max success, then smaller alpha_c, then smaller beta"


def select(rows):
    """Pre-registered rule: success (higher), then alpha_c (smaller), then beta (smaller)."""
    return sorted(
        rows,
        key=lambda row: (-row["overall"]["success_rate"], row["alpha_c"], row["beta"]),
    )[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--experts", required=True)
    parser.add_argument("--fit-report", required=True)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--betas", type=parse_floats, default=(0.0, 0.25, 0.5))
    parser.add_argument("--alpha-cs", type=parse_floats, default=(0.0, 0.05, 0.1))
    parser.add_argument("--episodes", type=int, default=100, help="validation episodes per level")
    parser.add_argument("--validation-start", type=int, default=VALIDATION_RANGE[0])
    parser.add_argument("--guard-samples", type=int, default=DEFAULT_GUARD_SAMPLES)
    parser.add_argument("--reward", default=DEFAULT_REWARD)
    parser.add_argument("--seed", type=int, default=0, help="PoE sampling seed")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    seeds = list(range(args.validation_start, args.validation_start + args.episodes))
    if args.episodes < 1 or seeds[0] < VALIDATION_RANGE[0] or seeds[-1] > VALIDATION_RANGE[1]:
        raise SystemExit(
            f"seeds {seeds[0]}-{seeds[-1]} are outside the Phase 1 validation range "
            f"{VALIDATION_RANGE[0]}-{VALIDATION_RANGE[1]}")
    if Path(args.out).exists():
        raise SystemExit(f"{args.out} already exists; choose a new name")

    kwargs = env_kwargs("v2")
    rows = []
    started = time.perf_counter()
    print("PoE Phase 1 planner selection (validation only):",
          {"validation_seeds": [seeds[0], seeds[-1]], "episodes_per_level": args.episodes,
           "experts": args.experts, "fit_report": args.fit_report}, flush=True)
    for beta, alpha_c in itertools.product(args.betas, args.alpha_cs):
        trial_start = time.perf_counter()
        simulator = PoEWorldSimulator(
            expert_file=args.experts,
            fit_report=args.fit_report,
            reward_variant=args.reward,
            guard_samples=args.guard_samples,
            coin_reward=kwargs["coin_reward"],
            seed=args.seed,
        )
        planner = DepthOnePlanner(simulator, args.alpha, beta, seed=0, alpha_c=alpha_c)
        result = evaluate(planner, seeds=seeds, env_kwargs=kwargs)
        row = {
            "alpha": args.alpha,
            "beta": beta,
            "alpha_c": alpha_c,
            "overall": {key: result["overall"][key] for key in METRICS},
            "by_level_success": {str(level): metrics["success_rate"]
                                 for level, metrics in result["by_level"].items()},
            "seconds": time.perf_counter() - trial_start,
        }
        rows.append(row)
        m = row["overall"]
        print(f"beta={beta:<5} alpha_c={alpha_c:<5} success={m['success_rate']:.3f} "
              f"caught={m['caught_rate']:.3f} timeout={m['timeout_rate']:.3f} "
              f"return={m['mean_reward']:.2f} per-level={list(row['by_level_success'].values())} "
              f"({row['seconds']:.1f}s)", flush=True)

    best = select(rows)
    top = max(r["overall"]["success_rate"] for r in rows)
    tied = [{"beta": r["beta"], "alpha_c": r["alpha_c"]} for r in rows
            if r["overall"]["success_rate"] == top]
    output = {
        "date": date.today().isoformat(),
        "protocol": "validation (Phase 1 protocol in poe/PLAN.md); no test seed is used",
        "game": {"patrol_random_p": kwargs["patrol_random_p"],
                 "coin_reward": kwargs["coin_reward"]},
        "levels": "the three 10x10 training levels",
        "validation_seeds": [seeds[0], seeds[-1]],
        "episodes_per_level": args.episodes,
        "grid": {"alpha": args.alpha, "beta": list(args.betas), "alpha_c": list(args.alpha_cs)},
        "selection_rule": RULE,
        "planner": "depth-1, tie-break seed 0; PoE sampling reseeded per episode",
        "simulator": {
            "type": "PoEWorldSimulator",
            "expert_file": args.experts,
            "fit_report": args.fit_report,
            "support": "from fit report",
            "reward_head": args.reward,
            "guard_samples": args.guard_samples,
            "sampling_seed": args.seed,
            "guards_are_sampled_from_poe": True,
            "environment_clones_used_for_guards": False,
        },
        "rows": rows,
        "configurations_tied_on_top_success": tied,
        "chosen": {"alpha": best["alpha"], "beta": best["beta"], "alpha_c": best["alpha_c"]},
        "total_seconds": time.perf_counter() - started,
        "notes": [
            "one fitted expert pool and one sampling seed",
            "validation seeds are not used in any final evaluation",
        ],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"TIED ON TOP SUCCESS ({top:.3f}): {tied}")
    print(f"CHOSEN: {output['chosen']}")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
