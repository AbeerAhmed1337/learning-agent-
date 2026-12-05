"""Tune the PoE depth-one planner on the Step 4 validation seeds."""

import argparse
import itertools
import json
import time
from datetime import date
from pathlib import Path

from evaluate import evaluate
from game_config import env_kwargs
from learning.planner import DepthOnePlanner
from learning.results_io import RESULTS_DIR
from poe.simulator import (
    DEFAULT_EXPERTS,
    DEFAULT_FIT_REPORT,
    DEFAULT_GUARD_SAMPLES,
    DEFAULT_REWARD,
    PoEWorldSimulator,
)

VAL_START = 12000
METRICS = (
    "success_rate",
    "caught_rate",
    "timeout_rate",
    "mean_reward",
    "mean_coins",
    "mean_steps",
)


def parse_floats(text):
    return tuple(float(value) for value in text.split(","))


def select(rows):
    return sorted(
        rows,
        key=lambda row: (
            -row["overall"]["success_rate"],
            -row["overall"]["mean_reward"],
            row["beta"],
            row["alpha_c"],
        ),
    )[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--betas", type=parse_floats, default=(0.0, 0.25, 0.5))
    parser.add_argument("--alpha-cs", type=parse_floats, default=(0.0, 0.05, 0.1))
    parser.add_argument("--episodes", type=int, default=30, help="validation episodes per level")
    parser.add_argument("--validation-start", type=int, default=VAL_START)
    parser.add_argument("--guard-samples", type=int, default=DEFAULT_GUARD_SAMPLES)
    parser.add_argument("--experts", default=DEFAULT_EXPERTS)
    parser.add_argument("--fit-report", default=DEFAULT_FIT_REPORT)
    parser.add_argument("--reward", default=DEFAULT_REWARD)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=str(RESULTS_DIR.parent / "poe" / "results"
                                             / "step4_tuning.json"))
    args = parser.parse_args()
    if args.episodes < 1:
        raise ValueError("--episodes must be positive")
    if not args.betas or not args.alpha_cs:
        raise ValueError("--betas and --alpha-cs must each contain at least one value")
    if Path(args.out).exists():
        raise SystemExit(f"{args.out} already exists; choose a new name")

    kwargs = env_kwargs("v2")
    seeds = list(range(args.validation_start, args.validation_start + args.episodes))
    rows = []
    started = time.perf_counter()
    print(
        "PoE planner tuning:",
        {"game": kwargs, "validation_seeds": [seeds[0], seeds[-1]],
         "episodes_per_level": args.episodes, "guard_samples": args.guard_samples},
    )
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
        planner = DepthOnePlanner(
            simulator, args.alpha, beta, seed=0, alpha_c=alpha_c)
        result = evaluate(planner, seeds=seeds, env_kwargs=kwargs)
        row = {
            "alpha": args.alpha,
            "beta": beta,
            "alpha_c": alpha_c,
            "overall": {key: result["overall"][key] for key in METRICS},
            "by_level_success": {
                str(level): metrics["success_rate"]
                for level, metrics in result["by_level"].items()
            },
            "seconds": time.perf_counter() - trial_start,
        }
        rows.append(row)
        metrics = row["overall"]
        print(
            f"beta={beta:<5} alpha_c={alpha_c:<5} "
            f"success={metrics['success_rate']:.3f} "
            f"caught={metrics['caught_rate']:.3f} "
            f"timeout={metrics['timeout_rate']:.3f} "
            f"return={metrics['mean_reward']:.2f} "
            f"per-level={list(row['by_level_success'].values())} "
            f"({row['seconds']:.1f}s)",
            flush=True,
        )

    best = select(rows)
    output = {
        "date": date.today().isoformat(),
        "game": {
            "patrol_random_p": kwargs["patrol_random_p"],
            "coin_reward": kwargs["coin_reward"],
        },
        "validation_seeds": [seeds[0], seeds[-1]],
        "episodes_per_level": args.episodes,
        "grid": {"alpha": args.alpha, "beta": list(args.betas),
                 "alpha_c": list(args.alpha_cs)},
        "selection_rule": (
            "max success, then max mean return, then smaller beta, then smaller alpha_c"
        ),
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
        "chosen": {
            "alpha": best["alpha"],
            "beta": best["beta"],
            "alpha_c": best["alpha_c"],
        },
        "total_seconds": time.perf_counter() - started,
        "notes": [
            "one fitted expert pool and one sampling seed",
            "validation seeds are not used in final evaluation",
            "the MLP's true-k decoding metric does not apply to this planner",
        ],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"CHOSEN: {output['chosen']}")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
