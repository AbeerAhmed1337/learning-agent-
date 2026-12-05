"""Tune the guard-proximity penalty for the TEMPO-weighted model planner."""

import argparse
import json
from datetime import date
from pathlib import Path

from evaluate import evaluate
from learning.planner import DepthOnePlanner, WorldModelSimulator
from learning.results_io import RESULTS_DIR, weights_path

ALPHA = 0.05
BETAS = (0.0, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0)
VALIDATION_START = 5_000
WORLD_VARIANT = "tempo_vdiff_ce_all_e30"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=30,
                        help="validation episodes per level")
    parser.add_argument("--out", default=str(RESULTS_DIR / "planner_beta_tempo_vdiff_search.json"))
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error("--episodes must be positive")

    model_path = weights_path(WORLD_VARIANT)
    if not model_path.exists():
        raise FileNotFoundError(f"world-model weights not found: {model_path}")
    output = Path(args.out)
    if output.exists():
        raise SystemExit(f"{output} already exists; not overwriting")

    seeds = list(range(VALIDATION_START, VALIDATION_START + args.episodes))
    rows = []
    for beta in BETAS:
        planner = DepthOnePlanner(
            WorldModelSimulator(WORLD_VARIANT, detector="rule"),
            alpha=ALPHA,
            beta=beta,
            seed=0,
        )
        result = evaluate(planner, seeds=seeds)
        row = {
            "alpha": ALPHA,
            "beta": beta,
            "overall": {
                key: result["overall"][key]
                for key in ("success_rate", "caught_rate", "timeout_rate", "mean_reward",
                            "mean_steps")
            },
            "by_level_success": {
                str(level): metrics["success_rate"]
                for level, metrics in result["by_level"].items()
            },
        }
        rows.append(row)
        overall = row["overall"]
        print(f"beta={beta:<5} success {overall['success_rate']:.3f} "
              f"caught {overall['caught_rate']:.3f} timeout {overall['timeout_rate']:.3f} "
              f"return {overall['mean_reward']:.2f} per-level "
              + " ".join(f"{rate:.2f}" for rate in row["by_level_success"].values()))

    best = sorted(rows, key=lambda row: (
        -row["overall"]["success_rate"],
        -row["overall"]["mean_reward"],
        row["beta"],
    ))[0]
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps({
        "date": date.today().isoformat(),
        "validation_seeds": [seeds[0], seeds[-1]],
        "episodes_per_level": args.episodes,
        "world_model": WORLD_VARIANT,
        "detector": "rule",
        "planner": "depth-1 world-model planner",
        "alpha_fixed": ALPHA,
        "beta_grid": list(BETAS),
        "selection_rule": "max success, then max mean return, then smaller beta",
        "rows": rows,
        "chosen": {"alpha": ALPHA, "beta": best["beta"]},
    }, indent=2) + "\n")
    print(f"\nCHOSEN on validation seeds: alpha={ALPHA}, beta={best['beta']}")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
