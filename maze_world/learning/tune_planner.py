"""Choose alpha and beta for the depth-1 planner. TRUE-DYNAMICS planner only.

The search uses VALIDATION seeds (5000 .. 5000+episodes-1, the same range q_learning.py
uses for validation), never the evaluation seeds 10000+. The winning values are then
FROZEN and used unchanged for every simulator.

Selection: highest overall success rate; ties broken by higher mean return, then
smaller alpha, then smaller beta. All grid points are saved, so a reader can see how
flat or noisy the search is (90 episodes per point, one tie-break seed).

Run from the maze_world directory:
    python -m learning.tune_planner
Writes results/planner_alpha_beta_search.json; refuses to overwrite it.
"""

import argparse
import itertools
import json
from datetime import date

from evaluate import evaluate
from learning.planner import DepthOnePlanner, TrueDynamicsSimulator
from learning.results_io import RESULTS_DIR

ALPHAS = (0.05, 0.1, 0.25, 0.5, 1.0)
BETAS = (0.0, 0.5, 2.0, 5.0)
VAL_START = 5000


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=30, help="validation episodes per level")
    parser.add_argument("--out", default=str(RESULTS_DIR / "planner_alpha_beta_search.json"))
    args = parser.parse_args()

    from pathlib import Path
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} already exists; not overwriting")

    seeds = list(range(VAL_START, VAL_START + args.episodes))
    rows = []
    for alpha, beta in itertools.product(ALPHAS, BETAS):
        planner = DepthOnePlanner(TrueDynamicsSimulator(), alpha, beta, seed=0)
        res = evaluate(planner, seeds=seeds)
        row = {"alpha": alpha, "beta": beta,
               "overall": {k: res["overall"][k] for k in
                           ("success_rate", "caught_rate", "timeout_rate", "mean_reward",
                            "mean_steps")},
               "by_level_success": {str(l): m["success_rate"] for l, m in res["by_level"].items()}}
        rows.append(row)
        o = row["overall"]
        print(f"alpha={alpha:<5} beta={beta:<4} success {o['success_rate']:.3f} "
              f"caught {o['caught_rate']:.3f} timeout {o['timeout_rate']:.3f} "
              f"return {o['mean_reward']:7.2f}  per-level success "
              + " ".join(f"{v:.2f}" for v in row["by_level_success"].values()))

    best = sorted(rows, key=lambda r: (-r["overall"]["success_rate"], -r["overall"]["mean_reward"],
                                       r["alpha"], r["beta"]))[0]
    print(f"\nCHOSEN (frozen for all planners): alpha={best['alpha']}, beta={best['beta']}")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({
        "date": date.today().isoformat(),
        "validation_seeds": [seeds[0], seeds[-1]],
        "episodes_per_level": args.episodes,
        "planner": "depth-1, true dynamics (env.clone), tie-break seed 0",
        "grid": {"alpha": list(ALPHAS), "beta": list(BETAS)},
        "selection_rule": "max success, then max mean return, then smaller alpha, then smaller beta",
        "rows": rows,
        "chosen": {"alpha": best["alpha"], "beta": best["beta"]},
    }, indent=2) + "\n")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
