"""Tune the depth-1 planner for the game, separately for each simulator.

Two planners are tuned on their own:
    true_dynamics   TrueDynamicsSimulator with K = --samples clones per action (default 8; with
                    random patrol steps one clone is only one sample of the future)
    world_model     WorldModelSimulator(--world, --reward, detector "rule")
Leaf score (see learning/planner.py):
    exit +10 / caught -10 replace the reward; otherwise
    reward - alpha * BFS distance to the exit - beta * guards within distance 1
           - alpha_c * BFS distance to the nearest remaining coin
Grid: beta in --betas x alpha_c in --alpha-cs, alpha fixed (--alpha, default 0.05).
Episodes: VALIDATION seeds 5,000 ... 5,000 + --episodes - 1 on every level (default 30 per level),
the same seeds for every grid point; never the evaluation seeds 10,000+. The game is created with
game_config.env_kwargs("v2") and passed to evaluate().
Selection per simulator: highest overall success rate, then highest mean return, then smaller
beta, then smaller alpha_c. Every grid row is saved.

Run from the maze_world directory:
    python -m learning.tune_planner_game
Writes results/planner_params_game.json; refuses to overwrite it. With --only <simulator> only that
simulator is tuned and the default file is results/planner_params_game_<simulator>.json (so the two
can be run one after the other); learning.run_planner_game reads either.
"""

import argparse
import itertools
import json
import time
from datetime import date
from pathlib import Path

from evaluate import evaluate
from game_config import env_kwargs
from learning.planner import DepthOnePlanner, TrueDynamicsSimulator, WorldModelSimulator
from learning.results_io import RESULTS_DIR

SIMULATORS = ("true_dynamics", "world_model")
VAL_START = 5000
METRICS = ("success_rate", "caught_rate", "timeout_rate", "mean_reward", "mean_coins", "mean_steps")


def parse_floats(text):
    return tuple(float(x) for x in text.split(","))


def make_planner(simulator, args, beta, alpha_c, kwargs):
    if simulator == "true_dynamics":
        sim = TrueDynamicsSimulator(n_samples=args.samples)
    else:
        sim = WorldModelSimulator(args.world, args.reward, detector="rule",
                                  coin_reward=kwargs["coin_reward"])
    return DepthOnePlanner(sim, args.alpha, beta, seed=0, alpha_c=alpha_c)


def select(rows):
    """Success, then mean return, then smaller beta, then smaller alpha_c."""
    return sorted(rows, key=lambda r: (-r["overall"]["success_rate"], -r["overall"]["mean_reward"],
                                       r["beta"], r["alpha_c"]))[0]


def tune_one(simulator, args, seeds, kwargs):
    rows = []
    started = time.perf_counter()
    for beta, alpha_c in itertools.product(args.betas, args.alpha_cs):
        t0 = time.perf_counter()
        planner = make_planner(simulator, args, beta, alpha_c, kwargs)
        res = evaluate(planner, seeds=seeds, env_kwargs=kwargs)
        row = {"alpha": args.alpha, "beta": beta, "alpha_c": alpha_c,
               "overall": {k: res["overall"][k] for k in METRICS},
               "by_level_success": {str(l): m["success_rate"] for l, m in res["by_level"].items()},
               "seconds": time.perf_counter() - t0}
        rows.append(row)
        o = row["overall"]
        print(f"  [{simulator}] beta={beta:<5} alpha_c={alpha_c:<5} success {o['success_rate']:.3f} "
              f"caught {o['caught_rate']:.3f} timeout {o['timeout_rate']:.3f} return "
              f"{o['mean_reward']:6.2f} coins {o['mean_coins']:.2f}  per-level success "
              + " ".join(f"{v:.2f}" for v in row["by_level_success"].values())
              + f"  ({row['seconds']:.0f}s)", flush=True)
    best = select(rows)
    print(f"CHOSEN for {simulator}: alpha={best['alpha']}, beta={best['beta']}, "
          f"alpha_c={best['alpha_c']}  (tuning took {time.perf_counter() - started:.0f}s)")
    return rows, best


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--betas", type=parse_floats, default=(0.0, 0.25, 0.5))
    parser.add_argument("--alpha-cs", type=parse_floats, default=(0.0, 0.05, 0.1))
    parser.add_argument("--episodes", type=int, default=30, help="validation episodes per level")
    parser.add_argument("--validation-start", type=int, default=VAL_START,
                        help="first validation seed (default: 5000)")
    parser.add_argument("--samples", type=int, default=8,
                        help="K: clones per action for the true-dynamics planner")
    parser.add_argument("--world", default="uniform_ce_all_e30_game2")
    parser.add_argument("--reward", default="reward_done_v2_game2")
    parser.add_argument("--only", choices=SIMULATORS, default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    default_name = ("planner_params_game.json" if args.only is None
                    else f"planner_params_game_{args.only}.json")
    out = Path(args.out) if args.out else RESULTS_DIR / default_name
    if out.exists():
        raise SystemExit(f"{out} already exists; not overwriting")

    kwargs = env_kwargs("v2")
    seeds = list(range(args.validation_start, args.validation_start + args.episodes))
    print("game:", {"patrol_random_p": kwargs["patrol_random_p"],
                    "coin_reward": kwargs["coin_reward"]}, "| validation seeds",
          f"{seeds[0]}-{seeds[-1]} per level")
    result = {}
    for simulator in (SIMULATORS if args.only is None else (args.only,)):
        rows, best = tune_one(simulator, args, seeds, kwargs)
        result[simulator] = {"rows": rows, "chosen": {
            "alpha": best["alpha"], "beta": best["beta"], "alpha_c": best["alpha_c"]}}

    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({
        "date": date.today().isoformat(),
        "game": {"patrol_random_p": kwargs["patrol_random_p"], "coin_reward": kwargs["coin_reward"]},
        "validation_seeds": [seeds[0], seeds[-1]], "episodes_per_level": args.episodes,
        "grid": {"alpha": args.alpha, "beta": list(args.betas), "alpha_c": list(args.alpha_cs)},
        "selection_rule": "max success, then max mean return, then smaller beta, then smaller "
                          "alpha_c",
        "planner": "depth-1, tie-break seed 0 (reseeded per episode)",
        "simulators": {
            "true_dynamics": f"env.clone(), K = {args.samples} clones per action, mean score",
            "world_model": f"{args.world} + {args.reward}, detector rule"},
        "true_dynamics_samples": args.samples,
        "world_model": {"world": args.world, "reward_head": args.reward},
        "results": result,
        "chosen": {s: r["chosen"] for s, r in result.items()},
        "notes": ["one model seed per world model / reward head; one tie-break seed",
                  "the detector v2_or_rule uses the parameters tuned with the rule detector"],
    }, indent=2) + "\n")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
