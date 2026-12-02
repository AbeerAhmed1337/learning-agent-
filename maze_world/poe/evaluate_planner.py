"""Evaluate the tuned PoE planner against the Step 4 baselines."""

import argparse
import json
import time
from datetime import date
from pathlib import Path

from evaluate import evaluate
from game_config import env_kwargs
from learning.astar_agent import AStarAgent
from learning.planner import (
    DepthOnePlanner,
    LoggedAgent,
    TrueDynamicsSimulator,
    WorldModelSimulator,
)
from learning.run_planner_game import (
    evaluate_q_learning,
    paired,
    summarize_logs,
    tag_episodes,
)
from learning.results_io import RESULTS_DIR
from poe.simulator import (
    DEFAULT_EXPERTS,
    DEFAULT_FIT_REPORT,
    DEFAULT_GUARD_SAMPLES,
    DEFAULT_REWARD,
    PoEWorldSimulator,
)


def parse_ints(text):
    return tuple(int(value) for value in text.split(","))


def _result_for_agent(name, agent, seeds, kwargs):
    logged = LoggedAgent(agent, name)
    started = time.perf_counter()
    result = tag_episodes(
        evaluate(logged, seeds=seeds, env_kwargs=kwargs), logged, name)
    result["wall_seconds"] = time.perf_counter() - started
    result["log_summary"] = summarize_logs(result["episodes"])
    return result


def _build_agents(args, params, kwargs):
    agents = {
        "poe": DepthOnePlanner(
            PoEWorldSimulator(
                expert_file=args.experts,
                fit_report=args.fit_report,
                reward_variant=args.reward,
                guard_samples=args.guard_samples,
                coin_reward=kwargs["coin_reward"],
                seed=args.sampling_seed,
            ),
            params["poe"]["alpha"],
            params["poe"]["beta"],
            seed=0,
            alpha_c=params["poe"]["alpha_c"],
        ),
        "mlp_planner_aug": DepthOnePlanner(
            WorldModelSimulator(
                args.mlp_world,
                args.reward,
                detector="rule",
                coin_reward=kwargs["coin_reward"],
            ),
            params["mlp_planner_aug"]["alpha"],
            params["mlp_planner_aug"]["beta"],
            seed=0,
            alpha_c=params["mlp_planner_aug"]["alpha_c"],
        ),
        "true_dynamics": DepthOnePlanner(
            TrueDynamicsSimulator(n_samples=args.true_dynamics_samples),
            params["true_dynamics"]["alpha"],
            params["true_dynamics"]["beta"],
            seed=0,
            alpha_c=params["true_dynamics"]["alpha_c"],
        ),
        "astar": AStarAgent(),
    }
    return agents


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--eval-starts", type=parse_ints, default=(10000, 13000))
    parser.add_argument("--episodes", type=int, default=100, help="episodes per level")
    parser.add_argument("--tuning-report", default=str(
        RESULTS_DIR.parent / "poe" / "results" / "step4_tuning.json"))
    parser.add_argument("--partner-params", default=str(
        RESULTS_DIR / "planner_game2_tuning_fresh_aug_tuned_params.json"))
    parser.add_argument("--mlp-world", default="uniform_ce_all_e30_game2_planner_aug")
    parser.add_argument("--experts", default=DEFAULT_EXPERTS)
    parser.add_argument("--fit-report", default=DEFAULT_FIT_REPORT)
    parser.add_argument("--reward", default=DEFAULT_REWARD)
    parser.add_argument("--guard-samples", type=int, default=DEFAULT_GUARD_SAMPLES)
    parser.add_argument("--sampling-seed", type=int, default=0)
    parser.add_argument("--true-dynamics-samples", type=int, default=8)
    parser.add_argument("--out-dir", default=str(
        RESULTS_DIR.parent / "poe" / "results"))
    args = parser.parse_args()
    if args.episodes < 1:
        raise ValueError("--episodes must be positive")
    if not args.eval_starts:
        raise ValueError("--eval-starts must contain at least one seed")
    if len(set(args.eval_starts)) != len(args.eval_starts):
        raise ValueError("--eval-starts must not contain duplicates")
    out_dir = Path(args.out_dir)
    outputs = [out_dir / f"step4_eval_{start}.json" for start in args.eval_starts]
    existing = [str(path) for path in outputs if path.exists()]
    if existing:
        raise SystemExit(f"refusing to overwrite: {', '.join(existing)}")

    tuning = json.loads(Path(args.tuning_report).read_text(encoding="utf-8"))
    partner = json.loads(Path(args.partner_params).read_text(encoding="utf-8"))
    params = {
        "poe": tuning["chosen"],
        "mlp_planner_aug": partner["planner_parameters"]["world_model"],
        "true_dynamics": partner["planner_parameters"]["true_dynamics"],
    }
    kwargs = env_kwargs("v2")
    for seed_start, out_path in zip(args.eval_starts, outputs):
        seeds = list(range(seed_start, seed_start + args.episodes))
        print(f"\nEvaluation seeds {seeds[0]}-{seeds[-1]} per level")
        agents = _build_agents(args, params, kwargs)
        results = {}
        for name, agent in agents.items():
            result = _result_for_agent(name, agent, seeds, kwargs)
            results[name] = result
            print(
                f"{name}: success={result['overall']['success_rate']:.3f}, "
                f"caught={result['overall']['caught_rate']:.3f}, "
                f"timeout={result['overall']['timeout_rate']:.3f}, "
                f"return={result['overall']['mean_reward']:.2f} "
                f"({result['wall_seconds']:.1f}s)",
                flush=True,
            )
        results["q_learning"] = evaluate_q_learning(seeds, kwargs)
        print(
            f"q_learning: success={results['q_learning']['overall']['success_rate']:.3f}, "
            f"caught={results['q_learning']['overall']['caught_rate']:.3f}, "
            f"timeout={results['q_learning']['overall']['timeout_rate']:.3f}, "
            f"return={results['q_learning']['overall']['mean_reward']:.2f}",
            flush=True,
        )
        comparisons = {
            f"poe vs {name}": paired(results["poe"]["episodes"], result["episodes"])
            for name, result in results.items()
            if name != "poe"
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({
            "date": date.today().isoformat(),
            "game": kwargs,
            "eval_seeds": [seeds[0], seeds[-1]],
            "episodes_per_level": args.episodes,
            "validation_seeds": tuning["validation_seeds"],
            "planner_parameters": params,
            "world_model_baseline": args.mlp_world,
            "reward_head": args.reward,
            "poe_sampling": {
                "guard_samples_per_action": args.guard_samples,
                "seed": args.sampling_seed,
                "environment_clones_used_for_poe_guards": False,
            },
            "results": {
                name: {
                    "overall": result["overall"],
                    "by_level": {str(level): metrics
                                 for level, metrics in result["by_level"].items()},
                    "log_summary": result.get("log_summary"),
                    "wall_seconds": result.get("wall_seconds"),
                    "episodes": result["episodes"],
                }
                for name, result in results.items()
            },
            "poe_paired_comparisons": comparisons,
            "notes": [
                "same evaluation seeds and environment settings for every agent",
                "the PoE guard futures are sampled from fitted PoE distributions",
                "the MLP world-model baseline uses the partner's retuned planner parameters",
                "Q-learning uses the saved greedy v2 agent for each level",
                "paired comparisons share initial level/seed states; trajectories diverge",
            ],
        }, indent=2) + "\n", encoding="utf-8")
        print(f"Saved {out_path}")

    print("\nComplete. PoE tuning used validation seeds "
          f"{tuning['validation_seeds'][0]}-{tuning['validation_seeds'][1]}; "
          "evaluation data is saved separately.")


if __name__ == "__main__":
    main()
