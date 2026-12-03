"""PoE prediction and planner evaluation on larger maps.

Run from maze_world/ with:
    python -m poe.evaluate_generalization

By default, the fitted PoE weights and planner parameters are loaded from Step 3/4 reports and
are not refit or retuned on the large maps. Optional planner-parameter overrides are explicitly
reported as map-adapted experiments, not strict zero-shot results. The 10x10 reward MLP is
replaced by an explicitly non-PoE rule reward because its input is fixed to 10x10.
"""

import argparse
import json
from datetime import date
from pathlib import Path

from poe.big_levels import register

LEVEL_INDICES = register()

from evaluate import evaluate as evaluate_episodes
from env_utils import collect_transitions
from game_config import env_kwargs
from learning.astar_agent import AStarAgent
from learning.planner import DepthOnePlanner, TrueDynamicsSimulator
from poe.framework import compute_samples, evaluate as evaluate_predictions, load_experts
from poe.simulator import (
    DEFAULT_EXPERTS,
    DEFAULT_FIT_REPORT,
    PoEWorldSimulator,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
POE_RESULTS = Path(__file__).parent / "results"
DEFAULT_TUNING_REPORT = POE_RESULTS / "step4_tuning.json"
DEFAULT_PARTNER_PARAMS = (
    PROJECT_ROOT / "results" / "planner_game2_tuning_fresh_aug_tuned_params.json"
)
LARGE_LEVEL_NAMES = ("Big15", "Big20", "Big20x2")


def _read_json(path):
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def _resolve_poe_parameters(tuned, alpha=None, beta=None, alpha_c=None):
    parameters = dict(tuned)
    overrides = {
        name: value
        for name, value in (
            ("alpha", alpha),
            ("beta", beta),
            ("alpha_c", alpha_c),
        )
        if value is not None
    }
    if any(value < 0 for value in overrides.values()):
        raise ValueError("planner parameter overrides must be non-negative")
    parameters.update(overrides)
    if overrides:
        source = "Step 4 tuning values with explicit large-map parameter overrides"
    else:
        source = "frozen Step 4 tuning report"
    return parameters, source, overrides


def _one_step_metrics(records, simulator, expert_file, levels):
    experts = load_experts(expert_file)
    samples_by_kind = compute_samples(records, experts, support=simulator.support)
    output = {}
    for kind, samples in samples_by_kind.items():
        metrics = evaluate_predictions(
            samples, simulator.models[kind][1], nu=simulator.nu)
        output[kind] = {
            "object_transitions": metrics["n"],
            "skipped_outside_support": samples.skipped_outside,
            "by_level": {
                name: metrics["per_level"].get(index, {"n": 0})
                for name, index in levels.items()
            },
        }
    return output


def _planner_result(agent, levels, seeds, kwargs):
    result = evaluate_episodes(
        agent, levels=list(levels.values()), seeds=seeds, env_kwargs=kwargs)
    return {
        "overall": result["overall"],
        "by_level": {
            name: result["by_level"][index]
            for name, index in levels.items()
        },
        "episodes": result["episodes"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--episodes-per-map", type=int, default=60)
    parser.add_argument(
        "--level", choices=LEVEL_INDICES,
        help="evaluate only this registered map instead of the default larger maps",
    )
    parser.add_argument("--transition-seed", type=int, default=74000)
    parser.add_argument("--planner-seed-start", type=int, default=75000)
    parser.add_argument("--guard-samples", type=int, default=8)
    parser.add_argument("--true-dynamics-samples", type=int, default=8)
    parser.add_argument("--sampling-seed", type=int, default=0)
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--beta", type=float)
    parser.add_argument("--alpha-c", type=float)
    parser.add_argument("--experts", default=DEFAULT_EXPERTS)
    parser.add_argument("--fit-report", default=str(DEFAULT_FIT_REPORT))
    parser.add_argument("--tuning-report", default=str(DEFAULT_TUNING_REPORT))
    parser.add_argument("--partner-params", default=str(DEFAULT_PARTNER_PARAMS))
    parser.add_argument("--out", default=str(POE_RESULTS / "step5_generalization.json"))
    args = parser.parse_args()
    if args.episodes_per_map < 1:
        raise ValueError("--episodes-per-map must be positive")
    if args.guard_samples < 1 or args.true_dynamics_samples < 1:
        raise ValueError("sample counts must be positive")
    out_path = Path(args.out)
    if out_path.exists():
        raise SystemExit(f"refusing to overwrite: {out_path}")

    level_names = (args.level,) if args.level else LARGE_LEVEL_NAMES
    levels = {name: LEVEL_INDICES[name] for name in level_names}
    kwargs = env_kwargs("v2")
    episode_count = args.episodes_per_map * len(levels)

    # This data is freshly collected on the large maps and used for evaluation only.
    print(
        f"Collecting {args.episodes_per_map} random-policy episodes per large map "
        "for one-step evaluation.",
        flush=True,
    )
    transition_records = collect_transitions(
        list(levels.values()), args.episodes_per_map,
        base_seed=args.transition_seed, env_kwargs=kwargs)

    simulator = PoEWorldSimulator(
        expert_file=args.experts,
        fit_report=args.fit_report,
        guard_samples=args.guard_samples,
        coin_reward=kwargs["coin_reward"],
        seed=args.sampling_seed,
        rule_based_reward=True,
    )
    one_step = _one_step_metrics(
        transition_records, simulator, args.experts, levels)

    poe_parameters, parameter_source, parameter_overrides = _resolve_poe_parameters(
        _read_json(args.tuning_report)["chosen"],
        alpha=args.alpha,
        beta=args.beta,
        alpha_c=args.alpha_c,
    )
    partner = _read_json(args.partner_params)
    true_parameters = partner["planner_parameters"]["true_dynamics"]
    planner_seeds = list(range(
        args.planner_seed_start, args.planner_seed_start + args.episodes_per_map))
    planners = {
        "poe": DepthOnePlanner(
            simulator, poe_parameters["alpha"], poe_parameters["beta"],
            seed=0, alpha_c=poe_parameters["alpha_c"]),
        "true_dynamics": DepthOnePlanner(
            TrueDynamicsSimulator(n_samples=args.true_dynamics_samples),
            true_parameters["alpha"], true_parameters["beta"],
            seed=0, alpha_c=true_parameters["alpha_c"]),
        "astar": AStarAgent(),
    }
    planner_results = {}
    for name, agent in planners.items():
        print(f"Evaluating {name} on {', '.join(levels)}.", flush=True)
        planner_results[name] = _planner_result(agent, levels, planner_seeds, kwargs)
        print(
            f"{name}: success={planner_results[name]['overall']['success_rate']:.3f}, "
            f"return={planner_results[name]['overall']['mean_reward']:.2f}",
            flush=True,
        )

    transition_ranges = {
        name: [
            args.transition_seed + i * args.episodes_per_map,
            args.transition_seed + (i + 1) * args.episodes_per_map - 1,
        ]
        for i, name in enumerate(levels)
    }
    report = {
        "date": date.today().isoformat(),
        "protocol": (
            "map-adapted planner-parameter evaluation; not strict zero-shot"
            if parameter_overrides
            else "zero-shot on larger maps; no fitting or tuning on these maps"
        ),
        "levels": levels,
        "game": kwargs,
        "episodes_per_map": args.episodes_per_map,
        "one_step_data": {
            "policy": "uniform random",
            "seed_ranges_by_level": transition_ranges,
            "total_transition_records": len(transition_records),
            "metrics": one_step,
        },
        "poe_model": {
            "expert_file": args.experts,
            "fit_report": args.fit_report,
            "weights_refit_on_test_maps": False,
            "support": simulator.support,
            "nu": simulator.nu,
            "guard_samples_per_action": args.guard_samples,
            "sampling_seed": args.sampling_seed,
        },
        "planner_evaluation": {
            "seed_range_per_map": [planner_seeds[0], planner_seeds[-1]],
            "same_seeds_for_all_agents": True,
            "poe_parameters": poe_parameters,
            "poe_parameter_source": parameter_source,
            "poe_parameter_overrides": parameter_overrides,
            "true_dynamics_parameters": true_parameters,
            "true_dynamics_samples": args.true_dynamics_samples,
            "reward": (
                "non-PoE rule: step cost, wall-bump penalty, coin reward; "
                "the 10x10 reward MLP is not used"
            ),
            "agents": planner_results,
        },
        "notes": [
            "PoE weights come from the 10x10 training report and are not refit on large maps.",
            (
                "Planner parameters are the frozen Step 4 validation selection."
                if not parameter_overrides
                else "Explicit planner overrides make this a map-adapted result, not a strict zero-shot result."
            ),
            "No MLP or Q-learning comparison is run because their inputs/tables are 10x10-specific.",
            "Per-map samples are one run; no repeated model fits or sampling seeds are measured.",
        ],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(
        "Step 5 zero-shot generalization:"
        if not parameter_overrides
        else "Step 5 map-adapted parameter evaluation:"
    )
    print(f"one-step records: {len(transition_records)}")
    print(f"planner episodes: {episode_count} per agent")
    print("saved", out_path)


if __name__ == "__main__":
    main()
