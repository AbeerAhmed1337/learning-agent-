"""poe/evaluate_final10.py - the pre-registered final test on the three 10x10 training levels.

Phase 1 protocol in poe/PLAN.md ("10x10 final test"). NO tuning and NO refitting happens here:
every learned number is read from the same files as in poe/evaluate_fresh10.py (whose helper
functions are imported unchanged), so the frozen-parameter sources are identical.

Agents (same seeds and environment settings for all):
  poe_batch03_plus_batch04   experts poe/experts/batch03_plus_batch04.py, fit
                             poe/results/batch03_plus_batch04_train_fit.json, parameters from
                             poe/results/phase1_batch03_plus_batch04_tuning.json
                             (validation 12,100-12,199): alpha 0.05, beta 0.25, alpha_c 0.05
  poe_batch02                experts poe/experts/batch02.py, fit poe/results/step3_base_local_eval.json,
                             parameters from poe/results/step4_tuning.json (validation 12,000-12,029)
  mlp_planner_aug            planner-augmented MLP world model, parameters from
                             results/planner_params_game_world_model_planner_aug.json
  true_dynamics              the game's true dynamics (K = 8), results/planner_params_game.json
  astar                      the A* agent
  q_learning                 the saved greedy v2 Q agent of each level (one table per level)
The learned planners use the reward head reward_done_v2_game2.

Levels: Courtyard, Warrens, Gauntlet (indices 0, 1, 2). These are the TRAINING levels, so this is
not a zero-shot test: the world models were fitted on them (other seeds) and the Q tables were
trained on them.

Test data (pre-registered): planner seeds 14,000-14,099 on each level; one-step transitions from
uniform-random play, base seed 14,500, 60 episodes per level. The registered test is run once and
needs --confirm-test-run. With any other seeds the run is a scratch smoke test and its output must
not go under poe/results/.

Run from maze_world/:
    python -m poe.evaluate_final10 --confirm-test-run --out poe/results/phase1_final10_test.json
"""

import argparse
import json
from datetime import date
from pathlib import Path

from poe.evaluate_fresh10 import (
    FROZEN_COMBINED,
    MLP_WORLD,
    POE_MODELS,
    build_agents,
    chaser_subsets,
    load_parameters,
    mlp_one_step,
    poe_one_step,
    run_agent,
)

from env_utils import collect_transitions
from game_config import env_kwargs
from learning.run_planner_depth1 import paired
from learning.run_planner_game import evaluate_q_learning
from poe.simulator import DEFAULT_REWARD

ROOT = Path(__file__).resolve().parents[1]
LEVELS = {"Courtyard": 0, "Warrens": 1, "Gauntlet": 2}
TEST_PLANNER_START, TEST_EPISODES, TEST_TRANSITION_SEED, TRANSITION_EPISODES = 14000, 100, 14500, 60


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--confirm-test-run", action="store_true",
                        help="required for the pre-registered test seeds (run once)")
    parser.add_argument("--planner-seed-start", type=int, default=TEST_PLANNER_START)
    parser.add_argument("--episodes", type=int, default=TEST_EPISODES, help="per level")
    parser.add_argument("--transition-seed", type=int, default=TEST_TRANSITION_SEED)
    parser.add_argument("--transition-episodes", type=int, default=TRANSITION_EPISODES)
    parser.add_argument("--guard-samples", type=int, default=8)
    parser.add_argument("--true-dynamics-samples", type=int, default=8)
    parser.add_argument("--sampling-seed", type=int, default=0)
    args = parser.parse_args()

    is_test = (args.planner_seed_start, args.episodes, args.transition_seed,
               args.transition_episodes) == (TEST_PLANNER_START, TEST_EPISODES,
                                             TEST_TRANSITION_SEED, TRANSITION_EPISODES)
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} already exists; choose a new name")
    if is_test and not args.confirm_test_run:
        raise SystemExit("these are the pre-registered test seeds; add --confirm-test-run to "
                         "run them (once)")
    if not is_test and out.resolve().is_relative_to((ROOT / "poe" / "results").resolve()):
        raise SystemExit("a run with non-registered seeds is a scratch smoke test; write its "
                         "output outside poe/results/")

    kwargs = env_kwargs("v2")
    params, provenance = load_parameters()
    seeds = list(range(args.planner_seed_start, args.planner_seed_start + args.episodes))

    print("Collecting fresh random-play transitions for one-step metrics.", flush=True)
    records = collect_transitions(list(LEVELS.values()), args.transition_episodes,
                                  base_seed=args.transition_seed, env_kwargs=kwargs)
    one_step = {
        "poe_batch03_plus_batch04": poe_one_step(records, POE_MODELS["poe_batch03_plus_batch04"],
                                                 LEVELS),
        "poe_batch02": poe_one_step(records, POE_MODELS["poe_batch02"], LEVELS),
        "mlp_base": mlp_one_step(records, "uniform_ce_all_e30_game2", LEVELS),
        "mlp_planner_aug": mlp_one_step(records, MLP_WORLD, LEVELS),
    }
    chaser = chaser_subsets(records, LEVELS)
    print(f"one-step records: {len(records)}", flush=True)

    agents = build_agents(params, kwargs, args.guard_samples, args.sampling_seed,
                          args.true_dynamics_samples)
    results = {}
    for name, agent in agents.items():
        results[name] = run_agent(name, agent, LEVELS, seeds, kwargs)
        o = results[name]["overall"]
        print(f"{name}: success={o['success_rate']:.3f} caught={o['caught_rate']:.3f} "
              f"timeout={o['timeout_rate']:.3f} return={o['mean_reward']:.2f} "
              f"({results[name]['wall_seconds']:.1f}s)", flush=True)

    q = evaluate_q_learning(seeds, kwargs)
    results["q_learning"] = {
        "overall": q["overall"],
        "by_level": {name: q["by_level"][index] for name, index in LEVELS.items()},
        "log_summary": q["log_summary"],
        "unseen_state_stats": q["unseen_state_stats"],
        "source_files": q["source_files"],
        "wall_seconds": q["wall_seconds"],
        "episodes": q["episodes"],
    }
    o = results["q_learning"]["overall"]
    print(f"q_learning: success={o['success_rate']:.3f} caught={o['caught_rate']:.3f} "
          f"timeout={o['timeout_rate']:.3f} return={o['mean_reward']:.2f} "
          f"({results['q_learning']['wall_seconds']:.1f}s)", flush=True)

    scopes = (("overall", tuple(LEVELS.values())),
              *[(name, (index,)) for name, index in LEVELS.items()])
    comparisons = {}
    for ours in ("poe_batch03_plus_batch04", "poe_batch02"):
        for other in results:
            if other != ours:
                comparisons[f"{ours} vs {other}"] = paired(
                    results[ours]["episodes"], results[other]["episodes"], scopes=scopes)

    report = {
        "date": date.today().isoformat(),
        "protocol": ("test, pre-registered (Phase 1 protocol in poe/PLAN.md), run once; training "
                     "levels, so NOT zero-shot; no tuning, no refit" if is_test else
                     "SCRATCH SMOKE TEST with non-registered seeds; not a result"),
        "levels": LEVELS,
        "game": kwargs,
        "planner_seeds_per_level": [seeds[0], seeds[-1]],
        "episodes_per_level": args.episodes,
        "same_seeds_for_all_agents": True,
        "one_step_data": {
            "policy": "uniform random", "base_seed": args.transition_seed,
            "episodes_per_level": args.transition_episodes, "records": len(records),
        },
        "frozen_parameters": params,
        "registered_combined_parameters": FROZEN_COMBINED,
        "parameter_provenance": provenance,
        "poe_models": POE_MODELS,
        "mlp_world_model": MLP_WORLD,
        "reward_head": DEFAULT_REWARD,
        "poe_sampling": {"guard_samples_per_action": args.guard_samples,
                         "seed": args.sampling_seed,
                         "environment_clones_used_for_poe_guards": False},
        "weights_refit_on_these_levels": False,
        "planner_results": results,
        "one_step_metrics": one_step,
        "chaser_decision_subsets": chaser,
        "paired_comparisons": comparisons,
        "notes": [
            "training levels: world models were fitted on them (other seeds) and the Q tables "
            "were trained on them; not a generalization result.",
            "paired comparisons share the initial state per (level, seed); trajectories diverge.",
            "PoE one-step top-1 uses each object's maximum-score cell with shared ties; the MLP's "
            "exact-set metric uses the true occupied-cell count (generous); k = 1 for the chaser.",
            "Each level has few distinct start configurations, so episodes are not independent.",
            "one expert fit per model and one PoE sampling seed.",
        ],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("saved", out)


if __name__ == "__main__":
    main()
