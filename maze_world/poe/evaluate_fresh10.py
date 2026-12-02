"""poe/evaluate_fresh10.py - strict zero-shot test on the unseen 10x10 layouts Fresh10A and Fresh10B.

Phase 1 Step 3 of the protocol in poe/PLAN.md. NO tuning and NO refitting happens here: every
learned number is read from a file that was produced on the training levels or on validation
seeds before this script existed.

Agents (all use the same seeds and the same environment settings):
  poe_batch03_plus_batch04  experts poe/experts/batch03_plus_batch04.py, fit
                            poe/results/batch03_plus_batch04_train_fit.json, planner parameters
                            from poe/results/phase1_batch03_plus_batch04_tuning.json
                            (validation seeds 12,100-12,199): alpha 0.05, beta 0.25, alpha_c 0.05
  poe_batch02               experts poe/experts/batch02.py, fit poe/results/step3_base_local_eval.json,
                            parameters from poe/results/step4_tuning.json (validation 12,000-12,029)
  mlp_planner_aug           the planner-augmented MLP world model, parameters from
                            results/planner_params_game_world_model_planner_aug.json
                            (validation 12,000-12,029)
  true_dynamics             the game's true dynamics (K = 8 samples), parameters from
                            results/planner_params_game.json (validation 5,000-5,029)
  astar                     the A* agent
  q_learning                not applicable: one table per training level
The learned planners use the reward head reward_done_v2_game2 (the maps are 10x10).

Test data (pre-registered): planner seeds 81,000-81,099 on each level; one-step transitions from
uniform-random play, base seed 81,500, 60 episodes per level. The pre-registered test is run once
and needs --confirm-test-run. With any other seeds the run is labelled a scratch smoke test and
its output must not go under poe/results/.

Run from maze_world/:
    python -m poe.evaluate_fresh10 --confirm-test-run --out poe/results/phase1_fresh10_zero_shot.json
"""

import argparse
import json
import time
from datetime import date
from pathlib import Path

from poe.big_levels import register

LEVEL_INDICES = register()      # must run before learning.planner is imported

import numpy as np
import torch

from env_utils import collect_transitions
from evaluate import evaluate as evaluate_episodes
from game_config import env_kwargs
from learning.astar_agent import AStarAgent
from learning.evaluate_world_model import _cells, _exact_match
from learning.planner import (
    DepthOnePlanner,
    LoggedAgent,
    TrueDynamicsSimulator,
    WorldModelSimulator,
)
from learning.results_io import weights_path
from learning.run_planner_depth1 import paired, summarize_logs
from learning.run_planner_game import tag_episodes
from learning.world_model import WorldModel, build_dataset
from poe.decision_metrics import (
    chaser_features,
    mlp_chaser_correct,
    poe_chaser_arrays,
    subset_masks,
    summarise,
)
from poe.framework import compute_samples, evaluate as evaluate_predictions, load_experts
from poe.simulator import DEFAULT_REWARD, PoEWorldSimulator

ROOT = Path(__file__).resolve().parents[1]
LEVEL_NAMES = ("Fresh10A", "Fresh10B")
TEST_PLANNER_START, TEST_EPISODES, TEST_TRANSITION_SEED, TRANSITION_EPISODES = 81000, 100, 81500, 60

POE_MODELS = {
    "poe_batch03_plus_batch04": {
        "experts": "poe/experts/batch03_plus_batch04.py",
        "fit_report": "poe/results/batch03_plus_batch04_train_fit.json",
        "params_file": "poe/results/phase1_batch03_plus_batch04_tuning.json",
    },
    "poe_batch02": {
        "experts": "poe/experts/batch02.py",
        "fit_report": "poe/results/step3_base_local_eval.json",
        "params_file": "poe/results/step4_tuning.json",
    },
}
MLP_WORLD = "uniform_ce_all_e30_game2_planner_aug"
MLP_PARAMS_FILE = "results/planner_params_game_world_model_planner_aug.json"
TRUE_DYNAMICS_PARAMS_FILE = "results/planner_params_game.json"
FROZEN_COMBINED = {"alpha": 0.05, "beta": 0.25, "alpha_c": 0.05}


def _read(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_parameters():
    """All planner parameters, read from the files that selected them (never tuned here)."""
    params, provenance = {}, {}
    for name, spec in POE_MODELS.items():
        tuning = _read(spec["params_file"])
        params[name] = tuning["chosen"]
        provenance[name] = {"file": spec["params_file"],
                            "validation_seeds": tuning["validation_seeds"],
                            "selection_rule": tuning["selection_rule"]}
    if params["poe_batch03_plus_batch04"] != FROZEN_COMBINED:
        raise SystemExit("the combined model's frozen parameters differ from the registered "
                         f"{FROZEN_COMBINED}: {params['poe_batch03_plus_batch04']}")
    mlp = _read(MLP_PARAMS_FILE)
    params["mlp_planner_aug"] = mlp["chosen"]["world_model"]
    provenance["mlp_planner_aug"] = {"file": MLP_PARAMS_FILE,
                                     "validation_seeds": mlp["validation_seeds"],
                                     "selection_rule": mlp["selection_rule"]}
    td = _read(TRUE_DYNAMICS_PARAMS_FILE)
    params["true_dynamics"] = td["chosen"]["true_dynamics"]
    provenance["true_dynamics"] = {"file": TRUE_DYNAMICS_PARAMS_FILE,
                                   "validation_seeds": td["validation_seeds"],
                                   "selection_rule": td["selection_rule"]}
    return params, provenance


def build_agents(params, kwargs, guard_samples, sampling_seed, true_dynamics_samples):
    agents = {}
    for name, spec in POE_MODELS.items():
        agents[name] = DepthOnePlanner(
            PoEWorldSimulator(expert_file=spec["experts"], fit_report=spec["fit_report"],
                              reward_variant=DEFAULT_REWARD, guard_samples=guard_samples,
                              coin_reward=kwargs["coin_reward"], seed=sampling_seed),
            params[name]["alpha"], params[name]["beta"], seed=0,
            alpha_c=params[name]["alpha_c"])
    agents["mlp_planner_aug"] = DepthOnePlanner(
        WorldModelSimulator(MLP_WORLD, DEFAULT_REWARD, detector="rule",
                            coin_reward=kwargs["coin_reward"]),
        params["mlp_planner_aug"]["alpha"], params["mlp_planner_aug"]["beta"], seed=0,
        alpha_c=params["mlp_planner_aug"]["alpha_c"])
    agents["true_dynamics"] = DepthOnePlanner(
        TrueDynamicsSimulator(n_samples=true_dynamics_samples),
        params["true_dynamics"]["alpha"], params["true_dynamics"]["beta"], seed=0,
        alpha_c=params["true_dynamics"]["alpha_c"])
    agents["astar"] = AStarAgent()
    return agents


def run_agent(name, agent, levels, seeds, kwargs):
    logged = LoggedAgent(agent, name)
    started = time.perf_counter()
    result = tag_episodes(evaluate_episodes(logged, levels=list(levels.values()), seeds=seeds,
                                            env_kwargs=kwargs), logged, name)
    return {
        "overall": result["overall"],
        "by_level": {n: result["by_level"][i] for n, i in levels.items()},
        "log_summary": summarize_logs(result["episodes"]),
        "wall_seconds": time.perf_counter() - started,
        "episodes": result["episodes"],
    }


def poe_one_step(records, spec, levels):
    simulator = PoEWorldSimulator(expert_file=spec["experts"], fit_report=spec["fit_report"],
                                  reward_variant=DEFAULT_REWARD,
                                  coin_reward=env_kwargs("v2")["coin_reward"])
    samples = compute_samples(records, load_experts(spec["experts"]), support=simulator.support)
    out = {}
    for kind, s in samples.items():
        m = evaluate_predictions(s, simulator.models[kind][1], nu=simulator.nu)
        out[kind] = {"n": m["n"], "top1": m["top1"], "nll": m["nll"],
                     "uniform_nll": m["uniform_nll"], "mean_prob_true": m["mean_prob_true"],
                     "skipped_outside_support": s.skipped_outside,
                     "by_level": {n: m["per_level"].get(i, {"n": 0}) for n, i in levels.items()}}
    return out


def mlp_one_step(records, variant, levels):
    """Exact-set accuracy as in learning/evaluate_world_model.py (top-k, k = true count)."""
    model = WorldModel(hidden_size=256)
    model.load_state_dict(torch.load(weights_path(variant), map_location="cpu"))
    model.eval()
    X, Y = build_dataset(records)
    with torch.no_grad():
        pred = model(X)
    level_ids = np.array([r["level"] for r in records])
    out = {}
    for kind, channel, method in (("player", 1, "argmax"), ("patrol", 2, "topk_set"),
                                  ("chaser", 5, "topk_set")):
        ok, _, applicable = _exact_match(method, _cells(pred, channel), _cells(Y, channel),
                                         _cells(X, channel, from_input=True))
        ok, applicable = ok.numpy(), applicable.numpy()
        entry = {}
        for scope, mask in (("overall", np.ones(len(records), bool)),
                            *[(n, level_ids == i) for n, i in levels.items()]):
            sel = mask & applicable
            entry[scope] = {"n": int(sel.sum()), "accuracy": float(ok[sel].mean()) if sel.any()
                            else None}
        out[kind] = entry
    return out


def chaser_subsets(records, levels):
    """Decision-relevant chaser top-1 on these transitions (same definitions as Step 1)."""
    feats = chaser_features(records)
    masks = subset_masks(feats)
    arrays, included = {}, []
    for name, spec in POE_MODELS.items():
        experts = [e for e in load_experts(spec["experts"]) if e.kind == "chaser"]
        correct, prob, inc, _ = poe_chaser_arrays(records, experts, spec["fit_report"])
        arrays[name] = (correct, prob)
        included.append(inc)
    for name, variant in (("mlp_base", "uniform_ce_all_e30_game2"), ("mlp_planner_aug", MLP_WORLD)):
        arrays[name] = (mlp_chaser_correct(records, feats, variant), None)
    stay = np.array([bool(f) and f["true_next"] == f["pos"] for f in feats])
    arrays["stay"] = (stay, None)
    common = masks["a_all_chaser_transitions"].copy()
    for inc in included:
        common &= inc
    return {key: {n: summarise(c, p, masks[key] & common) for n, (c, p) in arrays.items()}
            for key in masks}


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

    levels = {name: LEVEL_INDICES[name] for name in LEVEL_NAMES}
    kwargs = env_kwargs("v2")
    params, provenance = load_parameters()
    seeds = list(range(args.planner_seed_start, args.planner_seed_start + args.episodes))

    print("Collecting fresh random-play transitions for one-step metrics.", flush=True)
    records = collect_transitions(list(levels.values()), args.transition_episodes,
                                  base_seed=args.transition_seed, env_kwargs=kwargs)
    one_step = {
        "poe_batch03_plus_batch04": poe_one_step(records, POE_MODELS["poe_batch03_plus_batch04"],
                                                 levels),
        "poe_batch02": poe_one_step(records, POE_MODELS["poe_batch02"], levels),
        "mlp_base": mlp_one_step(records, "uniform_ce_all_e30_game2", levels),
        "mlp_planner_aug": mlp_one_step(records, MLP_WORLD, levels),
    }
    chaser = chaser_subsets(records, levels)
    print(f"one-step records: {len(records)}", flush=True)

    agents = build_agents(params, kwargs, args.guard_samples, args.sampling_seed,
                          args.true_dynamics_samples)
    results = {}
    for name, agent in agents.items():
        results[name] = run_agent(name, agent, levels, seeds, kwargs)
        o = results[name]["overall"]
        print(f"{name}: success={o['success_rate']:.3f} caught={o['caught_rate']:.3f} "
              f"timeout={o['timeout_rate']:.3f} return={o['mean_reward']:.2f} "
              f"({results[name]['wall_seconds']:.1f}s)", flush=True)

    scopes = (("overall", tuple(levels.values())),
              *[(name, (index,)) for name, index in levels.items()])
    comparisons = {}
    for ours in ("poe_batch03_plus_batch04", "poe_batch02"):
        for other in results:
            if other != ours:
                comparisons[f"{ours} vs {other}"] = paired(
                    results[ours]["episodes"], results[other]["episodes"], scopes=scopes)

    report = {
        "date": date.today().isoformat(),
        "protocol": ("test, pre-registered (Phase 1 protocol in poe/PLAN.md), run once; strict "
                     "zero-shot: no tuning, no refit" if is_test else
                     "SCRATCH SMOKE TEST with non-registered seeds; not a result"),
        "levels": levels,
        "game": kwargs,
        "planner_seeds_per_level": [seeds[0], seeds[-1]],
        "episodes_per_level": args.episodes,
        "same_seeds_for_all_agents": True,
        "one_step_data": {
            "policy": "uniform random", "base_seed": args.transition_seed,
            "episodes_per_level": args.transition_episodes, "records": len(records),
        },
        "frozen_parameters": params,
        "parameter_provenance": provenance,
        "poe_models": POE_MODELS,
        "mlp_world_model": MLP_WORLD,
        "reward_head": DEFAULT_REWARD,
        "poe_sampling": {"guard_samples_per_action": args.guard_samples,
                         "seed": args.sampling_seed,
                         "environment_clones_used_for_poe_guards": False},
        "weights_refit_on_these_maps": False,
        "planner_results": results,
        "one_step_metrics": one_step,
        "chaser_decision_subsets": chaser,
        "paired_comparisons": comparisons,
        "notes": [
            "q_learning: not applicable (one table per training level).",
            "paired comparisons share the initial state per (level, seed); trajectories diverge.",
            "PoE one-step top-1 uses each object's maximum-score cell with shared ties; the MLP's "
            "exact-set metric uses the true occupied-cell count (generous); k = 1 for the chaser.",
            "Each map has few distinct start configurations, so episodes are not independent.",
            "one expert fit per model and one PoE sampling seed.",
        ],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("saved", out)


if __name__ == "__main__":
    main()
