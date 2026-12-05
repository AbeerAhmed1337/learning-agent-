"""Measure autoregressive multi-step PoE prediction error on held-out transitions.

The PoE predicts each object's next cell. For subsequent predictions, this module
reconstructs the observation from those predicted cells and the game's deterministic
state-update rules. Patrol randomness is represented by the per-object MAP cell, not
sampled. Recorded actions are replayed; future observations are used only as targets.
"""

import argparse
import json
import math
import os
from collections import defaultdict

import numpy as np

from game_config import (
    CHASER_DETECTION_RANGE,
    CHASER_MEMORY_TICKS,
    PATROL_MOVE_EVERY,
    TICK_PERIOD,
)
from poe.framework import MAX_LIST_CELLS, _to_cells, load_experts, load_records
from poe.objects import KINDS, level_map, make_scene, next_cells


DEFAULT_FIT = "poe/results/step3_base_local_eval.json"
DEFAULT_EXPERTS = "poe/experts/batch02.py"
DEFAULT_MLP_REPORT = "results/multistep_game2_tempo.json"
DEFAULT_ONE_STEP_REPORT = "poe/results/step3_comparable_metrics.json"
DEFAULT_OUT = "poe/results/step3_multistep_metrics.json"
MAX_K = 10


def remaining_steps(records):
    remaining = np.ones(len(records), dtype=int)
    for i in range(len(records) - 2, -1, -1):
        same_episode = (records[i]["level"], records[i]["episode"]) == (
            records[i + 1]["level"], records[i + 1]["episode"])
        remaining[i] = remaining[i + 1] + 1 if same_episode else 1
    return remaining


def load_model(fit_path, expert_spec):
    with open(fit_path, "r", encoding="utf-8") as f:
        report = json.load(f)
    experts = load_experts(expert_spec)
    models = {}
    for kind in KINDS:
        rows = report["kinds"][kind]["experts"]
        kind_experts = [expert for expert in experts if expert.kind == kind]
        names = [row["expert"].rsplit(".", 1)[-1] for row in rows]
        if names != [expert.name.rsplit(".", 1)[-1] for expert in kind_experts]:
            raise ValueError(f"{kind}: expert order does not match {fit_path}")
        models[kind] = (
            kind_experts,
            np.asarray([row["weight"] for row in rows], dtype=np.float64),
        )
    hyperparameters = report["hyperparameters"]
    return models, hyperparameters["support"], float(hyperparameters["nu"])


def _map_cell(scene, me, experts, weights, action, support, nu):
    lm = scene.level
    candidates = ({me.pos, *lm.neighbors(me.pos)} if support == "local"
                  else set(lm.cells))
    scores = defaultdict(float)
    for expert, weight in zip(experts, weights):
        if weight == 0:
            continue
        try:
            output = _to_cells(expert.fn(scene, me, action))
        except Exception as exc:
            raise RuntimeError(
                f"expert {expert.name} failed during PoE rollout at {scene.tick=}"
            ) from exc
        if output is None:
            continue
        cells = sorted({cell for cell in output if cell in lm.index})
        if not cells or len(cells) > MAX_LIST_CELLS:
            continue
        cells = [cell for cell in cells if cell in candidates]
        if not cells:
            continue
        contribution = float(weight) * max(math.log((1.0 / nu) / len(cells)), 0.0)
        for cell in cells:
            scores[cell] += contribution
    return min(candidates, key=lambda cell: (-scores[cell], lm.index[cell]))


def predict_cells(obs, action, lm, models, support, nu):
    scene = make_scene(obs, lm)
    predictions = {}
    for kind in KINDS:
        experts, weights = models[kind]
        predictions[kind] = [
            _map_cell(scene, me, experts, weights, action, support, nu)
            for me in scene.instances(kind)
        ]
    return predictions


def advance_observation(obs, predictions, lm):
    """Build the next expert input from predicted positions and deterministic state rules."""
    player, coins, enemy_states, tick = obs
    next_player = predictions["player"][0]
    next_coins = tuple(coin for coin in coins if tuple(coin) != next_player)
    enemy_positions = {
        kind: iter(predictions[kind]) for kind in ("patrol", "chaser")
    }
    patrol_paths = [
        tuple(tuple(cell) for cell in definition["path"])
        for definition in lm.enemy_defs
        if definition["type"] == "patrol"
    ]
    patrol_index = 0
    next_enemies = []
    for etype, old_pos, path_index, direction, last_seen, memory_left in enemy_states:
        next_pos = next(enemy_positions[etype])
        if etype == "patrol":
            path = patrol_paths[patrol_index]
            patrol_index += 1
            target_index = (path_index + direction) % len(path)
            if ((tick + 1) % PATROL_MOVE_EVERY == 0
                    and next_pos == tuple(path[target_index])):
                path_index = target_index
        elif abs(old_pos[0] - next_player[0]) + abs(old_pos[1] - next_player[1]) <= (
                CHASER_DETECTION_RANGE):
            last_seen, memory_left = next_player, CHASER_MEMORY_TICKS
        elif memory_left > 0:
            memory_left -= 1
            if memory_left == 0:
                last_seen = None
        else:
            last_seen = None
        next_enemies.append(
            (etype, next_pos, path_index, direction, last_seen, memory_left)
        )
    if any(next(enemy_positions[kind], None) is not None
           for kind in enemy_positions):
        raise ValueError("prediction count does not match the observed enemy count")
    return (next_player, next_coins, tuple(next_enemies), (tick + 1) % TICK_PERIOD)


def _record_result(store, kind, level, k, predicted, truth):
    if not truth[kind]:
        return
    correct = set(predicted[kind]) == set(truth[kind])
    for scope in ("overall", f"level_{level}"):
        row = store[kind][scope][k]
        row["n"] += 1
        row["correct"] += int(correct)


def evaluate(records, models, support, nu, max_k, limit=None):
    n_records = len(records) if limit is None else min(limit, len(records))
    remaining = remaining_steps(records)
    results = {
        kind: {
            scope: {
                k: {"n": 0, "correct": 0, "accuracy": None}
                for k in range(1, max_k + 1)
            }
            for scope in ("overall", "level_0", "level_1", "level_2")
        }
        for kind in KINDS
    }
    for start in range(n_records):
        max_steps = min(max_k, int(remaining[start]))
        if max_steps == 0:
            continue
        level = records[start]["level"]
        lm = level_map(level)
        obs = records[start]["obs"]
        for k in range(1, max_steps + 1):
            action = records[start + k - 1]["action"]
            predicted_cells = predict_cells(obs, action, lm, models, support, nu)
            obs = advance_observation(obs, predicted_cells, lm)
            truth = next_cells(records[start + k - 1]["next_obs"], lm)
            for kind in KINDS:
                _record_result(results, kind, level, k, predicted_cells, truth)

    for kind in KINDS:
        for scopes in results[kind].values():
            for row in scopes.values():
                if row["n"]:
                    row["accuracy"] = row["correct"] / row["n"]
    return results, remaining


def compare_mlp(results, mlp_path, max_k, require_paired=True):
    with open(mlp_path, "r", encoding="utf-8") as f:
        report = json.load(f)
    if report["eval_file"] != "transitions_game2_eval.pkl":
        raise ValueError(f"unexpected MLP eval data in {mlp_path}")
    model_name = "uniform_ce_all_e30_game2"
    baseline = {}
    for kind in KINDS:
        baseline[kind] = {}
        for k in range(1, max_k + 1):
            row = report["results"][model_name][kind]["overall"][str(k)]
            poe_row = results[kind]["overall"][k]
            if require_paired and row["n"] != poe_row["n"]:
                raise ValueError(
                    f"{kind} k={k}: PoE n={poe_row['n']} != MLP n={row['n']}"
                )
            baseline[kind][str(k)] = {
                "n": row["n"],
                "accuracy": row["model_accuracy"],
                "poe_minus_mlp": (
                    poe_row["accuracy"] - row["model_accuracy"]
                    if poe_row["accuracy"] is not None and row["n"] == poe_row["n"]
                    else None
                ),
            }
    return baseline


def check_one_step(results, report_path, fit_path):
    with open(report_path, "r", encoding="utf-8") as f:
        report = json.load(f)
    fit = report["results"]["transitions_game2_eval.pkl"]["fits"][fit_path]
    differences = {}
    for kind in KINDS:
        actual = results[kind]["overall"][1]["accuracy"]
        reference = fit["poe_exact_set_top1"][kind]["overall"]["accuracy"]
        differences[kind] = abs(actual - reference)
        if differences[kind] > 1e-12:
            raise ValueError(
                f"{kind} k=1 mismatch: rollout={actual}, one-step={reference}"
            )
    return differences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-data", default="transitions_game2_eval.pkl")
    parser.add_argument("--fit-report", default=DEFAULT_FIT)
    parser.add_argument("--experts", default=DEFAULT_EXPERTS)
    parser.add_argument("--mlp-report", default=DEFAULT_MLP_REPORT)
    parser.add_argument("--one-step-report", default=DEFAULT_ONE_STEP_REPORT)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--max-k", type=int, default=MAX_K)
    parser.add_argument("--limit", type=int, default=None, help="smoke-test start count")
    args = parser.parse_args()
    if args.max_k < 1:
        raise ValueError("--max-k must be positive")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")
    if os.path.exists(args.out):
        raise SystemExit(f"{args.out} already exists; choose a new name")

    records, provenance = load_records(args.eval_data)
    models, support, nu = load_model(args.fit_report, args.experts)
    print(f"Rolling out PoE MAP predictions on {len(records)} held-out transitions...")
    results, remaining = evaluate(records, models, support, nu, args.max_k, args.limit)
    mlp = compare_mlp(results, args.mlp_report, args.max_k, args.limit is None)
    one_step_differences = (
        check_one_step(results, args.one_step_report, args.fit_report)
        if args.limit is None else None
    )
    start_count = len(records) if args.limit is None else min(args.limit, len(records))
    start_points = {
        str(k): int((remaining[:start_count] >= k).sum())
        for k in range(1, args.max_k + 1)
    }
    output = {
        "eval_data": provenance,
        "fit_report": args.fit_report,
        "expert_file": args.experts,
        "support": support,
        "nu": nu,
        "max_k": args.max_k,
        "start_limit": args.limit,
        "start_points_per_k": start_points,
        "definitions": {
            "rollout": (
                "Start from each real held-out observation, replay recorded actions, and "
                "feed each PoE per-object MAP prediction into the next step. Player, patrol, "
                "and chaser state fields not predicted by PoE are updated by the game's "
                "deterministic observation rules. No future observations are rollout inputs."
            ),
            "score": (
                "At each horizon compare predicted and true unique cell sets exactly per "
                "transition. PoE selects each object's MAP cell; ties choose the lowest "
                "walkable-cell index."
            ),
            "mlp_reference": (
                f"{args.mlp_report}: uniform_ce_all_e30_game2 uses "
                "the existing MLP autoregressive rollout and true-k top-k exact-set metric; "
                "the latter has an oracle count unavailable to PoE."
            ),
            "stochasticity": (
                "The v2 patrol is stochastic, but PoE predictions are deterministic MAP "
                "cells; these results do not measure sampled-rollout variance."
            ),
            "termination": (
                "Rollouts continue along the recorded action sequence and are scored only "
                "while the real episode has a target transition. Predicted collisions or "
                "exit events do not truncate the model rollout."
            ),
        },
        "one_step_exact_set_abs_difference": one_step_differences,
        "results": results,
        "mlp_reference": mlp,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
        f.write("\n")
    print(f"Saved {args.out}")
    for kind in KINDS:
        print(f"\n{kind}:")
        for k in range(1, args.max_k + 1):
            poe = results[kind]["overall"][k]
            mlp_row = mlp[kind][str(k)]
            poe_accuracy = ("n/a" if poe["accuracy"] is None
                            else f"{poe['accuracy']:.4f}")
            print(f"  k={k:2}: PoE {poe_accuracy} "
                  f"MLP {mlp_row['accuracy']:.4f} (n={poe['n']})")


if __name__ == "__main__":
    main()
