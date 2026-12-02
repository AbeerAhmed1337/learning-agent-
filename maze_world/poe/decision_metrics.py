"""poe/decision_metrics.py - chaser accuracy on the situations that matter for decisions.

EVALUATION ONLY. Nothing is fitted, tuned or selected here. The two data files are the frozen
held-out files and are hard-coded; there is no option to read any other file:
  transitions_game2_eval.pkl          (52,517 records)
  transitions_game2_planner_eval.pkl  (6,636 planner-visited records)
Weights of the PoE models come from fit reports that were fitted on transitions_game2_train.pkl
only (checked below; the script refuses a report whose training file is not that file).

Models compared on the chaser (levels 1 and 2 have one chaser each):
  poe_batch02   poe/experts/batch02.py  + poe/results/step3_base_local_eval.json
  poe_batch03   poe/experts/batch03.py  + poe/results/batch03_train_fit.json
  mlp_base      world_model_uniform_ce_all_e30_game2.pth
  mlp_planner_aug  world_model_uniform_ce_all_e30_game2_planner_aug.pth
  stay          reference: "the chaser does not move"

Metric: exact top-1 of the next chaser cell. PoE: the maximum-score cell among the local support
(own cell + walkable neighbours), ties broken by the lowest walkable-cell index (the same code as
poe/evaluate_step3.py). MLP: argmax of the chaser output grid; this equals the MLP's top-k
exact-set metric with k = 1 because there is one chaser. For PoE the mean probability of the true
cell is also reported (the MLP's outputs are per-cell sigmoids, not a distribution, so it has none).

Subsets, all defined on the BEFORE state (the player cell is the player's cell before the action):
  a  all chaser transitions
  b  chaser within Manhattan distance 3 of the player
  c  chaser tracking (memory_left > 0) AND chaser move tick (tick % 3 == 2)
  d  c AND b AND the chaser actually moved   (conditions on the outcome; a diagnostic slice)
  e  chaser not tracking (memory_left == 0) on its move tick

Run from maze_world/:   python -m poe.decision_metrics
"""

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from datetime import date

import numpy as np
import torch

from learning.results_io import weights_path
from learning.world_model import GRID_CELLS, WorldModel, build_inputs
from poe.evaluate_step3 import build_sample_metadata, sample_predictions, score_votes
from poe.framework import compute_samples, load_experts, load_records
from poe.objects import level_map, make_scene

EVAL_FILES = ("transitions_game2_eval.pkl", "transitions_game2_planner_eval.pkl")
TRAIN_FILE = "transitions_game2_train.pkl"
TRAIN_RECORDS = 479036
CHASER_CHANNEL = 5            # dynamic channel index of the chaser grid in the MLP output
CHASER_MOVE_PHASE = 2         # chaser move ticks are tick % 3 == 2
NEAR_DISTANCE = 3

POE_MODELS = (
    ("poe_batch02", "poe/experts/batch02.py", "poe/results/step3_base_local_eval.json"),
    ("poe_batch03", "poe/experts/batch03.py", "poe/results/batch03_train_fit.json"),
)
MLP_MODELS = (
    ("mlp_base", "uniform_ce_all_e30_game2"),
    ("mlp_planner_aug", "uniform_ce_all_e30_game2_planner_aug"),
)
SUBSETS = (
    ("a_all_chaser_transitions", "all chaser transitions"),
    ("b_within_distance_3", "chaser within Manhattan distance 3 of the player"),
    ("c_tracking_on_move_tick", "memory_left > 0 and tick % 3 == 2"),
    ("d_tracking_move_tick_near_and_moved",
     "c AND within distance 3 AND the chaser actually moved (conditions on the outcome)"),
    ("e_not_tracking_on_move_tick", "memory_left == 0 and tick % 3 == 2"),
)


def wilson(correct, n, z=1.96):
    if n == 0:
        return [None, None]
    p = correct / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [centre - half, centre + half]


def chaser_features(records):
    """Per record: before-state facts for the chaser (None if the level has no chaser)."""
    feats = []
    for rec in records:
        lm = level_map(rec["level"])
        scene = make_scene(rec["obs"], lm)
        if not scene.chasers:
            feats.append(None)
            continue
        if len(scene.chasers) != 1:
            raise ValueError("this script assumes at most one chaser per level")
        c = scene.chasers[0]
        nxt = [s for s in rec["next_obs"][2] if s[0] == "chaser"][0]
        feats.append({
            "pos": c.pos, "memory_left": c.memory_left, "tick": scene.tick,
            "distance": scene.manhattan(c.pos, scene.player.pos),
            "true_next": tuple(nxt[1]),
        })
    return feats


def subset_masks(feats):
    n = len(feats)
    has = np.array([f is not None for f in feats])
    get = lambda key, default=0: np.array([f[key] if f else default for f in feats])
    tick, memory, dist = get("tick"), get("memory_left"), get("distance", 99)
    moved = np.array([bool(f) and f["true_next"] != f["pos"] for f in feats])
    move_tick = tick % 3 == CHASER_MOVE_PHASE
    masks = {
        "a_all_chaser_transitions": has,
        "b_within_distance_3": has & (dist <= NEAR_DISTANCE),
        "c_tracking_on_move_tick": has & (memory > 0) & move_tick,
        "e_not_tracking_on_move_tick": has & (memory == 0) & move_tick,
    }
    masks["d_tracking_move_tick_near_and_moved"] = (
        masks["c_tracking_on_move_tick"] & masks["b_within_distance_3"] & moved)
    assert all(m.shape == (n,) for m in masks.values())
    return masks


def load_poe_weights(fit_path, samples):
    with open(fit_path, "r", encoding="utf-8") as f:
        report = json.load(f)
    train = report["train_data"]
    if train["file"] != TRAIN_FILE or "eval" in train["file"].lower():
        raise SystemExit(f"{fit_path}: fitted on {train['file']}, expected {TRAIN_FILE}")
    if train["records_used"] != TRAIN_RECORDS:
        raise SystemExit(f"{fit_path}: fitted on {train['records_used']} records, "
                         f"expected the full {TRAIN_RECORDS}")
    if report["hyperparameters"]["support"] != "local":
        raise SystemExit(f"{fit_path}: support is not local")
    rows = report["kinds"]["chaser"]["experts"]
    names = [row["expert"].rsplit(".", 1)[-1] for row in rows]
    if names != [n.rsplit(".", 1)[-1] for n in samples.expert_names]:
        raise SystemExit(f"{fit_path}: chaser expert order differs from the expert file")
    weights = np.array([row["weight"] for row in rows], dtype=np.float64)
    return weights, report["hyperparameters"]["nu"], {
        "fit_report": fit_path, "train_file": train["file"],
        "train_records_used": train["records_used"],
        "chaser_experts": {n: float(w) for n, w in zip(names, weights)},
        "nu": report["hyperparameters"]["nu"]}


def poe_chaser_arrays(records, experts, fit_path):
    """(correct bool (N,), prob float (N,), included bool (N,), info) for the chaser."""
    samples = compute_samples(records, experts, support="local")["chaser"]
    weights, nu, info = load_poe_weights(fit_path, samples)
    metadata, _, skipped, _ = build_sample_metadata(records, "chaser", "local")
    if len(metadata) != samples.n:
        raise SystemExit("sample mapping mismatch")
    scores = score_votes(samples, weights, nu)
    predictions = sample_predictions(records, metadata, scores)
    n = len(records)
    correct, prob = np.zeros(n, bool), np.full(n, np.nan)
    included = np.zeros(n, bool)
    for sid, item in enumerate(metadata):
        i = item["record"]
        row = scores[sid]
        ids = item["candidate_ids"]
        vals = [row.get(c, 0.0) for c in ids]
        top = max(vals)
        den = sum(math.exp(v - top) for v in vals)
        lm = level_map(item["level"])
        true_id = lm.index[item["true_cell"]]
        prob[i] = math.exp(row.get(true_id, 0.0) - top) / den
        correct[i] = predictions[i][0] == item["true_cell"]
        included[i] = True
    info["skipped_outside_support_records"] = len(skipped)
    info["expert_errors"] = [int(x) for x in samples.errors]
    info["expert_invalid"] = [int(x) for x in samples.invalid]
    return correct, prob, included, info


def mlp_chaser_correct(records, feats, variant):
    model = WorldModel(hidden_size=256)
    model.load_state_dict(torch.load(weights_path(variant), map_location="cpu"))
    model.eval()
    X = build_inputs(records)
    cells = np.zeros(len(records), dtype=np.int64)
    with torch.no_grad():
        for start in range(0, len(records), 8192):
            out = model(X[start:start + 8192])
            grid = out[:, CHASER_CHANNEL * GRID_CELLS:(CHASER_CHANNEL + 1) * GRID_CELLS]
            cells[start:start + 8192] = grid.argmax(dim=1).numpy()
    correct = np.zeros(len(records), bool)
    for i, f in enumerate(feats):
        if f is not None:
            r, c = f["true_next"]
            correct[i] = int(cells[i]) == r * 10 + c
    return correct


def summarise(correct, prob, mask):
    n = int(mask.sum())
    k = int(correct[mask].sum())
    out = {"n": n, "correct": k, "top1": k / n if n else None, "top1_wilson95": wilson(k, n)}
    if prob is not None:
        out["mean_prob_true_cell"] = float(np.nanmean(prob[mask])) if n else None
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="poe/results/phase1_decision_metrics.json")
    parser.add_argument("--max-records", type=int, default=None,
                        help="random subset for a quick test; do not use for the saved result")
    args = parser.parse_args()
    if os.path.exists(args.out):
        raise SystemExit(f"{args.out} already exists; choose a new name")
    if args.max_records is not None and args.out == "poe/results/phase1_decision_metrics.json":
        raise SystemExit("--max-records is for tests; give a different --out (e.g. a scratch path)")

    expert_sets = {name: [e for e in load_experts(path) if e.kind == "chaser"]
                   for name, path, _ in POE_MODELS}
    result = {
        "date": str(date.today()),
        "protocol": ("evaluation only, no fitting or selection; frozen held-out files that were "
                     "already used in Step 3, so they are previously seen evaluation data"),
        "definitions": {k: v for k, v in SUBSETS},
        "metric": ("exact top-1 of the next chaser cell. PoE ties: lowest walkable-cell index "
                   "(poe/evaluate_step3.py). MLP: argmax of the chaser grid = its top-k exact-set "
                   "metric with k = 1 (one chaser). 'stay' predicts the chaser does not move."),
        "notes": [
            "Subset d conditions on the chaser having moved (an outcome); it is a diagnostic "
            "slice, not a score a deployed model could be given.",
            "Which examples shaped batch03 is recorded in poe/prompts/batch03_chaser_contexts.*; "
            "whether any held-out data was used to design it is not verifiable here.",
            "Subsets overlap (b and c both contain d); n is given for every cell.",
        ],
        "models": {},
        "files": {},
    }
    for eval_file in EVAL_FILES:
        records, prov = load_records(eval_file, max_records=args.max_records, seed=0)
        feats = chaser_features(records)
        masks = subset_masks(feats)
        print(f"{eval_file}: {len(records)} records, "
              f"{int(masks['a_all_chaser_transitions'].sum())} with a chaser", flush=True)
        stay = np.array([bool(f) and f["true_next"] == f["pos"] for f in feats])
        arrays = {"stay": (stay, None)}
        poe_included = {}
        for name, path, fit in POE_MODELS:
            correct, prob, included, info = poe_chaser_arrays(records, expert_sets[name], fit)
            arrays[name] = (correct, prob)
            poe_included[name] = included
            result["models"].setdefault(name, {"expert_file": path, **info})
            print(f"  {name} done", flush=True)
        for name, variant in MLP_MODELS:
            arrays[name] = (mlp_chaser_correct(records, feats, variant), None)
            result["models"].setdefault(name, {"weights": str(weights_path(variant)),
                                               "k_for_top_k": 1})
            print(f"  {name} done", flush=True)
        # all models are scored on the same records: drop any record a PoE model skipped
        common = masks["a_all_chaser_transitions"].copy()
        for inc in poe_included.values():
            common &= inc
        block = {"records_in_file": prov["records_in_file"], "records_used": prov["records_used"],
                 "subset_seed": prov["subset_seed"],
                 "meta_seeds": {k: v for k, v in (prov["meta"] or {}).items()
                                if k in ("random", "q_policy", "held_out_seeds",
                                         "seed_ranges_by_level")},
                 "subsets": {}}
        for key, _ in SUBSETS:
            mask = masks[key] & common
            block["subsets"][key] = {name: summarise(c, p, mask) for name, (c, p) in arrays.items()}
        result["files"][eval_file] = block

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print("saved", args.out)

    names = ["stay", "poe_batch02", "poe_batch03", "mlp_base", "mlp_planner_aug"]
    for eval_file, block in result["files"].items():
        print(f"\n{eval_file}")
        print(f"{'subset':40s} {'n':>6s} " + " ".join(f"{n:>15s}" for n in names))
        for key, _ in SUBSETS:
            row = block["subsets"][key]
            cells = " ".join(
                f"{row[n]['top1']:15.4f}" if row[n]["top1"] is not None else f"{'n/a':>15s}"
                for n in names)
            print(f"{key:40s} {row['stay']['n']:6d} {cells}")


if __name__ == "__main__":
    sys.exit(main())
