"""poe/decision_metrics_batch04.py - the poe/decision_metrics.py evaluation with batch04 added.

EVALUATION ONLY, same logic and same frozen files as poe/decision_metrics.py (its functions are
imported unchanged). Writes a NEW file; poe/results/phase1_decision_metrics.json is not touched.

Models: stay, poe_batch02, poe_batch03, poe_batch04 (poe/experts/batch04.py alone, fitted on the
full transitions_game2_train.pkl), mlp_base, mlp_planner_aug.
NOTE: batch04.py contains only the three functions the fresh chat returned. It has no "stay on
idle ticks" expert, so poe_batch04 on its own is meaningful on the tracking move-tick subsets
(b, c, d) and is not a complete chaser model on subset a or e.

Run from maze_world/:   python -m poe.decision_metrics_batch04
"""

import argparse
import json
import os
from datetime import date

import numpy as np

from learning.results_io import weights_path
from poe.decision_metrics import (
    EVAL_FILES,
    MLP_MODELS,
    POE_MODELS,
    SUBSETS,
    chaser_features,
    mlp_chaser_correct,
    poe_chaser_arrays,
    subset_masks,
    summarise,
)
from poe.framework import load_experts, load_records

BATCH04 = ("poe_batch04", "poe/experts/batch04.py", "poe/results/batch04_train_fit.json")
ALL_POE = tuple(POE_MODELS) + (BATCH04,)
NAMES = ["stay", "poe_batch02", "poe_batch03", "poe_batch04", "mlp_base", "mlp_planner_aug"]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="poe/results/phase1_decision_metrics_batch04.json")
    args = parser.parse_args()
    if os.path.exists(args.out):
        raise SystemExit(f"{args.out} already exists; choose a new name")

    experts = {name: [e for e in load_experts(path) if e.kind == "chaser"]
               for name, path, _ in ALL_POE}
    result = {
        "date": str(date.today()),
        "protocol": ("evaluation only on the frozen held-out files (already used in Step 3); "
                     "same code as poe/decision_metrics.py; no fitting or selection here"),
        "definitions": {k: v for k, v in SUBSETS},
        "batch04_note": ("poe_batch04 is poe/experts/batch04.py alone: three chaser functions "
                         "returned by the fresh chat, no idle-tick expert"),
        "models": {}, "files": {},
    }
    for eval_file in EVAL_FILES:
        records, prov = load_records(eval_file)
        feats = chaser_features(records)
        masks = subset_masks(feats)
        stay = np.array([bool(f) and f["true_next"] == f["pos"] for f in feats])
        arrays, included = {"stay": (stay, None)}, []
        for name, path, fit in ALL_POE:
            correct, prob, inc, info = poe_chaser_arrays(records, experts[name], fit)
            arrays[name] = (correct, prob)
            included.append(inc)
            result["models"].setdefault(name, {"expert_file": path, **info})
        for name, variant in MLP_MODELS:
            arrays[name] = (mlp_chaser_correct(records, feats, variant), None)
            result["models"].setdefault(name, {"weights": str(weights_path(variant))})
        common = masks["a_all_chaser_transitions"].copy()
        for inc in included:
            common &= inc
        result["files"][eval_file] = {
            "records_in_file": prov["records_in_file"], "records_used": prov["records_used"],
            "subsets": {key: {n: summarise(c, p, masks[key] & common)
                              for n, (c, p) in arrays.items()} for key, _ in SUBSETS},
        }
        print(f"{eval_file} done", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print("saved", args.out)
    for eval_file, block in result["files"].items():
        print(f"\n{eval_file}")
        print(f"{'subset':40s} {'n':>6s} " + " ".join(f"{n:>15s}" for n in NAMES))
        for key, _ in SUBSETS:
            row = block["subsets"][key]
            cells = " ".join(f"{row[n]['top1']:15.4f}" if row[n]["top1"] is not None
                             else f"{'n/a':>15s}" for n in NAMES)
            print(f"{key:40s} {row['stay']['n']:6d} {cells}")


if __name__ == "__main__":
    main()
