"""poe/phase1_multistep.py - Phase 1 Step 6: multi-step rollout for the COMBINED PoE model.

EVALUATION ONLY, no planner seeds. Nothing is fitted or selected. The rollout code is the code of
poe/multistep_error.py, imported unchanged (load_model, evaluate, compare_mlp), so this rollout is
identical to the saved batch02 one (poe/results/step3_multistep_metrics.json); only the model
differs:

  eval data    transitions_game2_eval.pkl (frozen held-out file, evaluation only)
  experts      poe/experts/batch03_plus_batch04.py
  fit report   poe/results/batch03_plus_batch04_train_fit.json (local support, nu from the report)
  MLP report   results/multistep_game2_tempo.json (same file as for batch02)
  max k        10

multistep_error.check_one_step only knows the batch02 fit, so it is replaced here. No saved
one-step exact-set top-1 exists for the combined fit on this eval file (poe/results/
step3_comparable_metrics.json holds only the four older fits), so the k = 1 one-step result is
computed with the existing one-step code of poe/evaluate_step3.py (build_sample_metadata,
score_votes, sample_predictions, exact_set_report) and the k = 1 rollout must equal it exactly
(counts, not only accuracy). The JSON records which check was used.

Run from maze_world/ (the full run is a long job; see PLAN.md):
    python -m poe.phase1_multistep --out poe/results/phase1_multistep_combined.json
Smoke test (scratch output outside poe/results/):
    python -m poe.phase1_multistep --limit 200 --out <temp path>
"""

import argparse
import json
import os
import time
from datetime import date
from pathlib import Path

from poe.evaluate_step3 import (
    build_sample_metadata,
    exact_set_report,
    sample_predictions,
    score_votes,
)
from poe.framework import compute_samples, load_experts, load_records
from poe.multistep_error import compare_mlp, evaluate, load_model, remaining_steps
from poe.objects import KINDS

ROOT = Path(__file__).resolve().parents[1]
EVAL_DATA = "transitions_game2_eval.pkl"
EXPERTS = "poe/experts/batch03_plus_batch04.py"
FIT_REPORT = "poe/results/batch03_plus_batch04_train_fit.json"
MLP_REPORT = "results/multistep_game2_tempo.json"
OLD_BATCH02_REPORT = "poe/results/step3_multistep_metrics.json"
REGISTERED_OUT = "poe/results/phase1_multistep_combined.json"
MAX_K = 10
SCOPES = ("overall", "level_0", "level_1", "level_2")


def one_step_check(records, results):
    """k = 1 rollout must equal the one-step exact-set top-1 of the same fit (counts equal)."""
    with open(FIT_REPORT, "r", encoding="utf-8") as f:
        report = json.load(f)
    support, nu = report["hyperparameters"]["support"], float(report["hyperparameters"]["nu"])
    experts = load_experts(EXPERTS)
    checked = {}
    for kind, samples in compute_samples(records, experts, support).items():
        metadata, _, skipped, true_by_record = build_sample_metadata(records, kind, support)
        if len(metadata) != samples.n:
            raise ValueError(f"{kind}: sample mapping mismatch ({len(metadata)} != {samples.n})")
        rows = report["kinds"][kind]["experts"]
        if ([r["expert"].rsplit(".", 1)[-1] for r in rows]
                != [n.rsplit(".", 1)[-1] for n in samples.expert_names]):
            raise ValueError(f"{kind}: expert order does not match {FIT_REPORT}")
        weights = [float(r["weight"]) for r in rows]
        import numpy as np
        scores = score_votes(samples, np.asarray(weights, dtype=np.float64), nu)
        one = exact_set_report(records, sample_predictions(records, metadata, scores),
                               skipped, true_by_record, kind)
        checked[kind] = {"skipped_outside_support_objects": samples.skipped_outside}
        for scope in SCOPES:
            level_key = "overall" if scope == "overall" else scope.split("_")[1]
            roll = results[kind][scope][1]
            ref = one.get(level_key, {"n": 0, "correct": 0, "accuracy": None})
            # a level absent from the records (only possible with --limit) must be absent in both
            if (ref["n"], ref["correct"]) != (roll["n"], roll["correct"]):
                raise ValueError(f"{kind} {scope} k=1 mismatch: rollout "
                                 f"{roll['correct']}/{roll['n']} vs one-step "
                                 f"{ref['correct']}/{ref['n']}")
            checked[kind][scope] = {"n": ref["n"], "correct": ref["correct"],
                                    "accuracy": ref["accuracy"]}
    return {
        "check_used": ("computed k = 1 with the existing one-step code (poe/evaluate_step3.py: "
                       "build_sample_metadata, score_votes, sample_predictions, "
                       "exact_set_report) on the same records and the same fit; the k = 1 "
                       "rollout counts equal it exactly for every kind and scope"),
        "saved_one_step_result_found": False,
        "saved_results_searched": ["poe/results/step3_comparable_metrics.json "
                                   "(fits listed there are the four older batch02 fits only)"],
        "agreement": "exact (n and correct equal)",
        "one_step": checked,
    }


def old_batch02(max_k):
    with open(OLD_BATCH02_REPORT, "r", encoding="utf-8") as f:
        old = json.load(f)
    return {"source": OLD_BATCH02_REPORT, "expert_file": old["expert_file"],
            "fit_report": old["fit_report"],
            "overall_accuracy": {kind: {str(k): old["results"][kind]["overall"][str(k)]["accuracy"]
                                        for k in range(1, max_k + 1)} for kind in KINDS}}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=REGISTERED_OUT)
    parser.add_argument("--limit", type=int, default=None, help="smoke-test start count")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be positive")
    if os.path.exists(args.out):
        raise SystemExit(f"{args.out} already exists; choose a new name")
    if args.limit is not None and Path(args.out).resolve().is_relative_to(
            (ROOT / "poe" / "results").resolve()):
        raise SystemExit("a --limit run is a scratch smoke test; write its output outside "
                         "poe/results/")

    records, provenance = load_records(EVAL_DATA)
    if provenance["records_used"] != provenance["records_in_file"]:
        raise SystemExit("the evaluation file must be read in full")
    models, support, nu = load_model(FIT_REPORT, EXPERTS)
    n_starts = len(records) if args.limit is None else min(args.limit, len(records))
    print(f"Rolling out PoE MAP predictions (combined model) from {n_starts} of "
          f"{len(records)} held-out transitions, k up to {MAX_K}.", flush=True)

    started = time.perf_counter()
    results, remaining = evaluate(records, models, support, nu, MAX_K, args.limit)
    rollout_seconds = time.perf_counter() - started
    print(f"rollout: {rollout_seconds:.1f}s = {rollout_seconds / n_starts * 1000:.1f} ms per "
          f"start point", flush=True)

    mlp = compare_mlp(results, MLP_REPORT, MAX_K, args.limit is None)
    check = one_step_check(records[:n_starts], results) if args.limit is not None \
        else one_step_check(records, results)
    start_points = {str(k): int((remaining[:n_starts] >= k).sum()) for k in range(1, MAX_K + 1)}

    output = {
        "date": date.today().isoformat(),
        "protocol": ("evaluation only, no planner seeds" if args.limit is None else
                     "SCRATCH SMOKE TEST (--limit); not a result"),
        "eval_data": provenance,
        "records_in_eval_file": len(records),
        "start_limit": args.limit,
        "start_points_per_k": start_points,
        "expert_file": EXPERTS,
        "fit_report": FIT_REPORT,
        "support": support,
        "nu": nu,
        "max_k": MAX_K,
        "mlp_report": MLP_REPORT,
        "code": "rollout functions imported unchanged from poe/multistep_error.py",
        "definitions": {
            "rollout": (
                "Start from each real held-out observation, replay recorded actions, and feed "
                "each PoE per-object MAP prediction into the next step. Player, patrol, and "
                "chaser state fields not predicted by PoE are updated by the game's "
                "deterministic observation rules. No future observations are rollout inputs."),
            "score": ("At each horizon compare predicted and true unique cell sets exactly per "
                      "transition. PoE selects each object's MAP cell; ties choose the lowest "
                      "walkable-cell index."),
            "mlp_reference": (f"{MLP_REPORT}: uniform_ce_all_e30_game2 uses the existing MLP "
                              "autoregressive rollout and true-k top-k exact-set metric; the "
                              "latter has an oracle count unavailable to PoE."),
            "stochasticity": ("The v2 patrol is stochastic, but PoE predictions are "
                              "deterministic MAP cells; these results do not measure "
                              "sampled-rollout variance."),
            "termination": ("Rollouts continue along the recorded action sequence and are "
                            "scored only while the real episode has a target transition. "
                            "Predicted collisions or exit events do not truncate the model "
                            "rollout."),
            "positions": "per-object predictions are MAP cells of the map",
        },
        "caveats": [
            "MAP cells only: no sampling, so patrol randomness is not measured.",
            "the MLP reference uses the true object count (top-k with true k), which PoE does "
            "not have.",
            "one expert fit, evaluation on one frozen held-out file.",
        ],
        "one_step_check": check,
        "results": results,
        "mlp_reference": mlp,
        "old_batch02_reference": old_batch02(MAX_K),
        "rollout_seconds": rollout_seconds,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
        f.write("\n")
    print(f"Saved {args.out}")
    for kind in KINDS:
        print(f"\n{kind}:")
        for k in range(1, MAX_K + 1):
            row = results[kind]["overall"][k]
            acc = "n/a" if row["accuracy"] is None else f"{row['accuracy']:.4f}"
            print(f"  k={k:2}: combined {acc} MLP {mlp[kind][str(k)]['accuracy']:.4f} "
                  f"(n={row['n']})")


if __name__ == "__main__":
    main()
