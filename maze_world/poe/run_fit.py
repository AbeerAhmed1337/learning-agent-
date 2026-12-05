"""poe/run_fit.py - run experts over a transitions file, fit the weights, evaluate, save a JSON.

Example (from maze_world/, venv active):
    python -m poe.run_fit --data transitions_game2_train.pkl --experts poe.trivial_experts \
        --max-records 50000 --eval-data transitions_game2_eval.pkl --out poe/results/trivial_check.json

Rules enforced here:
  - the training file must not be an evaluation file (its name must not contain "eval");
  - an existing output file is never overwritten;
  - the JSON records the data file, record counts and the file's .meta.json sidecar.
"""

import argparse
import json
import os
import time

from poe.framework import (compute_samples, evaluate, expert_report, fit_weights,
                           load_experts, load_records)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="training transitions .pkl")
    parser.add_argument("--eval-data", default=None, help="evaluation transitions .pkl (never fitted)")
    parser.add_argument("--experts", nargs="+", required=True,
                        help="module names (poe.trivial_experts) or .py files")
    parser.add_argument("--max-records", type=int, default=None)
    parser.add_argument("--eval-max-records", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--nu", type=float, default=0.01, help="per-cell noise floor 1/R")
    parser.add_argument("--support", choices=("local", "walkable"), default="local",
                        help="cells a prediction may take: own cell + walkable neighbours "
                             "(default) or all walkable cells")
    parser.add_argument("--l1", type=float, default=1.0)
    parser.add_argument("--prune", type=float, default=0.01)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    if "eval" in os.path.basename(args.data).lower():
        raise SystemExit("refusing to fit on a file whose name contains 'eval'")
    if not os.path.exists(args.data):
        raise SystemExit(f"training file not found: {args.data}")
    if args.eval_data:
        if not os.path.exists(args.eval_data):
            raise SystemExit(f"evaluation file not found: {args.eval_data}")
        if os.path.samefile(args.data, args.eval_data):
            raise SystemExit("--data and --eval-data are the same file; the evaluation "
                             "file must be a different file from the one being fitted")
    if os.path.exists(args.out):
        raise SystemExit(f"{args.out} already exists; choose a new name")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    experts = []
    for spec in args.experts:
        experts.extend(load_experts(spec))
    print(f"{len(experts)} experts: " + ", ".join(e.name for e in experts))

    t0 = time.time()
    records, train_prov = load_records(args.data, args.max_records, args.seed)
    print(f"train records used: {len(records)} of {train_prov['records_in_file']}")
    samples = compute_samples(records, experts, support=args.support)
    t_run = time.time() - t0
    eval_samples, eval_prov = {}, None
    if args.eval_data:
        eval_records, eval_prov = load_records(args.eval_data, args.eval_max_records, args.seed)
        eval_samples = compute_samples(eval_records, experts, support=args.support)

    result = {"train_data": train_prov, "eval_data": eval_prov,
              "hyperparameters": {"nu": args.nu, "l1": args.l1, "prune": args.prune,
                                  "support": args.support},
              "expert_run_seconds": round(t_run, 1), "kinds": {}}
    for kind, s in samples.items():
        w, info = fit_weights(s, l1=args.l1, nu=args.nu, prune=args.prune)
        entry = {"fit": info, "train": evaluate(s, w, args.nu),
                 "skipped_outside_support_train": s.skipped_outside,
                 "experts": expert_report(s, w)}
        if kind in eval_samples:
            entry["eval"] = evaluate(eval_samples[kind], w, args.nu)
            entry["skipped_outside_support_eval"] = eval_samples[kind].skipped_outside
        result["kinds"][kind] = entry
        print(f"[{kind}] n={s.n} train top1={entry['train']['top1']:.4f} "
              f"nll={entry['train']['nll']:.3f} (uniform {entry['train']['uniform_nll']:.3f})"
              + (f" | eval top1={entry['eval']['top1']:.4f}" if "eval" in entry else ""))
        for row in entry["experts"]:
            prec = "n/a" if row["precision"] is None else f"{row['precision']:.3f}"
            print(f"    w={row['weight']:.3f} coverage={row['coverage']:.3f} precision={prec} "
                  f"errors={row['errors']}  {row['expert']}")
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
