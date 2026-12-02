"""poe/run_phase1_larger_maps.py - Phase 1 Step 4: local vs walkable support on the larger maps.

Runs poe/evaluate_generalization.py (unchanged) twice, once per support, on Big15, Big20 and
Big20x2 with the pre-registered seeds, and writes a small summary. Nothing is tuned or refitted.

Registered design (poe/PLAN.md, "Phase 1 Step 4"):
  model      poe/experts/batch03_plus_batch04.py
  local      poe/results/batch03_plus_batch04_train_fit.json          (existing fit)
  walkable   poe/results/phase1_batch03_plus_batch04_walkable_train_fit.json
             (one fit on the full transitions_game2_train.pkl, support walkable, same settings)
  planner    alpha 0.05, beta 0.25, alpha_c 0.05 for both (frozen; no tuning on 82,000+)
  seeds      planner 82,000-82,059 per map; one-step transitions base seed 82,500, 60 episodes
             per map (the seeds are constants of this script, not options)
  reward     the non-PoE rule reward (the learned reward head cannot run on larger maps)
  label      map-adapted parameters, new seeds (not strict zero-shot)

The registered run is made once and needs --confirm-test-run. Existing outputs are never
overwritten.

Run from maze_world/:   python -m poe.run_phase1_larger_maps --confirm-test-run
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERTS = "poe/experts/batch03_plus_batch04.py"
FITS = {
    "local": "poe/results/batch03_plus_batch04_train_fit.json",
    "walkable": "poe/results/phase1_batch03_plus_batch04_walkable_train_fit.json",
}
OUTS = {
    "local": "poe/results/phase1_larger_maps_local.json",
    "walkable": "poe/results/phase1_larger_maps_walkable.json",
}
SUMMARY = "poe/results/phase1_larger_maps_support_summary.json"
LOG = "poe/results/phase1_larger_maps_run_log.txt"
ALPHA, BETA, ALPHA_C = "0.05", "0.25", "0.05"
PLANNER_SEED_START, TRANSITION_SEED, EPISODES_PER_MAP = 82000, 82500, 60
MAPS = ("Big15", "Big20", "Big20x2")
TRAIN_FILE, TRAIN_RECORDS = "transitions_game2_train.pkl", 479036


def check_fit(support, path):
    full = ROOT / path
    if not full.exists():
        raise SystemExit(f"missing fit report: {path}")
    with full.open("r", encoding="utf-8") as f:
        report = json.load(f)
    train = report["train_data"]
    if train["file"] != TRAIN_FILE or train["records_used"] != TRAIN_RECORDS:
        raise SystemExit(f"{path}: not fitted on the full {TRAIN_FILE}")
    if report.get("eval_data"):
        raise SystemExit(f"{path}: a fit report with evaluation data is not accepted here")
    hp = report["hyperparameters"]
    if (hp["support"], hp["nu"], hp["l1"], hp["prune"]) != (support, 0.01, 1.0, 0.01):
        raise SystemExit(f"{path}: unexpected settings {hp}")


def read(path):
    with (ROOT / path).open("r", encoding="utf-8") as f:
        return json.load(f)


def summarise():
    summary = {"label": "map-adapted parameters, new seeds (not strict zero-shot)",
               "planner_seeds_per_map": [PLANNER_SEED_START, PLANNER_SEED_START + EPISODES_PER_MAP - 1],
               "transition_base_seed": TRANSITION_SEED, "episodes_per_map": EPISODES_PER_MAP,
               "frozen_parameters": {"alpha": float(ALPHA), "beta": float(BETA),
                                     "alpha_c": float(ALPHA_C)},
               "fit_reports": FITS, "outputs": OUTS, "by_support": {}}
    for support, path in OUTS.items():
        report = read(path)
        agents = report["planner_evaluation"]["agents"]
        block = {"planner_success_by_map": {}, "planner_overall": {}, "one_step_by_map": {}}
        for agent, result in agents.items():
            block["planner_overall"][agent] = {
                k: result["overall"].get(k)
                for k in ("success_rate", "caught_rate", "timeout_rate", "mean_reward")}
            for name in MAPS:
                cell = result["by_level"][name]
                block["planner_success_by_map"].setdefault(name, {})[agent] = {
                    k: cell.get(k) for k in ("success_rate", "caught_rate", "timeout_rate")}
        for kind, entry in report["one_step_data"]["metrics"].items():
            block["one_step_by_map"][kind] = {
                name: entry["by_level"].get(name) for name in MAPS}
        summary["by_support"][support] = block
    out = ROOT / SUMMARY
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--confirm-test-run", action="store_true",
                        help="required: the registered seeds are run once")
    args = parser.parse_args()
    if not args.confirm_test_run:
        raise SystemExit("these are the pre-registered test seeds (82,000+); add "
                         "--confirm-test-run to run them once")
    for support, path in FITS.items():
        check_fit(support, path)
    existing = [p for p in (*OUTS.values(), SUMMARY, LOG) if (ROOT / p).exists()]
    if existing:
        raise SystemExit(f"refusing to overwrite: {', '.join(existing)}")

    with (ROOT / LOG).open("w", encoding="utf-8") as log:
        for support in ("local", "walkable"):
            command = [
                sys.executable, "-m", "poe.evaluate_generalization",
                "--experts", EXPERTS, "--fit-report", FITS[support],
                "--alpha", ALPHA, "--beta", BETA, "--alpha-c", ALPHA_C,
                "--transition-seed", str(TRANSITION_SEED),
                "--planner-seed-start", str(PLANNER_SEED_START),
                "--episodes-per-map", str(EPISODES_PER_MAP),
                "--out", OUTS[support],
            ]
            log.write(f"=== {support} support: {' '.join(command)}\n")
            log.flush()
            result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode != 0:
                raise SystemExit(f"{support} run failed (exit {result.returncode}); see {LOG}")
    print("saved", summarise())


if __name__ == "__main__":
    main()
