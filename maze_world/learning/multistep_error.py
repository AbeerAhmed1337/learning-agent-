"""Multi-step prediction error of the world models on the held-out eval data.

Start from REAL states of transitions_eval.pkl (seeds 10000+), apply the RECORDED actions
for k = 1..10 steps, feeding the model its own decoded predictions (learning/rollout.py),
and compare the step-k prediction with the TRUE state k steps later.

  * A start point is used for step k only if the same episode still has at least k
    transitions from it (k records i .. i+k-1). The set of start points therefore shrinks
    as k grows; n is reported for every k.
  * Channels and metrics are exactly those of learning/evaluate_world_model.py (per
    transition exact match): player = argmax cell; patrol and chaser = exact SET match
    using the true number of distinct occupied cells; the chaser exists in levels 1-2 only.
    "coin" is an extra: the set of cells with predicted probability > 0.5 equals the true set.
  * Baseline "nothing moves": the START state's channel is used as the prediction of the
    state k steps later (same rule as the one-step baseline).
  * At k = 1 the rollout is the plain one-step model, so the numbers must equal the
    existing results/<variant>_guard_channels.json; this is checked and printed.

Run from the maze_world directory:
    python -m learning.multistep_error
    python -m learning.multistep_error --self-check      # decoder check only
    python -m learning.multistep_error --eval-data transitions_game2_eval.pkl --variants uniform_ce_all_e30_game2 tempo_vdiff_ce_all_e30_game2 --out-prefix results/multistep_game2_tempo
Writes JSON and PNG outputs under the selected prefix; refuses to overwrite.
"""

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import torch

from env_utils import load_transitions
from learning.evaluate_world_model import (
    CHANNELS_TO_EVALUATE, EVAL_PATH, _cells, _exact_match)
from learning.results_io import RESULTS_DIR, seed_range, weights_path
from learning.rollout import decode_next_state, rollout_predictions
from learning.world_model import STATE_SIZE, WorldModel, build_dataset

VARIANTS = (
    "uniform_ce_all_e30",
    "critical3_ce_all_e30",
    "tempo_vdiff_ce_all_e30",
    "uniform_chaser_mix_ce_all_e30",
)
CHANNELS = ("player", "patrol", "chaser", "coin")      # first three are the requested ones
SCOPES = ("overall", "level_0", "level_1", "level_2")
MAX_K = 10
COIN_OUT_CHANNEL = 0


def remaining_steps(records):
    """For each record, how many transitions of its episode remain from it (itself included)."""
    n = len(records)
    remaining = np.ones(n, dtype=int)
    for i in range(n - 2, -1, -1):
        same = (records[i]["level"], records[i]["episode"]) == (
            records[i + 1]["level"], records[i + 1]["episode"])
        remaining[i] = remaining[i + 1] + 1 if same else 1
    return remaining


def coin_match(pred_cells, true_cells, cur_cells):
    """Predicted coin set (probability > 0.5) == true coin set; baseline: start coins."""
    pred_set = pred_cells > 0                      # logit > 0  <=>  sigmoid > 0.5
    true_set = true_cells > 0.5
    cur_set = cur_cells > 0.5
    applicable = torch.ones(len(true_cells), dtype=torch.bool)
    return (pred_set == true_set).all(dim=1), (cur_set == true_set).all(dim=1), applicable


def channel_specs():
    specs = {name: CHANNELS_TO_EVALUATE[name] for name in ("player", "patrol", "chaser")}
    specs["coin"] = (COIN_OUT_CHANNEL, "coin", (0, 1, 2))
    return specs


def self_check(records, X, Y):
    """Decode the TRUE next state as if it were a prediction: the result must equal the
    true next input state exactly (except two patrols sharing a cell). Proves the
    decoder, the layout and the phase advance are consistent."""
    levels = np.array([r["level"] for r in records])
    pred = Y.numpy().copy()
    # Turn the 0/1 occupancy channels into logits so the decoder sees "model-like" output.
    for ch in (0, 1, 2, 4, 5):
        pred[:, ch * 100:(ch + 1) * 100] = (pred[:, ch * 100:(ch + 1) * 100] > 0) * 10.0 - 5.0
    decoded = decode_next_state(pred, X[:, :STATE_SIZE].numpy(), levels)
    # True next input state: take the next record's state where it exists in the same episode.
    ok = bad = 0
    bad_examples = []
    shared = 0
    for i in range(len(records) - 1):
        if (records[i]["level"], records[i]["episode"]) != (
                records[i + 1]["level"], records[i + 1]["episode"]):
            continue
        true_next = X[i + 1, :STATE_SIZE].numpy()
        if np.array_equal(decoded[i], true_next):
            ok += 1
        else:
            bad += 1
            diff = np.nonzero(decoded[i] != true_next)[0]
            if len(bad_examples) < 3:
                bad_examples.append((i, diff[:6].tolist()))
            patrol_counts = true_next[4 * 100:5 * 100]
            shared += bool((patrol_counts > 1).any())
    print(f"Decoder self-check on {ok + bad} consecutive transitions: {ok} identical, "
          f"{bad} differ (of which {shared} have two patrols on one cell)")
    if bad_examples:
        print("  first differing examples (record, differing input indices):", bad_examples)
    return {"identical": ok, "different": bad, "different_with_shared_patrol_cell": shared}


def run_variant(variant, X, Y, records, remaining, limit):
    model = WorldModel(hidden_size=256)
    model.load_state_dict(torch.load(weights_path(variant), map_location="cpu"))
    model.eval()

    n = len(records) if limit is None else limit
    levels_all = np.array([r["level"] for r in records])
    actions = X[:, STATE_SIZE:].argmax(dim=1).numpy()
    idx = np.arange(n)
    columns = np.stack([actions[np.minimum(idx + j, len(records) - 1)] for j in range(MAX_K)],
                       axis=1)
    start_states = X[:n, :STATE_SIZE].numpy()
    levels = torch.tensor(levels_all[:n])
    specs = channel_specs()

    results = {c: {s: {} for s in SCOPES} for c in CHANNELS}
    for k, pred in rollout_predictions(model, start_states, columns, levels_all[:n], MAX_K):
        active = torch.tensor(remaining[:n] >= k)
        true_rows = torch.tensor(np.minimum(idx + k - 1, len(records) - 1))
        true = Y[true_rows]
        for name, (ch, method, valid_levels) in specs.items():
            if method == "coin":
                model_ok, base_ok, applicable = coin_match(
                    _cells(pred, ch), _cells(true, ch), _cells(X[:n], COIN_OUT_CHANNEL, from_input=True))
            else:
                model_ok, base_ok, applicable = _exact_match(
                    method, _cells(pred, ch), _cells(true, ch), _cells(X[:n], ch, from_input=True))
            valid = active & applicable & torch.isin(levels, torch.tensor(valid_levels))
            scope_masks = {"overall": valid}
            for lvl in valid_levels:
                scope_masks[f"level_{lvl}"] = valid & (levels == lvl)
            for scope in SCOPES:
                mask = scope_masks.get(scope)
                if mask is None:
                    results[name][scope][k] = {"n": 0, "model_correct": 0, "baseline_correct": 0,
                                               "model_accuracy": None, "baseline_accuracy": None}
                    continue
                cnt = int(mask.sum())
                m, b = int(model_ok[mask].sum()), int(base_ok[mask].sum())
                results[name][scope][k] = {
                    "n": cnt, "model_correct": m, "baseline_correct": b,
                    "model_accuracy": m / cnt if cnt else None,
                    "baseline_accuracy": b / cnt if cnt else None}
    return results


def first_k_at_or_below(per_k):
    for k in range(1, MAX_K + 1):
        d = per_k[k]
        if d["n"] and d["model_accuracy"] <= d["baseline_accuracy"]:
            return k
    return None


def print_tables(all_results):
    for variant, res in all_results.items():
        for scope in SCOPES:
            print(f"\n=== {variant} | {scope}: accuracy % MODEL / BASELINE (n) ===")
            print(f"{'k':>3}" + "".join(f"{c:>30}" for c in CHANNELS))
            for k in range(1, MAX_K + 1):
                cells = []
                for c in CHANNELS:
                    d = res[c][scope][k]
                    cells.append("n/a".rjust(30) if not d["n"] else
                                 f"{d['model_accuracy'] * 100:6.2f} / {d['baseline_accuracy'] * 100:6.2f}"
                                 f" ({d['n']})".rjust(30))
                print(f"{k:>3}" + "".join(cells))


def make_plot(all_results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = ("player", "patrol", "chaser")
    fig, axes = plt.subplots(len(SCOPES), len(names), figsize=(14, 12), sharex=True)
    palette = ("tab:blue", "tab:red", "tab:purple", "tab:green", "tab:orange")
    colors = {variant: palette[i % len(palette)]
              for i, variant in enumerate(all_results)}
    baseline_results = next(iter(all_results.values()))
    ks = list(range(1, MAX_K + 1))
    for r, scope in enumerate(SCOPES):
        for c, name in enumerate(names):
            ax = axes[r][c]
            drew = False
            for variant, res in all_results.items():
                per_k = res[name][scope]
                if not per_k[1]["n"]:
                    continue
                ax.plot(ks, [per_k[k]["model_accuracy"] * 100 for k in ks], marker="o",
                        color=colors[variant], label=f"{variant} (model)")
                drew = True
            if drew:
                base = baseline_results[name][scope]
                ax.plot(ks, [base[k]["baseline_accuracy"] * 100 for k in ks], "k--",
                        label="nothing moves (baseline)")
            else:
                ax.text(0.5, 0.5, "not applicable", ha="center", va="center",
                        transform=ax.transAxes)
            ax.set_title(f"{name} | {scope}")
            ax.set_ylim(0, 102)
            ax.grid(alpha=0.3)
            if r == len(SCOPES) - 1:
                ax.set_xlabel("steps ahead k")
            if c == 0:
                ax.set_ylabel("exact-match accuracy (%)")
    axes[0][0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Multi-step prediction accuracy of the world models (rollout on own predictions)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-prefix", default=str(RESULTS_DIR / "multistep_error"))
    parser.add_argument("--eval-data", default=EVAL_PATH,
                        help="held-out transition file (default: transitions_eval.pkl)")
    parser.add_argument("--variants", nargs="+", default=None,
                        help="world-model variants to compare (default: built-in legacy set)")
    parser.add_argument("--limit", type=int, default=None,
                        help="use only the first N eval records as start points (smoke tests)")
    parser.add_argument("--self-check", action="store_true", help="only run the decoder check")
    args = parser.parse_args()

    records = load_transitions(args.eval_data)
    X, Y = build_dataset(records)
    check = self_check(records, X, Y)
    if args.self_check:
        return

    json_path, png_path = Path(args.out_prefix + ".json"), Path(args.out_prefix + ".png")
    for p in (json_path, png_path):
        if p.exists():
            raise SystemExit(f"{p} already exists; not overwriting")

    remaining = remaining_steps(records)
    print(f"Eval records: {len(records)}; start points per k: " + ", ".join(
        f"k={k}: {int((remaining >= k).sum())}" for k in range(1, MAX_K + 1)))

    all_results, sanity = {}, {}
    requested_variants = args.variants or VARIANTS
    available_variants = [variant for variant in requested_variants
                          if weights_path(variant).exists()]
    missing_variants = sorted(set(requested_variants) - set(available_variants))
    if missing_variants:
        print("Skipping variants with no saved weights:", ", ".join(missing_variants))
    if not available_variants:
        raise SystemExit("No requested world-model variants have saved weights.")
    for variant in available_variants:
        print(f"\nRolling out {variant} ...")
        all_results[variant] = run_variant(variant, X, Y, records, remaining, args.limit)
        ref_path = RESULTS_DIR / f"{variant}_guard_channels.json"
        if ref_path.exists() and args.limit is None:
            ref_data = json.loads(ref_path.read_text())
            if ref_data.get("eval_file") != args.eval_data:
                print(f"  Skipping k=1 cross-check: {ref_path.name} used a different eval file")
                continue
            ref = ref_data["results"]
            sanity[variant] = {}
            for name in ("player", "patrol", "chaser"):
                old = ref[name]["overall"]["all"]["model_accuracy"]
                new = all_results[variant][name]["overall"][1]["model_accuracy"]
                sanity[variant][name] = {"guard_channels_json": old, "rollout_k1": new,
                                         "abs_difference": abs(old - new)}
                print(f"  k=1 check {name}: guard_channels.json {old * 100:.4f}% vs "
                      f"rollout {new * 100:.4f}% (difference {abs(old - new) * 100:.4f} points)")

    print_tables(all_results)

    print("\nFIRST k WHERE THE MODEL IS AT OR BELOW THE 'NOTHING MOVES' BASELINE "
          "(None = never within k=1..10)")
    crossover = {}
    for variant, res in all_results.items():
        crossover[variant] = {}
        for c in CHANNELS:
            crossover[variant][c] = {s: first_k_at_or_below(res[c][s]) for s in SCOPES}
            print(f"  {variant:<22}{c:<8}" + "  ".join(
                f"{s}: {crossover[variant][c][s]}" for s in SCOPES))

    json_path.parent.mkdir(exist_ok=True)
    json_path.write_text(json.dumps({
        "date": date.today().isoformat(),
        "eval_file": args.eval_data, "eval_seed_range": seed_range(records),
        "eval_transitions": len(records), "max_k": MAX_K,
        "start_points_per_k": {str(k): int((remaining >= k).sum()) for k in range(1, MAX_K + 1)},
        "limit": args.limit,
        "definitions": "see the module docstrings of learning/multistep_error.py and "
                       "learning/rollout.py; metrics follow learning/evaluate_world_model.py",
        "decoder_self_check": check,
        "k1_vs_guard_channels_json": sanity,
        "first_k_model_at_or_below_baseline": crossover,
        "results": {v: {c: {s: {str(k): d for k, d in per_k.items()} for s, per_k in scopes.items()}
                        for c, scopes in res.items()} for v, res in all_results.items()},
        "not_measured": ["variation between training seeds (one seed per world model)",
                         "the recorded actions come from a RANDOM policy, not from a planner",
                         "states reached by a planner are not the same distribution"],
    }, indent=2) + "\n")
    make_plot(all_results, png_path)
    print(f"\nSaved {json_path}\nSaved {png_path}")


if __name__ == "__main__":
    main()
