"""Evaluate the reward / termination model on the held-out set (seeds 10000+).

Run from the maze_world directory:
    python -m learning.evaluate_reward_model --variant reward_done_v1

Writes results/reward_done_v1.json (section "evaluation"). Refuses to run if
that section already exists, so earlier results are never overwritten.

Definitions
  termination: classes continue / reached_exit / caught. Timeout transitions
      have terminated=False and count as "continue" (see reward_model.py).
  precision/recall are computed on the subset being reported:
      recall    = TP / (true samples of the class in the subset)
      precision = TP / (samples of the subset PREDICTED as the class)
      None when the denominator is 0 (e.g. no exit transition exists in Level 1).
  "critical" is the flag stored in each record (see env_utils.is_critical).
  reward: argmax class -> reward value. Accuracy = exact value match, MAE =
      mean |predicted value - true value|. Truncated (timeout) transitions are
      EXCLUDED from the reward metrics and reported only as a count.
  baseline: always predict "continue" and the most common reward value in the
      TRAINING data.
"""

import argparse
import json
from collections import Counter
from datetime import date

import torch

from env_utils import load_transitions
from learning.evaluate_world_model import EVAL_BASE_SEED, EVAL_PATH
from learning.results_io import results_path, seed_range, update_result
from learning.reward_model import (
    REWARD_TENSOR, REWARD_VALUES, TERM_CAUGHT, TERM_CONTINUE, TERM_EXIT, TERM_NAMES,
    RewardDoneModel, build_labels, build_reward_dataset, weights_file)

N_TERM = len(TERM_NAMES)


def event_group(record):
    """Event type of a transition, matching the distinct reward-producing combinations."""
    events = set(record["events"])
    if "timeout" in events:
        return "timeout" + ("+wall_bump" if "wall_bump" in events else "") \
            + ("+coin" if "coin_collected" in events else "")
    if "exit_reached" in events:
        return "exit"
    if "player_caught" in events:
        if "coin_collected" in events:
            return "caught+coin"
        return "caught+wall_bump" if "wall_bump" in events else "caught"
    if "coin_collected" in events:
        return "coin"
    if "wall_bump" in events:
        return "wall_bump"
    return "plain_step"


def ratio(a, b):
    return a / b if b else None


def confusion(true, pred, mask):
    """3x3 matrix, rows = true class, columns = predicted class."""
    m = torch.zeros(N_TERM, N_TERM, dtype=torch.long)
    t, p = true[mask], pred[mask]
    for i in range(N_TERM):
        for j in range(N_TERM):
            m[i, j] = int(((t == i) & (p == j)).sum())
    return m


def class_metrics(true, pred, mask, cls):
    t, p = true[mask] == cls, pred[mask] == cls
    tp, n_true, n_pred = int((t & p).sum()), int(t.sum()), int(p.sum())
    return {"n_true": n_true, "n_predicted": n_pred, "tp": tp,
            "fn": n_true - tp, "fp": n_pred - tp,
            "recall": ratio(tp, n_true), "precision": ratio(tp, n_pred)}


def termination_block(true, pred, mask):
    return {
        "n": int(mask.sum()),
        "accuracy": ratio(int(((true == pred) & mask).sum()), int(mask.sum())),
        "confusion_rows_true_cols_pred": confusion(true, pred, mask).tolist(),
        "reached_exit": class_metrics(true, pred, mask, TERM_EXIT),
        "caught": class_metrics(true, pred, mask, TERM_CAUGHT),
    }


def reward_block(true_idx, pred_idx, mask):
    n = int(mask.sum())
    if n == 0:
        return {"n": 0, "accuracy": None, "mae": None}
    true_v, pred_v = REWARD_TENSOR[true_idx[mask]], REWARD_TENSOR[pred_idx[mask]]
    return {"n": n, "accuracy": float((true_idx[mask] == pred_idx[mask]).float().mean()),
            "mae": float((true_v - pred_v).abs().mean())}


def pct(x):
    return "   n/a" if x is None else f"{x * 100:6.2f}"


def print_term_row(name, b):
    e, c = b["reached_exit"], b["caught"]
    print(f"  {name:<22}n={b['n']:<7}acc {pct(b['accuracy'])}% | "
          f"exit: recall {pct(e['recall'])}% ({e['tp']}/{e['n_true']}) prec {pct(e['precision'])}% "
          f"(pred {e['n_predicted']}) | "
          f"caught: recall {pct(c['recall'])}% ({c['tp']}/{c['n_true']}) prec {pct(c['precision'])}% "
          f"(pred {c['n_predicted']})")


def print_confusion(title, m):
    print(f"  {title}")
    print(f"    {'true \\ pred':<14}" + "".join(f"{n:>14}" for n in TERM_NAMES))
    for i, row in enumerate(m):
        print(f"    {TERM_NAMES[i]:<14}" + "".join(f"{v:>14}" for v in row))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default="reward_done_v1")
    parser.add_argument("--train-data", default="transitions_uniform.pkl",
                        help="used only to find the most common reward for the baseline")
    parser.add_argument("--hidden-size", type=int, default=128)
    args = parser.parse_args()

    path = results_path(args.variant)
    if path.exists() and "evaluation" in json.loads(path.read_text()):
        raise SystemExit(f"results/{path.name} already has an 'evaluation' section; "
                         "not overwriting. Remove it yourself if you want to re-run.")

    records = load_transitions(EVAL_PATH)
    X, term_true, reward_true, reward_mask = build_reward_dataset(records)
    levels = torch.tensor([r["level"] for r in records])
    critical = torch.tensor([bool(r["critical"]) for r in records])
    groups = [event_group(r) for r in records]
    print(f"Held-out eval set: {tuple(X.shape)} (seeds {EVAL_BASE_SEED}+), "
          f"{int((~reward_mask).sum())} timeout transitions excluded from reward metrics")

    model = RewardDoneModel(hidden_size=args.hidden_size)
    model.load_state_dict(torch.load(weights_file(args.variant)))
    model.eval()
    with torch.no_grad():
        term_logits, reward_logits = model(X)
    term_pred = term_logits.argmax(dim=1)
    reward_pred = reward_logits.argmax(dim=1)

    # Baseline: always "continue" + the most common TRAINING reward value.
    train_records = load_transitions(args.train_data)
    _, train_reward, train_mask = build_labels(train_records)
    common_idx = int(torch.bincount(train_reward[train_mask], minlength=len(REWARD_VALUES)).argmax())
    print(f"Baseline: always 'continue', always reward {REWARD_VALUES[common_idx]:+.2f} "
          "(most common in training data)")
    term_base = torch.full_like(term_true, TERM_CONTINUE)
    reward_base = torch.full_like(reward_true, common_idx)

    everyone = torch.ones_like(critical)
    scopes = {"overall": everyone, "level_0": levels == 0, "level_1": levels == 1,
              "level_2": levels == 2, "critical": critical, "non_critical": ~critical}

    # ---- termination ------------------------------------------------------
    term_report = {name: {"model": termination_block(term_true, term_pred, m),
                          "baseline_always_continue": termination_block(term_true, term_base, m)}
                   for name, m in scopes.items()}
    print("\n== TERMINATION (model) ==")
    print_confusion("confusion, overall (model)", term_report["overall"]["model"]
                    ["confusion_rows_true_cols_pred"])
    print_confusion("confusion, overall (baseline)", term_report["overall"]["baseline_always_continue"]
                    ["confusion_rows_true_cols_pred"])
    for name in scopes:
        print_term_row(name + " MODEL", term_report[name]["model"])
        print_term_row(name + " BASELINE", term_report[name]["baseline_always_continue"])
    for lvl in (0, 1, 2):
        print_confusion(f"confusion, level {lvl} (model)",
                        term_report[f"level_{lvl}"]["model"]["confusion_rows_true_cols_pred"])
    for name in ("critical", "non_critical"):
        print_confusion(f"confusion, {name} (model)",
                        term_report[name]["model"]["confusion_rows_true_cols_pred"])

    # ---- reward -----------------------------------------------------------
    reward_report = {"overall": {}, "by_level": {}, "by_event_type": {}}
    reward_report["overall"] = {
        "model": reward_block(reward_true, reward_pred, reward_mask),
        "baseline": reward_block(reward_true, reward_base, reward_mask)}
    for lvl in (0, 1, 2):
        m = reward_mask & (levels == lvl)
        reward_report["by_level"][f"level_{lvl}"] = {
            "model": reward_block(reward_true, reward_pred, m),
            "baseline": reward_block(reward_true, reward_base, m)}
    for g in sorted({g for g in groups if not g.startswith("timeout")}):
        m = reward_mask & torch.tensor([x == g for x in groups])
        entry = {"model": reward_block(reward_true, reward_pred, m),
                 "baseline": reward_block(reward_true, reward_base, m),
                 "true_value": REWARD_VALUES[int(reward_true[m][0])]}
        wrong = Counter(REWARD_VALUES[int(p)] for p, t in zip(reward_pred[m], reward_true[m])
                        if p != t)
        entry["wrong_predictions_by_value"] = {f"{k:+.2f}": v for k, v in sorted(wrong.items())}
        reward_report["by_event_type"][g] = entry
    reward_report["timeout_transitions_excluded"] = {
        "count": int((~reward_mask).sum()),
        "groups": dict(Counter(g for g in groups if g.startswith("timeout"))),
        "note": "reward -5.0 (+ step/bump/coin) depends on the step counter, which is not in X"}

    print("\n== REWARD (non-timeout transitions) ==")
    o = reward_report["overall"]
    print(f"  overall  MODEL acc {pct(o['model']['accuracy'])}% MAE {o['model']['mae']:.4f} | "
          f"BASELINE acc {pct(o['baseline']['accuracy'])}% MAE {o['baseline']['mae']:.4f} "
          f"(n={o['model']['n']})")
    for k, v in reward_report["by_level"].items():
        print(f"  {k:<9}MODEL acc {pct(v['model']['accuracy'])}% MAE {v['model']['mae']:.4f} | "
              f"BASELINE acc {pct(v['baseline']['accuracy'])}% MAE {v['baseline']['mae']:.4f} "
              f"(n={v['model']['n']})")
    print(f"  {'event type':<18}{'true':>8}{'n':>8}  {'MODEL acc':>10}{'MAE':>9}  "
          f"{'BASE acc':>9}{'MAE':>9}  wrong predictions")
    for g, v in reward_report["by_event_type"].items():
        print(f"  {g:<18}{v['true_value']:>+8.2f}{v['model']['n']:>8}  "
              f"{pct(v['model']['accuracy']):>10}{v['model']['mae']:>9.4f}  "
              f"{pct(v['baseline']['accuracy']):>9}{v['baseline']['mae']:>9.4f}  "
              f"{v['wrong_predictions_by_value'] or '-'}")

    # ---- agreement between the two heads (planner would use both) -----------
    reward_says_exit = REWARD_TENSOR[reward_pred] > 5
    reward_says_caught = REWARD_TENSOR[reward_pred] < -8
    head_implied = torch.zeros_like(term_pred)
    head_implied[reward_says_exit] = TERM_EXIT
    head_implied[reward_says_caught] = TERM_CAUGHT
    disagree = int(((head_implied != term_pred) & reward_mask).sum())
    consistency = {"rows": int(reward_mask.sum()), "disagreements": disagree,
                   "note": "reward head value >5 means exit, < -8 means caught; compared with the "
                           "termination head on non-timeout rows"}
    print(f"\nHead agreement: {disagree} of {consistency['rows']} non-timeout rows where the reward "
          "head's implied termination differs from the termination head")

    # ---- timeout rows in the termination head ----------------------------------
    timeout_rows = ~reward_mask
    timeout_note = {
        "count": int(timeout_rows.sum()),
        "predicted_as_continue": int(((term_pred == TERM_CONTINUE) & timeout_rows).sum()),
        "note": "terminated=False, so label is continue; the model cannot know a timeout is coming"}

    out = {
        "variant": args.variant,
        "date": date.today().isoformat(),
        "eval_file": EVAL_PATH,
        "eval_seed_range": seed_range(records),
        "eval_transitions": len(records),
        "definitions": "see the module docstring of learning/evaluate_reward_model.py",
        "baseline": {"termination": "always continue",
                     "reward": f"always {REWARD_VALUES[common_idx]:+.2f} (most common in training data)"},
        "termination": term_report,
        "reward": reward_report,
        "head_agreement": consistency,
        "timeout_rows_in_termination_head": timeout_note,
        "not_measured": ["variation between training seeds (one seed)",
                         "behaviour on imagined (world-model) states instead of real states"],
    }
    update_result(args.variant, evaluation=out)
    print(f"\nSaved results/{path.name}")


if __name__ == "__main__":
    main()
