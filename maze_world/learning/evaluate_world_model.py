import math
import os
from pathlib import Path

import torch

from env_utils import collect_transitions, load_transitions, save_transitions
from game_config import CHASER_MEMORY_TICKS
from learning.collect_chaser_data import chaser_state
from learning.world_model import (
    WorldModel,
    build_dataset,
    DYNAMIC_CHANNELS,
    GRID_CELLS,
    PLAYER_CHANNEL,
    STATIC_CHANNELS,
)

EVAL_BASE_SEED = 10000          # shared harness: train seeds 0-9999, eval 10000+
EVAL_EPISODES_PER_LEVEL = 100
EVAL_PATH = "transitions_eval.pkl"
PLAYER_INPUT_SLICE = slice(3 * GRID_CELLS, 4 * GRID_CELLS)   # player channel in the input


def load_eval_records(path=EVAL_PATH, env_kwargs=None,
                      episodes_per_level=EVAL_EPISODES_PER_LEVEL, base_seed=EVAL_BASE_SEED):
    """Random-policy transitions on held-out seeds (never used for training).

    path selects the eval file and env_kwargs the game it is built in (only used if the file is
    missing and has to be built). With the defaults this is the original eval cache, exactly as
    before. An existing file is loaded, never rebuilt."""
    if os.path.exists(path):
        return load_transitions(path)
    records = collect_transitions(
        levels=[0, 1, 2],
        episodes_per_level=episodes_per_level,
        base_seed=base_seed,
        env_kwargs=env_kwargs,
    )
    save_transitions(records, path)
    return records


def decode_predictions(pred):
    """Reshape a flat (N, 700) prediction back into (N, 7, 10, 10) grids."""
    n = pred.shape[0]
    return pred.reshape(n, DYNAMIC_CHANNELS, 10, 10)


def player_channel_accuracy(model, X, Y):
    """Fraction of samples where the model's predicted player cell matches
    the true next player cell. Player is channel index 1 among the 7
    dynamic channels (coin=0, player=1, patrol=2, patrol_dir=3,
    patrol_target=4, chaser=5, chaser_target=6)."""
    model.eval()
    with torch.no_grad():
        pred = model(X)

    pred_grids = decode_predictions(pred)
    true_grids = decode_predictions(Y)

    pred_player = pred_grids[:, PLAYER_CHANNEL].reshape(len(X), -1).argmax(dim=1)
    true_player = true_grids[:, PLAYER_CHANNEL].reshape(len(X), -1).argmax(dim=1)

    return (pred_player == true_player).float().mean().item()


def stay_put_baseline(X, Y):
    """Accuracy of the trivial predictor 'the player does not move'."""
    cur = X[:, PLAYER_INPUT_SLICE].argmax(dim=1)
    nxt = decode_predictions(Y)[:, PLAYER_CHANNEL].reshape(len(X), -1).argmax(dim=1)
    return (cur == nxt).float().mean().item()


# ----------------------------------------------------------------------
# Guard channels and critical / non-critical split
# ----------------------------------------------------------------------
# Dynamic channel indices in the model output (coin=0, player=1, patrol=2,
# patrol_dir=3, patrol_target=4, chaser=5, chaser_target=6). The same grid sits
# at input channel (dynamic index + STATIC_CHANNELS), which is what the
# "no-change" baseline reads.
#
# Metrics (every one is a per-transition EXACT match, averaged over transitions):
#   player:         argmax cell of the prediction == true next player cell.
#   patrol,
#   patrol_target,
#   chaser:         exact SET match. Let k be the number of distinct cells that
#                   are occupied in the true next state (value > 0); this equals
#                   the number of guards unless two guards share a cell. The
#                   predicted set is the k highest-scoring cells. It matches only
#                   if it equals the true set exactly. Giving the model the true
#                   k is generous to the model.
#   chaser_target_recall, chaser_target_specificity, chaser_target_balanced:
#                   the target cell can be absent (chaser has no memory). The model
#                   "says a target exists" if its largest predicted cell exceeds
#                   0.5 / CHASER_MEMORY_TICKS (half the smallest non-zero memory
#                   value).
#                     recall      = fraction of samples that HAVE a true target
#                                   where the model says a target exists.
#                     specificity = fraction of samples with NO true target where
#                                   the model says no target.
#                     balanced    = (recall + specificity) / 2.
#                   A model that always answers "present" gets recall 100%,
#                   specificity 0% and balanced accuracy 50%, so the metric can no
#                   longer be gamed. The plain presence accuracy used earlier
#                   could be: always answering "present" scored the share of
#                   samples that have a target. The baseline uses the current
#                   state's target presence in the same way.
#   chaser_target_cell:
#                   only samples whose true next state HAS a target. Match if the
#                   predicted argmax cell is the true target cell. Ignores the
#                   decayed memory value, which varies from 1/12 to 1.
#   An earlier version required all 100 cells to fall on the correct side of the
#   threshold at once. MSE-trained outputs carry small noise on empty cells, so
#   one noisy cell failed the whole sample; that metric was far too brittle and
#   is replaced by the two metrics above.
#   no-change baseline: the same match, using the CURRENT state's channel as the
#                   prediction of the next state (cells > 0 for set/presence
#                   metrics, argmax for player and chaser_target_cell; for
#                   chaser_target_cell the baseline is wrong when the current
#                   state has no target).
CHANNELS_TO_EVALUATE = {
    # name: (dynamic channel index, method, levels where the channel exists)
    "player": (1, "argmax", (0, 1, 2)),
    "patrol": (2, "topk_set", (0, 1, 2)),
    "patrol_target": (4, "topk_set", (0, 1, 2)),
    "chaser": (5, "topk_set", (1, 2)),
    "chaser_target_recall": (6, "presence_recall", (1, 2)),
    "chaser_target_specificity": (6, "presence_specificity", (1, 2)),
    "chaser_target_cell": (6, "target_cell", (1, 2)),
}
# chaser_target_balanced is derived from recall and specificity in
# guard_channel_report; it is listed here only to fix the output order.
CHANNEL_ORDER = ("player", "patrol", "patrol_target", "chaser",
                 "chaser_target_recall", "chaser_target_specificity",
                 "chaser_target_balanced", "chaser_target_cell")
SPLITS = ("all", "critical", "non_critical")


def _cells(tensor, channel, from_input=False):
    offset = (channel + STATIC_CHANNELS) if from_input else channel
    return tensor[:, offset * GRID_CELLS:(offset + 1) * GRID_CELLS]


TARGET_THRESHOLD = 0.5 / CHASER_MEMORY_TICKS


def _exact_match(method, pred_cells, true_cells, cur_cells):
    """Returns (model_match, baseline_match, applicable), boolean tensors (N,).
    Only samples where `applicable` is True are scored."""
    true_mask = true_cells > 0
    cur_mask = cur_cells > 0
    applicable = torch.ones(len(true_cells), dtype=torch.bool)
    if method == "argmax":
        model = pred_cells.argmax(dim=1) == true_cells.argmax(dim=1)
        baseline = cur_cells.argmax(dim=1) == true_cells.argmax(dim=1)
        return model, baseline, applicable
    if method in ("presence_recall", "presence_specificity"):
        pred_has = pred_cells.max(dim=1).values > TARGET_THRESHOLD
        cur_has = cur_mask.any(dim=1)
        true_has = true_mask.any(dim=1)
        if method == "presence_recall":
            return pred_has, cur_has, true_has              # scored where a target exists
        return ~pred_has, ~cur_has, ~true_has               # scored where none exists
    if method == "target_cell":
        applicable = true_mask.any(dim=1)
        true_cell = true_cells.argmax(dim=1)
        model = pred_cells.argmax(dim=1) == true_cell
        baseline = cur_mask.any(dim=1) & (cur_cells.argmax(dim=1) == true_cell)
        return model, baseline, applicable
    # topk_set
    k = true_mask.sum(dim=1, keepdim=True)
    rank = pred_cells.argsort(dim=1, descending=True).argsort(dim=1)
    pred_mask = rank < k
    return (pred_mask == true_mask).all(dim=1), (cur_mask == true_mask).all(dim=1), applicable


def chaser_target_diagnostics(model, X, Y, records):
    """Print numbers that show why the old chaser_target metric scored 0%."""
    model.eval()
    with torch.no_grad():
        pred = model(X)
    levels = torch.tensor([r["level"] for r in records])
    sel = torch.isin(levels, torch.tensor((1, 2)))
    p = _cells(pred, 6)[sel]
    t = _cells(Y, 6)[sel]
    has = (t > 0).any(dim=1)
    old_pred_mask = p > TARGET_THRESHOLD
    old_exact = (old_pred_mask == (t > 0)).all(dim=1)
    print("chaser_target diagnostics (Levels 1-2):")
    print(f"  samples: {len(t)}, with a true target: {int(has.sum())} "
          f"({has.float().mean()*100:.1f}%)")
    print(f"  true non-zero values: min {t[t > 0].min():.4f}, max {t[t > 0].max():.4f}; "
          f"threshold used: {TARGET_THRESHOLD:.4f}")
    print(f"  no-target samples: mean #cells above threshold = "
          f"{old_pred_mask[~has].sum(dim=1).float().mean():.2f}, "
          f"mean max prediction = {p[~has].max(dim=1).values.mean():.4f}")
    if has.any():
        at_true = p[has].gather(1, t[has].argmax(dim=1, keepdim=True)).squeeze(1)
        print(f"  target samples: mean prediction at the true cell = "
              f"{at_true.mean():.4f}, fraction above threshold = "
              f"{(at_true > TARGET_THRESHOLD).float().mean()*100:.1f}%, "
              f"mean #cells above threshold = {old_pred_mask[has].sum(dim=1).float().mean():.2f}")
    print(f"  OLD all-100-cells exact-set metric: {old_exact.float().mean()*100:.2f}% "
          f"({int(old_exact.sum())} of {len(t)} correct)")


def guard_channel_report(model, X, Y, records):
    """Returns {channel: {scope: {split: {n, model_correct, baseline_correct,
    model_accuracy, baseline_accuracy}}}}, scope = overall / level_0 / level_1 / level_2."""
    model.eval()
    with torch.no_grad():
        pred = model(X)

    levels = torch.tensor([r["level"] for r in records])
    critical = torch.tensor([bool(r["critical"]) for r in records])
    split_masks = {"all": torch.ones_like(critical), "critical": critical,
                   "non_critical": ~critical}

    report = {}
    for name, (ch, method, valid_levels) in CHANNELS_TO_EVALUATE.items():
        model_ok, base_ok, applicable = _exact_match(
            method, _cells(pred, ch), _cells(Y, ch), _cells(X, ch, from_input=True))
        valid = torch.isin(levels, torch.tensor(valid_levels)) & applicable
        scopes = {"overall": valid}
        for lvl in valid_levels:
            scopes[f"level_{lvl}"] = (levels == lvl) & applicable
        report[name] = {}
        for scope, scope_mask in scopes.items():
            report[name][scope] = {}
            for split in SPLITS:
                mask = scope_mask & split_masks[split]
                n = int(mask.sum())
                m = int(model_ok[mask].sum())
                b = int(base_ok[mask].sum())
                report[name][scope][split] = {
                    "n": n,
                    "model_correct": m,
                    "baseline_correct": b,
                    "model_accuracy": m / n if n else None,
                    "baseline_accuracy": b / n if n else None,
                }

    # Balanced accuracy for the chaser target: mean of recall and specificity.
    balanced = {}
    for scope in report["chaser_target_recall"]:
        balanced[scope] = {}
        for split in SPLITS:
            rec = report["chaser_target_recall"][scope][split]
            spec = report["chaser_target_specificity"][scope][split]
            entry = {"n": rec["n"] + spec["n"], "n_pos": rec["n"], "n_neg": spec["n"],
                     "model_correct": None, "baseline_correct": None,
                     "model_accuracy": None, "baseline_accuracy": None}
            if rec["n"] and spec["n"]:
                entry["model_accuracy"] = (rec["model_accuracy"] + spec["model_accuracy"]) / 2
                entry["baseline_accuracy"] = (
                    rec["baseline_accuracy"] + spec["baseline_accuracy"]) / 2
            balanced[scope][split] = entry
    report["chaser_target_balanced"] = balanced
    return {name: report[name] for name in CHANNEL_ORDER}


def _pct(x):
    return "   n/a" if x is None else f"{x * 100:6.2f}"


def _scope_label(scope):
    return scope.replace("level_", "L")


def print_guard_report(report):
    def cell(d):
        if d["model_accuracy"] is None:
            return f"- (n={d['n']})".ljust(42)
        if d["model_correct"] is None:    # balanced accuracy: no single error count
            return (f"{_pct(d['model_accuracy'])} / {_pct(d['baseline_accuracy'])}"
                    f"  n={d['n']} (+{d['n_pos']}/-{d['n_neg']})").ljust(42)
        errors = d["n"] - d["model_correct"]
        return (f"{_pct(d['model_accuracy'])} / {_pct(d['baseline_accuracy'])}"
                f"  err={errors} n={d['n']}").ljust(42)

    print("Cell format: MODEL% / NO-CHANGE-BASELINE%  err=<model errors> n=<samples>")
    print("(balanced accuracy shows n=<total> (+<with target>/-<without target>))")
    print(f"{'channel':<26}{'scope':<9}" + "".join(s.ljust(42) for s in SPLITS))
    for name, scopes in report.items():
        for scope, splits in scopes.items():
            print(f"{name:<26}{_scope_label(scope):<9}"
                  + "".join(cell(splits[s]) for s in SPLITS))
        print()


def print_comparison(report, label, cmp_report, cmp_label):
    """One block per channel: new model, comparison model and baseline side by
    side, all transitions, overall and per level."""
    def acc_err(d):
        if d is None or d["model_accuracy"] is None:
            return "n/a"
        text = _pct(d["model_accuracy"]).strip()
        if d["model_correct"] is not None:
            text += f" (err {d['n'] - d['model_correct']})"
        return text

    def base_err(d):
        if d["baseline_accuracy"] is None:
            return "n/a"
        text = _pct(d["baseline_accuracy"]).strip()
        if d["baseline_correct"] is not None:
            text += f" (err {d['n'] - d['baseline_correct']})"
        return text

    w = max(len(label), len(cmp_label), 8) + 14
    print(f"\nSIDE BY SIDE: {label} | {cmp_label} | no-change baseline "
          "(accuracy % and number of errors)")
    for split in SPLITS:
        print(f"\n=== split: {split} ===")
        for name in CHANNEL_ORDER:
            print(f"\n{name}")
            print(f"  {'scope':<7}{'n':>8}  {label:<{w}}{cmp_label:<{w}}baseline")
            for scope, splits in report[name].items():
                d = splits[split]
                c = cmp_report[name][scope][split] if cmp_report else None
                print(f"  {_scope_label(scope):<7}{d['n']:>8}  {acc_err(d):<{w}}"
                      f"{acc_err(c):<{w}}{base_err(d)}")


def _scopes(levels, valid_levels, applicable):
    scopes = {"overall": torch.isin(levels, torch.tensor(valid_levels)) & applicable}
    for lvl in valid_levels:
        scopes[f"level_{lvl}"] = (levels == lvl) & applicable
    return scopes


def chaser_distance_accuracy_report(model, X, Y, records, near_distance=3):
    """Exact chaser-set accuracy split by current Manhattan distance and actual movement."""
    model.eval()
    with torch.no_grad():
        prediction = model(X)

    channel = CHANNELS_TO_EVALUATE["chaser"][0]
    correct, _, applicable = _exact_match(
        "topk_set", _cells(prediction, channel), _cells(Y, channel),
        _cells(X, channel, from_input=True))
    before = [chaser_state(record["obs"]) for record in records]
    after = [chaser_state(record["next_obs"]) for record in records]
    present = torch.tensor([state is not None for state in before])
    near = torch.tensor([
        state is not None and state["distance"] <= near_distance for state in before])
    moved = torch.tensor([
        old is not None and new is not None and old["pos"] != new["pos"]
        for old, new in zip(before, after)])
    scopes = {
        "all_chaser_transitions": present,
        "near_chaser": near,
        "far_chaser": present & ~near,
        "near_chaser_moved": near & moved,
        "all_chaser_moved": present & moved,
    }

    result = {"near_distance": near_distance, "scopes": {}}
    for name, scope in scopes.items():
        mask = scope & applicable
        n = int(mask.sum())
        n_correct = int(correct[mask].sum())
        result["scopes"][name] = {
            "n": n,
            "correct": n_correct,
            "accuracy": n_correct / n if n else None,
        }
    return result


def print_chaser_distance_accuracy_report(report, label):
    print(f"\nCHASER exact-set accuracy by current distance ({label})")
    for scope, metrics in report["scopes"].items():
        accuracy = ("n/a" if metrics["accuracy"] is None
                    else f"{metrics['accuracy'] * 100:.2f}%")
        print(f"  {scope:<25} {metrics['correct']}/{metrics['n']} ({accuracy})")


def paired_comparison(model_a, model_b, X, Y, records):
    """Per-transition comparison of two models on the SAME eval transitions.

    For every channel, scope and split it counts: both correct, only A correct,
    only B correct, neither correct. This uses one trained model per variant, so
    it does NOT capture variation between training seeds."""
    for m in (model_a, model_b):
        m.eval()
    with torch.no_grad():
        pred_a, pred_b = model_a(X), model_b(X)
    levels = torch.tensor([r["level"] for r in records])
    critical = torch.tensor([bool(r["critical"]) for r in records])
    split_masks = {"all": torch.ones_like(critical), "critical": critical,
                   "non_critical": ~critical}

    out = {}
    for name, (ch, method, valid_levels) in CHANNELS_TO_EVALUATE.items():
        cur, true = _cells(X, ch, from_input=True), _cells(Y, ch)
        a_ok, base_ok, applicable = _exact_match(method, _cells(pred_a, ch), true, cur)
        b_ok, _, _ = _exact_match(method, _cells(pred_b, ch), true, cur)
        out[name] = {}
        for scope, scope_mask in _scopes(levels, valid_levels, applicable).items():
            out[name][scope] = {}
            for split in SPLITS:
                mask = scope_mask & split_masks[split]
                out[name][scope][split] = {
                    "n": int(mask.sum()),
                    "a_correct": int(a_ok[mask].sum()),
                    "b_correct": int(b_ok[mask].sum()),
                    "baseline_correct": int(base_ok[mask].sum()),
                    "both_correct": int((a_ok & b_ok)[mask].sum()),
                    "only_a_correct": int((a_ok & ~b_ok)[mask].sum()),
                    "only_b_correct": int((~a_ok & b_ok)[mask].sum()),
                    "neither_correct": int((~a_ok & ~b_ok)[mask].sum()),
                    "a_only_vs_baseline": int((a_ok & ~base_ok)[mask].sum()),
                    "baseline_only_vs_a": int((~a_ok & base_ok)[mask].sum()),
                    "b_only_vs_baseline": int((b_ok & ~base_ok)[mask].sum()),
                    "baseline_only_vs_b": int((~b_ok & base_ok)[mask].sum()),
                }
    return out


PAIRED_NOTE = ("Paired counts use the same eval transitions for both models, but only ONE "
               "training seed per variant was run. They do not capture variation between "
               "training seeds, so a small difference may be seed noise.")


def print_paired_summary(paired, label_a, label_b):
    """A = first model (e.g. weighted), B = second model (e.g. uniform)."""
    print("\nPAIRED COMPARISON on the same eval transitions")
    print(f"  A = {label_a}   B = {label_b}")
    print("  correct counts out of n; 'only A' = transitions only A got right, "
          "'only B' = only B got right")
    for split in ("critical", "non_critical"):
        print(f"\n=== split: {split} ===")
        print(f"{'channel':<26}{'scope':<8}{'n':>7}{'A correct':>11}{'B correct':>11}"
              f"{'A-B':>6}{'baseline':>10}{'only A':>8}{'only B':>8}")
        for name in CHANNEL_ORDER:
            if name == "chaser_target_balanced":
                continue    # derived metric, no per-transition correctness
            for scope, splits in paired[name].items():
                d = splits[split]
                print(f"{name:<26}{_scope_label(scope):<8}{d['n']:>7}{d['a_correct']:>11}"
                      f"{d['b_correct']:>11}{d['a_correct'] - d['b_correct']:>+6}"
                      f"{d['baseline_correct']:>10}{d['only_a_correct']:>8}{d['only_b_correct']:>8}")
            print()
    print("NOTE:", PAIRED_NOTE)


# ----------------------------------------------------------------------
# Final written report (printed and saved in the JSON)
# ----------------------------------------------------------------------
HANDFUL = 10    # a net difference of this many transitions or fewer is called "a handful"
REPORT_CHANNELS = ("player", "patrol", "patrol_target", "chaser")


def _sign_test_p(count_a, count_b):
    """Two-sided exact sign test: if the two models were equally good, each
    disagreement would favour either one with probability 0.5. This measures
    only the sampling noise of the finite eval set, NOT training-seed variation."""
    n = count_a + count_b
    if n == 0:
        return 1.0
    k = min(count_a, count_b)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def _compare_verdict(net, p, name_hi, name_lo):
    if abs(net) <= HANDFUL:
        return f"difference of only {net:+d} transitions: a handful"
    if p >= 0.05:
        return f"{net:+d} transitions, not distinguishable from eval-set noise (sign test p={p:.3f})"
    direction = "higher" if net > 0 else "lower"
    return (f"{net:+d} transitions, {direction}; larger than eval-set noise (sign test "
            f"p={p:.3f}), but training-seed variation was NOT measured, so this is "
            "not shown to be a real improvement or loss")


def build_final_report(paired, label_a, label_b):
    """Returns (lines, details). A = first model (weighted), B = second (uniform)."""
    lines, details = [], {"weighted_vs_uniform": {}, "chaser_critical_vs_baseline": {}}

    for split, title in (("critical", "CRITICAL transitions"),
                         ("non_critical", "NON-CRITICAL transitions")):
        lines.append(f"{title}: {label_a} (A) vs {label_b} (B), correct counts")
        for name in REPORT_CHANNELS:
            for scope, splits in paired[name].items():
                d = splits[split]
                if d["n"] == 0:
                    continue
                net = d["a_correct"] - d["b_correct"]
                p = _sign_test_p(d["only_a_correct"], d["only_b_correct"])
                verdict = _compare_verdict(net, p, label_a, label_b)
                lines.append(
                    f"  {name:<14}{_scope_label(scope):<9} n={d['n']:<6} "
                    f"A {d['a_correct']} ({d['a_correct'] / d['n'] * 100:.2f}%)  "
                    f"B {d['b_correct']} ({d['b_correct'] / d['n'] * 100:.2f}%)  "
                    f"only A {d['only_a_correct']}, only B {d['only_b_correct']}: {verdict}")
                details["weighted_vs_uniform"].setdefault(split, {}).setdefault(name, {})[scope] = {
                    "n": d["n"], "a_correct": d["a_correct"], "b_correct": d["b_correct"],
                    "net_a_minus_b": net, "only_a": d["only_a_correct"],
                    "only_b": d["only_b_correct"], "sign_test_p": p, "verdict": verdict}
        lines.append("")

    lines.append("CHASER on CRITICAL transitions vs the no-change baseline")
    for scope, splits in paired["chaser"].items():
        d = splits["critical"]
        if d["n"] == 0:
            continue
        for tag, label, correct, only_m, only_b in (
                ("a", label_a, d["a_correct"], d["a_only_vs_baseline"], d["baseline_only_vs_a"]),
                ("b", label_b, d["b_correct"], d["b_only_vs_baseline"], d["baseline_only_vs_b"])):
            net = correct - d["baseline_correct"]
            p = _sign_test_p(only_m, only_b)
            verdict = _compare_verdict(net, p, label, "baseline")
            lines.append(
                f"  {_scope_label(scope):<9} {label}: {correct} correct "
                f"({correct / d['n'] * 100:.2f}%) vs baseline {d['baseline_correct']} "
                f"({d['baseline_correct'] / d['n'] * 100:.2f}%) of n={d['n']}: {verdict}")
            details["chaser_critical_vs_baseline"].setdefault(scope, {})[label] = {
                "n": d["n"], "model_correct": correct,
                "baseline_correct": d["baseline_correct"], "net_model_minus_baseline": net,
                "sign_test_p": p, "verdict": verdict}
    lines.append("")

    def tally(split):
        higher = lower = handful = 0
        for name in REPORT_CHANNELS:
            for scope, splits in paired[name].items():
                d = splits[split]
                if d["n"] == 0:
                    continue
                net = d["a_correct"] - d["b_correct"]
                if abs(net) <= HANDFUL:
                    handful += 1
                elif net > 0:
                    higher += 1
                else:
                    lower += 1
        return higher, lower, handful

    for split in ("critical", "non_critical"):
        higher, lower, handful = tally(split)
        lines.append(f"SUMMARY {split}: across the channel/level rows above, {label_a} has "
                     f"more correct by more than {HANDFUL} in {higher} rows, fewer correct "
                     f"by more than {HANDFUL} in {lower} rows, and is within {HANDFUL} "
                     f"transitions in {handful} rows.")
        details[f"summary_{split}"] = {"a_higher": higher, "a_lower": lower,
                                       "within_handful": handful, "handful_threshold": HANDFUL}
    lines += [
        "",
        "MEASURED: every count above, on the same held-out eval transitions.",
        "NOT MEASURED: variation between training seeds (one seed per variant). The sign "
        "test only reflects the finite size of the eval set. A difference is called a "
        "handful when it is at most " + str(HANDFUL) + " transitions.",
        "REASONED, NOT TESTED: any explanation of why a difference appears. Weights are "
        "applied as mean(loss * weight) without normalisation (mean weight about 1.24), "
        "which also scales the overall loss; Adam largely cancels that, but it was not tested.",
    ]
    return lines, details


def gap_summary(report):
    """Critical vs non-critical accuracy and the gap (non-critical minus critical,
    in percentage points) for the model and for the no-change baseline."""
    out = {}
    for name, scopes in report.items():
        out[name] = {}
        for scope, splits in scopes.items():
            c, nc = splits["critical"], splits["non_critical"]
            row = {"n_critical": c["n"], "n_non_critical": nc["n"]}
            for key in ("model", "baseline"):
                ca, na = c[f"{key}_accuracy"], nc[f"{key}_accuracy"]
                row[f"{key}_critical"] = ca
                row[f"{key}_non_critical"] = na
                row[f"{key}_gap_points"] = None if ca is None or na is None else (na - ca) * 100
            mg, bg = row["model_gap_points"], row["baseline_gap_points"]
            row["model_gap_minus_baseline_gap_points"] = (
                None if mg is None or bg is None else mg - bg)
            out[name][scope] = row
    return out


def print_gap_summary(gaps, label):
    print(f"\nCRITICAL vs NON-CRITICAL, {label} model "
          "(gap = non-critical minus critical, in percentage points)")
    print(f"{'channel':<26}{'scope':<9}{'n crit':>7}{'n non':>8}  "
          f"{'MODEL crit':>10}{'non':>8}{'gap':>7}   "
          f"{'BASE crit':>9}{'non':>8}{'gap':>7}   {'model gap - base gap':>20}")
    for name, scopes in gaps.items():
        for scope, r in scopes.items():
            def pts(x):
                return "   n/a" if x is None else f"{x:6.2f}"
            print(f"{name:<26}{_scope_label(scope):<9}{r['n_critical']:>7}{r['n_non_critical']:>8}  "
                  f"{_pct(r['model_critical']):>10}{_pct(r['model_non_critical']):>8}"
                  f"{pts(r['model_gap_points']):>7}   "
                  f"{_pct(r['baseline_critical']):>9}{_pct(r['baseline_non_critical']):>8}"
                  f"{pts(r['baseline_gap_points']):>7}   "
                  f"{pts(r['model_gap_minus_baseline_gap_points']):>20}")
        print()


def loss_plateau(losses):
    """Relative change of the training loss over the last 5 epochs (from the end
    of epoch N-5 to the end of epoch N). Negative means the loss is still falling."""
    if losses is None or len(losses) < 6:
        return None
    window = losses[-6:]
    per_epoch = [(window[i] - window[i - 1]) / window[i - 1] * 100 for i in range(1, 6)]
    return {
        "epochs": len(losses),
        "loss_at_end_of_epoch_%d" % (len(losses) - 5): window[0],
        "loss_final": window[-1],
        "relative_change_over_last_5_epochs_percent": (window[-1] - window[0]) / window[0] * 100,
        "per_epoch_relative_change_percent": per_epoch,
    }


def key_facts(report):
    """Plain numbers behind the questions 'is the player near 100%?' and
    'does the chaser beat its no-change baseline?'."""
    facts = {}
    p = report["player"]["overall"]["all"]
    facts["player_overall"] = {
        "accuracy": p["model_accuracy"], "errors": p["n"] - p["model_correct"], "n": p["n"]}
    facts["player_by_level_critical"] = {
        scope: {"accuracy": s["critical"]["model_accuracy"],
                "errors": s["critical"]["n"] - s["critical"]["model_correct"],
                "n": s["critical"]["n"]}
        for scope, s in report["player"].items() if scope != "overall"}
    facts["chaser_vs_baseline"] = {}
    for scope, splits in report["chaser"].items():
        for split in SPLITS:
            d = splits[split]
            diff = d["model_correct"] - d["baseline_correct"]
            facts["chaser_vs_baseline"][f"{scope}/{split}"] = {
                "model_correct": d["model_correct"], "baseline_correct": d["baseline_correct"],
                "n": d["n"], "model_minus_baseline_correct": diff,
                "verdict": "beats baseline" if diff > 0 else (
                    "ties baseline" if diff == 0 else "below baseline")}
    return facts


def print_key_facts(facts, label):
    p = facts["player_overall"]
    print(f"\nKEY FACTS ({label} model)")
    print(f"  player overall: {p['accuracy']*100:.2f}% ({p['errors']} errors of {p['n']})")
    for scope, d in facts["player_by_level_critical"].items():
        if d["n"] == 0:
            continue
        print(f"  player critical {_scope_label(scope)}: {d['accuracy']*100:.2f}% "
              f"({d['errors']} errors of {d['n']})")
    for key, d in facts["chaser_vs_baseline"].items():
        print(f"  chaser {key:<24} model {d['model_correct']} vs baseline "
              f"{d['baseline_correct']} correct of {d['n']}: {d['verdict']} "
              f"({d['model_minus_baseline_correct']:+d})")


if __name__ == "__main__":
    import argparse
    import json
    from datetime import date

    from learning.results_io import (
        RESULTS_DIR, results_path, seed_range, update_result, weights_path)

    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default="uniform_ce",
                        help="run name whose weights (world_model_<variant>.pth) to evaluate")
    parser.add_argument("--eval-data", default=EVAL_PATH,
                        help="transition file to evaluate (default: transitions_eval.pkl)")
    parser.add_argument("--weights-file", default=None,
                        help="explicit weights file, overrides the variant's default path")
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--guard-channels", action="store_true",
                        help="only run the per-channel, critical/non-critical report")
    parser.add_argument("--compare-variant", default=None,
                        help="second variant evaluated live with the same metrics and "
                             "printed side by side (its weights are world_model_<variant>.pth)")
    parser.add_argument("--out", default=None,
                        help="guard-channel report filename/path (relative paths are under "
                             "results; default: <variant>_guard_channels.json)")
    parser.add_argument("--chaser-near-distance", type=int, default=3,
                        help="Manhattan distance threshold for the chaser accuracy split")
    args = parser.parse_args()

    if args.chaser_near_distance < 0:
        parser.error("--chaser-near-distance must be non-negative")

    records = load_eval_records(path=args.eval_data)
    X, Y = build_dataset(records)
    eval_seeds = seed_range(records)
    print("Held-out eval set:", X.shape, Y.shape,
          f"(seeds {eval_seeds[0]}-{eval_seeds[1]})")

    weights_file = args.weights_file or weights_path(args.variant)
    model = WorldModel(hidden_size=args.hidden_size)
    model.load_state_dict(torch.load(weights_file))

    if args.guard_channels:
        def training_info(variant):
            path = results_path(variant)
            if not path.exists():
                return {}
            return json.loads(path.read_text())

        info = training_info(args.variant)
        label = args.variant

        report = guard_channel_report(model, X, Y, records)
        print_guard_report(report)

        cmp_report, cmp_label, cmp_info, cmp_model = None, "n/a", {}, None
        if args.compare_variant:
            cmp_model = WorldModel(hidden_size=args.hidden_size)
            cmp_model.load_state_dict(torch.load(weights_path(args.compare_variant)))
            cmp_report = guard_channel_report(cmp_model, X, Y, records)
            cmp_info = training_info(args.compare_variant)
            cmp_label = args.compare_variant
        print_comparison(report, label, cmp_report, cmp_label)

        paired = None
        if cmp_report:
            paired = paired_comparison(model, cmp_model, X, Y, records)
            print_paired_summary(paired, label, cmp_label)
            final_lines, final_details = build_final_report(paired, label, cmp_label)
            print("\n" + "=" * 70 + "\nFINAL REPORT\n" + "=" * 70)
            print("\n".join(final_lines))

        gaps = gap_summary(report)
        print_gap_summary(gaps, label)
        cmp_gaps = gap_summary(cmp_report) if cmp_report else None

        plateau = loss_plateau(info.get("training", {}).get("epoch_losses"))
        cmp_plateau = loss_plateau(cmp_info.get("training", {}).get("epoch_losses"))
        print("\nTRAINING LOSS PLATEAU (relative change over the last 5 epochs; "
              "negative = still falling)")
        for name_, pl in ((label, plateau), (cmp_label, cmp_plateau)):
            if pl:
                steps = ", ".join(f"{v:+.1f}%" for v in pl["per_epoch_relative_change_percent"])
                print(f"  {name_}: {pl['relative_change_over_last_5_epochs_percent']:+.1f}% "
                      f"(final loss {pl['loss_final']:.4f}); per epoch: {steps}")
            elif name_ != "n/a":
                print(f"  {name_}: no epoch losses found in results JSON")

        facts = key_facts(report)
        print_key_facts(facts, label)
        cmp_facts = key_facts(cmp_report) if cmp_report else None
        if cmp_facts:
            print_key_facts(cmp_facts, cmp_label)

        chaser_distance_report = chaser_distance_accuracy_report(
            model, X, Y, records, args.chaser_near_distance)
        print_chaser_distance_accuracy_report(chaser_distance_report, label)
        cmp_chaser_distance_report = None
        if cmp_model is not None:
            cmp_chaser_distance_report = chaser_distance_accuracy_report(
                cmp_model, X, Y, records, args.chaser_near_distance)
            print_chaser_distance_accuracy_report(cmp_chaser_distance_report, cmp_label)

        chaser_target_diagnostics(model, X, Y, records)

        out = (RESULTS_DIR / f"{args.variant}_guard_channels.json" if args.out is None
               else Path(args.out))
        if args.out is not None and not out.is_absolute():
            out = RESULTS_DIR / out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({
            "variant": args.variant,
            "date": date.today().isoformat(),
            "model_file": os.path.basename(str(weights_file)),
            "training_torch_seed": info.get("hyperparameters", {}).get("torch_seed"),
            "training_summary": {
                "critical_weight": info.get("hyperparameters", {}).get("critical_weight"),
                "weight_application": info.get("hyperparameters", {}).get("weight_application"),
                "epochs": info.get("hyperparameters", {}).get("epochs"),
                "critical_training_records": info.get("dataset", {}).get("critical_records"),
                "critical_training_fraction": info.get("dataset", {}).get("critical_fraction"),
                "mean_sample_weight": info.get("dataset", {}).get("mean_sample_weight"),
            },
            "eval_file": args.eval_data,
            "eval_seed_range": seed_range(records),
            "eval_transitions": len(records),
            "chaser_distance_accuracy": chaser_distance_report,
            "metric_definitions": "see the comment block above CHANNELS_TO_EVALUATE in learning/evaluate_world_model.py",
            "results": report,
            "critical_gap_summary": gaps,
            "training_loss_plateau": plateau,
            "key_facts": facts,
            "paired_comparison": None if not paired else {
                "a": label, "b": cmp_label, "note": PAIRED_NOTE, "counts": paired,
            },
            "final_report": None if not paired else {
                "text": final_lines, "details": final_details,
            },
            "comparison": None if not cmp_report else {
                "variant": args.compare_variant,
                "label": cmp_label,
                "model_file": f"world_model_{args.compare_variant}.pth",
                "training_torch_seed": cmp_info.get("hyperparameters", {}).get("torch_seed"),
                "results": cmp_report,
                "chaser_distance_accuracy": cmp_chaser_distance_report,
                "critical_gap_summary": cmp_gaps,
                "training_loss_plateau": cmp_plateau,
                "key_facts": cmp_facts,
            },
        }, indent=2) + "\n")
        print(f"Saved {out}")
        raise SystemExit(0)

    acc = player_channel_accuracy(model, X, Y)
    base = stay_put_baseline(X, Y)
    print(f"Overall: model {acc*100:.1f}%  |  stay-put baseline {base*100:.1f}%  "
          f"(errors: {round((1 - acc) * len(X))} of {len(X)})")
    metrics = {
        "overall": {"n": len(X), "player_accuracy": acc, "stay_put_baseline": base},
        "by_level": {},
    }
    for lvl in (0, 1, 2):
        idx = [i for i, r in enumerate(records) if r["level"] == lvl]
        a = player_channel_accuracy(model, X[idx], Y[idx])
        b = stay_put_baseline(X[idx], Y[idx])
        print(f"Level {lvl}: model {a*100:.1f}%  |  stay-put {b*100:.1f}%  (n={len(idx)})")
        metrics["by_level"][str(lvl)] = {
            "n": len(idx), "player_accuracy": a, "stay_put_baseline": b,
        }

    update_result(
        args.variant,
        evaluation={
            "eval_set": "held-out (random policy)",
            "eval_file": args.eval_data,
            "eval_transitions": len(records),
            "eval_seed_range": seed_range(records),
            "metrics": metrics,
        },
    )
    print(f"Saved results/{args.variant}.json")
