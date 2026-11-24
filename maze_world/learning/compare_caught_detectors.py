"""Compare "caught" detectors on the held-out eval set (evaluation only).

Detectors
  v1        reward_done_v1 termination head (uniform loss)
  v2        reward_done_v2 termination head (class-weighted loss)
  rule      world model uniform_ce_all_e30 predicts the next state; "caught" when the
            predicted player cell equals any predicted guard cell.
              player = argmax cell of the predicted player channel
              guards = top-k cells of the predicted patrol channel plus top-k cells of the
                       predicted chaser channel, k = number of guards of that type in the
                       level config (known at planning time, so this is fair)
  v2_or_rule   v2 says caught OR the rule says caught
  rule_true_next_state   SANITY CHECK ONLY: the same rule applied to the TRUE next state.
            It separates "the rule is a bad idea" from "the world model's prediction is
            wrong". It is not a usable detector (it needs the true next state).

Metrics, overall / per level / critical / non_critical
  recall = TP / true caught, precision = TP / predicted caught,
  false alarms = predicted caught on transitions that are not caught, split into
  "on continue" (the transition really continues; this includes timeout rows) and
  "on exit".

Run from the maze_world directory (after training reward_done_v2):
    python -m learning.compare_caught_detectors
Writes results/reward_done_v2_comparison.json; refuses to overwrite an existing file.
"""

import argparse
import json
from datetime import date

import torch

from game_config import LEVELS
from learning.evaluate_reward_model import ratio
from learning.evaluate_world_model import EVAL_PATH, load_eval_records
from learning.results_io import RESULTS_DIR, seed_range, weights_path
from learning.reward_model import (
    TERM_CAUGHT, TERM_CONTINUE, TERM_EXIT, RewardDoneModel, build_reward_dataset,
    weights_file)
from learning.world_model import GRID_CELLS, WorldModel, build_dataset

PLAYER_CH, PATROL_CH, CHASER_CH = 1, 2, 5     # dynamic channel indices (world-model output)


def guard_counts(level):
    enemies = LEVELS[level]["enemies"]
    return (sum(e["type"] == "patrol" for e in enemies),
            sum(e["type"] == "chaser" for e in enemies))


def _channel(grids, ch):
    return grids[:, ch * GRID_CELLS:(ch + 1) * GRID_CELLS]


def rule_caught(grids, levels, use_threshold):
    """grids: (N, 700) next-state grids (predicted or true). Returns a bool tensor (N,).

    use_threshold=False: top-k cells (predicted states).
    use_threshold=True : cells with value > 0 (true states; avoids picking an empty cell
                         as a "guard" when two guards share one cell)."""
    out = torch.zeros(len(grids), dtype=torch.bool)
    player_cell = _channel(grids, PLAYER_CH).argmax(dim=1)
    for i in range(len(grids)):
        k_patrol, k_chaser = guard_counts(int(levels[i]))
        guard_cells = set()
        for ch, k in ((PATROL_CH, k_patrol), (CHASER_CH, k_chaser)):
            if k == 0:
                continue
            cells = _channel(grids[i:i + 1], ch)[0]
            if use_threshold:
                guard_cells.update(torch.nonzero(cells > 0).flatten().tolist())
            else:
                guard_cells.update(cells.topk(k).indices.tolist())
        out[i] = int(player_cell[i]) in guard_cells
    return out


def caught_metrics(true_term, flagged, mask):
    is_caught = true_term == TERM_CAUGHT
    p = flagged & mask
    tp = int((p & is_caught).sum())
    n_true = int((is_caught & mask).sum())
    n_pred = int(p.sum())
    return {
        "n": int(mask.sum()), "n_true_caught": n_true, "n_predicted_caught": n_pred,
        "tp": tp, "fn": n_true - tp,
        "recall": ratio(tp, n_true), "precision": ratio(tp, n_pred),
        "false_alarms_total": n_pred - tp,
        "false_alarms_on_continue": int((p & (true_term == TERM_CONTINUE)).sum()),
        "false_alarms_on_exit": int((p & (true_term == TERM_EXIT)).sum()),
    }


def pct(x):
    return "   n/a" if x is None else f"{x * 100:6.2f}"


def load_head(variant, hidden):
    model = RewardDoneModel(hidden_size=hidden)
    model.load_state_dict(torch.load(weights_file(variant)))
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v1", default="reward_done_v1")
    parser.add_argument("--v2", default="reward_done_v2")
    parser.add_argument("--world-model", default="uniform_ce_all_e30")
    parser.add_argument("--head-hidden", type=int, default=128)
    parser.add_argument("--world-hidden", type=int, default=256)
    args = parser.parse_args()

    out_path = RESULTS_DIR / f"{args.v2}_comparison.json"
    if out_path.exists():
        raise SystemExit(f"{out_path.name} already exists; not overwriting")

    records = load_eval_records()
    X, term_true, _, _ = build_reward_dataset(records)
    _, Y = build_dataset(records)
    levels = torch.tensor([r["level"] for r in records])
    critical = torch.tensor([bool(r["critical"]) for r in records])
    print(f"Eval: {len(records)} transitions from {EVAL_PATH}, "
          f"{int((term_true == TERM_CAUGHT).sum())} caught")

    flags = {}
    with torch.no_grad():
        for name, variant in (("v1", args.v1), ("v2", args.v2)):
            flags[name] = load_head(variant, args.head_hidden)(X)[0].argmax(dim=1) == TERM_CAUGHT
        world = WorldModel(hidden_size=args.world_hidden)
        world.load_state_dict(torch.load(weights_path(args.world_model)))
        world.eval()
        pred_next = world(X)

    flags["rule"] = rule_caught(pred_next, levels, use_threshold=False)
    flags["v2_or_rule"] = flags["v2"] | flags["rule"]
    flags["rule_true_next_state"] = rule_caught(Y, levels, use_threshold=True)

    scopes = {"overall": torch.ones_like(critical), "level_0": levels == 0,
              "level_1": levels == 1, "level_2": levels == 2,
              "critical": critical, "non_critical": ~critical}
    order = ["v1", "v2", "rule", "v2_or_rule", "rule_true_next_state"]
    report = {s: {d: caught_metrics(term_true, flags[d], m) for d in order}
              for s, m in scopes.items()}

    for scope in scopes:
        print(f"\n== {scope} ==")
        print(f"  {'detector':<22}{'true':>6}{'pred':>7}{'TP':>6}{'FN':>6}{'recall':>9}"
              f"{'precision':>11}{'false alarms':>14}{'(on continue)':>15}")
        for d in order:
            r = report[scope][d]
            print(f"  {d:<22}{r['n_true_caught']:>6}{r['n_predicted_caught']:>7}{r['tp']:>6}"
                  f"{r['fn']:>6}{pct(r['recall']):>9}{pct(r['precision']):>11}"
                  f"{r['false_alarms_total']:>14}{r['false_alarms_on_continue']:>15}")

    # How the OR combination changes things relative to the head alone.
    o = report["overall"]
    print("\nOR gain over v2 alone (overall): "
          f"recall {pct(o['v2']['recall'])}% -> {pct(o['v2_or_rule']['recall'])}%, "
          f"extra false alarms {o['v2_or_rule']['false_alarms_total'] - o['v2']['false_alarms_total']:+d}")

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path.write_text(json.dumps({
        "date": date.today().isoformat(),
        "eval_file": EVAL_PATH,
        "eval_seed_range": seed_range(records),
        "eval_transitions": len(records),
        "v1": args.v1, "v2": args.v2, "world_model": args.world_model,
        "definitions": "see the module docstring of learning/compare_caught_detectors.py",
        "results": report,
        "not_measured": ["variation between training seeds (one seed per model)",
                         "behaviour on imagined multi-step rollouts (only one-step real states)"],
    }, indent=2) + "\n")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
