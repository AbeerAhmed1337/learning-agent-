"""Why does the world-model planner lose to the chaser? Read-only diagnostic on the game.

Writes ONLY a new file, results/diag_chaser_planner_game.json (refuses to overwrite); nothing is
trained or modified. Inputs: results/planner_comparison_game.json (per-episode records),
results/planner_params_game.json (tuned parameters), the models uniform_ce_all_e30_game2 and
reward_done_v2_game2, and transitions_game2_eval.pkl (evaluation episodes on the training maps).
The game is created with game_config.env_kwargs("v2").

PART 1  Slices of the evaluation file (Levels 2 and 3, i.e. level indices 1 and 2). Per slice:
        n, chaser exact-set accuracy (the predicted top-1 chaser cell equals the true next cell),
        target-presence recall (the model says a remembered target exists, among transitions that
        truly have one) and specificity (it says none, among transitions that truly have none),
        and for every chaser error what the model predicted. Slices: (a) the chaser moved / did not;
        (b) chaser-player distance before the step 0-3 / 4-5 / 6+; (c) tracking (the chaser has a
        remembered target) / not; (d) the chaser's next cell is adjacent to or equal to the
        player's next cell (Manhattan <= 1) / not.
        Error kinds, for an error (predicted cell != true next cell): the chaser truly MOVED or
        STAYED, and the model predicted "stays" (its current cell), "moves_neighbour" (a cell next
        to the current cell, but not the true one: the wrong direction if it moved, a spurious move
        if it stayed) or "other" (any other cell).
PART 2  Replay of the world-model planner (rule detector, tuned parameters) on its LOST games on
        Levels 2 and 3 from the comparison file. The planner is seeded, so each replay must
        reproduce the recorded outcome and length (counted; games that do not are excluded). At
        each of the last 5 decision steps, for each of the 5 actions, the model's predicted chaser
        cell, player cell and caught flag are compared with K env.clone() futures. Reported: how
        often the chosen action looked safe to the model while the true result was a chaser catch,
        the predicted against the true chaser displacement, and the chaser-player distance at each
        of those steps.
PART 3  The same chaser measures on every decision state of the planner's own games on Levels 2
        and 3 (won and lost): the realized transition of the chosen action, and all 5 actions
        (one clone each; the chaser is deterministic). Compared with the evaluation file: distance
        distribution, tracking share, chaser-move-tick share, and chaser accuracy.
PART 4  Chaser catches only (caught_by == "chaser"): recall and precision of the rule detector
        (any guard, and a chaser-only variant) and of the reward head's termination head, on the
        evaluation file and on the planner's visited states.

Run from the maze_world directory:
    python -m learning.diag_chaser_planner_game
    python -m learning.diag_chaser_planner_game --max-games 10 --max-lost 5 --out <file>   # smoke
"""

import argparse
import json
import time
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np
import torch

from env_utils import load_transitions
from environment import MazeEnv, manhattan
from game_config import env_kwargs
from learning.collect_chaser_data import chaser_state
from learning.collect_game2_data import caught_by_of
from learning.evaluate_world_model import TARGET_THRESHOLD
from learning.planner import CAUGHT, DepthOnePlanner, WorldModelSimulator
from learning.results_io import MAZE_ROOT, RESULTS_DIR, weights_path
from learning.reward_model import TERM_CAUGHT, load_reward_model
from learning.world_model import GRID_CELLS, WorldModel, build_inputs

CHASER_LEVELS = (1, 2)
CHASER_CH, TARGET_CH, PLAYER_CH, PATROL_CH = 5, 6, 1, 2       # dynamic channel indices
PATROLS = {1: 1, 2: 2}                                         # patrol guards per chaser level
CONFIG = "world_model+rule"
LAST_STEPS = 5
KIND_NAMES = ("stays", "moves_neighbour", "other")


def pct(x):
    return "  n/a" if x is None else f"{100 * x:5.1f}"


def ratio(a, b):
    return None if b == 0 else a / b


def cell_of(index):
    return divmod(int(index), 10)


# ------------------------------------------------------------------------------------------
# Part 1 / 3 core: chaser metrics on a list of (obs, action, next_obs) records
# ------------------------------------------------------------------------------------------

def world_predictions(world, records):
    """(N, 700) predictions of the world model and the reward head's termination argmax."""
    X = build_inputs(records)
    with torch.no_grad():
        pred = world(X).numpy()
    return pred, X


def chaser_arrays(records, pred):
    """Per record: where the chaser was and went, what the model predicted, and slice labels."""
    n = len(records)
    cur, true, pcell = np.zeros((n, 2), int), np.zeros((n, 2), int), np.zeros((n, 2), int)
    dist = np.zeros(n, int)
    tracking = np.zeros(n, bool)
    true_target = np.zeros(n, bool)
    adjacent_next = np.zeros(n, bool)
    move_tick = np.zeros(n, bool)
    for i, r in enumerate(records):
        a, b = chaser_state(r["obs"]), chaser_state(r["next_obs"])
        cur[i], true[i] = a["pos"], b["pos"]
        dist[i] = manhattan(r["obs"][0], a["pos"])
        tracking[i] = a["last_seen"] is not None
        true_target[i] = b["last_seen"] is not None
        adjacent_next[i] = manhattan(b["pos"], r["next_obs"][0]) <= 1
        move_tick[i] = (r["obs"][3] + 1) % 3 == 0
    chaser_pred = pred[:, CHASER_CH * GRID_CELLS:(CHASER_CH + 1) * GRID_CELLS].argmax(axis=1)
    for i, idx in enumerate(chaser_pred):
        pcell[i] = cell_of(idx)
    says_target = pred[:, TARGET_CH * GRID_CELLS:(TARGET_CH + 1) * GRID_CELLS].max(
        axis=1) > TARGET_THRESHOLD
    return {"cur": cur, "true": true, "pred": pcell, "dist": dist, "tracking": tracking,
            "true_target": true_target, "says_target": says_target,
            "adjacent_next": adjacent_next, "move_tick": move_tick,
            "moved": (cur != true).any(axis=1), "correct": (true == pcell).all(axis=1)}


def error_kinds(arr, mask):
    """For the errors inside `mask`: counts by (true moved/stayed) x (predicted stays /
    moves_neighbour / other)."""
    out = {"true_moved": dict.fromkeys(KIND_NAMES, 0), "true_stayed": dict.fromkeys(KIND_NAMES, 0)}
    for i in np.flatnonzero(mask & ~arr["correct"]):
        p, c = arr["pred"][i], arr["cur"][i]
        kind = ("stays" if (p == c).all() else
                "moves_neighbour" if abs(p - c).sum() == 1 else "other")
        out["true_moved" if arr["moved"][i] else "true_stayed"][kind] += 1
    return out


def slice_metrics(arr, mask):
    n = int(mask.sum())
    pos, neg = mask & arr["true_target"], mask & ~arr["true_target"]
    return {
        "n": n,
        "chaser_set_accuracy": ratio(int((arr["correct"] & mask).sum()), n),
        "chaser_errors": int((~arr["correct"] & mask).sum()),
        "target_presence_recall": ratio(int((arr["says_target"] & pos).sum()), int(pos.sum())),
        "n_with_target": int(pos.sum()),
        "target_presence_specificity": ratio(int((~arr["says_target"] & neg).sum()), int(neg.sum())),
        "n_without_target": int(neg.sum()),
        "error_kinds": error_kinds(arr, mask),
    }


def slices_of(arr):
    d = arr["dist"]
    masks = {
        "all": np.ones(len(d), bool),
        "a_chaser_moved": arr["moved"], "a_chaser_did_not_move": ~arr["moved"],
        "b_distance_0_3": d <= 3, "b_distance_4_5": (d >= 4) & (d <= 5), "b_distance_6_plus": d >= 6,
        "c_tracking": arr["tracking"], "c_not_tracking": ~arr["tracking"],
        "d_next_adjacent_or_equal": arr["adjacent_next"], "d_next_not_adjacent": ~arr["adjacent_next"],
        "move_tick": arr["move_tick"], "not_move_tick": ~arr["move_tick"],
    }
    return {name: slice_metrics(arr, m) for name, m in masks.items()}


def state_distribution(arr):
    """How the states look: distance bands, tracking share, move-tick share, moved share."""
    d, n = arr["dist"], len(arr["dist"])
    return {"n": n,
            "distance_share": {"0-3": float((d <= 3).mean()), "4-5": float(((d >= 4) & (d <= 5)).mean()),
                               "6+": float((d >= 6).mean())},
            "mean_distance": float(d.mean()),
            "tracking_share": float(arr["tracking"].mean()),
            "chaser_move_tick_share": float(arr["move_tick"].mean()),
            "chaser_moved_share": float(arr["moved"].mean())}


# ------------------------------------------------------------------------------------------
# Part 4: detectors on chaser catches
# ------------------------------------------------------------------------------------------

def rule_flags(pred, levels):
    """(any-guard rule, chaser-only rule): predicted player cell equals a predicted guard cell /
    the predicted chaser cell. Guards: top-k patrol cells (k from the level) and the top-1 chaser."""
    n = len(pred)
    player = pred[:, PLAYER_CH * GRID_CELLS:(PLAYER_CH + 1) * GRID_CELLS].argmax(axis=1)
    chaser = pred[:, CHASER_CH * GRID_CELLS:(CHASER_CH + 1) * GRID_CELLS].argmax(axis=1)
    any_flag, chaser_flag = np.zeros(n, bool), player == chaser
    for i in range(n):
        k = PATROLS[int(levels[i])]
        cells = pred[i, PATROL_CH * GRID_CELLS:(PATROL_CH + 1) * GRID_CELLS]
        top = np.argpartition(-cells, k - 1)[:k]
        any_flag[i] = chaser_flag[i] or player[i] in top
    return any_flag, chaser_flag


def detector_report(flagged, caught_by):
    """caught_by: array of "patrol" / "chaser" / "both" / None strings."""
    chaser = caught_by == "chaser"
    anycatch = caught_by != "None"
    n_flag = int(flagged.sum())
    return {
        "chaser_catches": int(chaser.sum()),
        "recall_on_chaser_catches": ratio(int((flagged & chaser).sum()), int(chaser.sum())),
        "flagged": n_flag,
        "precision_flag_is_a_chaser_catch": ratio(int((flagged & chaser).sum()), n_flag),
        "precision_flag_is_any_catch": ratio(int((flagged & anycatch).sum()), n_flag),
        "false_alarms_no_catch_at_all": int((flagged & ~anycatch).sum()),
        "flags_on_patrol_catches": int((flagged & (caught_by == "patrol")).sum()),
    }


def detectors_on(world, head, records, pred=None, X=None):
    if pred is None:
        pred, X = world_predictions(world, records)
    levels = np.array([r["level"] for r in records])
    caught_by = np.array([str(caught_by_of(r["next_obs"], r["outcome"])) for r in records])
    with torch.no_grad():
        head_flag = (head(X)[0].argmax(dim=1) == TERM_CAUGHT).numpy()
    rule_any, rule_chaser = rule_flags(pred, levels)
    return {"n": len(records),
            "rule_any_guard": detector_report(rule_any, caught_by),
            "rule_chaser_only": detector_report(rule_chaser, caught_by),
            "reward_head": detector_report(head_flag, caught_by),
            "rule_or_reward_head": detector_report(rule_any | head_flag, caught_by)}


# ------------------------------------------------------------------------------------------
# Replay
# ------------------------------------------------------------------------------------------

def true_futures(env, action, k):
    """k independent clone futures of one action: chaser cells and catch kinds."""
    chaser_cells, catches, players = Counter(), Counter(), Counter()
    for _ in range(k):
        sim = env.clone()
        next_obs, _, _, _, info = sim.step(action)
        chaser_cells[chaser_state(next_obs)["pos"]] += 1
        players[sim.player] += 1
        catches[str(caught_by_of(next_obs, info["outcome"]))] += 1
    return chaser_cells, players, catches


def step_prediction(step):
    """What the planner's model predicted for one action: (player, chaser cell, caught)."""
    return step.player, tuple(step.guards[-1]), step.outcome == CAUGHT


def replay_game(planner, level, seed, recorded, kwargs, clone_samples, analyse_last):
    """Replays one game. Returns (decisions, reproduced). decisions: per decision step the state,
    the chosen action, the model's predictions and, for the real step and (one clone per action)
    the true next observations; for the last `analyse_last` steps also K clone futures."""
    env = MazeEnv(level, seed=seed, **kwargs)
    env.reset(seed=seed)
    decisions, steps_total = [], recorded["steps"]
    done = False
    while not done:
        t = env.steps
        action, _scores, steps = planner.decide(env)
        obs = env._observation()
        preds = [step_prediction(s) for s in steps]
        clone_next = []
        for a in range(5):                                    # one clone per action (Part 3)
            sim = env.clone()
            next_obs, _, _, _, info = sim.step(a)
            clone_next.append((next_obs, info["outcome"]))
        entry = {"t": t, "obs": obs, "action": action, "pred": preds, "clone_next": clone_next,
                 "chaser_now": chaser_state(obs)["pos"], "player_now": env.player,
                 "move_tick": (env.steps + 1) % 3 == 0}
        if analyse_last and t >= steps_total - LAST_STEPS:
            entry["futures"] = [true_futures(env, a, clone_samples) for a in range(5)]
        next_obs, _, terminated, truncated, info = env.step(action)
        entry["real_next"] = (next_obs, info["outcome"])
        decisions.append(entry)
        done = terminated or truncated
    reproduced = info["outcome"] == recorded["outcome"] and env.steps == recorded["steps"]
    return decisions, reproduced, info["outcome"], env.steps


def pseudo_records(decisions, level, outcome, which):
    """Records (obs, action, next_obs, outcome ...) of the realized steps or of all 5 actions."""
    out = []
    for d in decisions:
        if which == "realized":
            nxt, oc = d["real_next"]
            out.append({"obs": d["obs"], "action": d["action"], "next_obs": nxt, "outcome": oc,
                        "level": level, "episode_outcome": outcome})
        else:
            for a, (nxt, oc) in enumerate(d["clone_next"]):
                out.append({"obs": d["obs"], "action": a, "next_obs": nxt, "outcome": oc,
                            "level": level, "episode_outcome": outcome, "chosen": a == d["action"]})
    return out


def analyse_lost_game_steps(decisions, level, seed):
    """Per decision step among the last LAST_STEPS of a lost game: the model against the clone
    futures. Returns a list of per-step summaries."""
    out = []
    n = len(decisions)
    for d in decisions:
        if "futures" not in d:
            continue
        offset = n - d["t"]                       # 1 = the decision that led to the catch
        c0, p0 = d["chaser_now"], d["player_now"]
        per_action = []
        for a in range(5):
            chaser_cells, players, catches = d["futures"][a]
            pred_player, pred_chaser, pred_caught = d["pred"][a]
            true_chaser = chaser_cells.most_common(1)[0][0]
            k = sum(catches.values())
            true_chaser_catch = (catches["chaser"] + catches["both"]) / k
            true_any_catch = 1 - catches["None"] / k
            per_action.append({
                "action": a, "chosen": a == d["action"],
                "pred_caught": pred_caught, "true_chaser_catch_fraction": true_chaser_catch,
                "true_any_catch_fraction": true_any_catch,
                "pred_chaser": pred_chaser, "true_chaser": true_chaser,
                "pred_chaser_displacement": manhattan(pred_chaser, c0),
                "true_chaser_displacement": manhattan(true_chaser, c0),
                "chaser_cell_correct": pred_chaser == true_chaser,
                "pred_player": pred_player, "true_player": players.most_common(1)[0][0],
                "player_cell_correct": pred_player == players.most_common(1)[0][0],
                "chaser_distinct_futures": len(chaser_cells)})
        out.append({"level": level, "seed": seed, "offset_from_catch": offset, "t": d["t"],
                    "chosen_action": d["action"], "move_tick": d["move_tick"],
                    "chaser_player_distance": manhattan(p0, c0),
                    "tracking": chaser_state(d["obs"])["last_seen"] is not None,
                    "actions": per_action})
    return out


def lost_step_summary(step_rows):
    """Aggregates over the analysed steps (see the docstring, part 2)."""
    chosen = [(s, next(x for x in s["actions"] if x["chosen"])) for s in step_rows]
    summary = {"steps_analysed": len(step_rows)}
    summary["chosen_action_predicted_safe_but_true_chaser_catch_majority"] = sum(
        (not c["pred_caught"]) and c["true_chaser_catch_fraction"] >= 0.5 for _, c in chosen)
    summary["chosen_action_predicted_safe_but_true_chaser_catch_any"] = sum(
        (not c["pred_caught"]) and c["true_chaser_catch_fraction"] > 0 for _, c in chosen)
    summary["chosen_action_true_chaser_catch_majority"] = sum(
        c["true_chaser_catch_fraction"] >= 0.5 for _, c in chosen)
    summary["chosen_action_predicted_caught"] = sum(c["pred_caught"] for _, c in chosen)
    # action level: model caught flag against a true chaser catch (majority of the futures)
    conf = Counter()
    for s in step_rows:
        for x in s["actions"]:
            conf[("pred_caught" if x["pred_caught"] else "pred_safe",
                  "true_chaser_catch" if x["true_chaser_catch_fraction"] >= 0.5
                  else "no_chaser_catch")] += 1
    summary["all_actions_caught_flag_vs_true_chaser_catch"] = {
        f"{a}|{b}": v for (a, b), v in sorted(conf.items())}
    tp = conf[("pred_caught", "true_chaser_catch")]
    fn = conf[("pred_safe", "true_chaser_catch")]
    summary["all_actions_chaser_catch_recall"] = ratio(tp, tp + fn)
    # displacement: did the chaser truly move, and what did the model predict
    table = {"true_moved": dict.fromkeys(KIND_NAMES + ("correct",), 0),
             "true_stayed": dict.fromkeys(KIND_NAMES + ("correct",), 0)}
    errors, move_tick_errors = [], Counter()
    for s in step_rows:
        for x in s["actions"]:
            true_moved = x["true_chaser_displacement"] > 0
            row = table["true_moved" if true_moved else "true_stayed"]
            if x["chaser_cell_correct"]:
                row["correct"] += 1
            else:
                disp = x["pred_chaser_displacement"]
                row["stays" if disp == 0 else "moves_neighbour" if disp == 1 else "other"] += 1
                errors.append(abs(x["pred_chaser_displacement"] - x["true_chaser_displacement"]))
            move_tick_errors[(s["move_tick"], x["chaser_cell_correct"])] += 1
    summary["chaser_cell_by_true_movement"] = table
    summary["chaser_cell_accuracy_all_actions"] = ratio(
        sum(r["correct"] for r in table.values()), sum(sum(r.values()) for r in table.values()))
    summary["chaser_cell_accuracy_on_move_ticks"] = ratio(
        move_tick_errors[(True, True)], move_tick_errors[(True, True)] + move_tick_errors[(True, False)])
    summary["chaser_cell_accuracy_on_other_ticks"] = ratio(
        move_tick_errors[(False, True)], move_tick_errors[(False, True)] + move_tick_errors[(False, False)])
    summary["mean_abs_displacement_difference_on_errors"] = (
        float(np.mean(errors)) if errors else None)
    summary["player_cell_accuracy_all_actions"] = ratio(
        sum(x["player_cell_correct"] for s in step_rows for x in s["actions"]), 5 * len(step_rows))
    # distance at each of the last steps
    by_offset = {}
    for off in range(1, LAST_STEPS + 1):
        rows = [s for s in step_rows if s["offset_from_catch"] == off]
        if rows:
            d = np.array([s["chaser_player_distance"] for s in rows])
            by_offset[str(off)] = {
                "n": len(rows), "mean_chaser_player_distance": float(d.mean()),
                "median": float(np.median(d)), "min": int(d.min()), "max": int(d.max()),
                "distance_share_0_3": float((d <= 3).mean()),
                "tracking_share": float(np.mean([s["tracking"] for s in rows])),
                "move_tick_share": float(np.mean([s["move_tick"] for s in rows])),
                "chosen_predicted_safe_but_true_chaser_catch_majority": sum(
                    (not c["pred_caught"]) and c["true_chaser_catch_fraction"] >= 0.5
                    for s, c in chosen if s["offset_from_catch"] == off)}
    summary["by_offset_1_is_the_decision_before_the_catch"] = by_offset
    return summary


# ------------------------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--comparison", default=str(RESULTS_DIR / "planner_comparison_game.json"))
    parser.add_argument("--params", default=str(RESULTS_DIR / "planner_params_game.json"))
    parser.add_argument("--eval-file", default=str(MAZE_ROOT / "transitions_game2_eval.pkl"))
    parser.add_argument("--world", default="uniform_ce_all_e30_game2")
    parser.add_argument("--reward", default="reward_done_v2_game2")
    parser.add_argument("--clone-samples", type=int, default=16,
                        help="K clone futures per action at the last decision steps")
    parser.add_argument("--max-games", type=int, default=None,
                        help="smoke tests: replay at most this many games per level")
    parser.add_argument("--max-lost", type=int, default=None,
                        help="smoke tests: analyse at most this many lost games per level")
    parser.add_argument("--out", default=str(RESULTS_DIR / "diag_chaser_planner_game.json"))
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} already exists; not overwriting")
    started = time.perf_counter()

    kwargs = env_kwargs("v2")
    comparison = json.loads(Path(args.comparison).read_text())
    chosen = json.loads(Path(args.params).read_text())["chosen"]["world_model"]
    world = WorldModel(hidden_size=256)
    world.load_state_dict(torch.load(weights_path(args.world)))
    world.eval()
    head = load_reward_model(args.reward)
    print(f"world model {args.world}, reward head {args.reward}, planner parameters {chosen}")

    # ---- Part 1: slices of the evaluation file ------------------------------------------
    eval_records = [r for r in load_transitions(args.eval_file) if r["level"] in CHASER_LEVELS]
    eval_pred, eval_X = world_predictions(world, eval_records)
    eval_arr = chaser_arrays(eval_records, eval_pred)
    source = np.array([r["source"] for r in eval_records])
    part1 = {"transitions": len(eval_records),
             "by_source_n": {s: int((source == s).sum()) for s in sorted(set(source))}}
    part1["slices"] = slices_of(eval_arr)
    for s in sorted(set(source)):
        sub = {k: (v[source == s] if isinstance(v, np.ndarray) else v) for k, v in eval_arr.items()}
        part1[f"slices_source_{s}"] = slices_of(sub)
    print(f"\nPART 1: {len(eval_records)} evaluation transitions on Levels 2-3")
    for name, m in part1["slices"].items():
        print(f"  {name:<26} n={m['n']:>6}  chaser set acc {pct(m['chaser_set_accuracy'])}%  "
              f"target recall {pct(m['target_presence_recall'])}% (n={m['n_with_target']})  "
              f"specificity {pct(m['target_presence_specificity'])}% (n={m['n_without_target']})  "
              f"errors {m['chaser_errors']}")

    # ---- replay the planner's games on Levels 2 and 3 ---------------------------------------
    episodes = [e for e in comparison["results"][CONFIG]["episodes"] if e["level"] in CHASER_LEVELS]
    planner_cache = {}

    def planner_for(level):
        if level not in planner_cache:
            sim = WorldModelSimulator(args.world, args.reward, detector="rule",
                                      coin_reward=kwargs["coin_reward"])
            planner_cache[level] = DepthOnePlanner(sim, chosen["alpha"], chosen["beta"], seed=0,
                                                   alpha_c=chosen["alpha_c"])
        return planner_cache[level]

    replayed, lost_rows, per_level_counts = [], [], {}
    limit_games, limit_lost = Counter(), Counter()
    for e in sorted(episodes, key=lambda x: (x["level"], x["seed"])):
        level = e["level"]
        lost = e["outcome"] == "caught"
        if args.max_games and limit_games[level] >= args.max_games:
            continue
        limit_games[level] += 1
        analyse = lost and not (args.max_lost and limit_lost[level] >= args.max_lost)
        if analyse:
            limit_lost[level] += 1
        decisions, ok, outcome, steps = replay_game(
            planner_for(level), level, e["seed"], e, kwargs, args.clone_samples, analyse)
        count = per_level_counts.setdefault(str(level + 1), Counter())
        count["games"] += 1
        count["reproduced"] += ok
        if ok:
            replayed.append({"level": level, "seed": e["seed"], "outcome": outcome,
                             "killed_by": e.get("killed_by"), "decisions": decisions,
                             "analysed": analyse})
        else:
            count["not_reproduced"] += 1
            print(f"  WARNING: level {level + 1} seed {e['seed']} did not reproduce "
                  f"(recorded {e['outcome']}/{e['steps']}, replay {outcome}/{steps}); excluded")
    print("\nREPLAY (world_model+rule, tuned parameters): games reproduced exactly (outcome and "
          "length):", {k: dict(v) for k, v in per_level_counts.items()})

    # ---- Part 2 ------------------------------------------------------------------------------
    step_rows = []
    for g in replayed:
        if g["analysed"]:
            step_rows += analyse_lost_game_steps(g["decisions"], g["level"], g["seed"])
    part2 = {"games_replayed": {k: dict(v) for k, v in per_level_counts.items()},
             "lost_games_analysed": sum(g["analysed"] for g in replayed),
             "clone_futures_per_action": args.clone_samples, "last_steps": LAST_STEPS,
             "all": lost_step_summary(step_rows) if step_rows else None, "steps": step_rows}
    for level in CHASER_LEVELS:
        rows = [s for s in step_rows if s["level"] == level]
        part2[f"level_{level + 1}"] = lost_step_summary(rows) if rows else None
    if part2["all"]:
        s = part2["all"]
        print(f"\nPART 2: last {LAST_STEPS} decisions of {part2['lost_games_analysed']} lost games "
              f"({s['steps_analysed']} steps)")
        print(f"  chosen action predicted safe while the true result was a chaser catch (majority of "
              f"{args.clone_samples} futures): "
              f"{s['chosen_action_predicted_safe_but_true_chaser_catch_majority']} of "
              f"{s['chosen_action_true_chaser_catch_majority']} steps with a true chaser catch; model "
              f"predicted caught for the chosen action in {s['chosen_action_predicted_caught']} steps")
        print(f"  all actions: caught flag vs true chaser catch {s['all_actions_caught_flag_vs_true_chaser_catch']}"
              f"; recall {pct(s['all_actions_chaser_catch_recall'])}%")
        print(f"  chaser cell accuracy {pct(s['chaser_cell_accuracy_all_actions'])}% "
              f"(move ticks {pct(s['chaser_cell_accuracy_on_move_ticks'])}%, other ticks "
              f"{pct(s['chaser_cell_accuracy_on_other_ticks'])}%); by true movement "
              f"{s['chaser_cell_by_true_movement']}")
        for off, d in s["by_offset_1_is_the_decision_before_the_catch"].items():
            print(f"    offset {off}: mean chaser-player distance {d['mean_chaser_player_distance']:.1f} "
                  f"(median {d['median']:.0f}), tracking {100 * d['tracking_share']:.0f}%")

    # ---- Part 3: visited states ----------------------------------------------------------------
    realized, all5 = [], []
    for g in replayed:
        realized += pseudo_records(g["decisions"], g["level"], g["outcome"], "realized")
        all5 += pseudo_records(g["decisions"], g["level"], g["outcome"], "all5")
    vis_pred, vis_X = world_predictions(world, realized)
    all5_pred, all5_X = world_predictions(world, all5)
    vis_arr = chaser_arrays(realized, vis_pred)
    all5_arr = chaser_arrays(all5, all5_pred)
    outcome_arr = np.array([r["episode_outcome"] for r in realized])
    part3 = {
        "decision_states": len(realized),
        "evaluation_file_states": state_distribution(eval_arr),
        "visited_states": state_distribution(vis_arr),
        "visited_states_won_games": state_distribution(
            {k: v[outcome_arr == "success"] for k, v in vis_arr.items()}),
        "visited_states_lost_games": state_distribution(
            {k: v[outcome_arr == "caught"] for k, v in vis_arr.items()}),
        "chaser_accuracy_realized_transitions": slices_of(vis_arr),
        "chaser_accuracy_realized_won_games": slices_of(
            {k: v[outcome_arr == "success"] for k, v in vis_arr.items()}),
        "chaser_accuracy_realized_lost_games": slices_of(
            {k: v[outcome_arr == "caught"] for k, v in vis_arr.items()}),
        "chaser_accuracy_all_5_actions_one_clone_each": slices_of(all5_arr),
        "evaluation_file_slices_for_comparison": part1["slices"],
    }
    print(f"\nPART 3: {len(realized)} decision states of the planner's {len(replayed)} games")
    for name in ("evaluation_file_states", "visited_states", "visited_states_won_games",
                 "visited_states_lost_games"):
        d = part3[name]
        print(f"  {name:<28} n={d['n']:>6} distance share {d['distance_share']} mean "
              f"{d['mean_distance']:.2f} tracking {100 * d['tracking_share']:.0f}% move-tick "
              f"{100 * d['chaser_move_tick_share']:.0f}% chaser moved {100 * d['chaser_moved_share']:.0f}%")
    for label, key in (("evaluation file", None), ("visited (realized)", "chaser_accuracy_realized_transitions"),
                       ("visited, all 5 actions", "chaser_accuracy_all_5_actions_one_clone_each")):
        m = (part1["slices"] if key is None else part3[key])["all"]
        print(f"  chaser set accuracy, {label:<24} {pct(m['chaser_set_accuracy'])}%  recall "
              f"{pct(m['target_presence_recall'])}%  specificity {pct(m['target_presence_specificity'])}%")

    # ---- Part 4: chaser catches only ----------------------------------------------------------
    part4 = {"evaluation_file": detectors_on(world, head, eval_records, eval_pred, eval_X),
             "visited_states_realized": detectors_on(world, head, realized, vis_pred, vis_X),
             "visited_states_all_5_actions": detectors_on(world, head, all5, all5_pred, all5_X)}
    print("\nPART 4: chaser catches only (caught_by == chaser)")
    for scope, rep in part4.items():
        for det in ("rule_any_guard", "rule_chaser_only", "reward_head", "rule_or_reward_head"):
            d = rep[det]
            print(f"  {scope:<30} {det:<20} chaser catches {d['chaser_catches']:>5}  recall "
                  f"{pct(d['recall_on_chaser_catches'])}%  precision(chaser catch) "
                  f"{pct(d['precision_flag_is_a_chaser_catch'])}%  precision(any catch) "
                  f"{pct(d['precision_flag_is_any_catch'])}%  false alarms "
                  f"{d['false_alarms_no_catch_at_all']}")

    result = {
        "date": date.today().isoformat(),
        "game": {"patrol_random_p": kwargs["patrol_random_p"], "coin_reward": kwargs["coin_reward"]},
        "inputs": {"comparison": Path(args.comparison).name, "params": Path(args.params).name,
                   "eval_file": Path(args.eval_file).name, "world_model": args.world,
                   "reward_head": args.reward, "planner_parameters": chosen,
                   "planner_config": CONFIG},
        "definitions": __doc__,
        "part1_evaluation_file_slices": part1,
        "part2_last_steps_of_lost_games": part2,
        "part3_visited_states": part3,
        "part4_chaser_catch_detectors": part4,
        "measured": "every number above is computed here from the models, the evaluation file and "
                    "replays of the planner's games with env.clone() futures",
        "reasoned_only": ["why the errors arise (not measured)",
                          "that fixing them would change the planner's success (not tested)"],
        "not_measured": ["variation between training seeds (one seed per model)"],
        "wall_seconds": time.perf_counter() - started,
    }
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=1, default=lambda o: o.tolist()
                              if hasattr(o, "tolist") else str(o)) + "\n")
    print(f"\nSaved {out} ({time.perf_counter() - started:.0f}s)")


if __name__ == "__main__":
    main()
