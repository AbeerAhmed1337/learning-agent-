"""Diagnose why uniform_chaser_mix_ce_all_e30 ("mixed") plans worse than uniform_ce_all_e30
("uniform") although its one-step chaser accuracy is better.

Nothing is retrained and no model or result file is changed; the only output is a NEW JSON
file (default results/diag_chaser_mix.json; the script refuses to overwrite it).

Run from the maze_world directory:
    ..\\.venv\\Scripts\\python.exe -m learning.diag_chaser_mix
    ..\\.venv\\Scripts\\python.exe -m learning.diag_chaser_mix --parts 1 3        # cheap parts only
    ..\\.venv\\Scripts\\python.exe -m learning.diag_chaser_mix --max-replays 10 --episodes 10 --out C:\\tmp\\smoke.json

Parts
  1  Outcomes per level for both models (detectors rule and v2_or_rule), read from the per-episode
     records in results/planner_depth1_chaser_mix_paired.json: won, lost to a patrol, lost to a
     chaser, lost to both, timeout; the paired outcome per seed; and a breakdown by starting
     configuration.
  2  Replay. The planner is deterministic (seeded tie-breaks), so running the mixed model's
     planner (rule, alpha and beta as recorded in the paired file) on the same seeds reproduces
     the recorded games; this is checked against the recorded outcome and length. At every
     decision state both models predict the next state for all 5 actions and the TRUE next state
     is obtained with env.clone(). Reported:
       * last 3 decision steps of the mixed model's lost games on Levels 2 and 3 (offset 0 is
         the step in which the player was caught, -1 and -2 the two before it);
       * EXTRA: all decision states of the mixed model's own games and of the uniform model's
         own games, to see whether the models differ on the states a planner actually visits.
     For the chaser: is the predicted cell wrong, and does the model predict "stays" or "moves"
     (compared with the chaser's cell before the step) against what really happens.
  3  Detector check on the held-out transitions (transitions_eval.pkl): recall, precision and
     false alarms of the collision rule with each world model (and v2 OR rule), overall, per
     level, critical, and split by what caught the player (patrol or chaser).
  4  Depth-1 planner with the rule detector at beta = 0.25 for both models (seeds 10000-10099, the
     shared harness), plus the true-dynamics planner as a reference, with paired comparisons,
     and a paired comparison with the recorded beta = 0 games of the same model.

Level naming: courtyard = Level 1 (index 0), warrens = Level 2 (index 1), gauntlet = Level 3
(index 2). Only the warrens and the gauntlet have a chaser.
"""

import argparse
import json
import time
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import numpy as np
import torch

from environment import MazeEnv
from evaluate import evaluate
from learning.compare_caught_detectors import caught_metrics, load_head, rule_caught
from learning.evaluate_world_model import load_eval_records
from learning.planner import (
    CAUGHT, DepthOnePlanner, LoggedAgent, TrueDynamicsSimulator, WorldModelSimulator, guard_counts)
from learning.results_io import RESULTS_DIR, weights_path
from learning.reward_model import TERM_CAUGHT, build_reward_dataset
from learning.run_planner_depth1 import paired, summarize_logs
from learning.world_model import WorldModel

LEVEL_NAMES = ("courtyard", "warrens", "gauntlet")
CHASER_LEVELS = (1, 2)
UNIFORM, MIXED = "uniform_ce_all_e30", "uniform_chaser_mix_ce_all_e30"
NAMES = {"uniform": UNIFORM, "mixed": MIXED}


def pct(a, b):
    return None if not b else a / b


# ------------------------------------------------------------------------------------------
# Part 1: outcomes from the recorded episodes
# ------------------------------------------------------------------------------------------
def outcome_label(e):
    if e["outcome"] == "success":
        return "won"
    if e["outcome"] == "timeout":
        return "timeout"
    return {"patrol": "lost_to_patrol", "chaser": "lost_to_chaser"}.get(e["killed_by"], "lost_to_both")


def start_configuration_ids(level, seeds):
    """Index of the starting configuration (observation after reset) of each seed."""
    env = MazeEnv(level, seed=0)
    ids, ordered = {}, {}
    for s in seeds:
        key = env.reset(seed=s)[0]
        ordered.setdefault(key, len(ordered))
        ids[s] = ordered[key]
    return ids


def part1(paired_path):
    data = json.loads(Path(paired_path).read_text())
    out = {"source": str(paired_path), "alpha": data["alpha"], "config_beta": data["config_beta"],
           "eval_seeds": data["eval_seeds"]}
    for detector in ("rule", "v2_or_rule"):
        ua = {e["level"] * 100000 + e["seed"]: e for e in data["results"][f"uniform_wm+{detector}"]["episodes"]}
        mb = {e["level"] * 100000 + e["seed"]: e for e in data["results"][f"chaser_mix_wm+{detector}"]["episodes"]}
        block = {}
        for level in range(3):
            keys = sorted(k for k in ua if ua[k]["level"] == level)
            labels_u = {k: outcome_label(ua[k]) for k in keys}
            labels_m = {k: outcome_label(mb[k]) for k in keys}
            counts = {name: dict(Counter(labels.values())) for name, labels in
                      (("uniform", labels_u), ("mixed", labels_m))}
            contingency = Counter((labels_u[k], labels_m[k]) for k in keys)
            won_u = {k for k in keys if labels_u[k] == "won"}
            won_m = {k for k in keys if labels_m[k] == "won"}
            lost_by_mixed_but_won_by_uniform = Counter(labels_m[k] for k in won_u - won_m)
            seeds = [ua[k]["seed"] for k in keys]
            config_of = start_configuration_ids(level, seeds)
            per_config = defaultdict(lambda: {"games": 0, "uniform_won": 0, "mixed_won": 0})
            for k in keys:
                c = per_config[config_of[ua[k]["seed"]]]
                c["games"] += 1
                c["uniform_won"] += labels_u[k] == "won"
                c["mixed_won"] += labels_m[k] == "won"
            block[LEVEL_NAMES[level]] = {
                "games": len(keys),
                "outcome_counts": counts,
                "success_only_uniform": len(won_u - won_m), "success_only_mixed": len(won_m - won_u),
                "success_both": len(won_u & won_m), "success_neither": len(keys) - len(won_u | won_m),
                "mixed_outcome_in_games_only_uniform_won": dict(lost_by_mixed_but_won_by_uniform),
                "paired_outcome_counts": {f"uniform={a} | mixed={b}": n
                                          for (a, b), n in sorted(contingency.items())},
                "per_seed": [{"seed": ua[k]["seed"], "start_configuration": config_of[ua[k]["seed"]],
                              "uniform": labels_u[k], "uniform_steps": ua[k]["steps"],
                              "mixed": labels_m[k], "mixed_steps": mb[k]["steps"]} for k in keys],
                "per_start_configuration": {str(c): v for c, v in sorted(per_config.items())},
            }
        out[detector] = block
    return out


# ------------------------------------------------------------------------------------------
# Part 2: replay and per-state comparison of predictions with the truth
# ------------------------------------------------------------------------------------------
def describe_truth(step):
    sim = step.state                                  # env after the step (a clone)
    killers = sorted({e["type"] for e in sim.enemies if e["pos"] == sim.player}) if step.outcome == CAUGHT else []
    chasers = [e["pos"] for e in sim.enemies if e["type"] == "chaser"]
    return {"player": sim.player, "patrols": sorted(e["pos"] for e in sim.enemies if e["type"] == "patrol"),
            "chaser": chasers[0] if chasers else None, "outcome": step.outcome, "killers": killers}


def describe_prediction(step, level):
    n_patrol, _ = guard_counts(level)
    patrols, chasers = step.guards[:n_patrol], step.guards[n_patrol:]
    return {"player": step.player, "patrols": sorted(patrols), "chaser": chasers[0] if chasers else None,
            "outcome": step.outcome}


def replay(planner, sims, true_sim, level, seed):
    env = MazeEnv(level, seed=seed)
    env.reset(seed=seed)
    states = []
    while not (env.terminated or env.truncated):
        chasers = [e["pos"] for e in env.enemies if e["type"] == "chaser"]
        before = {"player": env.player, "chaser": chasers[0] if chasers else None}
        action, _, _ = planner.decide(env)
        truth = [describe_truth(s) for s in true_sim.expand(env)]
        pred = {name: [describe_prediction(s, level) for s in sim.expand(env)] for name, sim in sims.items()}
        states.append({"tick": env.steps, "action": action, "before": before, "truth": truth, "pred": pred})
        env.step(action)
    killers = sorted({e["type"] for e in env.enemies if e["pos"] == env.player}) if env.outcome == "caught" else []
    return {"level": level, "seed": seed, "outcome": env.outcome, "steps": env.steps,
            "killed_by": "+".join(killers) or None, "states": states}


def state_stats(states, model, mode):
    """mode 'chosen': the action the planner played; 'all': all 5 candidate actions."""
    c = Counter()
    danger = defaultdict(lambda: {"truly_caught_actions": 0, "flagged_caught": 0})
    for st in states:
        for a in ([st["action"]] if mode == "chosen" else range(5)):
            t, p, b = st["truth"][a], st["pred"][model][a], st["before"]
            c["n"] += 1
            c["player_wrong"] += p["player"] != t["player"]
            c["patrol_wrong"] += p["patrols"] != t["patrols"]
            wrong = p["chaser"] != t["chaser"]
            c["chaser_wrong"] += wrong
            actual_moves, pred_moves = t["chaser"] != b["chaser"], p["chaser"] != b["chaser"]
            c[f"chaser_actual_{'moves' if actual_moves else 'stays'}__pred_{'moves' if pred_moves else 'stays'}"] += 1
            if actual_moves and pred_moves and wrong:
                c["chaser_both_move_but_different_cell"] += 1
            c[f"outcome_actual_{t['outcome']}__pred_{p['outcome']}"] += 1
            if t["outcome"] == CAUGHT:
                key = "+".join(t["killers"]) or "unknown"
                danger[key]["truly_caught_actions"] += 1
                danger[key]["flagged_caught"] += p["outcome"] == CAUGHT
            elif p["outcome"] == CAUGHT:
                c["false_caught_alarms"] += 1
    out = dict(c)
    n = c["n"]
    out["rates"] = {"player_wrong": pct(c["player_wrong"], n), "patrol_wrong": pct(c["patrol_wrong"], n),
                    "chaser_wrong": pct(c["chaser_wrong"], n)}
    out["catch_recall_by_killer"] = {k: {**v, "recall": pct(v["flagged_caught"], v["truly_caught_actions"])}
                                     for k, v in danger.items()}
    return out


def part2(paired_path, args):
    data = json.loads(Path(paired_path).read_text())
    alpha = data["alpha"]
    beta_rule = {"uniform": data["config_beta"]["uniform_wm+rule"], "mixed": data["config_beta"]["chaser_mix_wm+rule"]}
    sims = {name: WorldModelSimulator(variant, detector="rule") for name, variant in NAMES.items()}
    planners = {name: DepthOnePlanner(sims[name], alpha, beta_rule[name], seed=0) for name in NAMES}
    true_sim = TrueDynamicsSimulator()
    recorded = {name: {(e["level"], e["seed"]): e for e in data["results"][f"{key}+rule"]["episodes"]}
                for name, key in (("uniform", "uniform_wm"), ("mixed", "chaser_mix_wm"))}

    games = {"uniform": [], "mixed": []}
    seeds = list(range(data["eval_seeds"][0], data["eval_seeds"][1] + 1))
    checks = {n: {"replayed": 0, "same_outcome_and_length": 0} for n in NAMES}
    t0 = time.perf_counter()
    for name in ("mixed", "uniform"):
        for level in CHASER_LEVELS:
            todo = seeds if args.max_replays is None else seeds[:args.max_replays]
            for seed in todo:
                g = replay(planners[name], sims, true_sim, level, seed)
                rec = recorded[name][(level, seed)]
                same = g["outcome"] == rec["outcome"] and g["steps"] == rec["steps"]
                checks[name]["replayed"] += 1
                checks[name]["same_outcome_and_length"] += same
                g["matches_recorded"] = same
                games[name].append(g)
    print(f"  replay done in {time.perf_counter() - t0:.0f}s; reproduction check: {checks}")

    def report(states_by_level, label):
        block = {}
        for scope, states in list(states_by_level.items()) + [("both_levels", sum(states_by_level.values(), []))]:
            block[scope] = {"decision_states": len(states)}
            for mode in ("chosen", "all"):
                block[scope][mode] = {m: state_stats(states, m, mode) for m in NAMES} if states else {}
        return block

    # (a) last three decision steps of the mixed model's lost games
    lost = [g for g in games["mixed"] if g["outcome"] == "caught"]
    out = {"alpha": alpha, "beta": beta_rule, "reproduction_check": checks,
           "mixed_lost_games": {LEVEL_NAMES[lv]: {"games": sum(g["level"] == lv for g in lost),
                                                  "killed_by": dict(Counter(g["killed_by"] for g in lost if g["level"] == lv))}
                                for lv in CHASER_LEVELS}}
    last3_by_level = {LEVEL_NAMES[lv]: [dict(s, offset=i - 2, killed_by=g["killed_by"], seed=g["seed"], level=lv)
                                        for g in lost if g["level"] == lv
                                        for i, s in enumerate(g["states"][-3:])]
                      for lv in CHASER_LEVELS}
    out["last3_mixed_lost_games"] = report(last3_by_level, "last3")
    by_offset, by_killer = {}, {}
    all_last3 = sum(last3_by_level.values(), [])
    for off in (-2, -1, 0):
        by_offset[str(off)] = {m: state_stats([s for s in all_last3 if s["offset"] == off], m, "chosen")
                               for m in NAMES}
    for killer in sorted({s["killed_by"] for s in all_last3}):
        by_killer[killer] = {m: state_stats([s for s in all_last3 if s["killed_by"] == killer], m, "chosen")
                             for m in NAMES}
    out["last3_by_offset_chosen_action"] = by_offset
    out["last3_by_killer_chosen_action"] = by_killer
    out["raw_last3_chosen_action"] = [
        {"level": LEVEL_NAMES[s["level"]], "seed": s["seed"], "killed_by": s["killed_by"], "offset": s["offset"],
         "tick": s["tick"], "action": s["action"], "before": s["before"], "truth": s["truth"][s["action"]],
         "pred": {m: s["pred"][m][s["action"]] for m in NAMES}} for s in all_last3]

    # (b) EXTRA: every decision state of each model's own games
    for name in ("mixed", "uniform"):
        per_level = {LEVEL_NAMES[lv]: [s for g in games[name] if g["level"] == lv for s in g["states"]]
                     for lv in CHASER_LEVELS}
        out[f"all_decision_states_of_{name}_planner_games"] = report(per_level, name)
    return out


# ------------------------------------------------------------------------------------------
# Part 3: detector check on the held-out transitions
# ------------------------------------------------------------------------------------------
def killer_of(record):
    player, _, enemies, _ = record["next_obs"]
    return "+".join(sorted({e[0] for e in enemies if e[1] == player})) or None


def part3():
    records = load_eval_records()
    X, term_true, _, _ = build_reward_dataset(records)
    levels = np.array([r["level"] for r in records])
    critical = torch.tensor([bool(r["critical"]) for r in records])
    killers = [killer_of(r) if r["outcome"] == "caught" else None for r in records]
    flags = {}
    with torch.no_grad():
        for name, variant in NAMES.items():
            model = WorldModel(hidden_size=256)
            model.load_state_dict(torch.load(weights_path(variant)))
            model.eval()
            flags[f"rule_{name}"] = rule_caught(model(X), levels, use_threshold=False)
        head = load_head("reward_done_v2", 128)(X)[0].argmax(dim=1) == TERM_CAUGHT
    flags["v2_head"] = head
    for name in NAMES:
        flags[f"v2_or_rule_{name}"] = head | flags[f"rule_{name}"]
    scopes = {"overall": torch.ones_like(critical), "critical": critical}
    for lv in range(3):
        scopes[LEVEL_NAMES[lv]] = torch.tensor(levels == lv)
    out = {"eval_transitions": len(records), "caught_transitions": int((term_true == TERM_CAUGHT).sum()),
           "caught_by": dict(Counter(k for k in killers if k)), "detectors": {}}
    for det, flag in flags.items():
        out["detectors"][det] = {s: caught_metrics(term_true, flag, m) for s, m in scopes.items()}
        by_killer = {}
        for kind in sorted({k for k in killers if k}):
            mask = torch.tensor([k == kind for k in killers])
            n_true = int(mask.sum())
            tp = int((flag & mask).sum())
            by_killer[kind] = {"caught_transitions": n_true, "found": tp, "recall": pct(tp, n_true)}
        out["detectors"][det]["recall_by_what_caught_the_player"] = by_killer
        by_killer_level = {}
        for lv in CHASER_LEVELS:
            for kind in ("chaser", "patrol"):
                mask = torch.tensor([k == kind and levels[i] == lv for i, k in enumerate(killers)])
                n_true = int(mask.sum())
                by_killer_level[f"{LEVEL_NAMES[lv]}:{kind}"] = {
                    "caught_transitions": n_true, "found": int((flag & mask).sum()),
                    "recall": pct(int((flag & mask).sum()), n_true)}
        out["detectors"][det]["recall_by_level_and_killer"] = by_killer_level
    return out


# ------------------------------------------------------------------------------------------
# Part 4: planner with a cautious beta
# ------------------------------------------------------------------------------------------
def part4(paired_path, args):
    data = json.loads(Path(paired_path).read_text())
    alpha, beta = data["alpha"], args.beta
    seeds = list(range(10_000, 10_000 + args.episodes))
    configs = {
        "uniform_wm+rule": DepthOnePlanner(WorldModelSimulator(UNIFORM, detector="rule"), alpha, beta, seed=0),
        "chaser_mix_wm+rule": DepthOnePlanner(WorldModelSimulator(MIXED, detector="rule"), alpha, beta, seed=0),
        "true_dynamics": DepthOnePlanner(TrueDynamicsSimulator(), alpha, beta, seed=0),
    }
    results = {}
    for name, agent in configs.items():
        logged = LoggedAgent(agent, name)
        res = evaluate(logged, seeds=seeds)
        for e in res["episodes"]:
            e.update(logged.log[(e["level"], e["seed"])])
            e["config"] = name
        res["log_summary"] = summarize_logs(res["episodes"])
        results[name] = res
        print("  " + name, {LEVEL_NAMES[lv]: f"{m['success_rate'] * 100:.0f}/{m['caught_rate'] * 100:.0f}/{m['timeout_rate'] * 100:.0f}"
                            for lv, m in res["by_level"].items()})
    out = {"alpha": alpha, "beta": beta, "eval_seeds": [seeds[0], seeds[-1]], "episodes_per_level": args.episodes,
           "reference": "true-dynamics planner at the same beta (EXTRA, not asked for)",
           "results": {k: {"by_level": {LEVEL_NAMES[lv]: m for lv, m in v["by_level"].items()},
                           "overall": v["overall"],
                           "killed_by": {LEVEL_NAMES[lv]: v["log_summary"][f"level_{lv}"]["killed_by"] for lv in range(3)},
                           "episodes": v["episodes"]} for k, v in results.items()},
           "paired_comparisons": {
               "uniform_wm+rule vs chaser_mix_wm+rule": paired(results["uniform_wm+rule"]["episodes"],
                                                               results["chaser_mix_wm+rule"]["episodes"]),
               "uniform_wm+rule vs true_dynamics": paired(results["uniform_wm+rule"]["episodes"],
                                                          results["true_dynamics"]["episodes"]),
               "chaser_mix_wm+rule vs true_dynamics": paired(results["chaser_mix_wm+rule"]["episodes"],
                                                             results["true_dynamics"]["episodes"])}}
    if args.episodes == data["episodes_per_level"]:
        out["beta_effect_same_seeds"] = {}
        for name, key in (("uniform_wm+rule", "uniform_wm+rule"), ("chaser_mix_wm+rule", "chaser_mix_wm+rule")):
            recorded = data["results"][key]["episodes"]      # recorded at beta = config_beta
            out["beta_effect_same_seeds"][name] = {
                "recorded_beta": data["config_beta"][key], "new_beta": beta,
                "paired_recorded_vs_new": paired(recorded, results[name]["episodes"]),
                "recorded_by_level": {LEVEL_NAMES[lv]: data["results"][key]["by_level"][str(lv)]["success_rate"]
                                      for lv in range(3)}}
    return out


def print_summary(report):
    print("\n================ SUMMARY ================")
    if "part1" in report:
        for det in ("rule", "v2_or_rule"):
            print(f"\n[1] outcomes, detector {det} (uniform | mixed): won / lost to patrol / lost to chaser / both / timeout")
            for lv, b in report["part1"][det].items():
                f = lambda c: " / ".join(str(c.get(k, 0)) for k in ("won", "lost_to_patrol", "lost_to_chaser", "lost_to_both", "timeout"))
                print(f"  {lv:<10} {f(b['outcome_counts']['uniform'])} | {f(b['outcome_counts']['mixed'])}   "
                      f"(only uniform won {b['success_only_uniform']}, only mixed won {b['success_only_mixed']})")
    if "part2" in report:
        p2 = report["part2"]
        print("\n[2] reproduction check (replayed games equal to the recorded ones):", p2["reproduction_check"])
        for title, key in (("LAST 3 decision steps of mixed lost games", "last3_mixed_lost_games"),
                           ("all decision states of the MIXED planner's games", "all_decision_states_of_mixed_planner_games"),
                           ("all decision states of the UNIFORM planner's games", "all_decision_states_of_uniform_planner_games")):
            for mode in ("chosen", "all"):
                b = p2[key]["both_levels"]
                if not b.get(mode):
                    continue
                print(f"  {title} [{mode} action(s)], n states = {p2[key]['both_levels']['decision_states']}:")
                for m in NAMES:
                    s = b[mode][m]
                    print(f"     {m:<8} chaser wrong {s['rates']['chaser_wrong'] * 100:5.1f}%  "
                          f"actual stays/pred moves {s.get('chaser_actual_stays__pred_moves', 0)}  "
                          f"actual moves/pred stays {s.get('chaser_actual_moves__pred_stays', 0)}  "
                          f"actual moves/pred moves {s.get('chaser_actual_moves__pred_moves', 0)}  "
                          f"player wrong {s['rates']['player_wrong'] * 100:.1f}%  patrol wrong {s['rates']['patrol_wrong'] * 100:.1f}%")
    if "part3" in report:
        print("\n[3] detector on held-out transitions (overall): recall / precision / false alarms")
        for det, d in report["part3"]["detectors"].items():
            o = d["overall"]
            print(f"  {det:<22} recall {o['recall'] * 100:5.1f}%  precision {o['precision'] * 100:5.1f}%  "
                  f"false alarms {o['false_alarms_on_continue']}   by killer: " +
                  ", ".join(f"{k} {v['recall'] * 100:.1f}%" for k, v in d["recall_by_what_caught_the_player"].items()))
    if "part4" in report:
        print("\n[4] planner at beta = %s: success/caught/timeout %% per level" % report["part4"]["beta"])
        for name, r in report["part4"]["results"].items():
            print("  %-22s" % name, {lv: f"{m['success_rate'] * 100:.0f}/{m['caught_rate'] * 100:.0f}/{m['timeout_rate'] * 100:.0f}"
                                     for lv, m in r["by_level"].items()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parts", type=int, nargs="*", default=[1, 2, 3, 4], choices=[1, 2, 3, 4])
    parser.add_argument("--paired-json", default=str(RESULTS_DIR / "planner_depth1_chaser_mix_paired.json"))
    parser.add_argument("--out", default=str(RESULTS_DIR / "diag_chaser_mix.json"))
    parser.add_argument("--beta", type=float, default=0.25, help="part 4")
    parser.add_argument("--episodes", type=int, default=100, help="part 4: episodes per level")
    parser.add_argument("--max-replays", type=int, default=None,
                        help="part 2: replay only the first N seeds per level (smoke tests)")
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} already exists; not overwriting")

    report = {"date": date.today().isoformat(), "models": NAMES, "level_names": LEVEL_NAMES,
              "note": "level_names: courtyard = Level 1, warrens = Level 2, gauntlet = Level 3"}
    if 1 in args.parts:
        print("part 1: outcomes from the recorded episodes")
        report["part1"] = part1(args.paired_json)
    if 2 in args.parts:
        print("part 2: replay and per-state comparison")
        report["part2"] = part2(args.paired_json, args)
    if 3 in args.parts:
        print("part 3: detector check on the held-out transitions")
        report["part3"] = part3()
    if 4 in args.parts:
        print("part 4: planner with beta =", args.beta)
        report["part4"] = part4(args.paired_json, args)
    print_summary(report)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=lambda o: list(o) if isinstance(o, tuple) else str(o)) + "\n")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
