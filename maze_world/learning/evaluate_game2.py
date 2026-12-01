"""Evaluation of the world model and the reward/termination model on "evaluation episodes on the
training maps" (transitions_game2_eval.pkl): random-agent episodes (source = "random") and
Q-policy episodes (source = "q_policy"). Evaluation only: nothing is trained and no existing file
is changed. Every metric is reported for the whole file and separately for each source.

Models:    world model  uniform_ce_all_e30_game2     reward head  reward_done_v2_game2

Files written to results/ (never overwritten):
    uniform_ce_all_e30_game2_guard_channels.json   one-step accuracy per channel (existing layout)
    patrol_ceiling_and_heads_game2.json            route oracle, patrol probabilities, reward head

Metric definitions
  One-step exact matches (player, patrol, patrol_target, chaser, and the chaser-target metrics
  presence recall / specificity / balanced / target cell): exactly as in
  learning/evaluate_world_model.py (see the comment block above CHANNELS_TO_EVALUATE there).
  ROUTE ORACLE: for every transition the starting state is rebuilt as a MazeEnv without random
  patrol steps (patrols only follow their routes), the recorded action is applied, and the result
  is compared with the true next state using the same exact matches. A predictor that knows the
  route-following rules perfectly and nothing else can reach at most this accuracy on the patrol
  channels, because it cannot know on which ticks a patrol takes a random step. --self-check
  proves the oracle on episodes of the game without random patrol steps (it must reproduce 100%).
  PATROL PROBABILITIES (patrol channel logits -> p = sigmoid, one value per cell; the model is
  trained with per-cell binary cross-entropy, so the values are cell marginals, not a distribution
  that sums to one):
    pairs                   one (transition, patrol) pair per patrol guard.
    mean_prob_true_cell     mean of p at the patrol's true next cell.
    mean_nll_true_cell      mean of -log(p) at the true next cell (p clipped at 1e-12).
    mean_total_mass         mean over transitions of the sum of p over the 100 cells; a calibrated
                            model gives about the number of patrols.
    patrol-move ticks       pairs in which the oracle patrol moves (tick phase % 5 == 4 and the
                            oracle patrol changes cell). Only there can a patrol leave its route.
    observed_route_follow   share of move-tick pairs whose true next cell equals the oracle's
                            route cell.
    model_prob_route_cell   mean p at the oracle's route cell on the same pairs.
    expected_route_follow   mean of (1 - p_game + p_game / k), k = walkable neighbours of the
                            patrol's cell: the share expected if random steps are uniform among
                            the neighbours and may land on the route cell.
    p_hat                   (move-tick pairs that left the route) / sum(1 - 1/k): an estimate of
                            the game's random-step probability.
  REWARD HEAD: caught recall / precision / false alarms and exit recall / precision are the
  termination head's argmax against the true outcome (compare_caught_detectors.caught_metrics for
  caught). Reward accuracy is the share of non-timeout transitions whose predicted reward VALUE
  equals the true value.

Run from the maze_world directory:
    python -m learning.evaluate_game2
    python -m learning.evaluate_game2 --self-check
"""

import argparse
import json
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np
import torch

from env_utils import encode_observation, load_transitions
from environment import MazeEnv
from game_config import PATROL_MOVE_EVERY
from learning.compare_caught_detectors import caught_metrics
from learning.evaluate_reward_model import ratio
from learning.evaluate_world_model import CHANNELS_TO_EVALUATE, guard_channel_report
from learning.results_io import MAZE_ROOT, RESULTS_DIR, read_data_meta, results_path, \
    seed_range, weights_path
from learning.reward_model import TERM_CAUGHT, TERM_EXIT, load_reward_model
from learning.world_model import GRID_CELLS, WorldModel, build_dataset

PATROL_CH = 2                                      # dynamic channel index of the patrol grid
STATIC = 2
ORACLE_CHANNELS = {"player": 1, "patrol": 2, "patrol_target": 4, "chaser": 5}   # dynamic index
SPLITS = ("all", "critical", "non_critical")
LEVEL_NAMES = {0: "level_0", 1: "level_1", 2: "level_2"}
SOURCES = ("random", "q_policy")


def pct(x):
    return "  n/a" if x is None else f"{100 * x:5.1f}"


# ------------------------------------------------------------------------------------------
# Route oracle
# ------------------------------------------------------------------------------------------

class Oracle:
    """Rebuilds MazeEnv states from observations and applies the route-following rules."""

    def __init__(self):
        self.envs = {lvl: MazeEnv(lvl, seed=0) for lvl in (0, 1, 2)}      # no random patrol steps
        for env in self.envs.values():
            env.max_steps = 10 ** 9                  # no timeout inside the one-step replay

    def next_obs(self, obs, level, action):
        env = self.envs[level]
        player, coins, enemy_states, phase = obs
        env.player = tuple(player)
        env.coins_remaining = set(tuple(c) for c in coins)
        env.steps = phase
        env.total_reward = 0.0
        env.terminated = env.truncated = False
        env.outcome = "playing"
        env.events = []
        env.enemies = []
        for definition, (etype, pos, path_index, direction, last_seen, memory) in zip(
                env.level["enemies"], enemy_states):
            env.enemies.append({"type": etype, "pos": tuple(pos),
                                "path": [tuple(p) for p in definition.get("path", [])],
                                "path_index": path_index, "direction": direction,
                                "last_seen": last_seen, "memory_left": memory})
        return env.step(action)[0], env


def run_oracle(records):
    """Returns (correct, pairs): correct[channel] = bool array (N,) of oracle exact matches;
    pairs = per (transition, patrol) arrays used by the probability metrics."""
    oracle = Oracle()
    correct = {name: np.zeros(len(records), dtype=bool) for name in ORACLE_CHANNELS}
    pairs = defaultdict(list)
    for i, r in enumerate(records):
        level = r["level"]
        predicted_obs, env = oracle.next_obs(r["obs"], level, r["action"])
        true_grid = encode_observation(r["next_obs"], level)[0]
        pred_grid = encode_observation(predicted_obs, level)[0]
        for name, ch in ORACLE_CHANNELS.items():
            t, p = true_grid[ch + STATIC], pred_grid[ch + STATIC]
            correct[name][i] = (np.argmax(t) == np.argmax(p)) if name == "player" \
                else np.array_equal(t > 0, p > 0)
        phase = r["obs"][3]
        for a, b, c in zip(r["obs"][2], r["next_obs"][2], predicted_obs[2]):
            if a[0] != "patrol":
                continue
            start, true, route = tuple(a[1]), tuple(b[1]), tuple(c[1])
            pairs["row"].append(i)
            pairs["route"].append(route[0] * 10 + route[1])
            pairs["true"].append(true[0] * 10 + true[1])
            pairs["k"].append(len(list(env._neighbors(start))))
            pairs["move_tick"].append(phase % PATROL_MOVE_EVERY == PATROL_MOVE_EVERY - 1
                                      and route != start)
    return correct, {k: np.array(v) for k, v in pairs.items()}


def oracle_report(correct, records):
    levels = np.array([r["level"] for r in records])
    critical = np.array([bool(r["critical"]) for r in records])
    split_masks = {"all": np.ones_like(critical), "critical": critical, "non_critical": ~critical}
    out = {}
    for name, (_, _, valid_levels) in CHANNELS_TO_EVALUATE.items():
        if name not in ORACLE_CHANNELS:
            continue
        out[name] = {}
        scopes = {"overall": np.isin(levels, valid_levels)}
        scopes.update({LEVEL_NAMES[lvl]: levels == lvl for lvl in valid_levels})
        for scope, scope_mask in scopes.items():
            out[name][scope] = {}
            for split, split_mask in split_masks.items():
                m = scope_mask & split_mask
                n, c = int(m.sum()), int(correct[name][m].sum())
                out[name][scope][split] = {"n": n, "oracle_correct": c,
                                           "oracle_accuracy": c / n if n else None}
    return out


def subset_pairs(pairs, index):
    """Pairs of the transitions in `index`, with rows renumbered to positions within `index`."""
    mapping = np.full(int(pairs["row"].max()) + 1 if len(pairs["row"]) else 1, -1)
    mapping[index[index < len(mapping)]] = np.arange(len(index))[index < len(mapping)]
    local = mapping[pairs["row"]]
    keep = local >= 0
    out = {k: v[keep] for k, v in pairs.items()}
    out["row"] = local[keep]
    return out


# ------------------------------------------------------------------------------------------
# Patrol probabilities
# ------------------------------------------------------------------------------------------

def patrol_probabilities(model, X, records, pairs, game_p):
    model.eval()
    with torch.no_grad():
        logits = model(X)[:, PATROL_CH * GRID_CELLS:(PATROL_CH + 1) * GRID_CELLS]
    prob = torch.sigmoid(logits).numpy()
    rows = pairs["row"]
    p_true, p_route = prob[rows, pairs["true"]], prob[rows, pairs["route"]]
    levels = np.array([r["level"] for r in records])[rows]
    move, k = pairs["move_tick"], pairs["k"]
    follow = pairs["true"] == pairs["route"]
    mass_per_row = prob.sum(axis=1)
    out = {}
    for scope, mask in (("overall", np.ones(len(rows), bool)),
                        *((LEVEL_NAMES[lvl], levels == lvl) for lvl in (0, 1, 2))):
        entry = {}
        for tick_name, sel in (("all_ticks", mask), ("patrol_move_ticks", mask & move),
                               ("other_ticks", mask & ~move)):
            n = int(sel.sum())
            entry[tick_name] = {
                "pairs": n,
                "mean_prob_true_cell": float(p_true[sel].mean()) if n else None,
                "mean_nll_true_cell": float(-np.log(np.clip(p_true[sel], 1e-12, 1)).mean())
                if n else None}
        rows_in_scope = np.unique(rows[mask])
        if len(rows_in_scope):
            entry["all_ticks"]["mean_total_mass"] = float(mass_per_row[rows_in_scope].mean())
            entry["all_ticks"]["mean_patrols_per_transition"] = float(
                mask.sum() / len(rows_in_scope))
        sel = mask & move
        if sel.any():
            entry["patrol_move_ticks"].update({
                "observed_route_follow": float(follow[sel].mean()),
                "model_prob_route_cell": float(p_route[sel].mean()),
                "calibration_gap_model_minus_observed":
                    float(p_route[sel].mean() - follow[sel].mean()),
                "expected_route_follow_if_game_p": float(((1 - game_p) + game_p / k[sel]).mean()),
                "p_hat": float((~follow[sel]).sum() / (1 - 1 / k[sel]).sum())})
        out[scope] = entry
    return out


# ------------------------------------------------------------------------------------------
# Reward head
# ------------------------------------------------------------------------------------------

def reward_head_report(variant, X, records, mask_by_name):
    """mask_by_name: {"all": all-true mask, "random": ..., "q_policy": ...} (numpy bool)."""
    model = load_reward_model(variant)
    with torch.no_grad():
        term_logits, reward_logits = model(X)
    term_pred = term_logits.argmax(dim=1)
    term_true = torch.tensor([TERM_CAUGHT if r["outcome"] == "caught" else
                              TERM_EXIT if r["outcome"] == "success" else 0 for r in records])
    true_value = np.array([round(float(r["reward"]), 2) for r in records])
    non_timeout = np.array([not r["truncated"] for r in records])
    pred_value = model.reward_tensor[reward_logits.argmax(dim=1)].numpy().astype(np.float64).round(2)
    classes = set(round(v, 2) for v in model.reward_values)
    levels = torch.tensor([r["level"] for r in records])
    critical = torch.tensor([bool(r["critical"]) for r in records])
    out = {"variant": variant, "reward_classes": list(model.reward_values)}
    for name, base in mask_by_name.items():
        base_t = torch.tensor(base)
        scopes = {"overall": base_t, "level_0": base_t & (levels == 0),
                  "level_1": base_t & (levels == 1), "level_2": base_t & (levels == 2),
                  "critical": base_t & critical, "non_critical": base_t & ~critical}
        exit_true = term_true == TERM_EXIT
        exit_pred = term_pred == TERM_EXIT
        entry = {"caught": {s: caught_metrics(term_true, term_pred == TERM_CAUGHT, m)
                            for s, m in scopes.items()}}
        entry["exit"] = {s: {"n_true_exit": int((exit_true & m).sum()),
                             "n_predicted_exit": int((exit_pred & m).sum()),
                             "recall": ratio(int((exit_pred & exit_true & m).sum()),
                                             int((exit_true & m).sum())),
                             "precision": ratio(int((exit_pred & exit_true & m).sum()),
                                                int((exit_pred & m).sum()))}
                         for s, m in scopes.items()}
        sel = base & non_timeout
        by_value = {}
        for v in sorted(set(true_value[sel])):
            s2 = sel & (true_value == v)
            by_value[f"{v:+.2f}"] = {"n": int(s2.sum()),
                                     "correct": int((pred_value[s2] == v).sum()),
                                     "in_reward_classes": bool(v in classes)}
        entry["termination_accuracy"] = float((term_pred == term_true)[base_t].float().mean())
        entry["reward_value_accuracy_non_timeout"] = (
            float((pred_value[sel] == true_value[sel]).mean()) if sel.any() else None)
        entry["non_timeout_rows"] = int(sel.sum())
        entry["reward_accuracy_by_true_value"] = by_value
        out[name] = entry
    return out


# ------------------------------------------------------------------------------------------

def training_info(variant):
    path = results_path(variant)
    info = json.loads(path.read_text()) if path.exists() else {}
    return {"results_file": path.name if path.exists() else None,
            "trained_on_file": info.get("dataset", {}).get("file"),
            "training_data_meta": info.get("dataset", {}).get("data_meta"),
            "torch_seed": info.get("hyperparameters", {}).get("torch_seed"),
            "epochs": info.get("hyperparameters", {}).get("epochs"),
            "training_seconds": info.get("training", {}).get("training_seconds")}


def write_new(path, payload):
    if path.exists():
        raise SystemExit(f"{path.name} already exists; not overwriting")
    path.write_text(json.dumps(payload, indent=2) + "\n")
    print("saved", path)


def self_check(episodes=15):
    """The oracle must reproduce episodes of the game without random patrol steps exactly."""
    rng = np.random.default_rng(0)
    records = []
    for level in (0, 1, 2):
        env = MazeEnv(level, seed=0)
        for seed in range(episodes):
            obs, _ = env.reset(seed=seed)
            done = False
            while not done:
                action = int(rng.integers(5))
                next_obs, _, terminated, truncated, _ = env.step(action)
                records.append({"level": level, "obs": obs, "action": action, "next_obs": next_obs,
                                "critical": False})
                obs, done = next_obs, terminated or truncated
    correct, _ = run_oracle(records)
    for name, ok in correct.items():
        print(f"  oracle, {name}: {int(ok.sum())} of {len(ok)} identical")
    return all(ok.all() for ok in correct.values())


def print_tables(name, report, oracle, probs, heads):
    print(f"\n--- {name} ---")
    for ch in ("player", "patrol", "patrol_target", "chaser"):
        row = report[ch]["overall"]["all"]
        print(f"  {ch:<14} model {pct(row['model_accuracy'])}%  (n={row['n']})", end="")
        if ch in oracle:
            print(f"   route oracle {pct(oracle[ch]['overall']['all']['oracle_accuracy'])}%")
        else:
            print()
    for ch in ("chaser_target_recall", "chaser_target_specificity", "chaser_target_balanced",
               "chaser_target_cell"):
        row = report[ch]["overall"]["all"]
        print(f"  {ch:<27} {pct(row['model_accuracy'])}%  (n={row['n']})")
    e = probs["overall"]["patrol_move_ticks"]
    if e.get("pairs"):
        print(f"  patrol-move ticks: P(true cell) {e['mean_prob_true_cell']:.3f}, NLL "
              f"{e['mean_nll_true_cell']:.3f}, P(route cell) {e['model_prob_route_cell']:.3f}, "
              f"observed route follow {e['observed_route_follow']:.3f}, expected "
              f"{e['expected_route_follow_if_game_p']:.3f}, p_hat {e['p_hat']:.3f}")
    o, x = heads["caught"]["overall"], heads["exit"]["overall"]
    print(f"  reward head: caught recall {pct(o['recall'])}% precision {pct(o['precision'])}% "
          f"false alarms {o['false_alarms_total']}; exit recall {pct(x['recall'])}% precision "
          f"{pct(x['precision'])}%; reward value accuracy "
          f"{pct(heads['reward_value_accuracy_non_timeout'])}%")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--eval-file", default="transitions_game2_eval.pkl")
    parser.add_argument("--world", default="uniform_ce_all_e30_game2")
    parser.add_argument("--reward", default="reward_done_v2_game2")
    parser.add_argument("--out-suffix", default="",
                        help="optional text added to the output names (smoke tests)")
    parser.add_argument("--subsample", type=int, default=1,
                        help="keep every N-th transition (smoke tests only)")
    parser.add_argument("--self-check", action="store_true",
                        help="only check that the route oracle reproduces the game without "
                             "random patrol steps")
    args = parser.parse_args()

    if args.self_check:
        print("Route-oracle self-check:")
        raise SystemExit(0 if self_check() else 1)

    eval_path = Path(args.eval_file)
    if not eval_path.is_absolute():
        eval_path = MAZE_ROOT / eval_path
    if not eval_path.exists():
        raise SystemExit(f"{eval_path} not found; run python -m learning.collect_game2_data")
    meta = read_data_meta(eval_path) or {}
    game_p = float((meta.get("game") or {}).get("patrol_random_p", 0.2))
    records = load_transitions(eval_path)[::args.subsample]
    source = np.array([r["source"] for r in records])
    masks = {"all": np.ones(len(records), bool), **{s: source == s for s in SOURCES}}
    print(f"Evaluation episodes on the training maps ({eval_path.name}): {len(records)} "
          f"transitions { {s: int(m.sum()) for s, m in masks.items() if s != 'all'} }")

    names = {"guard": f"{args.world}_guard_channels{args.out_suffix}.json",
             "heads": f"patrol_ceiling_and_heads_game2{args.out_suffix}.json"}
    for n in names.values():
        if (RESULTS_DIR / n).exists():
            raise SystemExit(f"results/{n} already exists; not overwriting")
    RESULTS_DIR.mkdir(exist_ok=True)

    X, Y = build_dataset(records)
    model = WorldModel(hidden_size=256)
    model.load_state_dict(torch.load(weights_path(args.world)))
    model.eval()

    print("Running the route oracle ...")
    correct, pairs = run_oracle(records)

    guard, oracle, probs = {}, {}, {}
    for name, m in masks.items():
        idx = np.flatnonzero(m)
        sub_records = [records[i] for i in idx]
        guard[name] = guard_channel_report(model, X[idx], Y[idx], sub_records)
        oracle[name] = oracle_report({k: v[idx] for k, v in correct.items()}, sub_records)
        probs[name] = patrol_probabilities(model, X[idx], sub_records, subset_pairs(pairs, idx),
                                           game_p)
    heads = reward_head_report(args.reward, X, records, masks)
    for name in masks:
        print_tables(name, guard[name], oracle[name], probs[name], heads[name])

    write_new(RESULTS_DIR / names["guard"], {
        "variant": args.world, "date": date.today().isoformat(),
        "model_file": f"world_model_{args.world}.pth", "eval_file": eval_path.name,
        "eval_description": "evaluation episodes on the training maps: random-agent episodes "
                            "(source = random) and Q-policy episodes (source = q_policy)",
        "eval_seed_range": seed_range(records), "eval_transitions": len(records),
        "transitions_per_source": {s: int(m.sum()) for s, m in masks.items() if s != "all"},
        "training": training_info(args.world),
        "metric_definitions": "see the comment block above CHANNELS_TO_EVALUATE in "
                              "learning/evaluate_world_model.py",
        "results": guard["all"], "by_source": {s: guard[s] for s in SOURCES}})
    write_new(RESULTS_DIR / names["heads"], {
        "date": date.today().isoformat(), "eval_file": eval_path.name,
        "eval_transitions": len(records), "game": meta.get("game"),
        "definitions": __doc__.split("Metric definitions")[1].split("Run from")[0].strip(),
        "world_model": args.world, "reward_head": args.reward,
        "route_oracle": oracle, "patrol_probabilities": probs, "reward_head_results": heads,
        "training": {"world_model": training_info(args.world),
                     "reward_head": training_info(args.reward)},
        "not_measured": ["variation between training seeds (one seed per model)",
                         "multi-step rollouts and planning (not part of this evaluation)"]})


if __name__ == "__main__":
    main()
