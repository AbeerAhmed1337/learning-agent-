"""Training data and evaluation episodes for the game (coin reward 2.0, patrol random steps with
probability 0.2; the game is created with game_config.env_kwargs("v2")).

Two files, both written by one command that stops after printing the data report:

  transitions_game2_train.pkl   (+ transitions_game2_train.meta.json)
    Part 1  random agent: 500 episodes per level, base seed 0 (collect_transitions recipe).
            source = "random", scenario = "random".
    Part 2  diversity-first targeted episodes, base seeds from 40,000.
            Chaser scenarios on Levels 2 and 3 (indices 1, 2), each after a random prefix of 0-15
            random moves:
              approach_retreat_wait  approach until detected, retreat out of range, wait until the
                                     chaser's memory expires, repeat
              hover                  keep the distance at 5-6 so detection switches on and off
              stand_still            stand still at distance 3-4 through several chaser move ticks
              lure                   lure the chaser around walls to random waypoints
              mixed                  random moves with scenario moves mixed in
            Patrol scenario "patrol_approach" on all three levels (switch off with
            --no-patrol-scenario): approach a patrol to within 2 cells, then step away or wait
            through its next move tick.
            Every targeted episode is capped at 60 ticks and ends early at the scenario goal or
            after 15 idle ticks. One-step branching: from a sample of visited states and from every
            state with a patrol within 2 cells, env.clone() takes each of the 5 actions once
            (scenario = "branch"). Collection continues until every quota is met or --max-episodes
            is reached; chaser_routine + chaser_move_tick are capped at 20% of Part 2 and exact
            duplicate (obs, action, next_obs) records at 3 copies. source = "targeted".
    Part 3  balanced success / catch games on all three levels: the best Q agent per level
            (results_v2/q_learning_v2_level{N}_best_agent.pkl), epsilon-greedy with epsilon cycling
            through --epsilons by episode index, base seeds from 60,000, until each level has
            --outcome-quota episodes that reach the exit and --outcome-quota that end in a catch,
            or --outcome-max-episodes is reached (shortfalls are reported, never padded).
            Balance: an episode is kept only if its (level, outcome) bucket has not reached its cap
            (--outcome-cap for success and caught, --timeout-cap for timeout); a surplus episode is
            discarded completely and counted per level and outcome.
            source = "q_policy", with policy_epsilon.

  transitions_game2_eval.pkl   (+ .meta.json)   "evaluation episodes on the training maps"
    100 random-agent episodes per level on seeds 10,000-10,099 and 100 q_policy episodes per
    level on seeds 10,100-10,199 (same epsilon cycle). No targeted episodes.

Record fields (existing loaders and trainers only read the first group):
    level, episode, t, seed, obs, action, reward, next_obs, terminated, truncated, critical,
    outcome (step outcome), events,
    source, scenario, policy_epsilon, episode_outcome, caught_by ("patrol" | "chaser" | "both" |
    None, the enemy types on the player's cell after a catch), patrol_within_2 (a patrol within
    Manhattan distance 2 of the player before the step), tick_phase (env.steps % TICK_PERIOD
    before the step), chaser_band ("0-2" | "3-4" | "5-6" | "7+" before the step; None on levels
    without a chaser), chaser_situation.
chaser_situation is the label of collect_chaser_data.situation(), unchanged. It labels ANY catch on
Levels 2-3 as "chaser_caught", whether a patrol or the chaser caught the player; use caught_by to
tell them apart.

Run from the maze_world directory (existing files are never overwritten):
    python -m learning.collect_game2_data                   # both files
    python -m learning.collect_game2_data --train-only      # only the training file
    python -m learning.collect_game2_data --check-parts-1-2 # Parts 1 and 2 only, writes nothing
Parts 1 and 2 are deterministic. With their default settings the command checks that they give
the same numbers as the report of the first training file (EXPECTED_PARTS) and stops without
writing anything if they do not.
"""

import argparse
import json
import random
import time
from collections import Counter
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from env_utils import collect_transitions, is_critical, save_transitions
from environment import MazeEnv, manhattan
from game_config import (
    CHASER_DETECTION_RANGE, LEVELS, NUM_ACTIONS, PATROL_MOVE_EVERY, WAIT, env_kwargs)
from learning.collect_chaser_data import chaser_state, shortest_distance, situation, valid_actions
from learning.results_io import MAZE_ROOT

RANDOM_BASE_SEED = 0
RANDOM_EPISODES_PER_LEVEL = 500
TARGETED_BASE_SEED = 40_000
QPOLICY_BASE_SEED = 60_000
EVAL_RANDOM_BASE_SEED = 10_000
EVAL_QPOLICY_BASE_SEED = 10_100
EVAL_EPISODES = 100
TARGETED_EPISODE_CAP = 60
IDLE_LIMIT = 15
PREFIX_MAX = 15
EPSILONS = (0.0, 0.1, 0.25, 0.5, 0.8)
IDLE_SITUATIONS = ("chaser_routine", "chaser_move_tick")
CHASER_LEVELS = (1, 2)
CHASER_SCENARIOS = ("approach_retreat_wait", "hover", "stand_still", "lure", "mixed")
PATROL_SCENARIO = "patrol_approach"
QUOTA_SITUATIONS = ("chaser_detected", "target_forgotten", "tracking_move_tick",
                    "tracking_critical", "chaser_proximity")
# chaser_proximity (a chaser within 2 cells while it remembers nothing) cannot happen: within 2
# cells the chaser is inside its detection range of 5, so it always remembers the player and the
# label is tracking_critical. The quota is therefore reported but not required.
UNREACHABLE_QUOTAS = {"chaser_proximity": "impossible by definition: a chaser within 2 cells is "
                                          "inside its detection range, so the label is "
                                          "tracking_critical"}
DUPLICATE_CAP = 3
IDLE_SHARE_CAP = 0.20
TARGETED_EPISODE_ID = 100_000
QPOLICY_EPISODE_ID = 200_000
# What Parts 1 and 2 gave with the default settings (report of the first training file).
EXPECTED_PARTS = {
    "part1_transitions": 154_817, "part2_transitions": 150_003, "part2_episodes": 4_992,
    "part2_quota_achieved": {
        "chaser_detected": 3172, "target_forgotten": 821, "tracking_move_tick": 28774,
        "tracking_critical": 13518, "chaser_proximity": 0, "chaser_caught": 6514,
        "patrol_within_2_no_catch": 47525, "caught_by_patrol": 4654, "caught_by_chaser": 2022}}
PREVIOUS_FILE_EXIT_TRANSITIONS = 3_041
BALANCE_RATIO = 1.5
REFERENCE = {"chaser_move_share": 0.047, "detect_events": 608, "forget_events": 5,
             "distinct_situations": 585, "exit_transitions": 56}


# ------------------------------------------------------------------------------------------
# Record fields
# ------------------------------------------------------------------------------------------

def distance_band(distance):
    if distance is None:
        return None
    return "0-2" if distance <= 2 else "3-4" if distance <= 4 else "5-6" if distance <= 6 else "7+"


def patrol_near(obs):
    return any(e[0] == "patrol" and manhattan(e[1], obs[0]) <= 2 for e in obs[2])


def caught_by_of(next_obs, outcome):
    if outcome != "caught":
        return None
    kinds = {e[0] for e in next_obs[2] if tuple(e[1]) == tuple(next_obs[0])}
    return "both" if len(kinds) == 2 else (kinds.pop() if kinds else None)


def add_fields(record, source, scenario, epsilon=None):
    """Adds the tagging fields to a base record (episode_outcome is filled in later)."""
    obs, next_obs = record["obs"], record["next_obs"]
    chaser = chaser_state(obs)
    record.update({
        "source": source, "scenario": scenario, "policy_epsilon": epsilon,
        "episode_outcome": None,
        # situation() reads only env.steps, which is t + 1 after the step.
        "chaser_situation": situation(obs, next_obs, record["events"],
                                      SimpleNamespace(steps=record["t"] + 1)),
        "caught_by": caught_by_of(next_obs, record["outcome"]),
        "patrol_within_2": patrol_near(obs), "tick_phase": obs[3],
        "chaser_band": distance_band(chaser["distance"]) if chaser else None,
    })
    return record


def base_record(level, episode, t, seed, obs, action, step_result, env_after):
    next_obs, reward, terminated, truncated, info = step_result
    return {"level": level, "episode": episode, "t": t, "seed": seed, "obs": obs,
            "action": action, "reward": reward, "next_obs": next_obs,
            "terminated": terminated, "truncated": truncated,
            "critical": is_critical(env_after, info["events"]), "outcome": info["outcome"],
            "events": info["events"]}


def set_episode_outcome(records, outcome):
    for r in records:
        r["episode_outcome"] = outcome


# ------------------------------------------------------------------------------------------
# Part 1: random agent
# ------------------------------------------------------------------------------------------

def collect_random(kwargs, episodes_per_level, base_seed=RANDOM_BASE_SEED):
    records = collect_transitions([0, 1, 2], episodes_per_level, base_seed=base_seed,
                                  env_kwargs=kwargs)
    last = {}
    for r in records:
        last[(r["level"], r["episode"])] = r["outcome"]
    for r in records:
        add_fields(r, "random", "random")
        r["episode_outcome"] = last[(r["level"], r["episode"])]
    return records


def collect_random_evaluation(kwargs, episodes, base_seed=EVAL_RANDOM_BASE_SEED):
    """Random-agent episodes with seeds base_seed ... base_seed + episodes - 1 on every level."""
    records = []
    for level in (0, 1, 2):
        env = MazeEnv(level, seed=base_seed, **kwargs)
        rng = np.random.default_rng(base_seed + level)
        for i in range(episodes):
            seed = base_seed + i
            obs, _ = env.reset(seed=seed)
            episode, t, done, rows = seed + 1000 * level, 0, False, []
            while not done:
                action = int(rng.integers(NUM_ACTIONS))
                step = env.step(action)
                rows.append(add_fields(base_record(level, episode, t, seed, obs, action, step, env),
                                       "random", "random"))
                obs, done, t = step[0], step[2] or step[3], t + 1
            set_episode_outcome(rows, rows[-1]["outcome"])
            records.extend(rows)
    return records


# ------------------------------------------------------------------------------------------
# Part 3: Q policy
# ------------------------------------------------------------------------------------------

def load_q_agents(directory=MAZE_ROOT / "results_v2"):
    from learning.q_learning import QAgent
    agents = {}
    for level in (0, 1, 2):
        path = Path(directory) / f"q_learning_v2_level{level + 1}_best_agent.pkl"
        if not path.exists():
            raise SystemExit(f"Q agent not found: {path}")
        agent = QAgent.load(path)
        if agent.level_index != level:
            raise SystemExit(f"{path} is a level-{agent.level_index + 1} agent, expected {level + 1}")
        agents[level] = agent
    return agents


def play_q_episode(env, agent, level, seed, episode, epsilon, source="q_policy"):
    """One epsilon-greedy episode: uniformly random action with probability epsilon, else the
    agent's greedy action. Returns the records (episode_outcome filled in)."""
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed)
    rows, t, done = [], 0, False
    while not done:
        action = int(rng.integers(NUM_ACTIONS)) if rng.random() < epsilon else int(agent(env))
        step = env.step(action)
        rows.append(add_fields(base_record(level, episode, t, seed, obs, action, step, env),
                               source, "q_policy", epsilon))
        obs, done, t = step[0], step[2] or step[3], t + 1
    set_episode_outcome(rows, rows[-1]["outcome"])
    return rows


def collect_q_policy(kwargs, agents, outcome_quota, outcome_cap, timeout_cap, max_episodes,
                     epsilons, base_seed):
    """Per level: play epsilon-greedy episodes (seeds from base_seed, one seed per episode played)
    and keep an episode only while its outcome bucket is below its cap (outcome_cap for success
    and caught, timeout_cap for timeout); a surplus episode is discarded with all its transitions
    and counted. A level stops when success and caught both reached outcome_quota, or after
    max_episodes episodes played. Returns (records, per-level report)."""
    if outcome_cap < outcome_quota:
        raise SystemExit("--outcome-cap must be at least --outcome-quota")
    records, report, seed = [], {}, base_seed
    for level in (0, 1, 2):
        env = MazeEnv(level, seed=base_seed, **kwargs)
        kept, discarded, played = Counter(), Counter(), 0
        for i in range(max_episodes):
            if kept["success"] >= outcome_quota and kept["caught"] >= outcome_quota:
                break
            rows = play_q_episode(env, agents[level], level, seed, QPOLICY_EPISODE_ID + seed,
                                  epsilons[i % len(epsilons)])
            seed += 1
            played += 1
            outcome = rows[-1]["episode_outcome"]
            cap = timeout_cap if outcome == "timeout" else outcome_cap
            if kept[outcome] >= cap:
                discarded[outcome] += 1
                continue
            kept[outcome] += 1
            records.extend(rows)
        report[str(level + 1)] = {
            "episodes_played": played, "kept": dict(kept), "discarded": dict(discarded),
            "outcome_quota": outcome_quota, "outcome_cap": outcome_cap,
            "timeout_cap": timeout_cap,
            "shortfall_success": max(0, outcome_quota - kept["success"]),
            "shortfall_caught": max(0, outcome_quota - kept["caught"]),
            "transitions": sum(r["level"] == level for r in records)}
    return records, report


def balance_verdicts(q_report):
    """Plain statement per level: balanced = both outcomes reached the quota and the larger one is
    at most BALANCE_RATIO times the smaller one."""
    out = {}
    for level, rep in q_report.items():
        s, c = rep["kept"].get("success", 0), rep["kept"].get("caught", 0)
        quota = rep["outcome_quota"]
        ratio = max(s, c) / max(1, min(s, c))
        balanced = min(s, c) >= quota and ratio <= BALANCE_RATIO
        why = ("" if balanced else
               f"; shortfall: success {rep['shortfall_success']}, caught {rep['shortfall_caught']}"
               if min(s, c) < quota else f"; ratio {ratio:.2f} above {BALANCE_RATIO}")
        out[level] = {"success": s, "caught": c, "ratio_larger_to_smaller": ratio,
                      "balanced": balanced,
                      "text": f"Level {level}: success {s}, caught {c} (quota {quota}) -> "
                              f"{'BALANCED' if balanced else 'NOT balanced'}{why}"}
    return out


def print_q_policy_balance(q_report, verdicts, transitions_per_level, exit_transitions):
    print("\nPart 3 balance (episodes of source q_policy)")
    for level, rep in q_report.items():
        print(f"  Level {level}: played {rep['episodes_played']:,}, kept {rep['kept']}, "
              f"discarded {rep['discarded']} (caps: success/caught {rep['outcome_cap']}, timeout "
              f"{rep['timeout_cap']}); {rep['transitions']:,} transitions kept")
    for v in verdicts.values():
        print("  " + v["text"])
    total = sum(transitions_per_level.values())
    print("Share of each level in the whole file: " + ", ".join(
        f"Level {k} {100 * v / total:.1f}%" for k, v in transitions_per_level.items()))
    print(f"Exit transitions in the whole file: {exit_transitions:,} "
          f"(the first training file had {PREVIOUS_FILE_EXIT_TRANSITIONS:,})")


def collect_q_policy_evaluation(kwargs, agents, episodes, epsilons,
                                base_seed=EVAL_QPOLICY_BASE_SEED):
    records = []
    for level in (0, 1, 2):
        env = MazeEnv(level, seed=base_seed, **kwargs)
        for i in range(episodes):
            seed = base_seed + i
            records.extend(play_q_episode(env, agents[level], level, seed, seed + 1000 * level,
                                          epsilons[i % len(epsilons)]))
    return records


# ------------------------------------------------------------------------------------------
# Part 2: targeted scenarios
# ------------------------------------------------------------------------------------------

def chaser_enemy(env):
    return next((e for e in env.enemies if e["type"] == "chaser"), None)


def move_cell(env, action):
    if action == WAIT:
        return env.player
    dr, dc = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}[action]
    return (env.player[0] + dr, env.player[1] + dc)


def toward(env, target, rng):
    """A move (never WAIT) that minimises the walking distance to target; ties random."""
    scored = [(shortest_distance(env.level["layout"], move_cell(env, a), target), a)
              for a in valid_actions(env) if a != WAIT]
    best = min(s for s, _ in scored)
    return rng.choice([a for s, a in scored if s == best])


def away(env, source, rng):
    scored = [(shortest_distance(env.level["layout"], move_cell(env, a), source), a)
              for a in valid_actions(env) if a != WAIT]
    best = max(s for s, _ in scored)
    return rng.choice([a for s, a in scored if s == best])


class ApproachRetreatWait:
    def __init__(self, env, rng):
        self.phase, self.cycles = "approach", 0

    def act(self, env, rng):
        chaser = chaser_enemy(env)
        d, detected = manhattan(env.player, chaser["pos"]), chaser["last_seen"] is not None
        if self.phase == "approach" and detected:
            self.phase = "retreat"
        if self.phase == "retreat" and d > CHASER_DETECTION_RANGE:
            self.phase = "wait"
        if self.phase == "wait" and d <= CHASER_DETECTION_RANGE:
            self.phase = "retreat"
        if self.phase == "wait" and not detected:
            self.phase, self.cycles = "approach", self.cycles + 1
        if self.phase == "approach":
            return toward(env, chaser["pos"], rng)
        return away(env, chaser["pos"], rng) if self.phase == "retreat" else WAIT

    def done(self, env):
        return self.cycles >= 2


class Hover:
    def __init__(self, env, rng):
        self.toggles, self.was_detected = 0, None

    def act(self, env, rng):
        chaser = chaser_enemy(env)
        detected = chaser["last_seen"] is not None
        if self.was_detected is not None and detected != self.was_detected:
            self.toggles += 1
        self.was_detected = detected
        if manhattan(env.player, chaser["pos"]) <= CHASER_DETECTION_RANGE:
            return away(env, chaser["pos"], rng)
        return toward(env, chaser["pos"], rng)

    def done(self, env):
        return self.toggles >= 4


class StandStill:
    def __init__(self, env, rng):
        self.waiting, self.waited = False, 0

    def act(self, env, rng):
        chaser = chaser_enemy(env)
        d = manhattan(env.player, chaser["pos"])
        if self.waiting or 3 <= d <= 4:
            self.waiting, self.waited = True, self.waited + 1
            return WAIT
        return away(env, chaser["pos"], rng) if d < 3 else toward(env, chaser["pos"], rng)

    def done(self, env):
        return self.waited >= 12


class Lure:
    def __init__(self, env, rng):
        layout = env.level["layout"]
        cells = [(r, c) for r in range(len(layout)) for c in range(len(layout[0]))
                 if layout[r][c] != "#"]
        self.waypoints = rng.sample([c for c in cells
                                     if shortest_distance(layout, env.player, c) >= 5], 2)
        self.index, self.detected_once = 0, False

    def act(self, env, rng):
        chaser = chaser_enemy(env)
        self.detected_once = self.detected_once or chaser["last_seen"] is not None
        if not self.detected_once:
            return toward(env, chaser["pos"], rng)
        if self.index < 2 and env.player == self.waypoints[self.index]:
            self.index += 1
        if self.index >= 2:
            return WAIT
        return toward(env, self.waypoints[self.index], rng)

    def done(self, env):
        return self.index >= 2


class Mixed:
    PARTS = (ApproachRetreatWait, Hover, StandStill, Lure)

    def __init__(self, env, rng):
        self.block, self.sub = 0, None

    def act(self, env, rng):
        if self.sub is None or self.block % 10 == 0:
            self.sub = rng.choice(self.PARTS)(env, rng)
        self.block += 1
        if rng.random() < 0.5:
            return rng.choice(valid_actions(env))
        return self.sub.act(env, rng)

    def done(self, env):
        return False


class PatrolApproach:
    def __init__(self, env, rng):
        self.mode, self.waited, self.finished = None, 0, False

    def act(self, env, rng):
        patrols = [e for e in env.enemies if e["type"] == "patrol"]
        nearest = min(patrols, key=lambda e: manhattan(env.player, e["pos"]))
        if manhattan(env.player, nearest["pos"]) > 2 and self.mode is None:
            return toward(env, nearest["pos"], rng)
        if self.mode is None:
            self.mode = rng.choice(("away", "wait"))
        if self.mode == "away":
            self.finished = True
            return away(env, nearest["pos"], rng)
        self.waited += 1
        self.finished = (env.steps + 1) % PATROL_MOVE_EVERY == 0      # this wait spans a patrol move
        return WAIT

    def done(self, env):
        return self.finished


SCENARIO_CLASSES = {"approach_retreat_wait": ApproachRetreatWait, "hover": Hover,
                    "stand_still": StandStill, "lure": Lure, "mixed": Mixed,
                    PATROL_SCENARIO: PatrolApproach}


def run_targeted_episode(env, level, seed, scenario, episode, rng, branch_sample):
    """One capped scenario episode. Returns (records, branch records, final outcome)."""
    env.reset(seed=seed)
    controller = SCENARIO_CLASSES[scenario](env, rng)
    prefix = rng.randint(0, PREFIX_MAX)
    records, branches, idle, outcome = [], [], 0, "playing"
    for t in range(TARGETED_EPISODE_CAP):
        obs = env._observation()
        action = (rng.choice(valid_actions(env)) if t < prefix else controller.act(env, rng))
        if patrol_near(obs) or rng.random() < branch_sample:
            for a in range(NUM_ACTIONS):                 # one-step branching on a clone
                clone = env.clone()
                step = clone.step(a)
                branches.append(add_fields(base_record(level, episode, t, seed, obs, a, step, clone),
                                           "targeted", "branch"))
        step = env.step(action)
        record = add_fields(base_record(level, episode, t, seed, obs, action, step, env),
                            "targeted", scenario)
        records.append(record)
        outcome = record["outcome"]
        if scenario == PATROL_SCENARIO:
            idle = 0 if record["patrol_within_2"] else idle + 1
        else:
            idle = idle + 1 if record["chaser_situation"] in IDLE_SITUATIONS else 0
        if step[2] or step[3] or (t >= prefix and controller.done(env)) or idle >= IDLE_LIMIT:
            break
    return records, branches, ("capped" if outcome == "playing" else outcome)


class QuotaTracker:
    """Counts what the kept Part-2 records cover and decides which new records to keep."""

    def __init__(self, quota, caught_quota, patrol_near_quota, caught_by_quota):
        self.targets = {**{s: quota for s in QUOTA_SITUATIONS}, "chaser_caught": caught_quota,
                        "patrol_within_2_no_catch": patrol_near_quota,
                        "caught_by_patrol": caught_by_quota, "caught_by_chaser": caught_by_quota}
        self.counts = Counter()
        self.duplicates = Counter()
        self.kept = self.idle = self.rejected_idle = self.rejected_duplicate = 0

    def accept(self, r):
        key = (r["obs"], r["action"], r["next_obs"])
        if self.duplicates[key] >= DUPLICATE_CAP:
            self.rejected_duplicate += 1
            return False
        if r["chaser_situation"] in IDLE_SITUATIONS and \
                self.idle + 1 > IDLE_SHARE_CAP * (self.kept + 1):
            self.rejected_idle += 1
            return False
        self.duplicates[key] += 1
        self.kept += 1
        self.idle += r["chaser_situation"] in IDLE_SITUATIONS
        self.counts[r["chaser_situation"]] += 1
        self.counts["patrol_within_2_no_catch"] += bool(
            r["patrol_within_2"] and r["outcome"] != "caught")
        for who in ("patrol", "chaser"):
            self.counts[f"caught_by_{who}"] += r["caught_by"] in (who, "both")
        return True

    def met(self):
        return all(self.counts[k] >= v for k, v in self.targets.items()
                   if k not in UNREACHABLE_QUOTAS)

    def report(self):
        return {"targets": self.targets, "achieved": {k: self.counts[k] for k in self.targets},
                "all_met": self.met(), "unreachable_quotas": UNREACHABLE_QUOTAS,
                "shortfalls": {k: v - self.counts[k] for k, v in self.targets.items()
                               if self.counts[k] < v}, "kept": self.kept, "idle_kept": self.idle,
                "idle_share": self.idle / max(1, self.kept),
                "rejected_for_idle_cap": self.rejected_idle,
                "rejected_for_duplicate_cap": self.rejected_duplicate}


def collect_targeted(kwargs, quotas, max_episodes, branch_sample, patrol_scenario=True,
                     base_seed=TARGETED_BASE_SEED, max_transitions=None):
    combos = [(lvl, sc) for lvl in CHASER_LEVELS for sc in CHASER_SCENARIOS]
    if patrol_scenario:
        combos += [(lvl, PATROL_SCENARIO) for lvl in (0, 1, 2)]
    envs = {lvl: MazeEnv(lvl, seed=base_seed, **kwargs) for lvl in (0, 1, 2)}
    rng = random.Random(base_seed)
    records, episodes = [], 0
    for i in range(max_episodes):
        if quotas.met() or (max_transitions and len(records) >= max_transitions):
            break
        level, scenario = combos[i % len(combos)]
        seed = base_seed + i
        rows, branches, outcome = run_targeted_episode(
            envs[level], level, seed, scenario, TARGETED_EPISODE_ID + i, rng, branch_sample)
        kept = [r for r in rows + branches if quotas.accept(r)]
        set_episode_outcome(kept, outcome)
        records.extend(kept)
        episodes += 1
    return records, episodes


# ------------------------------------------------------------------------------------------
# Report
# ------------------------------------------------------------------------------------------

def chaser_statistics(records):
    """Levels 2-3 chaser statistics. A "situation" is a distinct tuple (chaser position,
    remembered target, memory left, player position) among transitions in which the chaser moves;
    situations_without_memory drops memory_left (the definition of the reference number 585)."""
    rows = [r for r in records if r["level"] in CHASER_LEVELS]
    moves = detects = forgets = idle = critical = 0
    situations, situations_no_memory = set(), set()
    for r in rows:
        a, b = chaser_state(r["obs"]), chaser_state(r["next_obs"])
        moved = a["pos"] != b["pos"]
        moves += moved
        detects += "chaser_detected" in r["events"]
        forgets += a["last_seen"] is not None and b["last_seen"] is None
        idle += r["chaser_situation"] in IDLE_SITUATIONS
        critical += bool(r["critical"])
        if moved:
            situations.add((a["pos"], a["last_seen"], a["memory_left"], r["obs"][0]))
            situations_no_memory.add((a["pos"], a["last_seen"], r["obs"][0]))
    n = max(1, len(rows))
    return {"transitions_levels_2_3": len(rows), "chaser_moves": moves,
            "chaser_move_share": moves / n, "detect_events": detects, "forget_events": forgets,
            "distinct_move_situations": len(situations),
            "distinct_move_situations_without_memory_left": len(situations_no_memory),
            "critical_share": critical / n, "idle_share": idle / n}


def count_table(records, field, keys=None):
    out = {}
    for level in (0, 1, 2):
        rows = [r for r in records if r["level"] == level]
        out[str(level + 1)] = dict(Counter(str(r[field]) for r in rows))
    return out


def episode_outcomes(records):
    """Episode outcome counts per level, from the non-branch records (one entry per episode)."""
    seen = {}
    for r in records:
        if r["scenario"] != "branch":
            seen[(r["level"], r["source"], r["episode"])] = r["episode_outcome"]
    out = {str(level + 1): dict(Counter(o for (lv, _, _), o in seen.items() if lv == level))
           for level in (0, 1, 2)}
    return out


def source_report(records):
    return {
        "transitions": len(records),
        "transitions_per_level": {str(level + 1): sum(r["level"] == level for r in records)
                                  for level in (0, 1, 2)},
        "critical_share": sum(bool(r["critical"]) for r in records) / max(1, len(records)),
        "chaser": chaser_statistics(records),
        "caught_by_per_level": count_table(records, "caught_by"),
        "patrol_within_2": sum(bool(r["patrol_within_2"]) for r in records),
        "patrol_within_2_no_catch": sum(bool(r["patrol_within_2"]) and r["outcome"] != "caught"
                                        for r in records),
        "episode_outcomes_per_level": episode_outcomes(records),
        "exit_transitions": sum(r["outcome"] == "success" for r in records),
        "exit_transitions_per_level": {str(level + 1): sum(
            r["outcome"] == "success" and r["level"] == level for r in records)
            for level in (0, 1, 2)},
    }


def build_report(records):
    report = {"total": source_report(records), "by_source": {}}
    for source in ("random", "targeted", "q_policy"):
        rows = [r for r in records if r["source"] == source]
        if rows:
            report["by_source"][source] = source_report(rows)
    report["distribution"] = {
        "source": dict(Counter(r["source"] for r in records)),
        "chaser_situation": dict(Counter(r["chaser_situation"] for r in records)),
        "scenario": dict(Counter(r["scenario"] for r in records)),
        "level": dict(Counter(str(r["level"] + 1) for r in records)),
        "chaser_band": dict(Counter(str(r["chaser_band"]) for r in records)),
        "caught_by": dict(Counter(str(r["caught_by"]) for r in records)),
        "outcome": dict(Counter(r["outcome"] for r in records)),
        "episode_outcome": dict(Counter(str(r["episode_outcome"]) for r in records)),
    }
    return report


def print_report(title, report):
    print(f"\n{'=' * 78}\nDATA REPORT: {title}\n{'=' * 78}")
    blocks = [("total", report["total"])] + list(report["by_source"].items())
    print("\nLevels 2-3 chaser statistics")
    print(f"  {'source':<10}{'trans':>9}{'moves':>8}{'detect':>8}{'forget':>8}{'situations':>12}"
          f"{'(no mem)':>10}{'critical':>10}{'routine+movetick':>18}")
    for name, rep in blocks:
        c = rep["chaser"]
        print(f"  {name:<10}{c['transitions_levels_2_3']:>9,}{100 * c['chaser_move_share']:>7.1f}%"
              f"{c['detect_events']:>8,}{c['forget_events']:>8,}{c['distinct_move_situations']:>12,}"
              f"{c['distinct_move_situations_without_memory_left']:>10,}"
              f"{100 * c['critical_share']:>9.1f}%{100 * c['idle_share']:>17.1f}%")
    print("\nAll levels")
    for name, rep in blocks:
        print(f"  [{name}] {rep['transitions']:,} transitions {rep['transitions_per_level']}, "
              f"critical {100 * rep['critical_share']:.1f}%, exit transitions "
              f"{rep['exit_transitions']} {rep['exit_transitions_per_level']}")
        print(f"      caught_by per level: {rep['caught_by_per_level']}")
        print(f"      patrol_within_2: {rep['patrol_within_2']:,} "
              f"(without a catch: {rep['patrol_within_2_no_catch']:,})")
        print(f"      episode outcomes per level: {rep['episode_outcomes_per_level']}")
    total = report["total"]["chaser"]
    ref = REFERENCE
    print("\nDiversity against the original random-agent data "
          f"(reference: {100 * ref['chaser_move_share']:.1f}% chaser moves, {ref['detect_events']} "
          f"detects, {ref['forget_events']} forgets, {ref['distinct_situations']} distinct "
          f"situations, {ref['exit_transitions']} exit transitions)")
    pairs = (("detect events", ref["detect_events"], total["detect_events"]),
             ("forget events", ref["forget_events"], total["forget_events"]),
             ("distinct situations (reference definition, no memory_left)",
              ref["distinct_situations"], total["distinct_move_situations_without_memory_left"]),
             ("exit transitions", ref["exit_transitions"], report["total"]["exit_transitions"]))
    for name, before, after in pairs:
        print(f"  {name}: {before} -> {after:,} ({after / before:.1f}x)")
    print(f"  chaser move share: {100 * ref['chaser_move_share']:.1f}% -> "
          f"{100 * total['chaser_move_share']:.1f}%")
    improved = (total["distinct_move_situations_without_memory_left"] > ref["distinct_situations"]
                and total["forget_events"] > ref["forget_events"])
    print("  Diversity improved." if improved else "  Diversity did NOT improve on the reference.")
    if "random" in report["by_source"]:
        r = report["by_source"]["random"]["chaser"]
        print(f"  (the random part of this file on its own: {r['detect_events']} detects, "
              f"{r['forget_events']} forgets, {r['distinct_move_situations_without_memory_left']} "
              "situations; the reference numbers come from the original random-agent data)")


def write_meta(path, kind, kwargs, report, extra):
    meta = {"file": path.name, "kind": kind, "date": date.today().isoformat(),
            "game": {"patrol_random_p": kwargs["patrol_random_p"],
                     "coin_reward": kwargs["coin_reward"]},
            **extra, "report": report}
    path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def parse_epsilons(text):
    return tuple(float(x) for x in text.split(","))


def seed_range_of(records):
    seeds = [r["seed"] for r in records]
    return [min(seeds), max(seeds)] if seeds else None


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--which", choices=("both", "train", "eval"), default="both")
    parser.add_argument("--out-train", default="transitions_game2_train.pkl")
    parser.add_argument("--out-eval", default="transitions_game2_eval.pkl")
    parser.add_argument("--random-episodes-per-level", type=int, default=RANDOM_EPISODES_PER_LEVEL)
    parser.add_argument("--quota", type=int, default=2000,
                        help="minimum transitions of each of: chaser_detected, target_forgotten, "
                             "tracking_move_tick, tracking_critical, chaser_proximity")
    parser.add_argument("--caught-quota", type=int, default=500,
                        help="minimum chaser_caught transitions (the label covers any catch)")
    parser.add_argument("--patrol-near-quota", type=int, default=2000,
                        help="minimum transitions with patrol_within_2 and no catch")
    parser.add_argument("--caught-by-quota", type=int, default=500,
                        help="minimum catches by a patrol and by the chaser")
    parser.add_argument("--max-episodes", type=int, default=20_000,
                        help="Part 2: stop after this many targeted episodes if quotas are unmet")
    parser.add_argument("--max-transitions", type=int, default=150_000,
                        help="Part 2: also stop once this many transitions are kept (memory: the "
                             "trainers hold the whole file as float tensors, about 6.4 KB per "
                             "transition). 150,000 is the setting of the first training file; "
                             "Part 2 then ends on this cap with the target_forgotten quota unmet")
    parser.add_argument("--branch-sample", type=float, default=0.1,
                        help="share of visited states that are branched (patrol_within_2 states "
                             "are always branched)")
    parser.add_argument("--no-patrol-scenario", action="store_true")
    parser.add_argument("--outcome-quota", type=int, default=300,
                        help="Part 3: exit episodes and catch episodes per level")
    parser.add_argument("--outcome-max-episodes", type=int, default=3000,
                        help="Part 3: episodes per level at most")
    parser.add_argument("--outcome-cap", type=int, default=450,
                        help="Part 3: most success episodes and most caught episodes kept per "
                             "level (450 keeps the larger outcome within 1.5x of the quota of "
                             "300; 300 gives an exact 1:1 balance)")
    parser.add_argument("--timeout-cap", type=int, default=50,
                        help="Part 3: most timeout episodes kept per level")
    parser.add_argument("--train-only", action="store_true",
                        help="only rebuild the training file; the evaluation file is not touched")
    parser.add_argument("--check-parts-1-2", action="store_true",
                        help="run Parts 1 and 2 only, check them against EXPECTED_PARTS, write "
                             "nothing")
    parser.add_argument("--epsilons", type=parse_epsilons, default=EPSILONS)
    parser.add_argument("--eval-random-episodes", type=int, default=EVAL_EPISODES)
    parser.add_argument("--eval-q-policy-episodes", type=int, default=EVAL_EPISODES)
    args = parser.parse_args()
    if args.train_only:
        args.which = "train"
    if args.check_parts_1_2:
        args.which = "check"                      # no output files are involved
    started, started_at = time.perf_counter(), time.strftime("%Y-%m-%dT%H:%M:%S")

    kwargs = env_kwargs("v2")
    paths = {}
    for kind, name in (("train", args.out_train), ("eval", args.out_eval)):
        path = Path(name) if Path(name).is_absolute() else MAZE_ROOT / name
        if args.which in ("both", kind):
            if path.exists() or path.with_suffix(".meta.json").exists():
                raise SystemExit(f"{path.name} or its .meta.json already exists; not overwriting")
            paths[kind] = path
    agents = None if args.check_parts_1_2 else load_q_agents()   # stops naming a missing path
    print("game:", {"patrol_random_p": kwargs["patrol_random_p"],
                    "coin_reward": kwargs["coin_reward"]})

    if args.check_parts_1_2 and not paths:
        paths["train"] = None
    if "train" in paths:
        random_records = collect_random(kwargs, args.random_episodes_per_level)
        print(f"Part 1 random agent: {len(random_records):,} transitions")
        quotas = QuotaTracker(args.quota, args.caught_quota, args.patrol_near_quota,
                              args.caught_by_quota)
        targeted, n_episodes = collect_targeted(
            kwargs, quotas, args.max_episodes, args.branch_sample, not args.no_patrol_scenario,
            max_transitions=args.max_transitions)
        qr = quotas.report()
        print(f"Part 2 targeted: {len(targeted):,} transitions from {n_episodes:,} episodes; "
              f"quotas met: {qr['all_met']}")
        print("  quota targets:", qr["targets"])
        print("  achieved:     ", qr["achieved"])
        print("  shortfalls:   ", qr["shortfalls"], "(chaser_proximity is impossible by "
              "definition, see UNREACHABLE_QUOTAS)")
        print(f"  idle share {100 * qr['idle_share']:.1f}% (cap 20%), rejected for the idle cap "
              f"{qr['rejected_for_idle_cap']:,}, for the duplicate cap "
              f"{qr['rejected_for_duplicate_cap']:,}")

        # Parts 1 and 2 are deterministic: with their default settings they must give the numbers
        # of the first training file; otherwise stop before anything is written.
        part12_args = ("random_episodes_per_level", "quota", "caught_quota", "patrol_near_quota",
                       "caught_by_quota", "max_episodes", "max_transitions", "branch_sample")
        defaults_used = (all(getattr(args, a) == parser.get_default(a) for a in part12_args)
                         and not args.no_patrol_scenario)
        got = {"part1_transitions": len(random_records), "part2_transitions": len(targeted),
               "part2_episodes": n_episodes, "part2_quota_achieved": qr["achieved"]}
        reproduction = {"checked": defaults_used, "expected": EXPECTED_PARTS, "got": got}
        if defaults_used and got != EXPECTED_PARTS:
            raise SystemExit(
                "STOP: Parts 1 and 2 do not reproduce the first training file.\n"
                f"  expected {EXPECTED_PARTS}\n  got      {got}\n"
                "Nothing was written. Parts 1 and 2 are deterministic, so the code or the game "
                "they run on has changed since that file was built.")
        if defaults_used:
            print(f"Parts 1 and 2 reproduced: Part 1 {got['part1_transitions']:,} transitions, "
                  f"Part 2 {got['part2_transitions']:,} transitions from "
                  f"{got['part2_episodes']:,} episodes (identical to the first training file; "
                  "the quota counts above are the ones to compare with its report)")
        else:
            print("Parts 1 and 2 NOT checked against the first training file (non-default "
                  "settings).")
        if args.check_parts_1_2:
            print("--check-parts-1-2: nothing written.")
            return
        qpolicy, q_report = collect_q_policy(
            kwargs, agents, args.outcome_quota, args.outcome_cap, args.timeout_cap,
            args.outcome_max_episodes, args.epsilons, QPOLICY_BASE_SEED)
        print(f"Part 3 q_policy: {len(qpolicy):,} transitions kept")
        records = random_records + targeted + qpolicy
        save_transitions(records, paths["train"])
        report = build_report(records)
        print_report(paths["train"].name, report)
        verdicts = balance_verdicts(q_report)
        print_q_policy_balance(q_report, verdicts, report["total"]["transitions_per_level"],
                               report["total"]["exit_transitions"])
        write_meta(paths["train"], "training", kwargs, report, {
            "collected_at": started_at, "collection_seconds": time.perf_counter() - started,
            "reproduction_of_parts_1_and_2": reproduction,
            "evaluation_file": "not touched" if args.which == "train" else "built in the same run",
            "parts": {
                "random": {"episodes_per_level": args.random_episodes_per_level,
                           "base_seed": RANDOM_BASE_SEED, "seed_range": seed_range_of(random_records)},
                "targeted": {"base_seed": TARGETED_BASE_SEED, "episodes": n_episodes,
                             "max_episodes": args.max_episodes,
                             "max_transitions": args.max_transitions,
                             "episode_cap_ticks": TARGETED_EPISODE_CAP, "idle_limit": IDLE_LIMIT,
                             "branch_sample": args.branch_sample,
                             "patrol_scenario": not args.no_patrol_scenario,
                             "duplicate_cap": DUPLICATE_CAP, "idle_share_cap": IDLE_SHARE_CAP,
                             "quotas": quotas.report(), "seed_range": seed_range_of(targeted)},
                "q_policy": {"base_seed": QPOLICY_BASE_SEED, "epsilons": list(args.epsilons),
                             "outcome_quota": args.outcome_quota,
                             "max_episodes_per_level": args.outcome_max_episodes,
                             "outcome_cap": args.outcome_cap, "timeout_cap": args.timeout_cap,
                             "per_level": q_report, "balance": verdicts,
                             "seed_range": seed_range_of(qpolicy)}}})
        print(f"saved {paths['train']} and its .meta.json")

    if "eval" in paths:
        records = (collect_random_evaluation(kwargs, args.eval_random_episodes)
                   + collect_q_policy_evaluation(kwargs, agents, args.eval_q_policy_episodes,
                                                 args.epsilons))
        save_transitions(records, paths["eval"])
        report = build_report(records)
        print_report("evaluation episodes on the training maps, " + paths["eval"].name, report)
        write_meta(paths["eval"], "evaluation episodes on the training maps", kwargs, report, {
            "random": {"episodes_per_level": args.eval_random_episodes,
                       "seeds": [EVAL_RANDOM_BASE_SEED,
                                 EVAL_RANDOM_BASE_SEED + args.eval_random_episodes - 1]},
            "q_policy": {"episodes_per_level": args.eval_q_policy_episodes,
                         "seeds": [EVAL_QPOLICY_BASE_SEED,
                                   EVAL_QPOLICY_BASE_SEED + args.eval_q_policy_episodes - 1],
                         "epsilons": list(args.epsilons)}})
        print(f"saved {paths['eval']} and its .meta.json")


if __name__ == "__main__":
    main()
