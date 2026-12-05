"""Agent construction and bookkeeping for the pygame viewer (no pygame import here).

Builds the agents of learning/run_planner_game.py for the game: random, A*, the greedy Q-learning
agent of each level (results_v2), the true-dynamics planner (K clone futures per action) and the
world-model planners wm_rule / wm_v2_or_rule (world model uniform_ce_all_e30_game2, reward head
reward_done_v2_game2 loaded with its own reward classes and checked against the game's coin
reward, detector rule or v2_or_rule). The planner parameters (alpha, beta, alpha_c, K) come from
results/planner_params_game.json: the "world_model" entry for both world-model agents, the
"true_dynamics" entry for the true-dynamics agent.
"""

import json
from pathlib import Path

from game_config import LEVELS, env_kwargs
from learning.astar_agent import AStarAgent, RandomAgent
from learning.planner import (
    CAUGHT, CONTINUE, EXIT, DepthOnePlanner, TrueDynamicsSimulator, WorldModelSimulator,
    guard_counts)
from learning.results_io import RESULTS_DIR

AGENT_NAMES = ("random", "astar", "q_learning", "true_dynamics", "wm_rule", "wm_v2_or_rule")
WORLD_MODEL = "uniform_ce_all_e30_game2"
REWARD_HEAD = "reward_done_v2_game2"
DETECTOR_OF = {"wm_rule": "rule", "wm_v2_or_rule": "v2_or_rule"}
PARAMS_FILES = ("planner_params_game.json", "planner_params_game_true_dynamics.json",
                "planner_params_game_world_model.json")
SEARCH_FILE = RESULTS_DIR / "planner_alpha_beta_search.json"
# The partner's Q-learning results live in learning/results/ (older ones in results/).
Q_AGENT_DIRS = (RESULTS_DIR, Path(__file__).resolve().parent / "results")
# The v2 game's Q agents (learning/run_q_learning_v2.py) live in results_v2/ with a _v2 suffix.
RESULTS_V2_DIR = RESULTS_DIR.parent / "results_v2"
Q_VERSIONS = ("v1", "v2")


def q_v2_paths(level_index):
    """(best-agent pickle, training JSON) of the v2-trained Q agent for a level index."""
    stem = RESULTS_V2_DIR / f"q_learning_v2_level{level_index + 1}"
    return Path(f"{stem}_best_agent.pkl"), Path(f"{stem}.json")


def q_agent_path(level_index, q_version="v1"):
    """v1: q_learning_level{N}_best_agent.pkl for level index N-1, results/ first, then
    learning/results/. v2: results_v2/q_learning_v2_level{N}_best_agent.pkl only; a missing
    v2 file is an error that names the path (there is no fallback to a v1 agent)."""
    if q_version == "v2":
        path = q_v2_paths(level_index)[0]
        if not path.exists():
            raise FileNotFoundError(f"v2 Q agent not found. Searched only: {path}")
        return path
    name = f"q_learning_level{level_index + 1}_best_agent.pkl"
    for folder in Q_AGENT_DIRS:
        if (folder / name).exists():
            return folder / name
    raise FileNotFoundError(f"{name} not found in " + " or ".join(str(f) for f in Q_AGENT_DIRS))


def load_q_agent(level_index, q_version="v1"):
    """Greedy Q-learning agent for one level (QAgent.__call__ never explores; q_learning.py
    is not modified)."""
    from learning.q_learning import QAgent
    path = q_agent_path(level_index, q_version)
    agent = QAgent.load(path)
    if agent.level_index != level_index:
        raise ValueError(f"{path} was trained for level index "
                         f"{agent.level_index}, expected {level_index}")
    return agent
ACTION_NAMES = ("UP", "DOWN", "LEFT", "RIGHT", "WAIT")


def load_alpha_beta(alpha=None, beta=None, search_file=SEARCH_FILE):
    """Frozen planner parameters: command-line values, else the saved search result."""
    if alpha is not None and beta is not None:
        return alpha, beta
    path = Path(search_file)
    if not path.exists():
        raise SystemExit(f"{path} not found. Run `python -m learning.tune_planner` first or "
                         "pass --alpha and --beta.")
    chosen = json.loads(path.read_text())["chosen"]
    return chosen["alpha"], chosen["beta"]


def game_env_kwargs():
    """The game's environment settings (MazeEnv keyword arguments)."""
    return env_kwargs("v2")


def load_game_params(files=None):
    """Planner parameters of the game, from results/planner_params_game.json (or, if the two
    simulators were tuned separately, planner_params_game_<simulator>.json):
    {"true_dynamics": {alpha, beta, alpha_c}, "world_model": {...}, "samples": K}.
    Stops with a clear message naming the files searched if a simulator has no entry."""
    chosen, samples = {}, None
    searched = [Path(f) for f in (files or [RESULTS_DIR / name for name in PARAMS_FILES])]
    for path in searched:
        if path.exists():
            data = json.loads(path.read_text())
            for sim, values in data["chosen"].items():
                chosen.setdefault(sim, values)
            samples = samples or data.get("true_dynamics_samples")
    missing = {"true_dynamics", "world_model"} - set(chosen)
    if missing:
        raise SystemExit(f"no tuned planner parameters for {sorted(missing)}; searched "
                         + ", ".join(str(p) for p in searched))
    return {**chosen, "samples": samples or 8}


def q_training_info(agent, level_index, q_version="v1"):
    """What the training JSON says about how this Q agent was trained, or None if the file is
    not found (the path searched is then q_training_path).

    v1: the partner's q_learning_level{N}.json. Its summary has no best-seed field, so the saved
    best agent is matched to one of the training runs by its Q-table size; if that is not
    unique, the mean over the runs is reported.
    v2: results_v2/q_learning_v2_level{N}.json. Same "histories" structure (config, eval_*,
    q_table_size) plus summary.best_agent_seed, version, patrol_random_p and coin_reward, so the
    seed is read from the file (and cross-checked against the Q-table size)."""
    if q_version == "v2":
        return _q_training_info_v2(agent, level_index)
    info = _q_training_info_v1(agent, level_index)
    if info is not None:
        info.update({"q_version": "v1", "trained_on": "v1 game",
                     "trained_on_note": "predates the v2 switch; the JSON has no version field"})
    return info


def q_training_path(level_index, q_version="v1"):
    """The training JSON that q_training_info looks for (first candidate for v1)."""
    if q_version == "v2":
        return q_v2_paths(level_index)[1]
    return Q_AGENT_DIRS[0] / f"q_learning_level{level_index + 1}.json"


def _q_training_info_v2(agent, level_index):
    path = q_v2_paths(level_index)[1]
    if not path.exists():
        return None
    from learning.q_learning import VAL_SEEDS
    data = json.loads(path.read_text())
    summary, histories = data["summary"], data["histories"]
    best = summary.get("best_agent_seed")
    by_seed = [h for h in histories if h["config"]["agent_seed"] == best]
    if len(histories) == 1:
        h = histories[0]
        which = (f"single training seed run: only seed {h['config']['agent_seed']} was trained, "
                 "so there was no choice among seeds")
    elif best is not None and len(by_seed) == 1:
        h = by_seed[0]
        which = f"best agent = training seed {best} (summary.best_agent_seed in the JSON)"
    else:
        matches = [x for x in histories if x["q_table_size"] == len(agent.q)]
        h = matches[0] if len(matches) == 1 else histories[0]
        which = ("training seed identified by Q-table size" if len(matches) == 1
                 else "training seed NOT identifiable (best_agent_seed missing); showing the first run")
    if h["q_table_size"] != len(agent.q):
        which += (f"; WARNING: the loaded Q-table has {len(agent.q):,} states but the JSON run "
                  f"has {h['q_table_size']:,}")
    return {"file": path.name, "level": level_index + 1, "level_name": LEVELS[level_index]["name"],
            "states": len(agent.q), "episodes": h["config"]["episodes"],
            "val_first": h["eval_success"][0], "val_first_episode": h["eval_episode"][0],
            "val_last": h["eval_success"][-1], "val_last_episode": h["eval_episode"][-1],
            "which": which, "validation_seeds": len(VAL_SEEDS), "q_version": "v2",
            "trained_on": (f"v2 game (patrol p = {summary['patrol_random_p']}, "
                           f"coin reward {summary['coin_reward']})"),
            "trained_on_note": None}


def _q_training_info_v1(agent, level_index):
    name = f"q_learning_level{level_index + 1}.json"
    path = next((f / name for f in Q_AGENT_DIRS if (f / name).exists()), None)
    if path is None:
        return None
    from learning.q_learning import VAL_SEEDS
    histories = json.loads(path.read_text())["histories"]
    matches = [h for h in histories if h["q_table_size"] == len(agent.q)]
    if len(matches) == 1:
        h = matches[0]
        first, last = h["eval_success"][0], h["eval_success"][-1]
        which = f"best agent = training seed {h['config']['agent_seed']}, matched by Q-table size"
    else:
        h = histories[0]
        first = sum(x["eval_success"][0] for x in histories) / len(histories)
        last = sum(x["eval_success"][-1] for x in histories) / len(histories)
        which = f"mean over {len(histories)} training seeds (best agent not identifiable)"
    return {"file": name, "level": level_index + 1, "level_name": LEVELS[level_index]["name"],
            "states": len(agent.q), "episodes": h["config"]["episodes"],
            "val_first": first, "val_first_episode": h["eval_episode"][0],
            "val_last": last, "val_last_episode": h["eval_episode"][-1],
            "which": which, "validation_seeds": len(VAL_SEEDS)}


class ViewedAgent:
    """decide(env) -> (action, scores or None, simulated Steps or None).

    For the Q-learning agent, q_state(env) describes the state the agent is about to act in
    (call it BEFORE decide / env.step)."""

    def __init__(self, name, factory, level, planner=None, q_version="v1", info=None):
        self.name, self.factory, self.level = name, factory, level
        self.q_version = q_version
        self.info = info or {}
        self.planner = planner
        self.agent = None if planner else factory()
        self.has_scores = planner is not None
        self.has_prediction = planner is not None and isinstance(
            planner.simulator, WorldModelSimulator)
        self.is_q = name == "q_learning"
        self.training = q_training_info(self.agent, level, q_version) if self.is_q else None
        self.training_path = q_training_path(level, q_version) if self.is_q else None

    def info_lines(self):
        """Short texts for the panel: the models and the planner parameters of a planner agent."""
        i = self.info
        if not i:
            return []
        lines = []
        if "world_model" in i:
            lines += [f"world model: {i['world_model']}", f"reward head: {i['reward_head']}",
                      f"detector: {i['detector']}"]
        else:
            lines.append(f"true dynamics: K = {i['samples']} clone futures per action (mean score)")
        lines.append(f"alpha {i['alpha']:g}   beta {i['beta']:g}   alpha_c {i['alpha_c']:g}")
        return lines

    def q_state(self, env):
        """The Q-table entry of the current state, whether the state is in the table, and the
        guards inside the agent's guard radius (offsets from the player), i.e. what the state
        key contains."""
        from learning.q_learning import GUARD_RADIUS
        values = self.agent.q.get(self.agent.key(env._observation()))
        guards = []
        for e in env.enemies:
            dr, dc = e["pos"][0] - env.player[0], e["pos"][1] - env.player[1]
            if abs(dr) + abs(dc) <= GUARD_RADIUS:
                state = (f"moving {e['direction']:+d}" if e["type"] == "patrol" else
                         "chasing" if e["last_seen"] is not None else "not chasing")
                guards.append({"type": e["type"], "dr": dr, "dc": dc, "state": state})
        return {"values": None if values is None else [float(v) for v in values],
                "seen": values is not None, "guards": guards, "radius": GUARD_RADIUS}

    def reset(self):
        """Called on restart. Planners reseed themselves at tick 0; the random agent is
        rebuilt so a restart of the same seed repeats the same game."""
        if self.agent is not None and self.name == "random":
            self.agent = self.factory()

    def decide(self, env):
        if self.planner is not None:
            return self.planner.decide(env)
        return int(self.agent(env)), None, None


def build_agent(name, level, params=None, overrides=None, q_version="v2"):
    """One agent for the game. params: load_game_params() (read from the results folder if None);
    overrides: optional {"alpha", "beta", "alpha_c", "samples"} that replace the tuned values.
    q_version only matters for q_learning: the Q agents of the game are in results_v2."""
    if name not in AGENT_NAMES:
        raise ValueError(f"unknown agent {name!r}; choose from {AGENT_NAMES}")
    if name == "random":
        return ViewedAgent(name, lambda: RandomAgent(seed=0), level)
    if name == "astar":
        return ViewedAgent(name, AStarAgent, level)
    if name == "q_learning":
        agent = load_q_agent(level, q_version)  # greedy: QAgent.__call__ never explores
        return ViewedAgent(name, lambda: agent, level, q_version=q_version)
    params = params or load_game_params()
    values = dict(params["true_dynamics" if name == "true_dynamics" else "world_model"])
    samples = params["samples"]
    for key, value in (overrides or {}).items():
        if value is None:
            continue
        if key == "samples":
            samples = int(value)
        else:
            values[key] = value
    info = {"alpha": values["alpha"], "beta": values["beta"], "alpha_c": values["alpha_c"]}
    if name == "true_dynamics":
        sim = TrueDynamicsSimulator(n_samples=samples)
        info["samples"] = samples
    else:
        # The reward head is loaded with its own classes and checked against the game's coin reward.
        sim = WorldModelSimulator(WORLD_MODEL, REWARD_HEAD, detector=DETECTOR_OF[name],
                                  coin_reward=game_env_kwargs()["coin_reward"])
        info.update({"world_model": WORLD_MODEL, "reward_head": REWARD_HEAD,
                     "detector": DETECTOR_OF[name]})
    planner = DepthOnePlanner(sim, values["alpha"], values["beta"], seed=0,
                              alpha_c=values["alpha_c"])
    return ViewedAgent(name, None, level, planner=planner, info=info)


def actual_outcome(env):
    return {"success": EXIT, "caught": CAUGHT}.get(env.outcome, CONTINUE)


def guard_types_for_prediction(level):
    """Order of Step.guards for world-model steps: patrols first, then chasers."""
    n_patrol, n_chaser = guard_counts(level)
    return ["patrol"] * n_patrol + ["chaser"] * n_chaser


def compare_prediction(step, env):
    """Predicted next state (a planner Step) against the real state after the step.

    Guards are compared PER TYPE: Step.guards is ordered patrols first, then chasers
    (guard_types_for_prediction), so the predicted cells are split by type and each type
    is compared, as a set, with the actual positions of the enemies of that type."""
    kinds = guard_types_for_prediction(env.level_index)
    by_type = {}
    for kind in dict.fromkeys(kinds):                          # patrol, chaser (those present)
        pred = sorted({cell for k, cell in zip(kinds, step.guards) if k == kind})
        actual = sorted({e["pos"] for e in env.enemies if e["type"] == kind})
        by_type[kind] = {"pred": pred, "actual": actual, "ok": pred == actual}
    actual_guards = {e["pos"] for e in env.enemies}
    pred_guards = set(step.guards)
    return {
        "pred_player": step.player, "actual_player": env.player,
        "player_ok": step.player == env.player,
        "by_type": by_type,
        # kept for compatibility: all guards as one set
        "pred_guards": sorted(pred_guards), "actual_guards": sorted(actual_guards),
        "guards_ok": pred_guards == actual_guards,
        "pred_outcome": step.outcome, "actual_outcome": actual_outcome(env),
    }


def outcome_title(env):
    """Text for the end-of-episode banner, including what caught the player."""
    if env.outcome == "success":
        return "SUCCESS: REACHED THE EXIT"
    if env.outcome == "caught":
        kinds = sorted({e["type"] for e in env.enemies if e["pos"] == env.player})
        return "CAUGHT BY " + " AND ".join("A " + k.upper() for k in kinds)
    if env.outcome == "timeout":
        return "TIMEOUT"
    return "EPISODE OVER"
