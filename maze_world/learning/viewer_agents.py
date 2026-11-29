"""Agent construction and bookkeeping for the pygame viewer (no pygame import here).

Builds the same agents as learning/run_planner_depth1.py: the same frozen alpha / beta
(from results/planner_alpha_beta_search.json), the same world models, reward_done_v2,
detectors, A*, random and the partner's greedy Q-learning agent.
"""

import json
from pathlib import Path

from game_config import LEVELS
from learning.astar_agent import AStarAgent, RandomAgent
from learning.planner import (
    CAUGHT, CONTINUE, EXIT, DepthOnePlanner, TrueDynamicsSimulator, WorldModelSimulator,
    guard_counts)
from learning.results_io import RESULTS_DIR

AGENT_NAMES = ("random", "astar", "q_learning", "true_dynamics",
               "uniform_wm_rule", "uniform_wm_v2_or_rule",
               "weighted_wm_rule", "weighted_wm_v2_or_rule",
               "tempo_wm_rule", "tempo_wm_v2_or_rule",
               "chaser_mix_wm_rule", "chaser_mix_wm_v2_or_rule")
WORLD_MODELS = {
    "uniform": "uniform_ce_all_e30",
    "weighted": "critical3_ce_all_e30",
    "tempo": "tempo_vdiff_ce_all_e30",
    "chaser_mix": "uniform_chaser_mix_ce_all_e30",
}
SEARCH_FILE = RESULTS_DIR / "planner_alpha_beta_search.json"
# The partner's Q-learning results live in learning/results/ (older ones in results/).
Q_AGENT_DIRS = (RESULTS_DIR, Path(__file__).resolve().parent / "results")


def q_agent_path(level_index):
    """q_learning_level{N}_best_agent.pkl for level index N-1: results/ first, then
    learning/results/."""
    name = f"q_learning_level{level_index + 1}_best_agent.pkl"
    for folder in Q_AGENT_DIRS:
        if (folder / name).exists():
            return folder / name
    raise FileNotFoundError(f"{name} not found in " + " or ".join(str(f) for f in Q_AGENT_DIRS))


def load_q_agent(level_index):
    """Greedy Q-learning agent for one level (QAgent.__call__ never explores; q_learning.py
    is not modified)."""
    from learning.q_learning import QAgent
    agent = QAgent.load(q_agent_path(level_index))
    if agent.level_index != level_index:
        raise ValueError(f"{q_agent_path(level_index)} was trained for level index "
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


def q_training_info(agent, level_index):
    """What the partner's q_learning_level{N}.json says about how this Q agent was trained,
    or None if the file is not found. The saved best agent is matched to one of the training
    runs by its Q-table size; if that is not unique, the mean over the runs is reported."""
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

    def __init__(self, name, factory, level, planner=None):
        self.name, self.factory, self.level = name, factory, level
        self.planner = planner
        self.agent = None if planner else factory()
        self.has_scores = planner is not None
        self.has_prediction = planner is not None and isinstance(
            planner.simulator, WorldModelSimulator)
        self.is_q = name == "q_learning"
        self.training = q_training_info(self.agent, level) if self.is_q else None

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


def build_agent(name, level, alpha, beta):
    if name not in AGENT_NAMES:
        raise ValueError(f"unknown agent {name!r}; choose from {AGENT_NAMES}")
    if name == "random":
        return ViewedAgent(name, lambda: RandomAgent(seed=0), level)
    if name == "astar":
        return ViewedAgent(name, AStarAgent, level)
    if name == "q_learning":
        agent = load_q_agent(level)             # greedy: QAgent.__call__ never explores
        return ViewedAgent(name, lambda: agent, level)
    if name == "true_dynamics":
        sim = TrueDynamicsSimulator()
    else:
        family, _, detector = name.partition("_wm_")
        sim = WorldModelSimulator(WORLD_MODELS[family], detector=detector)
    return ViewedAgent(name, None, level, planner=DepthOnePlanner(sim, alpha, beta, seed=0))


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
