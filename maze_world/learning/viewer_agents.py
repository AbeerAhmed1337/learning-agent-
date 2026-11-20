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
               "weighted_wm_rule", "weighted_wm_v2_or_rule")
WORLD_MODELS = {"uniform": "uniform_ce_all_e30", "weighted": "critical3_ce_all_e30"}
SEARCH_FILE = RESULTS_DIR / "planner_alpha_beta_search.json"
Q_AGENT_PATH = RESULTS_DIR / "q_learning_level1_best_agent.pkl"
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


class ViewedAgent:
    """decide(env) -> (action, scores or None, simulated Steps or None)."""

    def __init__(self, name, factory, level, planner=None):
        self.name, self.factory, self.level = name, factory, level
        self.planner = planner
        self.agent = None if planner else factory()
        self.has_scores = planner is not None
        self.has_prediction = planner is not None and isinstance(
            planner.simulator, WorldModelSimulator)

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
        if level != 0:
            raise SystemExit("q_learning is only available on level 0 (the partner trained it "
                             "for The Courtyard only); use --level 0.")
        from learning.q_learning import QAgent
        agent = QAgent.load(Q_AGENT_PATH)       # greedy: QAgent.__call__ never explores
        return ViewedAgent(name, lambda: agent, level)
    if name == "true_dynamics":
        sim = TrueDynamicsSimulator()
    else:
        family, _, detector = name.partition("_wm_")
        sim = WorldModelSimulator(WORLD_MODELS[family], detector=detector)
    return ViewedAgent(name, None, level, planner=DepthOnePlanner(sim, alpha, beta, seed=0))


def actual_outcome(env):
    return {"success": EXIT, "caught": CAUGHT}.get(env.outcome, CONTINUE)


def compare_prediction(step, env):
    """Predicted next state (a planner Step) against the real state after the step."""
    actual_guards = {e["pos"] for e in env.enemies}
    pred_guards = set(step.guards)
    return {
        "pred_player": step.player, "actual_player": env.player,
        "player_ok": step.player == env.player,
        "pred_guards": sorted(pred_guards), "actual_guards": sorted(actual_guards),
        "guards_ok": pred_guards == actual_guards,
        "pred_outcome": step.outcome, "actual_outcome": actual_outcome(env),
    }


def guard_types_for_prediction(level):
    """Order of Step.guards for world-model steps: patrols first, then chasers."""
    n_patrol, n_chaser = guard_counts(level)
    return ["patrol"] * n_patrol + ["chaser"] * n_chaser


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
