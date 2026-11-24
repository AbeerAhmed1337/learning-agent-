"""Depth-1 planning agent with pluggable simulators.

Each real step: from the current REAL state try all 5 actions, predict the result
with a simulator, score each result, play the best action in the real game.

Simulators (same interface: expand(env) -> list of 5 Step, one per action)
  TrueDynamicsSimulator   env.clone() + step          (Experiment 3)
  WorldModelSimulator     world model + reward_done_v2 (Experiments 4 and 5)

Score of an action (identical for every simulator, same alpha and beta)
  outcome "exit"    -> exactly +10   (REPLACES the predicted reward)
  outcome "caught"  -> exactly -10   (REPLACES the predicted reward)
  otherwise         -> predicted reward, restricted to the non-terminal classes
                       (-0.07, -0.02, +0.98; the head's terminal classes are ignored)
                       - alpha * BFS_distance(player, exit)   known walls, predicted player cell
                       - beta  * (number of guards within Manhattan distance 1 of the player)
The terminal outcome decides the score; the reward head / env reward is not used for it,
so a caught verdict scores -10 even if the reward head predicted an ordinary step.
For true dynamics the outcome is the environment's outcome, and the -5 timeout reward is
removed from the step reward (a world model cannot predict it), so every simulator scores
the same quantities. A predicted player cell that lies on a wall (a world-model error)
gets the distance WALL_DISTANCE, which is worse than any real cell.

World-model outcome rules
    exit   : predicted player cell == exit cell
    caught : detector "rule"       -> predicted player cell is in the predicted guard cells
             detector "v2_or_rule" -> the rule OR the reward_done_v2 termination head says caught
    guards : top-k cells of the predicted patrol channel plus top-k cells of the predicted
             chaser channel, k = number of guards of that type in the level config.
    Caught is checked before exit, as in environment.py.
"""

from collections import deque
from dataclasses import dataclass, field

import numpy as np
import torch

from env_utils import encode_state, flatten_state
from environment import manhattan
from game_config import LEVELS, NUM_ACTIONS, REWARDS
from learning.results_io import weights_path
from learning.reward_model import (
    REWARD_VALUES, TERM_CAUGHT, RewardDoneModel, weights_file)
from learning.world_model import GRID_CELLS, WorldModel

CONTINUE, EXIT, CAUGHT = "continue", "exit", "caught"
TERMINAL_BONUS = 10.0
WALL_DISTANCE = 40.0
DETECTORS = ("rule", "v2_or_rule")
# Reward classes allowed when the outcome is "continue": -0.07, -0.02, +0.98. The head's
# probability on the terminal classes (+9.98, -10.02, -10.07, -9.02) is ignored there, so
# terminal outcomes come ONLY from the caught detector and the exit rule.
NON_TERMINAL_REWARD_IDX = [i for i, v in enumerate(REWARD_VALUES) if abs(v) < 5]
PLAYER_CH, PATROL_CH, CHASER_CH = 1, 2, 5     # dynamic channel indices of the world-model output


# ----------------------------------------------------------------------
# Static level knowledge (walls, exit): allowed, it is known to the agent
# ----------------------------------------------------------------------
def _distance_map(level_index):
    level = LEVELS[level_index]
    layout = level["layout"]
    exit_cell = tuple(level["exit"])
    dist = {exit_cell: 0}
    queue = deque([exit_cell])
    while queue:
        r, c = queue.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nxt = (r + dr, c + dc)
            if (0 <= nxt[0] < len(layout) and 0 <= nxt[1] < len(layout[0])
                    and layout[nxt[0]][nxt[1]] != "#" and nxt not in dist):
                dist[nxt] = dist[(r, c)] + 1
                queue.append(nxt)
    return dist


DIST_MAPS = [_distance_map(i) for i in range(len(LEVELS))]


def guard_counts(level_index):
    enemies = LEVELS[level_index]["enemies"]
    return (sum(e["type"] == "patrol" for e in enemies),
            sum(e["type"] == "chaser" for e in enemies))


# ----------------------------------------------------------------------
# Decoding a world-model output row (700 numbers) into positions
# ----------------------------------------------------------------------
def _cell(index):
    return divmod(int(index), 10)


def decode_player(pred_row):
    """Player = argmax cell of the predicted player channel."""
    return _cell(np.argmax(pred_row[PLAYER_CH * GRID_CELLS:(PLAYER_CH + 1) * GRID_CELLS]))


def decode_guards(pred_row, level_index):
    """Returns (patrol_cells, chaser_cells): top-k cells per guard channel, k from the level."""
    k_patrol, k_chaser = guard_counts(level_index)
    out = []
    for ch, k in ((PATROL_CH, k_patrol), (CHASER_CH, k_chaser)):
        if k == 0:
            out.append([])
            continue
        cells = pred_row[ch * GRID_CELLS:(ch + 1) * GRID_CELLS]
        top = np.argpartition(-cells, k - 1)[:k]
        out.append([_cell(i) for i in top])
    return out[0], out[1]


# ----------------------------------------------------------------------
# Simulators
# ----------------------------------------------------------------------
@dataclass
class Step:
    reward: float
    outcome: str                  # CONTINUE | EXIT | CAUGHT
    player: tuple
    guards: list                  # cells of all guards after the step
    state: object = None          # successor state for deeper search (None if not available)
    extra: dict = field(default_factory=dict)


class TrueDynamicsSimulator:
    """Ground truth: clone the real environment and step it."""
    name = "true_dynamics"

    def expand(self, env):
        steps = []
        for action in range(NUM_ACTIONS):
            sim = env.clone()
            _, reward, _, _, info = sim.step(action)
            outcome = {"success": EXIT, "caught": CAUGHT}.get(info["outcome"], CONTINUE)
            if info["outcome"] == "timeout":
                reward -= REWARDS["timeout"]      # not predictable by a world model
            steps.append(Step(reward, outcome, sim.player,
                              [e["pos"] for e in sim.enemies], state=sim))
        return steps


class WorldModelSimulator:
    """World model for the next state, reward_done_v2 for the reward value."""

    def __init__(self, world_variant, reward_variant="reward_done_v2", detector="rule",
                 world_hidden=256, reward_hidden=128):
        if detector not in DETECTORS:
            raise ValueError(f"detector must be one of {DETECTORS}")
        self.detector = detector
        self.name = f"{world_variant}+{detector}"
        self.world = WorldModel(hidden_size=world_hidden)
        self.world.load_state_dict(torch.load(weights_path(world_variant)))
        self.world.eval()
        self.reward_model = RewardDoneModel(hidden_size=reward_hidden)
        self.reward_model.load_state_dict(torch.load(weights_file(reward_variant)))
        self.reward_model.eval()

    def expand(self, env):
        state_vec = flatten_state(*encode_state(env))
        return self.expand_vector(state_vec, env.level_index)

    def expand_vector(self, state_vec, level_index):
        """state_vec: the 915-number encoded state. Returns 5 Steps (one per action)."""
        x = np.concatenate([np.tile(state_vec, (NUM_ACTIONS, 1)),
                            np.eye(NUM_ACTIONS, dtype=np.float32)], axis=1)
        x = torch.tensor(x, dtype=torch.float32)
        with torch.no_grad():
            pred = self.world(x).numpy()
            term_logits, reward_logits = self.reward_model(x)
        term_pred = term_logits.argmax(dim=1).numpy()
        reward_idx = reward_logits.argmax(dim=1).numpy()
        restricted = reward_logits[:, NON_TERMINAL_REWARD_IDX].argmax(dim=1).numpy()
        exit_cell = tuple(LEVELS[level_index]["exit"])

        steps = []
        for a in range(NUM_ACTIONS):
            player = decode_player(pred[a])
            patrols, chasers = decode_guards(pred[a], level_index)
            guards = patrols + chasers
            caught = player in guards
            if self.detector == "v2_or_rule":
                caught = caught or term_pred[a] == TERM_CAUGHT
            if caught:
                outcome = CAUGHT
            elif player == exit_cell:
                outcome = EXIT
            else:
                outcome = CONTINUE
            if outcome == CONTINUE:
                reward = float(REWARD_VALUES[NON_TERMINAL_REWARD_IDX[restricted[a]]])
            else:
                reward = float(REWARD_VALUES[reward_idx[a]])    # informational; the score ignores it
            steps.append(Step(reward, outcome, player, guards, extra={"pred": pred[a]}))
        return steps


# ----------------------------------------------------------------------
# Scoring and the planner
# ----------------------------------------------------------------------
def score_step(step, level_index, alpha, beta):
    if step.outcome == EXIT:
        return TERMINAL_BONUS
    if step.outcome == CAUGHT:
        return -TERMINAL_BONUS
    distance = DIST_MAPS[level_index].get(step.player, WALL_DISTANCE)
    near = sum(manhattan(step.player, g) <= 1 for g in step.guards)
    return step.reward - alpha * distance - beta * near


class DepthOnePlanner:
    """Callable agent: agent(env) -> action. Plugs into evaluate.py."""

    def __init__(self, simulator, alpha, beta, seed=0):
        self.simulator = simulator
        self.alpha, self.beta = alpha, beta
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.decisions = 0
        self.tie_decisions = 0       # decisions where more than one action had the best score

    def _reseed_for_episode(self, env):
        # Same (seed, episode seed, level) -> same tie-breaking stream for every simulator.
        self.rng = np.random.default_rng([self.seed, int(env.initial_seed), env.level_index])

    def scores(self, env):
        steps = self.simulator.expand(env)
        return [score_step(s, env.level_index, self.alpha, self.beta) for s in steps], steps

    def decide(self, env):
        """Returns (action, scores, steps): the chosen action plus the 5 action scores and
        the 5 simulated Steps behind them. __call__ uses exactly this, so a viewer that
        calls decide() sees the same choice the evaluation would make."""
        if env.steps == 0:
            self._reseed_for_episode(env)
        scores, steps = self.scores(env)
        best = max(scores)
        candidates = [a for a, s in enumerate(scores) if s >= best - 1e-6]
        self.decisions += 1
        self.tie_decisions += len(candidates) > 1
        return int(self.rng.choice(candidates)), scores, steps

    def __call__(self, env):
        return self.decide(env)[0]


# ----------------------------------------------------------------------
# Logging wrapper (works for ANY agent, including A* and random)
# ----------------------------------------------------------------------
class LoggedAgent:
    """Wraps an agent and records, per episode (keyed by (level, seed)):
    the enemy type(s) standing on the player at the end, WAIT count, back-and-forth
    moves (cell == the cell two decisions ago), number of distinct cells visited,
    the most visits to one cell, and for planners the share of decisions with tied
    best actions. Needs the episode_end hook in evaluate.py."""

    def __init__(self, agent, name):
        self.agent, self.name = agent, name
        self.log = {}
        self._positions = []
        self._waits = 0
        self._tie0 = self._dec0 = 0

    def reset(self):
        if hasattr(self.agent, "reset"):
            self.agent.reset()
        self._positions, self._waits = [], 0
        self._tie0 = getattr(self.agent, "tie_decisions", 0)
        self._dec0 = getattr(self.agent, "decisions", 0)

    def __call__(self, env):
        self._positions.append(env.player)
        action = self.agent(env)
        self._waits += action == 4
        return action

    def episode_end(self, env, info):
        pos = self._positions
        back_and_forth = sum(pos[i] == pos[i - 2] and pos[i] != pos[i - 1]
                             for i in range(2, len(pos)))
        visits = {}
        for p in pos:
            visits[p] = visits.get(p, 0) + 1
        killers = sorted({e["type"] for e in env.enemies if e["pos"] == env.player})
        decisions = getattr(self.agent, "decisions", 0) - self._dec0
        ties = getattr(self.agent, "tie_decisions", 0) - self._tie0
        self.log[(env.level_index, env.initial_seed)] = {
            "killed_by": "+".join(killers) if info["outcome"] == "caught" and killers else None,
            "waits": int(self._waits),
            "back_and_forth": int(back_and_forth),
            "distinct_cells": len(visits),
            "max_visits_one_cell": max(visits.values()),
            "tie_fraction": (ties / decisions) if decisions else None,
        }
