"""Depth-1 planning agent with pluggable simulators.

Each real step: from the current REAL state try all 5 actions, predict the result
with a simulator, score each result, play the best action in the real game.

Simulators (same interface: expand(env) -> list of 5 Step, one per action)
  TrueDynamicsSimulator   env.clone() + step          (Experiment 3); n_samples = K clones per action
  WorldModelSimulator     world model + a reward head (Experiments 4 and 5)
                          optional exact chaser-rule override and sampled patrol futures

Score of an action (identical for every simulator, same alpha and beta)
  outcome "exit"    -> exactly +10   (REPLACES the predicted reward)
  outcome "caught"  -> exactly -10   (REPLACES the predicted reward)
  otherwise         -> predicted reward, restricted to the non-terminal classes
                       (-0.07, -0.02, +0.98; the head's terminal classes are ignored)
                       - alpha * BFS_distance(player, exit)   known walls, predicted player cell
                       - beta  * (number of guards within Manhattan distance 1 of the player)
                       - alpha_c * BFS_distance(player, nearest coin that remains after the step)
                         (0 when no coin is left, or when alpha_c = 0, the default)
The coins that remain after the step are the real state's coins minus the one on the predicted
player cell (a Step carries them in Step.coins), so both simulators use the same rule.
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
    guards : top-k cells of the predicted patrol and chaser channels, k = number of guards of
             that type in the level config. With patrol_samples > 1, each future instead gets
             patrol cells from env.clone() using the exact game patrol rule.
    Caught is checked before exit, as in environment.py.
With chaser_expert=True, chaser cells come from the exact game rule. With patrol_samples > 1,
patrol cells also come from that rule. The player and non-terminal reward remain model-based;
with detector="rule", the termination head does not decide caught/exit.
"""

from collections import deque
from dataclasses import dataclass, field

import numpy as np
import torch

from env_utils import encode_state, flatten_state
from environment import manhattan
from game_config import LEVELS, NUM_ACTIONS, PATROL_MOVE_EVERY, REWARDS
from learning.results_io import weights_path
from learning.chaser_expert import predict_chasers
from learning.reward_model import REWARD_VALUES, TERM_CAUGHT, load_reward_model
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


def _all_pairs(level_index):
    """{cell: {cell: BFS distance}} on the static grid (walls known)."""
    layout = LEVELS[level_index]["layout"]
    out = {}
    for r, row in enumerate(layout):
        for c, ch in enumerate(row):
            if ch == "#":
                continue
            dist, queue = {(r, c): 0}, deque([(r, c)])
            while queue:
                cr, cc = queue.popleft()
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nxt = (cr + dr, cc + dc)
                    if (0 <= nxt[0] < len(layout) and 0 <= nxt[1] < len(layout[0])
                            and layout[nxt[0]][nxt[1]] != "#" and nxt not in dist):
                        dist[nxt] = dist[(cr, cc)] + 1
                        queue.append(nxt)
            out[(r, c)] = dist
    return out


ALL_PAIRS = [_all_pairs(i) for i in range(len(LEVELS))]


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
    coins: object = None          # coins that remain after the step (None: unknown)


class TrueDynamicsSimulator:
    """Ground truth: clone the real environment and step it.

    n_samples = K (default 1, the original behaviour): for each action take K independent
    env.clone() futures and score each; the planner uses the MEAN score. In a game with random
    patrol steps every clone draws its own random stream, so a single clone is only ONE sample of
    the possible futures of an action; K > 1 averages over several. In a game without random
    steps all clones are identical and K > 1 only costs time. The first sample is the Step that
    represents the action (its state is the clone a viewer shows); the others are in
    Step.extra["samples"] (all K, including the first)."""
    name = "true_dynamics"

    def __init__(self, n_samples=1):
        if n_samples < 1:
            raise ValueError("n_samples must be at least 1")
        self.n_samples = n_samples

    def expand(self, env):
        steps = []
        for action in range(NUM_ACTIONS):
            samples = []
            for _ in range(self.n_samples):
                sim = env.clone()
                _, reward, _, _, info = sim.step(action)
                outcome = {"success": EXIT, "caught": CAUGHT}.get(info["outcome"], CONTINUE)
                if info["outcome"] == "timeout":
                    reward -= REWARDS["timeout"]      # not predictable by a world model
                samples.append(Step(reward, outcome, sim.player,
                                    [e["pos"] for e in sim.enemies], state=sim,
                                    coins=frozenset(sim.coins_remaining)))
            step = samples[0]
            if self.n_samples > 1:
                step.extra["samples"] = samples
            steps.append(step)
        return steps


def check_reward_classes(reward_values, coin_reward, name="reward head"):
    """Fail loudly if the reward classes cannot express the game's coin transition (coin reward
    plus the step cost). A head with the wrong classes would load without any error and report a
    wrong coin reward."""
    needed = round(coin_reward + REWARDS["step"], 2)
    if not any(abs(round(v, 2) - needed) < 1e-6 for v in reward_values):
        raise ValueError(
            f"{name}: reward classes {tuple(reward_values)} do not contain the coin transition "
            f"reward {needed} (coin reward {coin_reward} + step cost {REWARDS['step']}); the head "
            "was trained on a game with another coin reward, or its classes were loaded wrongly")


class WorldModelSimulator:
    """World model for the next state, a reward head for the reward value.

    The head is loaded with load_reward_model(variant), i.e. with the reward classes recorded
    for that head (derived from its training data), not with the default classes. The classes are
    checked against the game's coin transition reward: at construction if coin_reward is given,
    otherwise on the first expand() from env.coin_reward. If patrol_samples > 1, each action is
    evaluated across that many patrol futures; the planner averages their scores."""

    def __init__(self, world_variant, reward_variant="reward_done_v2", detector="rule",
                 world_hidden=256, reward_hidden=128, coin_reward=None,
                 chaser_expert=False, patrol_samples=1):
        if detector not in DETECTORS:
            raise ValueError(f"detector must be one of {DETECTORS}")
        if patrol_samples < 1:
            raise ValueError("patrol_samples must be at least 1")
        self.detector = detector
        self.chaser_expert = chaser_expert
        self.patrol_samples = patrol_samples
        self.name = (f"{world_variant}+{detector}"
                     + ("+chaser_expert" if chaser_expert else "")
                     + ("+sampled_patrol" if patrol_samples > 1 else ""))
        self.world = WorldModel(hidden_size=world_hidden)
        self.world.load_state_dict(torch.load(weights_path(world_variant)))
        self.world.eval()
        self.reward_model = load_reward_model(reward_variant, reward_hidden)
        self.reward_values = self.reward_model.reward_values
        self.non_terminal_idx = [i for i, v in enumerate(self.reward_values) if abs(v) < 5]
        self._classes_checked = coin_reward is not None
        if coin_reward is not None:
            check_reward_classes(self.reward_values, coin_reward, reward_variant)
        self.reward_variant = reward_variant

    def expand(self, env):
        if not self._classes_checked:
            check_reward_classes(self.reward_values, env.coin_reward, self.reward_variant)
            self._classes_checked = True
        state_vec = flatten_state(*encode_state(env))
        chaser_predictions = ([predict_chasers(env, action) for action in range(NUM_ACTIONS)]
                              if self.chaser_expert else None)
        steps = self.expand_vector(state_vec, env.level_index, coins=env.coins_remaining,
                                   chaser_predictions=chaser_predictions)
        if self.patrol_samples == 1:
            return steps

        patrol_count, _ = guard_counts(env.level_index)
        for action, step in enumerate(steps):
            samples = []
            for patrols in self._sample_patrol_positions(env, action):
                guards = patrols + step.guards[patrol_count:]
                caught = step.player in guards
                if self.detector == "v2_or_rule":
                    caught = caught or step.extra["termination_caught"]
                if caught:
                    outcome = CAUGHT
                elif step.player == tuple(LEVELS[env.level_index]["exit"]):
                    outcome = EXIT
                else:
                    outcome = CONTINUE
                reward = (step.extra["non_terminal_reward"] if outcome == CONTINUE
                          else step.reward)
                samples.append(Step(
                    reward, outcome, step.player, guards, state=step.state,
                    extra=dict(step.extra), coins=step.coins))
            steps[action] = samples[0]
            steps[action].extra["samples"] = samples
        return steps

    def _sample_patrol_positions(self, env, action):
        """Sample patrol outcomes only; keep player, chaser, and reward predictions model-based."""
        patrols_now = [enemy["pos"] for enemy in env.enemies if enemy["type"] == "patrol"]
        if (env.steps + 1) % PATROL_MOVE_EVERY:
            return [patrols_now] * self.patrol_samples

        # Use the known patrol dynamics for these futures; discard each clone's other predictions.
        sample_count = self.patrol_samples if env.patrol_random_p > 0 else 1
        patrol_samples = []
        for _ in range(sample_count):
            sim = env.clone()
            sim.step(action)
            patrol_samples.append(
                [enemy["pos"] for enemy in sim.enemies if enemy["type"] == "patrol"])
        if sample_count == 1:
            patrol_samples *= self.patrol_samples
        return patrol_samples

    def expand_vector(self, state_vec, level_index, coins=None, chaser_predictions=None):
        """state_vec: the 915-number encoded state. Returns 5 Steps (one per action).
        coins: the real state's remaining coins (used for Step.coins; None = unknown).
        chaser_predictions: optional exact chaser states, one sequence per action."""
        x = np.concatenate([np.tile(state_vec, (NUM_ACTIONS, 1)),
                            np.eye(NUM_ACTIONS, dtype=np.float32)], axis=1)
        x = torch.tensor(x, dtype=torch.float32)
        with torch.no_grad():
            pred = self.world(x).numpy()
            term_logits, reward_logits = self.reward_model(x)
        term_pred = term_logits.argmax(dim=1).numpy()
        reward_idx = reward_logits.argmax(dim=1).numpy()
        restricted = reward_logits[:, self.non_terminal_idx].argmax(dim=1).numpy()
        exit_cell = tuple(LEVELS[level_index]["exit"])

        steps = []
        for a in range(NUM_ACTIONS):
            player = decode_player(pred[a])
            patrols, chasers = decode_guards(pred[a], level_index)
            if chaser_predictions is not None:
                chasers = [state.pos for state in chaser_predictions[a]]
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
                reward = float(self.reward_values[self.non_terminal_idx[restricted[a]]])
            else:
                reward = float(self.reward_values[reward_idx[a]])   # informational; not scored
            remaining = None if coins is None else frozenset(c for c in coins if c != player)
            steps.append(Step(
                reward, outcome, player, guards,
                extra={"pred": pred[a],
                       "non_terminal_reward": float(
                           self.reward_values[self.non_terminal_idx[restricted[a]]]),
                       "termination_caught": bool(term_pred[a] == TERM_CAUGHT)},
                coins=remaining))
        return steps


# ----------------------------------------------------------------------
# Scoring and the planner
# ----------------------------------------------------------------------
def coin_distance(step, level_index):
    """BFS distance from the step's player cell to the nearest remaining coin; 0 if no coin is
    left or the coins are unknown."""
    if not step.coins:
        return 0.0
    from_player = ALL_PAIRS[level_index].get(step.player)
    if from_player is None:                      # predicted player cell on a wall
        return WALL_DISTANCE
    return float(min(from_player.get(c, WALL_DISTANCE) for c in step.coins))


def score_step(step, level_index, alpha, beta, alpha_c=0.0):
    if step.outcome == EXIT:
        return TERMINAL_BONUS
    if step.outcome == CAUGHT:
        return -TERMINAL_BONUS
    distance = DIST_MAPS[level_index].get(step.player, WALL_DISTANCE)
    near = sum(manhattan(step.player, g) <= 1 for g in step.guards)
    score = step.reward - alpha * distance - beta * near
    if alpha_c:
        score -= alpha_c * coin_distance(step, level_index)
    return score


class DepthOnePlanner:
    """Callable agent: agent(env) -> action. Plugs into evaluate.py."""

    def __init__(self, simulator, alpha, beta, seed=0, alpha_c=0.0):
        self.simulator = simulator
        self.alpha, self.beta, self.alpha_c = alpha, beta, alpha_c
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.decisions = 0
        self.tie_decisions = 0       # decisions where more than one action had the best score

    def _reseed_for_episode(self, env):
        # Same (seed, episode seed, level) -> same tie-breaking stream for every simulator.
        self.rng = np.random.default_rng([self.seed, int(env.initial_seed), env.level_index])

    def scores(self, env):
        steps = self.simulator.expand(env)
        scores = []
        for s in steps:
            samples = s.extra.get("samples") or [s]      # K futures of one action: mean score
            scores.append(float(np.mean([
                score_step(x, env.level_index, self.alpha, self.beta, self.alpha_c)
                for x in samples])))
        return scores, steps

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
