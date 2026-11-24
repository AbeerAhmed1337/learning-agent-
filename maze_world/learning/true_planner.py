"""true_planner.py - Experiment 3: known-dynamics model-based agent.

At every tick the planner "imagines" the future by simulating copies of the
REAL game (env.clone()). It looks `horizon` ticks ahead, scores each possible
future, and executes the first action of the best one. This is model-predictive
control (MPC) with a perfect model, so it is the reference for Experiment 4,
where the same planner will query a LEARNED model instead of the true game.

How the search works (layer by layer):
    layer 0: the current state
    layer k: every state reachable in k ticks. Different action sequences that
             lead to the SAME state are merged, keeping the best return. This is
             valid because the dynamics depend only on the observation (the
             Markov property we designed into the state), and it keeps the
             search small enough to look far ahead.
Scoring a future:
    return = sum over ticks of  gamma^k * reward_k
    If the future has not ended after `horizon` ticks, add a heuristic estimate
    of the rest: the discounted value of walking the static shortest path to the
    exit (ignores guards: guards are handled by the true simulation inside the
    horizon).
Moves into walls are skipped (identical to WAIT but with a penalty).
"""

import os
import sys
from collections import deque

import numpy as np

# Allow this script to run directly from the learning directory.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from evaluate import EVAL_SEEDS, evaluate, format_table
from game_config import ACTIONS, REWARDS, WAIT
from learning.plots import plot_comparison, plot_series, save_json

TUNE_SEEDS = list(range(0, 20))      # used to choose the horizon (never the test seeds)


class TrueDynamicsPlanner:
    def __init__(self, horizon=8, gamma=0.97):
        self.horizon = horizon
        self.gamma = gamma
        self._dist_cache = {}              # level_index -> {cell: steps to exit}
        self.nodes_last = 0                # simulator steps used by the last decision
        self.nodes_total = 0
        self.decisions = 0

    # ---- static helper: BFS distance to the exit on the empty grid ----
    def _distance_map(self, env):
        cached = self._dist_cache.get(env.level_index)
        if cached is not None:
            return cached
        goal = tuple(env.level["exit"])
        dist = {goal: 0}
        queue = deque([goal])
        while queue:
            cell = queue.popleft()
            for nxt in env._neighbors(cell):
                if nxt not in dist:
                    dist[nxt] = dist[cell] + 1
                    queue.append(nxt)
        self._dist_cache[env.level_index] = dist
        return dist

    def _leaf_value(self, env, dist):
        """Discounted value of walking straight to the exit from here."""
        d = dist.get(env.player)
        if d is None:
            return 0.0
        g = self.gamma
        steps = REWARDS["step"] * (1 - g ** d) / (1 - g)
        return steps + (g ** d) * REWARDS["exit"]

    def _legal_actions(self, sim):
        actions = [WAIT]
        for a in (0, 1, 2, 3):
            dr, dc = ACTIONS[a]
            if not sim._is_wall((sim.player[0] + dr, sim.player[1] + dc)):
                actions.append(a)
        return actions

    # ---- the decision ----
    def __call__(self, env):
        dist = self._distance_map(env)
        g = self.gamma
        nodes = 0

        best_score, best_action = -float("inf"), WAIT

        def consider(score, action):
            nonlocal best_score, best_action
            if score > best_score or (score == best_score and action < best_action):
                best_score, best_action = score, action

        root = env.clone()
        frontier = {root._observation(): (0.0, None, root)}   # obs -> (return, first action, sim)

        for k in range(self.horizon):
            new_frontier = {}
            for _, (ret, first, sim) in frontier.items():
                for a in self._legal_actions(sim):
                    child = sim.clone()
                    _, r, terminated, truncated, _ = child.step(a)
                    nodes += 1
                    total = ret + (g ** k) * r
                    first_action = a if first is None else first
                    if terminated or truncated:
                        consider(total, first_action)           # the future ended
                        continue
                    key = child._observation()
                    old = new_frontier.get(key)
                    if old is None or total > old[0] or (total == old[0] and first_action < old[1]):
                        new_frontier[key] = (total, first_action, child)
            frontier = new_frontier
            if not frontier:
                break

        for _, (ret, first, sim) in frontier.items():           # futures still running at the horizon
            consider(ret + (g ** self.horizon) * self._leaf_value(sim, dist), first)

        self.nodes_last = nodes
        self.nodes_total += nodes
        self.decisions += 1
        return best_action

    @property
    def mean_nodes(self):
        return self.nodes_total / max(1, self.decisions)


def horizon_sweep(horizons=(1, 2, 4, 6, 8, 10), seeds=TUNE_SEEDS, levels=(0, 1, 2)):
    """Success / cost versus lookahead horizon, on the TUNING seeds."""
    rows = {}
    for h in horizons:
        planner = TrueDynamicsPlanner(horizon=h)
        res = evaluate(planner, levels=levels, seeds=seeds)
        rows[h] = {
            "by_level": {l: res["by_level"][l] for l in levels},
            "overall": res["overall"],
            "mean_nodes_per_decision": planner.mean_nodes,
        }
        o = res["overall"]
        print(f"horizon {h:>2}: success {o['success_rate']:.2f}  reward {o['mean_reward']:.2f}  "
              f"{o['mean_decision_ms']:.2f} ms/step  {planner.mean_nodes:.0f} sim steps/decision")
    return rows


if __name__ == "__main__":
    from learning.astar_agent import AStarAgent, RandomAgent

    out = "results"
    sweep = horizon_sweep()

    # choose the smallest horizon within 1 success-point of the best (cheaper = better)
    best_success = max(r["overall"]["success_rate"] for r in sweep.values())
    chosen = min(h for h, r in sweep.items() if r["overall"]["success_rate"] >= best_success - 0.01)
    print(f"\nChosen horizon (on tuning seeds): {chosen}")

    plot_series(
        {f"Level {l + 1}": (list(sweep), [sweep[h]["by_level"][l]["success_rate"] for h in sweep])
         for l in (0, 1, 2)},
        os.path.join(out, "exp3_horizon_vs_success.png"),
        "True-dynamics planner: success vs lookahead horizon (tuning seeds)",
        "horizon (ticks)", "success rate",
    )
    plot_series(
        {"decision time": (list(sweep), [sweep[h]["overall"]["mean_decision_ms"] for h in sweep])},
        os.path.join(out, "exp3_horizon_vs_cost.png"),
        "True-dynamics planner: cost vs lookahead horizon",
        "horizon (ticks)", "ms per decision", yscale="log",
    )

    planner = TrueDynamicsPlanner(horizon=chosen)
    results = {
        "random": evaluate(RandomAgent(0)),
        "A*": evaluate(AStarAgent()),
        f"true planner (H={chosen})": evaluate(planner),
    }
    print()
    print(format_table(results))
    plot_comparison(results, os.path.join(out, "exp3_comparison.png"),
                    "Experiment 3: classical search vs known-dynamics planning (test seeds)")
    save_json({"chosen_horizon": chosen,
               "sweep": {str(h): r for h, r in sweep.items()},
               "test": {k: {"by_level": v["by_level"], "overall": v["overall"]}
                        for k, v in results.items()}},
              os.path.join(out, "exp3_true_planner.json"))