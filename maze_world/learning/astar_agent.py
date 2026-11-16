"""astar_agent.py - Experiment 1: classical search baseline.

AStarAgent plans a shortest path to the exit on the STATIC grid with A*,
re-planning every tick. It has no model of how guards will move: it only
sees where they are RIGHT NOW and treats cells near them as expensive.
That is what makes it a "classical, model-free" baseline, as opposed to
Experiment 3, which plans with the true dynamics (env.clone()).

Reads the env's public fields plus env._neighbors (grid adjacency).
"""

import heapq
import itertools

import numpy as np

from environment import manhattan
from game_config import ACTIONS, NUM_ACTIONS, WAIT

_DELTA_TO_ACTION = {delta: a for a, delta in ACTIONS.items() if a != WAIT}


class AStarAgent:
    """A* to the exit, re-planned every tick.

    danger_radius : cells within this Manhattan distance of a guard are "dangerous"
    danger_cost   : extra cost for stepping onto a dangerous cell
    wait_if_blocked : if the best next step is dangerous but the current cell
                      is safe, WAIT instead of stepping in
    """

    def __init__(self, danger_radius=1, danger_cost=20.0, wait_if_blocked=True):
        self.danger_radius = danger_radius
        self.danger_cost = danger_cost
        self.wait_if_blocked = wait_if_blocked

    def _is_dangerous(self, env, cell):
        return any(
            manhattan(cell, e["pos"]) <= self.danger_radius for e in env.enemies
        )

    def plan(self, env, goal):
        """A* path (list of cells, start..goal) or [] if unreachable."""
        start = env.player
        counter = itertools.count()          # deterministic tie-break
        frontier = [(manhattan(start, goal), next(counter), 0.0, start)]
        best_g = {start: 0.0}
        parent = {start: None}

        while frontier:
            _, _, g, cell = heapq.heappop(frontier)
            if cell == goal:
                path = [cell]
                while parent[path[-1]] is not None:
                    path.append(parent[path[-1]])
                return path[::-1]
            if g > best_g.get(cell, float("inf")):
                continue
            for nxt in env._neighbors(cell):
                step_cost = 1.0
                if self._is_dangerous(env, nxt):
                    step_cost += self.danger_cost
                new_g = g + step_cost
                if new_g < best_g.get(nxt, float("inf")):
                    best_g[nxt] = new_g
                    parent[nxt] = cell
                    # Manhattan distance never overestimates (every step costs >= 1)
                    heapq.heappush(
                        frontier, (new_g + manhattan(nxt, goal), next(counter), new_g, nxt)
                    )
        return []

    def __call__(self, env):
        path = self.plan(env, tuple(env.level["exit"]))
        if len(path) < 2:
            return WAIT
        nxt = path[1]
        if (
            self.wait_if_blocked
            and self._is_dangerous(env, nxt)
            and not self._is_dangerous(env, env.player)
        ):
            return WAIT
        delta = (nxt[0] - env.player[0], nxt[1] - env.player[1])
        return _DELTA_TO_ACTION[delta]


class RandomAgent:
    """Uniformly random actions: the floor every other agent must beat."""

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def __call__(self, env):
        return int(self.rng.integers(NUM_ACTIONS))