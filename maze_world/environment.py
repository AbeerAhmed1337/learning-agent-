"""Turn-based Maze World environment.

The API intentionally resembles Gymnasium:
    observation, info = env.reset(seed=...)
    observation, reward, terminated, truncated, info = env.step(action)

No Gymnasium dependency is required.
"""

from collections import deque
import random

from game_config import ACTIONS, DEFAULT_MAX_STEPS, LEVELS, REWARDS


class MazeEnv:
    """Deterministic maze dynamics with seedable enemy initialization."""

    def __init__(self, level_index=0, max_steps=DEFAULT_MAX_STEPS, seed=None):
        if not 0 <= level_index < len(LEVELS):
            raise ValueError(f"level_index must be between 0 and {len(LEVELS)-1}")
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")

        self.level_index = level_index
        self.level = LEVELS[level_index]
        self.max_steps = max_steps
        self.rng = random.Random(seed)
        self.initial_seed = seed
        self.reset(seed=seed)

    def reset(self, seed=None):
        """Reset the episode. Passing the same seed reproduces enemy setup."""
        if seed is not None:
            self.rng = random.Random(seed)
            self.initial_seed = seed

        self.player = tuple(self.level["player_start"])
        self.coins_remaining = set(tuple(c) for c in self.level["coins"])
        self.steps = 0
        self.total_reward = 0.0
        self.terminated = False
        self.truncated = False
        self.outcome = "playing"

        self.enemies = []
        for definition in self.level["enemies"]:
            path = [tuple(p) for p in definition.get("path", [])]
            start_index = 0
            direction = 1
            if path:
                # The spawn is the route's first waypoint in the supplied maps.
                start_index = path.index(tuple(definition["spawn"])) \
                    if tuple(definition["spawn"]) in path else 0
                direction = self.rng.choice((-1, 1))

            self.enemies.append({
                "type": definition["type"],
                "pos": tuple(definition["spawn"]),
                "path": path,
                "path_index": start_index,
                "direction": direction,
                "last_seen": None,
                "memory_left": 0,
            })

        return self._observation(), self._info()

    def _is_wall(self, cell):
        row, col = cell
        layout = self.level["layout"]
        return (
            row < 0 or row >= len(layout)
            or col < 0 or col >= len(layout[row])
            or layout[row][col] == "#"
        )

    def _neighbors(self, cell):
        row, col = cell
        for dr, dc in ACTIONS.values():
            nxt = (row + dr, col + dc)
            if not self._is_wall(nxt):
                yield nxt

    def _shortest_path(self, start, goal):
        """Return a BFS path including start and goal, or [] if unreachable."""
        if start == goal:
            return [start]

        queue = deque([start])
        parents = {start: None}

        while queue:
            current = queue.popleft()
            for nxt in self._neighbors(current):
                if nxt in parents:
                    continue
                parents[nxt] = current
                if nxt == goal:
                    path = [goal]
                    node = goal
                    while parents[node] is not None:
                        node = parents[node]
                        path.append(node)
                    return list(reversed(path))
                queue.append(nxt)
        return []

    def _move_patrol(self, enemy):
        path = enemy["path"]
        if len(path) < 2:
            return

        current_index = enemy["path_index"]
        target_index = (current_index + enemy["direction"]) % len(path)
        target = path[target_index]
        route = self._shortest_path(enemy["pos"], target)

        if len(route) > 1:
            enemy["pos"] = route[1]

        if enemy["pos"] == target:
            enemy["path_index"] = target_index

    def _move_chaser(self, enemy):
    # Calculate Manhattan distance
        distance = abs(enemy["pos"][0] - self.player[0]) + \
                abs(enemy["pos"][1] - self.player[1])

        # Detect player
        if distance <= 5:
            enemy["last_seen"] = self.player
            enemy["memory_left"] = 3

        # Remember player temporarily
        elif enemy["memory_left"] > 0:
            enemy["memory_left"] -= 1

        # Forget player
        else:
            enemy["last_seen"] = None

        # Find target
        target = enemy["last_seen"]

        if target is None:
            return

        # Find shortest path using BFS
        path = self._shortest_path(enemy["pos"], target)

        # Move one cell towards target
        if len(path) > 1:
            enemy["pos"] = path[1]

            
    def _move_enemies(self):
        for enemy in self.enemies:
            if enemy["type"] == "patrol":
                self._move_patrol(enemy)
            elif enemy["type"] == "chaser":
                self._move_chaser(enemy)

    def _observation(self):
        """Hashable, complete-enough state for tabular agents and logging."""
        enemy_state = tuple(
            (
                e["type"], e["pos"], e["path_index"], e["direction"],
                e["last_seen"], e["memory_left"]
            )
            for e in self.enemies
        )
        return (
            self.player,
            tuple(sorted(self.coins_remaining)),
            enemy_state,
            self.steps,
        )

    def _info(self):
        return {
            "level": self.level_index,
            "level_name": self.level["name"],
            "steps": self.steps,
            "coins_collected": len(self.level["coins"]) - len(self.coins_remaining),
            "coins_remaining": len(self.coins_remaining),
            "outcome": self.outcome,
            "seed": self.initial_seed,
        }

    def step(self, action):
        if self.terminated or self.truncated:
            raise RuntimeError("Episode is finished. Call reset() before step().")
        if action not in ACTIONS:
            raise ValueError("action must be 0, 1, 2, or 3")

        reward = REWARDS["step"]
        self.steps += 1

        dr, dc = ACTIONS[action]
        candidate = (self.player[0] + dr, self.player[1] + dc)

        if self._is_wall(candidate):
            reward += REWARDS["invalid_move"]
        else:
            self.player = candidate

        if self.player in self.coins_remaining:
            self.coins_remaining.remove(self.player)
            reward += REWARDS["coin"]

        # Exit is always usable; coins are optional objectives.
        if self.player == tuple(self.level["exit"]):
            reward += REWARDS["exit"]
            self.terminated = True
            self.outcome = "success"
        else:
            self._move_enemies()
            if any(e["pos"] == self.player for e in self.enemies):
                reward += REWARDS["caught"]
                self.terminated = True
                self.outcome = "caught"

        if not self.terminated and self.steps >= self.max_steps:
            reward += REWARDS["timeout"]
            self.truncated = True
            self.outcome = "timeout"

        self.total_reward += reward
        return (
            self._observation(),
            reward,
            self.terminated,
            self.truncated,
            self._info(),
        )

    def render_ascii(self):
        """Simple terminal renderer useful for debugging without Pygame."""
        grid = [list(row) for row in self.level["layout"]]
        for coin in self.coins_remaining:
            grid[coin[0]][coin[1]] = "$"
        erow, ecol = self.level["exit"]
        grid[erow][ecol] = "D"
        for enemy in self.enemies:
            r, c = enemy["pos"]
            grid[r][c] = "G" if enemy["type"] == "patrol" else "C"
        r, c = self.player
        grid[r][c] = "P"
        return "\n".join("".join(row) for row in grid)
