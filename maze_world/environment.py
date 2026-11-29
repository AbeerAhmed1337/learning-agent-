"""Fixed-timestep Maze World environment.

One call to step() advances exactly ONE simulation tick (TICK_MS = 100 ms of
game time). The world keeps moving when the player chooses WAIT:
patrol guards and chasers move on their own schedules.

The API intentionally resembles Gymnasium:
    observation, info = env.reset(seed=...)
    observation, reward, terminated, truncated, info = env.step(action)

No Gymnasium dependency is required. The formal definition of state, action,
reward, termination and reproducibility lives in the docstring of
game_config.py.
"""

from collections import deque
import random

from game_config import (
    ACTIONS,
    CHASER_DETECTION_RANGE,
    CHASER_MEMORY_TICKS,
    CHASER_MOVE_EVERY,
    DEFAULT_MAX_STEPS,
    LEVELS,
    MIN_PATROL_SPAWN_DISTANCE,
    MOVE_DELTAS,
    PATROL_MOVE_EVERY,
    RANDOM_SEED,
    REWARDS,
    TICK_MS,
    TICK_PERIOD,
    WAIT,
)


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


class MazeEnv:
    """Maze dynamics. In v1 (patrol_random_p == 0) they are deterministic and randomness
    is used only inside reset(). In v2 (patrol_random_p > 0) patrols also take random
    steps, drawn from a separate generator (self.step_rng) that reset() never touches."""

    def __init__(
        self, level_index=0, max_steps=DEFAULT_MAX_STEPS, seed=RANDOM_SEED,
        patrol_random_p=0.0, coin_reward=None,
    ):
        # Defaults are the v1 game. coin_reward=None keeps REWARDS["coin"] (1.0).
        self.patrol_random_p = float(patrol_random_p)
        if not 0.0 <= self.patrol_random_p <= 1.0:
            raise ValueError("patrol_random_p must be between 0 and 1")
        self.coin_reward = REWARDS["coin"] if coin_reward is None else float(coin_reward)
        self._reset_count = 0
        self._clone_count = 0
        self._clone_path = ""
        self.step_rng = None
        if not 0 <= level_index < len(LEVELS):
            raise ValueError(f"level_index must be between 0 and {len(LEVELS)-1}")
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")

        self.level_index = level_index
        self.level = LEVELS[level_index]
        self.max_steps = max_steps

        # An explicit None requests a non-reproducible seed; otherwise the
        # configured default makes new environments reproducible.
        if seed is None:
            seed = random.SystemRandom().randrange(2**31)
        self.rng = random.Random(seed)
        self.initial_seed = seed
        self.reset(seed=seed)

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def reset(self, seed=None):
        """Reset the episode.

        Passing a seed reseeds the RNG, so the same seed always reproduces the
        same patrol start waypoints and directions. Passing seed=None keeps the
        current RNG stream (Gymnasium behaviour), so consecutive resets differ.
        """
        if seed is not None:
            self.rng = random.Random(seed)
            self.initial_seed = seed
            self._reset_count = 0
        else:
            self._reset_count += 1

        if self.patrol_random_p > 0:
            # v2: separate stream, seeded from the reset seed. self.rng (used below to pick
            # patrol starts) is not touched, so starting states equal v1 for the same seed.
            # A string seed is hashed with SHA-512, so it is stable across processes.
            self.step_rng = random.Random(f"patrol:{self.initial_seed}:{self._reset_count}")
            self._clone_count = 0
            self._clone_path = ""
        else:
            self.step_rng = None                    # v1: no extra random draws at all

        self.player = tuple(self.level["player_start"])
        self.coins_remaining = set(tuple(c) for c in self.level["coins"])
        self.steps = 0                      # ticks elapsed
        self.total_reward = 0.0
        self.terminated = False
        self.truncated = False
        self.outcome = "playing"
        self.events = []

        # Tiles already taken by enemies that do not patrol (chasers).
        occupied = {
            tuple(d["spawn"]) for d in self.level["enemies"] if not d.get("path")
        }

        self.enemies = []
        for definition in self.level["enemies"]:
            spawn = tuple(definition["spawn"])
            path = [tuple(p) for p in definition.get("path", [])]
            pos = spawn
            start_index = 0
            direction = 1

            if path:
                # Seed picks the starting waypoint and walking direction, but
                # never a waypoint that is on top of the player or another enemy.
                candidates = [
                    i for i, waypoint in enumerate(path)
                    if waypoint not in occupied
                    and manhattan(waypoint, self.player) >= MIN_PATROL_SPAWN_DISTANCE
                ]
                if not candidates:
                    candidates = [path.index(spawn) if spawn in path else 0]
                start_index = self.rng.choice(candidates)
                direction = self.rng.choice((-1, 1))
                pos = path[start_index]

            occupied.add(pos)
            self.enemies.append({
                "type": definition["type"],
                "pos": pos,
                "path": path,
                "path_index": start_index,
                "direction": direction,
                "last_seen": None,
                "memory_left": 0,
            })

        return self._observation(), self._info()

    # ------------------------------------------------------------------
    # Grid helpers
    # ------------------------------------------------------------------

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
        for dr, dc in MOVE_DELTAS:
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

    # ------------------------------------------------------------------
    # Enemy behaviour
    # ------------------------------------------------------------------

    def _move_patrol(self, enemy):
        """Advance one cell along a fixed route (BFS between waypoints)."""
        path = enemy["path"]
        if len(path) < 2:
            return

        # v2: with probability p the patrol steps to a uniformly random walkable
        # 4-neighbour instead of following its route. Its target waypoint is unchanged, so
        # on later moves it walks back towards it; if the random step lands on the target
        # the path index advances below, as usual.
        if self.step_rng is not None and self.step_rng.random() < self.patrol_random_p:
            options = list(self._neighbors(enemy["pos"]))
            if options:
                enemy["pos"] = self.step_rng.choice(options)
                target_index = (enemy["path_index"] + enemy["direction"]) % len(path)
                if enemy["pos"] == path[target_index]:
                    enemy["path_index"] = target_index
                return

        current_index = enemy["path_index"]
        target_index = (current_index + enemy["direction"]) % len(path)
        target = path[target_index]
        route = self._shortest_path(enemy["pos"], target)

        if len(route) > 1:
            enemy["pos"] = route[1]

        if enemy["pos"] == target:
            enemy["path_index"] = target_index

    def _update_chaser_perception(self, enemy):
        """Detect / remember / forget the player. Runs every tick."""
        if manhattan(enemy["pos"], self.player) <= CHASER_DETECTION_RANGE:
            if enemy["last_seen"] is None:
                self.events.append("chaser_detected")
            enemy["last_seen"] = self.player
            enemy["memory_left"] = CHASER_MEMORY_TICKS
        elif enemy["memory_left"] > 0:
            enemy["memory_left"] -= 1
            if enemy["memory_left"] == 0:
                enemy["last_seen"] = None
        else:
            enemy["last_seen"] = None

    def _move_chaser(self, enemy):
        """Step one cell toward the last known player position (BFS)."""
        target = enemy["last_seen"]
        if target is None:
            return

        path = self._shortest_path(enemy["pos"], target)
        if len(path) > 1:
            enemy["pos"] = path[1]

    def _advance_enemies(self):
        """Move enemies according to the fixed simulation clock."""
        for enemy in self.enemies:
            if enemy["type"] == "patrol":
                if self.steps % PATROL_MOVE_EVERY == 0:
                    self._move_patrol(enemy)
            elif enemy["type"] == "chaser":
                self._update_chaser_perception(enemy)
                if self.steps % CHASER_MOVE_EVERY == 0:
                    self._move_chaser(enemy)

    def _player_caught(self):
        return any(e["pos"] == self.player for e in self.enemies)

    # ------------------------------------------------------------------
    # Observation / info
    # ------------------------------------------------------------------

    def _observation(self):
        """Hashable state for tabular agents and logging (see game_config.py)."""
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
            self.steps % TICK_PERIOD,
        )

    def _info(self):
        return {
            "level": self.level_index,
            "level_name": self.level["name"],
            "steps": self.steps,
            "time_ms": self.steps * TICK_MS,
            "coins_collected": len(self.level["coins"]) - len(self.coins_remaining),
            "coins_remaining": len(self.coins_remaining),
            "outcome": self.outcome,
            "seed": self.initial_seed,
            "events": list(self.events),
        }

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------

    def step(self, action):
        """Advance the world by one tick.

        Order inside a tick:
          1. player acts (move or WAIT)
          2. coin pickup
          3. collision check (player walked into an enemy)
          4. exit check
          5. enemies move on their schedule
          6. collision check (an enemy walked into the player)
          7. timeout check
        """
        if self.terminated or self.truncated:
            raise RuntimeError("Episode is finished. Call reset() before step().")
        if action not in ACTIONS:
            raise ValueError("action must be 0 (up), 1 (down), 2 (left), 3 (right) or 4 (wait)")

        self.events = []
        reward = REWARDS["step"]
        self.steps += 1

        # 1. Player action
        if action == WAIT:
            self.events.append("wait")
        else:
            dr, dc = ACTIONS[action]
            candidate = (self.player[0] + dr, self.player[1] + dc)
            if self._is_wall(candidate):
                reward += REWARDS["invalid_move"]
                self.events.append("wall_bump")
            else:
                self.player = candidate

        # 2. Coins
        if self.player in self.coins_remaining:
            self.coins_remaining.remove(self.player)
            reward += self.coin_reward
            self.events.append("coin_collected")

        exit_cell = tuple(self.level["exit"])

        if self._player_caught():
            # 3. Player walked onto an enemy tile.
            reward += REWARDS["caught"]
            self.terminated = True
            self.outcome = "caught"
            self.events.append("player_caught")
        elif self.player == exit_cell:
            # 4. Exit is always usable; coins are optional objectives.
            reward += REWARDS["exit"]
            self.terminated = True
            self.outcome = "success"
            self.events.append("exit_reached")
        else:
            # 5-6. The world advances even if the player chose WAIT.
            self._advance_enemies()
            if self._player_caught():
                reward += REWARDS["caught"]
                self.terminated = True
                self.outcome = "caught"
                self.events.append("player_caught")

        # 7. Timeout
        if not self.terminated and self.steps >= self.max_steps:
            reward += REWARDS["timeout"]
            self.truncated = True
            self.outcome = "timeout"
            self.events.append("timeout")

        self.total_reward += reward
        return (
            self._observation(),
            reward,
            self.terminated,
            self.truncated,
            self._info(),
        )


    # ------------------------------------------------------------------
    # Debug rendering
    # ------------------------------------------------------------------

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

    def clone(self):
        """Return an independent copy of the current environment state."""
        new = MazeEnv.__new__(MazeEnv)
        new.level_index = self.level_index
        new.level = self.level
        new.max_steps = self.max_steps
        new.rng = random.Random()
        new.rng.setstate(self.rng.getstate())
        new.initial_seed = self.initial_seed
        new.patrol_random_p = self.patrol_random_p
        new.coin_reward = self.coin_reward
        new._reset_count = self._reset_count
        new._clone_count = 0
        new.step_rng = None
        if self.step_rng is not None:
            # v2: do NOT copy the parent's step_rng (the clone would replay the parent's real
            # future) and do not consume it. Seed the clone's own stream from the reset seed,
            # the current tick and a per-env clone counter (plus the clone ancestry, so a
            # clone of a clone differs from its siblings).
            self._clone_count += 1
            new._clone_path = f"{self._clone_path}/{self._clone_count}"
            new.step_rng = random.Random(
                f"clone:{self.initial_seed}:{self._reset_count}:{self.steps}:{new._clone_path}")
        else:
            new._clone_path = ""
        new.player = self.player
        new.coins_remaining = set(self.coins_remaining)
        new.steps = self.steps
        new.total_reward = self.total_reward
        new.terminated = self.terminated
        new.truncated = self.truncated
        new.outcome = self.outcome
        new.events = list(self.events)
        new.enemies = [
            {**enemy, "path": list(enemy["path"])} for enemy in self.enemies
        ]
        return new