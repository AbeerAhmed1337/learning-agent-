"""poe/objects.py - turn a raw observation into named objects for programmatic experts.

An observation is the tuple the game logs: (player, coins, enemy_states, tick_phase), where an
enemy state is (type, pos, path_index, direction, last_seen, memory_left). This module turns it
into a `Scene` with named objects (player.pos, patrol.direction, chaser.last_seen, ...) and a few
generic helpers (is_wall, neighbors, bfs_path). Experts see ONLY a Scene, never the environment.

What a Scene exposes is the same information the MLP gets in its encoded state: walls, exit,
coins, positions, patrol direction and next waypoint, chaser memory, tick phase. The helpers are
generic grid utilities (4-neighbour moves in the order UP, DOWN, LEFT, RIGHT; plain BFS).

Nothing here depends on a 10x10 map: sizes come from the level's layout strings.
"""

from collections import deque
from dataclasses import dataclass

from game_config import LEVELS, TICK_PERIOD

UP, DOWN, LEFT, RIGHT, WAIT = 0, 1, 2, 3, 4
ACTION_NAMES = {UP: "UP", DOWN: "DOWN", LEFT: "LEFT", RIGHT: "RIGHT", WAIT: "WAIT"}
ACTION_DELTAS = {UP: (-1, 0), DOWN: (1, 0), LEFT: (0, -1), RIGHT: (0, 1), WAIT: (0, 0)}
_MOVE_ORDER = (UP, DOWN, LEFT, RIGHT)

KINDS = ("player", "patrol", "chaser")


class LevelMap:
    """Static knowledge of one level: walls, exit, size, walkable cells, BFS helpers."""

    def __init__(self, level):
        layout = level["layout"]
        widths = {len(row) for row in layout}
        if len(widths) != 1:
            raise ValueError(f"layout rows have different lengths: {sorted(widths)}")
        self.name = level.get("name", "?")
        self.layout = tuple(layout)
        self.rows, self.cols = len(layout), len(layout[0])
        self.exit = tuple(level["exit"])
        self.walls = frozenset((r, c) for r, row in enumerate(layout)
                               for c, ch in enumerate(row) if ch == "#")
        self.cells = [(r, c) for r in range(self.rows) for c in range(self.cols)
                      if (r, c) not in self.walls]
        self.index = {cell: i for i, cell in enumerate(self.cells)}
        self.enemy_defs = level["enemies"]
        self._paths = {}

    def is_wall(self, cell):
        r, c = cell
        return r < 0 or r >= self.rows or c < 0 or c >= self.cols or (r, c) in self.walls

    def neighbors(self, cell):
        """Walkable 4-neighbours, in the order UP, DOWN, LEFT, RIGHT."""
        r, c = cell
        out = []
        for action in _MOVE_ORDER:
            dr, dc = ACTION_DELTAS[action]
            nxt = (r + dr, c + dc)
            if not self.is_wall(nxt):
                out.append(nxt)
        return out

    def step_cell(self, cell, action):
        """The cell a move action leads to from `cell` (the same cell if a wall blocks it)."""
        dr, dc = ACTION_DELTAS[action]
        nxt = (cell[0] + dr, cell[1] + dc)
        return cell if self.is_wall(nxt) else nxt

    def bfs_path(self, start, goal):
        """Shortest walkable path including start and goal, or [] if unreachable."""
        start, goal = tuple(start), tuple(goal)
        key = (start, goal)
        cached = self._paths.get(key)
        if cached is not None:
            return list(cached)
        if start == goal:
            path = [start]
        else:
            queue = deque([start])
            parents = {start: None}
            path = []
            while queue and not path:
                current = queue.popleft()
                for nxt in self.neighbors(current):
                    if nxt in parents:
                        continue
                    parents[nxt] = current
                    if nxt == goal:
                        node, path = goal, [goal]
                        while parents[node] is not None:
                            node = parents[node]
                            path.append(node)
                        path.reverse()
                        break
                    queue.append(nxt)
        self._paths[key] = tuple(path)
        return list(path)

    def distance(self, a, b):
        path = self.bfs_path(a, b)
        return len(path) - 1 if path else None


_MAPS = {}


def level_map(level):
    """LevelMap for a level index (into game_config.LEVELS) or a level dict (cached)."""
    level_dict = LEVELS[level] if isinstance(level, int) else level
    key = id(level_dict)
    cached = _MAPS.get(key)
    if cached is None or cached[0] is not level_dict:
        cached = (level_dict, LevelMap(level_dict))
        _MAPS[key] = cached
    return cached[1]


@dataclass(frozen=True)
class PlayerObj:
    pos: tuple


@dataclass(frozen=True)
class PatrolObj:
    index: int            # j-th patrol of the level
    pos: tuple
    direction: int        # +1 / -1: walking direction along its route
    route: tuple          # waypoints of the route (static level knowledge)
    route_index: int      # index of the last waypoint it reached
    target: tuple         # the waypoint it is walking to


@dataclass(frozen=True)
class ChaserObj:
    index: int            # j-th chaser of the level
    pos: tuple
    last_seen: object     # cell where it last saw the player, or None
    memory_left: int      # ticks of memory left (0 if it has no target)


class Scene:
    """Everything an expert may look at for one transition (no environment access)."""

    def __init__(self, level, player, patrols, chasers, coins, tick):
        self.level = level
        self.player = player
        self.patrols = patrols
        self.chasers = chasers
        self.coins = coins
        self.tick = tick                 # tick phase of the CURRENT state, 0 .. tick_period-1
        self.tick_period = TICK_PERIOD

    # --- static level knowledge -------------------------------------
    @property
    def exit(self):
        return self.level.exit

    @property
    def rows(self):
        return self.level.rows

    @property
    def cols(self):
        return self.level.cols

    def is_wall(self, cell):
        return self.level.is_wall(cell)

    def neighbors(self, cell):
        return self.level.neighbors(cell)

    def step_cell(self, cell, action):
        return self.level.step_cell(cell, action)

    def bfs_path(self, start, goal):
        return self.level.bfs_path(start, goal)

    def distance(self, a, b):
        return self.level.distance(a, b)

    def manhattan(self, a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def instances(self, kind):
        return {"player": [self.player], "patrol": self.patrols, "chaser": self.chasers}[kind]


def make_scene(obs, level):
    """Build a Scene from a logged observation and its level (index, dict or LevelMap)."""
    lm = level if isinstance(level, LevelMap) else level_map(level)
    player, coins, enemy_states, phase = obs
    patrols, chasers = [], []
    for definition, state in zip(lm.enemy_defs, enemy_states):
        etype, pos, path_index, direction, last_seen, memory_left = state
        if etype != definition["type"]:
            raise ValueError(f"enemy type mismatch: {etype} vs {definition['type']}")
        if etype == "patrol":
            route = tuple(tuple(p) for p in definition["path"])
            target = route[(path_index + direction) % len(route)]
            patrols.append(PatrolObj(len(patrols), tuple(pos), int(direction), route,
                                     int(path_index), target))
        else:
            chasers.append(ChaserObj(len(chasers), tuple(pos),
                                     None if last_seen is None else tuple(last_seen),
                                     int(memory_left)))
    return Scene(lm, PlayerObj(tuple(player)), patrols, chasers,
                 frozenset(tuple(c) for c in coins), int(phase))


def next_cells(next_obs, level):
    """True next cells per kind from a logged next observation: {kind: [cell, ...]} in object order."""
    lm = level if isinstance(level, LevelMap) else level_map(level)
    player, _, enemy_states, _ = next_obs
    out = {"player": [tuple(player)], "patrol": [], "chaser": []}
    for definition, state in zip(lm.enemy_defs, enemy_states):
        out[definition["type"]].append(tuple(state[1]))
    return out
