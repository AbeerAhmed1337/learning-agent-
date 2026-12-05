"""poe/big_levels.py - larger hand-made levels for the generalization test.

Importing this module does nothing. Call `register()` to APPEND the levels to
`game_config.LEVELS` (levels 0-2 keep their indices; existing files are not edited).

IMPORTANT: `learning/planner.py` builds its distance tables once, at import time, from whatever
is in LEVELS at that moment. Call `register()` BEFORE importing `learning.planner`.

Levels (all have patrol routes that are rectangles):
  Big15    15x15, 1 patrol, 1 chaser
  Big20    20x20, 1 patrol, 1 chaser
  Big20x2  20x20, 2 patrols, 1 chaser
  Fresh10A 10x10, 1 patrol, 1 chaser   (unseen layout, not one of the three training levels)
  Fresh10B 10x10, 1 patrol, 1 chaser   (unseen layout)
  Fresh20x2x2 20x20, 2 patrols, 2 chasers (unseen layout)
  Challenge20x3x3 20x20, 3 patrols, 3 chasers (Gauntlet-style guard stress test)
New levels are appended at the end of this list, so earlier indices do not change.
"""

from collections import deque

from game_config import LEVELS


def _build(n, name, inner_walls, coins, routes, chaser_spawn,
           player_start=(1, 1), exit_cell=None):
    if exit_cell is None:
        exit_cell = (n - 2, n - 2)
    grid = [["#" if r in (0, n - 1) or c in (0, n - 1) else "." for c in range(n)]
            for r in range(n)]
    for r, c in inner_walls:
        grid[r][c] = "#"
    enemies = [{"type": "patrol", "spawn": route[0], "path": list(route)} for route in routes]
    enemies.append({"type": "chaser", "spawn": chaser_spawn, "path": []})
    return {
        "name": name,
        "layout": ["".join(row) for row in grid],
        "player_start": player_start,
        "exit": exit_cell,
        "coins": list(coins),
        "enemies": enemies,
    }


def validate_level(level):
    """Raise ValueError if the level is malformed or unplayable."""
    layout = level["layout"]
    if len({len(row) for row in layout}) != 1:
        raise ValueError(f"{level['name']}: layout rows have different lengths")
    rows, cols = len(layout), len(layout[0])

    def walkable(cell):
        r, c = cell
        return 0 <= r < rows and 0 <= c < cols and layout[r][c] != "#"

    for label, cell in [("player_start", level["player_start"]), ("exit", level["exit"])]:
        if not walkable(tuple(cell)):
            raise ValueError(f"{level['name']}: {label} {cell} is not walkable")
    for coin in level["coins"]:
        if not walkable(tuple(coin)):
            raise ValueError(f"{level['name']}: coin {coin} is not walkable")
    for enemy in level["enemies"]:
        if not walkable(tuple(enemy["spawn"])):
            raise ValueError(f"{level['name']}: enemy spawn {enemy['spawn']} is not walkable")
        path = enemy["path"]
        for a, b in zip(path, path[1:] + path[:1]):
            if a[0] != b[0] and a[1] != b[1]:
                raise ValueError(f"{level['name']}: route legs must be straight ({a} -> {b})")
            (r0, c0), (r1, c1) = a, b
            for r in range(min(r0, r1), max(r0, r1) + 1):
                for c in range(min(c0, c1), max(c0, c1) + 1):
                    if not walkable((r, c)):
                        raise ValueError(f"{level['name']}: route cell {(r, c)} is a wall")
    start = tuple(level["player_start"])
    seen, queue = {start}, deque([start])
    while queue:
        r, c = queue.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nxt = (r + dr, c + dc)
            if walkable(nxt) and nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    needed = [tuple(level["exit"])] + [tuple(c) for c in level["coins"]]
    missing = [c for c in needed if c not in seen]
    if missing:
        raise ValueError(f"{level['name']}: unreachable from the start: {missing}")


def _rect(top, left, bottom, right):
    return [(top, left), (top, right), (bottom, right), (bottom, left)]


def make_levels():
    big15 = _build(
        15, "Big15",
        inner_walls=[(6, 5), (6, 6), (7, 7), (6, 12), (7, 12), (11, 2), (11, 3), (12, 6), (12, 7)],
        coins=[(1, 7), (8, 12), (12, 2)],
        routes=[_rect(3, 3, 10, 10)],
        chaser_spawn=(11, 11))
    walls20 = [(7, 7), (7, 8), (10, 10), (10, 11), (2, 10), (2, 11), (16, 6), (16, 7),
               (8, 17), (9, 17)]
    coins20 = [(1, 10), (9, 16), (17, 3), (10, 6)]
    big20 = _build(20, "Big20", walls20, coins20, [_rect(4, 4, 14, 14)], (16, 16))
    big20x2 = _build(20, "Big20x2", walls20, coins20,
                     [_rect(4, 4, 14, 14), _rect(6, 6, 12, 12)], (16, 16))
    # Two UNSEEN 10x10 layouts (different walls and routes from the three training levels).
    fresh10a = _build(
        10, "Fresh10A",
        inner_walls=[(2, 2), (2, 3), (2, 4), (4, 4), (8, 3), (8, 4), (5, 8), (6, 8)],
        coins=[(1, 6), (5, 4), (8, 1)],
        routes=[_rect(3, 3, 6, 6)],
        chaser_spawn=(7, 7))
    fresh10b = _build(
        10, "Fresh10B",
        inner_walls=[(3, 4), (3, 7), (4, 7), (5, 7), (7, 2), (7, 3)],
        coins=[(1, 4), (6, 6), (8, 2)],
        routes=[_rect(2, 3, 5, 5)],
        chaser_spawn=(7, 7))
    gauntlet = LEVELS[2]["layout"]
    scaled_gauntlet = [
        "".join(cell * 2 for cell in row)
        for row in gauntlet
        for _ in range(2)
    ]
    fresh_walls = [
        (row, col)
        for row in range(1, 19)
        for col in range(1, 19)
        if scaled_gauntlet[row][col] == "#"
    ]
    fresh_routes = [
        [(6, 4), (6, 16), (10, 16), (10, 4)],
        [(14, 6), (14, 14), (16, 14), (16, 6)],
    ]
    fresh20x2x2 = _build(
        20, "Fresh20x2x2",
        inner_walls=fresh_walls,
        coins=[(2, 12), (6, 8), (8, 16), (10, 10), (14, 4), (17, 17)],
        routes=fresh_routes,
        chaser_spawn=(3, 16),
        player_start=(2, 2),
        exit_cell=(17, 17))
    fresh20x2x2["enemies"].append(
        {"type": "chaser", "spawn": (16, 3), "path": []})
    challenge_routes = fresh_routes + [[(2, 14), (2, 16), (4, 16), (4, 14)]]
    challenge20 = _build(
        20, "Challenge20x3x3",
        inner_walls=fresh_walls,
        coins=list(fresh20x2x2["coins"]),
        routes=challenge_routes,
        chaser_spawn=(3, 12),
        player_start=(2, 2),
        exit_cell=(17, 17))
    challenge20["enemies"].extend([
        {"type": "chaser", "spawn": (16, 3), "path": []},
        {"type": "chaser", "spawn": (12, 8), "path": []},
    ])
    levels = [big15, big20, big20x2, fresh10a, fresh10b, fresh20x2x2, challenge20]
    for level in levels:
        validate_level(level)
    return levels


def register():
    """Append the big levels to LEVELS (once). Returns {name: level index}."""
    indices = {}
    existing = {level["name"]: i for i, level in enumerate(LEVELS)}
    for level in make_levels():
        if level["name"] in existing:
            indices[level["name"]] = existing[level["name"]]
        else:
            LEVELS.append(level)
            indices[level["name"]] = len(LEVELS) - 1
    return indices
