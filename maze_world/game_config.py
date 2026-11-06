"""Configuration and level definitions for Maze World."""

GRID_SIZE = 10
CELL_SIZE = 64
HUD_HEIGHT = 92
WINDOW_WIDTH = GRID_SIZE * CELL_SIZE
WINDOW_HEIGHT = GRID_SIZE * CELL_SIZE + HUD_HEIGHT
FPS = 60
DEFAULT_MAX_STEPS = 300

# Actions: 0=up, 1=down, 2=left, 3=right
ACTIONS = {
    0: (-1, 0),
    1: (1, 0),
    2: (0, -1),
    3: (0, 1),
}
ACTION_NAMES = {0: "UP", 1: "DOWN", 2: "LEFT", 3: "RIGHT"}

REWARDS = {
    "step": -0.02,
    "invalid_move": -0.05,
    "coin": 1.0,
    "exit": 10.0,
    "caught": -10.0,
    "timeout": -5.0,
}

COLORS = {
    "background": (18, 22, 32),
    "floor": (37, 45, 61),
    "wall": (75, 91, 116),
    "grid": (48, 58, 75),
    "player": (75, 190, 255),
    "patrol": (255, 174, 66),
    "chaser": (242, 83, 100),
    "coin": (255, 220, 70),
    "door_locked": (130, 100, 170),
    "door_open": (75, 205, 135),
    "text": (235, 240, 248),
    "muted": (160, 173, 193),
    "panel": (27, 33, 47),
}

# '#' is a wall and '.' is walkable floor.
# Each level has a fixed layout, but enemy initial route direction is seedable.
LEVELS = [
    {
        "name": "The Courtyard",
        "layout": [
            "##########",
            "#........#",
            "#.##.....#",
            "#........#",
            "#.....##.#",
            "#........#",
            "#.##.....#",
            "#........#",
            "#........#",
            "##########",
        ],
        "player_start": (1, 1),
        "exit": (8, 8),
        "coins": [(1, 4), (3, 7), (7, 2)],
        "enemies": [
            {"type": "patrol", "spawn": (5, 4),
             "path": [(5, 4), (5, 7), (7, 7), (7, 4)]},
        ],
    },
    {
        "name": "The Warrens",
        "layout": [
            "##########",
            "#........#",
            "#.##.##..#",
            "#........#",
            "#..##.##.#",
            "#........#",
            "#.##.##..#",
            "#........#",
            "#........#",
            "##########",
        ],
        "player_start": (1, 1),
        "exit": (8, 8),
        "coins": [(1, 7), (3, 4), (7, 1), (8, 6)],
        "enemies": [
            {"type": "patrol", "spawn": (3, 2),
             "path": [(3, 2), (3, 7), (5, 7), (5, 2)]},
            {"type": "chaser", "spawn": (7, 7), "path": []},
        ],
    },
    {
        "name": "The Gauntlet",
        "layout": [
            "##########",
            "#........#",
            "#.##.##..#",
            "#........#",
            "#..##.##.#",
            "#........#",
            "#.##.##..#",
            "#........#",
            "#........#",
            "##########",
        ],
        "player_start": (1, 1),
        "exit": (8, 8),
        "coins": [(1, 6), (3, 2), (3, 7), (5, 5), (7, 2), (8, 6)],
        "enemies": [
            {"type": "patrol", "spawn": (3, 2),
             "path": [(3, 2), (3, 7), (5, 7), (5, 2)]},
            {"type": "patrol", "spawn": (7, 3),
             "path": [(7, 3), (7, 7), (8, 7), (8, 3)]},
            {"type": "chaser", "spawn": (7, 7), "path": []},
        ],
    },
]
