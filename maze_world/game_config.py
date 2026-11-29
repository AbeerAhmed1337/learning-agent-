"""Configuration and level definitions for Maze World.
=====================================================================
FORMAL ENVIRONMENT DEFINITION
=====================================================================

TIME MODEL
    The simulation runs on a fixed clock: 1 tick = TICK_MS (100 ms).
    One call to env.step(action) advances exactly one tick, whether the
    action is a move or WAIT. The world keeps moving when the player
    stands still:
        * patrol guards move one cell every PATROL_MOVE_EVERY ticks
        * chasers sense every tick and move every CHASER_MOVE_EVERY ticks
    The environment never reads the wall clock, so transitions are
    reproducible. The Pygame front-end only decides *when* to call step().

STATE  (what env.reset() / env.step() return as `observation`)
    A hashable tuple, usable directly as a Q-table key:
        (
            player_pos,                 # (row, col)
            coins_remaining,            # sorted tuple of (row, col)
            enemy_states,               # one tuple per enemy, see below
            tick_phase,                 # steps % TICK_PERIOD
        )
    enemy state = (type, pos, path_index, direction, last_seen, memory_left)
        type        "patrol" | "chaser"
        pos         (row, col)
        path_index  index of the last waypoint a patrol reached (0 for chasers)
        direction   +1 / -1 patrol direction along its route (+1 for chasers)
        last_seen   (row, col) the chaser is heading to, or None
        memory_left ticks the chaser still remembers the player
    tick_phase is the minimum clock information needed to know *when* each
    enemy will next move. The absolute tick count is not part of the state
    (it is in info["steps"]), which keeps the state space finite.

ACTION  (discrete, 5 actions)
    0 = UP, 1 = DOWN, 2 = LEFT, 3 = RIGHT, 4 = WAIT
    Walking into a wall leaves the player in place and is penalised.

REWARD  (per tick, summed; see REWARDS below)
    step          every tick (time pressure, including WAIT)
    invalid_move  walking into a wall
    coin          collecting a coin
    exit          reaching the exit
    caught        touching a patrol guard or chaser
    timeout       running out of ticks

TERMINATION
    terminated=True  -> reached exit ("success") or caught ("caught")
    truncated=True   -> steps >= max_steps ("timeout")

RESET AND REPRODUCIBILITY
    RANDOM_SEED is the default seed for a new environment and the game.
    env.reset(seed=s) reseeds a private random.Random(s). The RNG is used
    ONLY at reset, to pick each patrol's starting waypoint and direction.
    After that the dynamics are fully deterministic, so the same level +
    same seed + same action sequence always gives identical observations,
    rewards and outcomes (checked in test_environment.py).
    This describes v1. In v2 (env_kwargs("v2"), see below) patrols also take
    random steps from a separate generator seeded from the reset seed, so the
    same seed + same actions is still reproducible, but env.clone() futures
    differ from the real future (see MazeEnv.clone).
"""

from math import gcd

GRID_SIZE = 10
CELL_SIZE = 64
HUD_HEIGHT = 92
WINDOW_WIDTH = GRID_SIZE * CELL_SIZE
WINDOW_HEIGHT = GRID_SIZE * CELL_SIZE + HUD_HEIGHT
FPS = 60

# ---------------------------------------------------------------------
# Fixed-timestep simulation
# ---------------------------------------------------------------------
TICK_MS = 100                 # one simulation tick = 100 ms
DEFAULT_MAX_STEPS = 300       # in ticks -> 30 seconds of game time
RANDOM_SEED = 42              # reproducible environment seed

PATROL_MOVE_EVERY = 5         # patrol guard moves once every 5 ticks (500 ms)
CHASER_MOVE_EVERY = 3         # chaser moves once every 3 ticks (300 ms)
CHASER_DETECTION_RANGE = 5    # Manhattan distance at which a chaser notices the player
CHASER_MEMORY_TICKS = 12      # ticks a chaser remembers the last seen position
MIN_PATROL_SPAWN_DISTANCE = 4 # a patrol never starts this close to the player

# Number of ticks after which every enemy's move schedule repeats.
TICK_PERIOD = PATROL_MOVE_EVERY * CHASER_MOVE_EVERY // gcd(
    PATROL_MOVE_EVERY, CHASER_MOVE_EVERY
)

# Human input only (game.py): minimum ticks between two player moves.
# The AI environment is not limited by this; it can act every tick.
HUMAN_MOVE_COOLDOWN_TICKS = 2

# ---------------------------------------------------------------------
# Actions
# ---------------------------------------------------------------------
# Actions: 0=up, 1=down, 2=left, 3=right, 4=wait
UP, DOWN, LEFT, RIGHT, WAIT = 0, 1, 2, 3, 4
NUM_ACTIONS = 5

ACTIONS = {
    UP: (-1, 0),
    DOWN: (1, 0),
    LEFT: (0, -1),
    RIGHT: (0, 1),
    WAIT: (0, 0),
}
ACTION_NAMES = {UP: "UP", DOWN: "DOWN", LEFT: "LEFT", RIGHT: "RIGHT", WAIT: "WAIT"}

# The four directions used for movement and BFS (excludes WAIT).
MOVE_DELTAS = [ACTIONS[a] for a in (UP, DOWN, LEFT, RIGHT)]

# ---------------------------------------------------------------------
# Game versions (explicit parameters; nothing is read from the environment)
# v1 is the original game: MazeEnv(...) with its defaults.
# v2 = larger coin reward and per-move patrol randomness; the observation
# format is identical. Build a v2 environment with
#     MazeEnv(level, seed=..., **env_kwargs("v2"))
# ---------------------------------------------------------------------
V2 = {"coin_reward": 2.0, "patrol_random_p": 0.2}


def env_kwargs(version="v1"):
    """MazeEnv keyword arguments of a game version: {} for v1, a copy of V2 for v2."""
    if version == "v1":
        return {}
    if version == "v2":
        return dict(V2)
    raise ValueError(f"version must be 'v1' or 'v2', got {version!r}")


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
# Each level has a fixed layout. Patrol routes are fixed rectangles; the seed
# picks which waypoint a patrol starts at and which way round it walks.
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