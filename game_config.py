import pygame

GRID_SIZE = 10
CELL_SIZE = 64
HUD_HEIGHT = 40
BORDER = 32
BOARD_PX = GRID_SIZE * CELL_SIZE
WINDOW_SIZE = (BOARD_PX + 2 * BORDER, HUD_HEIGHT + BOARD_PX + 2 * BORDER)
FPS = 60
SPRITE_SIZE = 48
ENEMY_SIZE = 40
COIN_SIZE = 24
SPRITE_SCALE = 3
SHADOW_HEIGHT = 16
OVERLAY_FRAMES = 60

REWARD_STEP = -0.02
REWARD_COIN = 1.0
REWARD_DOOR = 10.0
REWARD_CAUGHT = -10.0
REWARD_TIMEOUT = -5.0
DEFAULT_MAX_STEPS = 300

QL_ALPHA = 0.15
QL_GAMMA = 0.95
QL_EPSILON_START = 1.0
QL_EPSILON_MIN = 0.05
QL_EPSILON_DECAY_FRAC = 0.75

COLOR_BG = (20, 24, 20)
COLOR_WALL = (0x74, 0x74, 0x7A)
COLOR_WALL_EDGE = (0x2C, 0x2C, 0x32)
COLOR_FLOOR_A = (0x8E, 0xE0, 0x45)
COLOR_FLOOR_B = (0x76, 0xC9, 0x36)
COLOR_GRASS = (0x4E, 0xA8, 0x2A)
COLOR_SKIN = (250, 214, 180)
COLOR_HAIR = (96, 56, 34)
COLOR_TUNIC = (226, 84, 52)
COLOR_COLLAR = (252, 238, 210)
COLOR_BELT = (240, 190, 70)
COLOR_PACK = (66, 106, 190)
COLOR_BOOT = (78, 50, 36)
COLOR_EYE = (36, 28, 40)
COLOR_BLUSH = (244, 150, 132)
COLOR_LINE = (44, 28, 30)
COLOR_GOLD = (255, 206, 64)
COLOR_TEXT = (236, 236, 244)
COLOR_OUTLINE = (0, 0, 0)
COLOR_SLIME = (86, 168, 76)
COLOR_SLIME_DARK = (56, 128, 46)
COLOR_GOBLIN = (170, 62, 52)
COLOR_GOBLIN_DARK = (110, 36, 30)
COLOR_DOOR_WOOD = (120, 74, 40)
COLOR_DOOR_DARK = (80, 46, 26)
COLOR_DOOR_FRAME = (60, 40, 24)
COLOR_IRON = (60, 60, 66)
COLOR_CAUGHT = (240, 80, 60)

LEVELS = [
    {
        "name": "The Courtyard",
        "walls": {
            (1, 2), (1, 3), (1, 7), (2, 5),
            (3, 1), (3, 3), (3, 5), (3, 7),
            (4, 1), (4, 7),
            (5, 1), (5, 2), (5, 3), (5, 5), (5, 6), (5, 7),
            (7, 1), (7, 3), (7, 4), (7, 7),
            (8, 7),
        },
        "player_start": (0, 0),
        "door_cell": (9, 9),
        "coins": {(0, 4), (0, 8), (8, 9)},
        "enemies": [
            {"type": "patrol", "spawn": (6, 2),
             "path": [(6, 2), (6, 6), (9, 6), (9, 2)]},
        ],
    },
    {
        "name": "The Warrens",
        "walls": {
            (1, 1), (1, 3), (1, 5), (1, 7),
            (2, 3), (2, 7),
            (3, 1), (3, 3), (3, 5), (3, 7),
            (4, 5),
            (5, 2), (5, 3), (5, 5), (5, 6),
            (6, 5),
            (7, 1), (7, 2), (7, 5), (7, 6), (7, 8),
            (8, 8),
        },
        "player_start": (0, 0),
        "door_cell": (9, 9),
        "coins": {(0, 2), (4, 6), (6, 4)},
        "enemies": [
            {"type": "patrol", "spawn": (4, 0),
             "path": [(4, 0), (4, 2), (2, 2), (2, 0)]},
            {"type": "chase", "spawn": (6, 0), "path": None},
        ],
    },
    {
        "name": "The Gauntlet",
        "walls": {
            (0, 2), (0, 4), (0, 6), (0, 8),
            (1, 2), (1, 6),
            (2, 2), (2, 4), (2, 6), (2, 8),
            (3, 4),
            (4, 0), (4, 2), (4, 4), (4, 6), (4, 8),
            (5, 6),
            (6, 0), (6, 2), (6, 4), (6, 6), (6, 8),
            (7, 4),
            (8, 0), (8, 2), (8, 4), (8, 6), (8, 8),
        },
        "player_start": (0, 0),
        "door_cell": (9, 9),
        "coins": {(1, 1), (3, 7), (5, 5), (7, 3), (9, 4), (9, 8)},
        "enemies": [
            {"type": "patrol", "spawn": (3, 0),
             "path": [(3, 0), (3, 1), (1, 1), (1, 0)]},
            {"type": "patrol", "spawn": (7, 7),
             "path": [(7, 7), (5, 7), (5, 9), (7, 9)]},
            {"type": "chase", "spawn": (9, 0), "path": None},
        ],
    },
]

MOVES = {
    pygame.K_UP: (-1, 0),
    pygame.K_DOWN: (1, 0),
    pygame.K_LEFT: (0, -1),
    pygame.K_RIGHT: (0, 1),
}


def shade(color, delta):
    return tuple(max(0, min(255, v + delta)) for v in color)


def cell_origin(row, col):
    return BORDER + col * CELL_SIZE, HUD_HEIGHT + BORDER + row * CELL_SIZE


def can_enter(cell, walls):
    r, c = cell
    return 0 <= r < GRID_SIZE and 0 <= c < GRID_SIZE and cell not in walls


__all__ = [
    "GRID_SIZE", "CELL_SIZE", "HUD_HEIGHT", "BORDER", "BOARD_PX", "WINDOW_SIZE", "FPS",
    "SPRITE_SIZE", "ENEMY_SIZE", "COIN_SIZE", "SPRITE_SCALE", "SHADOW_HEIGHT", "OVERLAY_FRAMES",
    "REWARD_STEP", "REWARD_COIN", "REWARD_DOOR", "REWARD_CAUGHT", "REWARD_TIMEOUT", "DEFAULT_MAX_STEPS",
    "QL_ALPHA", "QL_GAMMA", "QL_EPSILON_START", "QL_EPSILON_MIN", "QL_EPSILON_DECAY_FRAC",
    "COLOR_BG", "COLOR_WALL", "COLOR_WALL_EDGE", "COLOR_FLOOR_A", "COLOR_FLOOR_B", "COLOR_GRASS",
    "COLOR_SKIN", "COLOR_HAIR", "COLOR_TUNIC", "COLOR_COLLAR", "COLOR_BELT", "COLOR_PACK", "COLOR_BOOT",
    "COLOR_EYE", "COLOR_BLUSH", "COLOR_LINE", "COLOR_GOLD", "COLOR_TEXT", "COLOR_OUTLINE",
    "COLOR_SLIME", "COLOR_SLIME_DARK", "COLOR_GOBLIN", "COLOR_GOBLIN_DARK", "COLOR_DOOR_WOOD",
    "COLOR_DOOR_DARK", "COLOR_DOOR_FRAME", "COLOR_IRON", "COLOR_CAUGHT", "LEVELS", "MOVES",
    "shade", "cell_origin", "can_enter",
]
