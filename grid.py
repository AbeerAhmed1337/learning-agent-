import argparse
import json
import math
import pickle
import random
from collections import defaultdict, deque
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

# --- Rewards ---
REWARD_STEP = -0.02
REWARD_COIN = 1.0
REWARD_DOOR = 10.0
REWARD_CAUGHT = -10.0
REWARD_TIMEOUT = -5.0
DEFAULT_MAX_STEPS = 300

# --- Q-learning defaults ---
QL_ALPHA = 0.15
QL_GAMMA = 0.95
QL_EPSILON_START = 1.0
QL_EPSILON_MIN = 0.05
QL_EPSILON_DECAY_FRAC = 0.75  # reach min epsilon at 75% of training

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


def bfs_path(start, goal, walls):
    if start == goal:
        return [start]
    queue = deque([start])
    prev = {start: None}
    while queue:
        cur = queue.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nxt = (cur[0] + dr, cur[1] + dc)
            if nxt in prev or not can_enter(nxt, walls):
                continue
            prev[nxt] = cur
            if nxt == goal:
                path = [nxt]
                node = cur
                while node is not None:
                    path.append(node)
                    node = prev[node]
                return list(reversed(path))
            queue.append(nxt)
    return None


# ---------------- sprites (unchanged) ----------------

def build_player_sprite():
    k = SPRITE_SCALE

    def p(*v):
        return tuple(int(round(n * k)) for n in v)

    size = SPRITE_SIZE * k
    art = pygame.Surface((size, size), pygame.SRCALPHA)
    pygame.draw.ellipse(art, COLOR_BOOT, p(14, 38, 9, 5))
    pygame.draw.ellipse(art, COLOR_BOOT, p(25, 38, 9, 5))
    pygame.draw.rect(art, COLOR_PACK, p(6, 26, 12, 13), border_radius=4 * k)
    pygame.draw.rect(art, shade(COLOR_PACK, -40), p(6, 26, 12, 13), k, border_radius=4 * k)
    pygame.draw.rect(art, COLOR_TUNIC, p(14, 27, 20, 13), border_radius=6 * k)
    pygame.draw.polygon(art, COLOR_COLLAR, [p(19, 28), p(29, 28), p(24, 33)])
    pygame.draw.rect(art, COLOR_BELT, p(14, 34, 20, 3))
    pygame.draw.rect(art, shade(COLOR_BELT, 40), p(22, 33, 4, 5))
    pygame.draw.circle(art, COLOR_SKIN, p(11, 34), int(3.5 * k))
    pygame.draw.circle(art, COLOR_SKIN, p(37, 34), int(3.5 * k))
    pygame.draw.circle(art, COLOR_HAIR, p(24, 15), 14 * k)
    pygame.draw.circle(art, COLOR_SKIN, p(24, 18), 11 * k)
    fringe = [(11, 17), (12, 9), (24, 3), (36, 9), (37, 17),
              (32, 12), (27, 16), (22, 11), (17, 16), (14, 12)]
    pygame.draw.polygon(art, COLOR_HAIR, [p(*pt) for pt in fringe])
    pygame.draw.ellipse(art, COLOR_EYE, p(17, 18, 5, 6))
    pygame.draw.ellipse(art, COLOR_EYE, p(26, 18, 5, 6))
    pygame.draw.circle(art, (255, 255, 255), p(19.3, 20), k)
    pygame.draw.circle(art, (255, 255, 255), p(28.3, 20), k)
    pygame.draw.ellipse(art, COLOR_BLUSH, p(16, 24.5, 4, 3))
    pygame.draw.ellipse(art, COLOR_BLUSH, p(28, 24.5, 4, 3))
    pygame.draw.arc(art, COLOR_EYE, p(21.5, 24.5, 5, 3.5), math.pi, 2 * math.pi, k)

    line = pygame.mask.from_surface(art).to_surface(
        setcolor=(*COLOR_LINE, 255), unsetcolor=(0, 0, 0, 0))
    out = pygame.Surface((size, size), pygame.SRCALPHA)
    pygame.draw.ellipse(out, (0, 0, 0, 80), p(9, 41, 30, 6))
    for dx in (-k, 0, k):
        for dy in (-k, 0, k):
            out.blit(line, (dx, dy))
    out.blit(art, (0, 0))
    return pygame.transform.smoothscale(out, (SPRITE_SIZE, SPRITE_SIZE))


def build_wall_tile(row, col, size=CELL_SIZE):
    rng = random.Random((row * 73856093) ^ (col * 19349663))
    base = shade(COLOR_WALL, rng.randint(-8, 8))
    bevel = max(2, size // 16)
    tile = pygame.Surface((size, size))
    tile.fill(base)
    pygame.draw.rect(tile, shade(base, 30), (0, 0, size, bevel))
    pygame.draw.rect(tile, shade(base, 18), (0, 0, bevel, size))
    pygame.draw.rect(tile, shade(base, -32), (0, size - bevel, size, bevel))
    pygame.draw.rect(tile, shade(base, -22), (size - bevel, 0, bevel, size))
    for _ in range(size // 2):
        x = rng.randrange(bevel, size - bevel - 1)
        y = rng.randrange(bevel, size - bevel - 1)
        delta = -40 if rng.random() < 0.6 else 48
        pygame.draw.rect(tile, shade(base, delta), (x, y, 2, 2))
    if size >= CELL_SIZE and rng.random() < 0.35:
        x, y = rng.randrange(12, size - 12), rng.randrange(8, size - 30)
        pts = [(x, y)]
        for _ in range(3):
            x = max(bevel, min(size - bevel - 1, x + rng.randint(-6, 6)))
            y = min(size - bevel - 1, y + rng.randint(4, 8))
            pts.append((x, y))
        pygame.draw.lines(tile, shade(base, -48), False, pts)
    pygame.draw.rect(tile, COLOR_WALL_EDGE, tile.get_rect(), 1)
    return tile


def build_floor_tiles():
    size = CELL_SIZE
    half = size // 2
    variants = []
    for v in range(6):
        rng = random.Random(v * 7919)
        tile = pygame.Surface((size, size))
        tile.fill(COLOR_FLOOR_A)
        pygame.draw.rect(tile, COLOR_FLOOR_B, (half, 0, half, half))
        pygame.draw.rect(tile, COLOR_FLOOR_B, (0, half, half, half))
        for _ in range(rng.randint(2, 4)):
            x, y = rng.randint(8, size - 8), rng.randint(10, size - 6)
            for dx, dy in ((-3, -5), (0, -7), (3, -5)):
                pygame.draw.line(tile, COLOR_GRASS, (x, y), (x + dx, y + dy), 2)
        if v == 5:
            fx, fy = rng.randint(14, size - 14), rng.randint(14, size - 14)
            for dx, dy in ((-3, 0), (3, 0), (0, -3), (0, 3)):
                pygame.draw.circle(tile, (255, 255, 255), (fx + dx, fy + dy), 2)
            pygame.draw.circle(tile, (255, 210, 70), (fx, fy), 2)
        variants.append(tile)
    return variants


def build_frame_surface():
    frame = pygame.Surface(WINDOW_SIZE, pygame.SRCALPHA)
    cols = WINDOW_SIZE[0] // BORDER
    rows = (WINDOW_SIZE[1] - HUD_HEIGHT) // BORDER
    for i in range(cols):
        for j in range(rows):
            if 0 < i < cols - 1 and 0 < j < rows - 1:
                continue
            frame.blit(build_wall_tile(i + 50, j + 50, BORDER),
                       (i * BORDER, HUD_HEIGHT + j * BORDER))
    return frame


def build_background(level, floor_tiles, frame_surface):
    bg = pygame.Surface(WINDOW_SIZE)
    bg.fill(COLOR_BG)
    walls = level["walls"]
    for row in range(GRID_SIZE):
        for col in range(GRID_SIZE):
            if (row, col) in walls:
                tile = build_wall_tile(row, col)
            else:
                tile = floor_tiles[(row * 5 + col * 3 + row * col) % len(floor_tiles)]
            bg.blit(tile, cell_origin(row, col))

    shadow = pygame.Surface((CELL_SIZE, SHADOW_HEIGHT), pygame.SRCALPHA)
    for y in range(SHADOW_HEIGHT):
        alpha = int(110 * (1 - y / SHADOW_HEIGHT))
        pygame.draw.line(shadow, (0, 0, 0, alpha), (0, y), (CELL_SIZE, y))
    for row in range(GRID_SIZE):
        for col in range(GRID_SIZE):
            if (row, col) not in walls and (row == 0 or (row - 1, col) in walls):
                bg.blit(shadow, cell_origin(row, col))

    bg.blit(frame_surface, (0, 0))
    return bg


def build_enemy_patroller():
    k = SPRITE_SCALE

    def p(*v):
        return tuple(int(round(n * k)) for n in v)

    size = ENEMY_SIZE * k
    art = pygame.Surface((size, size), pygame.SRCALPHA)
    pygame.draw.ellipse(art, COLOR_SLIME, p(7, 14, 26, 21))
    pygame.draw.ellipse(art, COLOR_SLIME_DARK, p(7, 14, 26, 21), k)
    pygame.draw.circle(art, (255, 255, 255), p(15, 21), int(3 * k))
    pygame.draw.circle(art, (255, 255, 255), p(25, 21), int(3 * k))
    pygame.draw.circle(art, COLOR_EYE, p(15, 22), int(1.5 * k))
    pygame.draw.circle(art, COLOR_EYE, p(25, 22), int(1.5 * k))
    pygame.draw.arc(art, COLOR_EYE, p(16, 26, 8, 4), 0, math.pi, k)

    line = pygame.mask.from_surface(art).to_surface(
        setcolor=(20, 20, 20, 255), unsetcolor=(0, 0, 0, 0))
    out = pygame.Surface((size, size), pygame.SRCALPHA)
    pygame.draw.ellipse(out, (0, 0, 0, 70), p(7, 33, 26, 5))
    for dx in (-k, 0, k):
        for dy in (-k, 0, k):
            out.blit(line, (dx, dy))
    out.blit(art, (0, 0))
    normal = pygame.transform.smoothscale(out, (ENEMY_SIZE, ENEMY_SIZE))
    squashed = pygame.Surface((ENEMY_SIZE, ENEMY_SIZE), pygame.SRCALPHA)
    squashed.blit(pygame.transform.smoothscale(out, (ENEMY_SIZE + 2, ENEMY_SIZE - 4)), (-1, 4))
    return [normal, squashed]


def build_enemy_chaser():
    k = SPRITE_SCALE

    def p(*v):
        return tuple(int(round(n * k)) for n in v)

    size = ENEMY_SIZE * k
    art = pygame.Surface((size, size), pygame.SRCALPHA)
    pygame.draw.polygon(art, COLOR_GOBLIN, [p(10, 16), p(4, 8), p(13, 12)])
    pygame.draw.polygon(art, COLOR_GOBLIN, [p(30, 16), p(36, 8), p(27, 12)])
    pygame.draw.circle(art, COLOR_GOBLIN, p(20, 22), int(11 * k))
    pygame.draw.circle(art, COLOR_GOBLIN_DARK, p(20, 22), int(11 * k), k)
    pygame.draw.polygon(art, COLOR_EYE, [p(13, 20), p(19, 18), p(18, 22)])
    pygame.draw.polygon(art, COLOR_EYE, [p(27, 20), p(21, 18), p(22, 22)])
    pygame.draw.line(art, COLOR_EYE, p(16, 27), p(24, 27), k)

    line = pygame.mask.from_surface(art).to_surface(
        setcolor=(20, 10, 10, 255), unsetcolor=(0, 0, 0, 0))
    out = pygame.Surface((size, size), pygame.SRCALPHA)
    pygame.draw.ellipse(out, (0, 0, 0, 70), p(8, 33, 24, 5))
    for dx in (-k, 0, k):
        for dy in (-k, 0, k):
            out.blit(line, (dx, dy))
    out.blit(art, (0, 0))
    normal = pygame.transform.smoothscale(out, (ENEMY_SIZE, ENEMY_SIZE))
    jitter = pygame.Surface((ENEMY_SIZE, ENEMY_SIZE), pygame.SRCALPHA)
    jitter.blit(normal, (1, 0))
    return [normal, jitter]


def build_door_surface():
    size = CELL_SIZE
    s = pygame.Surface((size, size), pygame.SRCALPHA)
    pygame.draw.ellipse(s, (20, 14, 10, 150), (size // 2 - 22, size - 16, 44, 12))
    door_w, door_h = 34, 48
    dx = (size - door_w) // 2
    dy = size - door_h - 6
    pygame.draw.rect(s, COLOR_DOOR_FRAME, (dx - 3, dy - 3, door_w + 6, door_h + 4),
                     border_radius=3)
    pygame.draw.rect(s, COLOR_DOOR_WOOD, (dx, dy, door_w, door_h), border_radius=2)
    for i in range(1, 4):
        x = dx + i * (door_w // 4)
        pygame.draw.line(s, COLOR_DOOR_DARK, (x, dy + 2), (x, dy + door_h - 2), 1)
    pygame.draw.rect(s, COLOR_IRON, (dx, dy + 12, door_w, 4))
    pygame.draw.rect(s, COLOR_IRON, (dx, dy + 32, door_w, 4))
    pygame.draw.circle(s, (230, 190, 70), (dx + door_w - 6, dy + door_h // 2), 3)
    pygame.draw.circle(s, (150, 120, 40), (dx + door_w - 6, dy + door_h // 2), 3, 1)
    glow = pygame.Surface((6, door_h), pygame.SRCALPHA)
    for i in range(6):
        a = 90 - i * 14
        pygame.draw.line(glow, (100, 220, 220, max(0, a)), (i, 0), (i, door_h))
    s.blit(glow, (dx - 9, dy))
    return s


def build_coin_surface():
    frames = []
    for glint in ((-3, -3), (3, 3)):
        s = pygame.Surface((COIN_SIZE, COIN_SIZE), pygame.SRCALPHA)
        c = (COIN_SIZE // 2, COIN_SIZE // 2)
        pygame.draw.ellipse(s, (0, 0, 0, 70), (4, COIN_SIZE - 5, 16, 3))
        pygame.draw.circle(s, (200, 150, 40), c, 9)
        pygame.draw.circle(s, COLOR_GOLD, c, 8)
        pygame.draw.circle(s, (255, 236, 140), (c[0] - 2, c[1] - 2), 3)
        pygame.draw.circle(s, (255, 255, 255),
                           (c[0] + glint[0], c[1] + glint[1]), 2)
        frames.append(s)
    return frames


def build_hud_bar():
    bar = pygame.Surface((WINDOW_SIZE[0], HUD_HEIGHT), pygame.SRCALPHA)
    bar.fill((0, 0, 0, 160))
    pygame.draw.line(bar, (*COLOR_GOLD, 120),
                     (0, HUD_HEIGHT - 1), (WINDOW_SIZE[0], HUD_HEIGHT - 1))
    return bar


def render_outlined(font, text, color):
    face = font.render(text, True, color)
    edge = font.render(text, True, COLOR_OUTLINE)
    surf = pygame.Surface((face.get_width() + 2, face.get_height() + 2),
                          pygame.SRCALPHA)
    surf.blit(edge, (2, 2))
    surf.blit(face, (0, 0))
    return surf


def build_assets():
    fonts = {
        "hud": pygame.font.SysFont("consolas", 22, bold=True),
        "title": pygame.font.SysFont("consolas", 56, bold=True),
        "small": pygame.font.SysFont("consolas", 24, bold=True),
    }
    player = build_player_sprite()
    floor_tiles = build_floor_tiles()
    frame_surface = build_frame_surface()
    backgrounds = [build_background(lvl, floor_tiles, frame_surface) for lvl in LEVELS]
    return {
        "fonts": fonts,
        "player": {1: player, -1: pygame.transform.flip(player, True, False)},
        "backgrounds": backgrounds,
        "patroller": build_enemy_patroller(),
        "chaser": build_enemy_chaser(),
        "door": build_door_surface(),
        "coin": build_coin_surface(),
        "hud": build_hud_bar(),
    }


# ---------------- enemy stepping ----------------

def step_patroller(enemy, walls):
    path = enemy["path"]
    if not path:
        return
    target = path[(enemy["path_idx"] + 1) % len(path)]
    pos = enemy["pos"]
    if pos == target:
        enemy["path_idx"] = (enemy["path_idx"] + 1) % len(path)
        return
    dr = 0 if target[0] == pos[0] else (1 if target[0] > pos[0] else -1)
    dc = 0 if target[1] == pos[1] else (1 if target[1] > pos[1] else -1)
    for cand in [(pos[0] + dr, pos[1]) if dr else None,
                 (pos[0], pos[1] + dc) if dc else None]:
        if cand is None:
            continue
        if can_enter(cand, walls):
            enemy["pos"] = cand
            if cand == target:
                enemy["path_idx"] = (enemy["path_idx"] + 1) % len(path)
            return


def step_chaser(enemy, player_cell, walls):
    path = bfs_path(enemy["pos"], player_cell, walls)
    if path and len(path) > 1:
        enemy["pos"] = path[1]


# ---------------- Env (headless, Day 3) ----------------

class Env:
    ACTIONS = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}
    ACTION_NAMES = {0: "up", 1: "down", 2: "left", 3: "right"}
    NUM_ACTIONS = 4

    def __init__(self, level_index, max_steps=DEFAULT_MAX_STEPS):
        if not (0 <= level_index < len(LEVELS)):
            raise ValueError(f"Invalid level index: {level_index}")
        self.level_index = level_index
        self.level = LEVELS[level_index]
        self.walls = self.level["walls"]
        self.max_steps = max_steps
        self._reset_state()

    def _reset_state(self):
        self.row, self.col = self.level["player_start"]
        self.facing = 1
        self.coins_remaining = set(self.level["coins"])
        self.enemies = []
        for e in self.level["enemies"]:
            path_idx = 0
            if e["path"] and e["spawn"] in e["path"]:
                path_idx = e["path"].index(e["spawn"])
            self.enemies.append({
                "type": e["type"],
                "pos": e["spawn"],
                "path": e["path"],
                "path_idx": path_idx,
            })
        self.steps = 0
        self.done = False
        self.info = {"success": False, "caught": False, "timeout": False}

    def reset(self):
        self._reset_state()
        return self._state()

    def _state(self):
        return (
            self.row,
            self.col,
            tuple(e["pos"] for e in self.enemies),
            tuple(sorted(self.coins_remaining)),
        )

    def step(self, action):
        if self.done:
            raise RuntimeError("step() called after done; call reset() first")
        if action not in self.ACTIONS:
            raise ValueError(f"Invalid action: {action}")

        dr, dc = self.ACTIONS[action]
        self.steps += 1
        if dc:
            self.facing = dc

        target = (self.row + dr, self.col + dc)
        moved = can_enter(target, self.walls)
        if moved:
            self.row, self.col = target

        reward = REWARD_STEP

        if moved:
            cell = (self.row, self.col)
            if cell in self.coins_remaining:
                self.coins_remaining.discard(cell)
                reward += REWARD_COIN
            if cell == self.level["door_cell"]:
                reward += REWARD_DOOR
                self.done = True
                self.info["success"] = True
                return self._state(), reward, self.done, self.info

        for enemy in self.enemies:
            if enemy["type"] == "patrol":
                step_patroller(enemy, self.walls)
            else:
                step_chaser(enemy, (self.row, self.col), self.walls)

        for enemy in self.enemies:
            if enemy["pos"] == (self.row, self.col):
                reward += REWARD_CAUGHT
                self.done = True
                self.info["caught"] = True
                return self._state(), reward, self.done, self.info

        if self.steps >= self.max_steps:
            reward += REWARD_TIMEOUT
            self.done = True
            self.info["timeout"] = True

        return self._state(), reward, self.done, self.info

    def render(self, screen, assets, ticks=0, hud_label="Agent"):
        screen.blit(assets["backgrounds"][self.level_index], (0, 0))
        screen.blit(assets["door"], cell_origin(*self.level["door_cell"]))

        coin_frame = assets["coin"][(ticks // 500) % len(assets["coin"])]
        coin_off = (CELL_SIZE - COIN_SIZE) // 2
        for cell in self.coins_remaining:
            x, y = cell_origin(*cell)
            screen.blit(coin_frame, (x + coin_off, y + coin_off))

        enemy_off = (CELL_SIZE - ENEMY_SIZE) // 2
        for enemy in self.enemies:
            sprites = assets["patroller"] if enemy["type"] == "patrol" else assets["chaser"]
            frame = sprites[(ticks // 400) % len(sprites)]
            x, y = cell_origin(*enemy["pos"])
            screen.blit(frame, (x + enemy_off, y + enemy_off))

        x, y = cell_origin(self.row, self.col)
        inset = (CELL_SIZE - SPRITE_SIZE) // 2
        screen.blit(assets["player"][self.facing], (x + inset, y + inset))

        screen.blit(assets["hud"], (0, 0))
        font = assets["fonts"]["hud"]
        left = font.render(f"L{self.level_index + 1} — {hud_label}", True, COLOR_TEXT)
        center = font.render(
            f"Coins: {len(self.level['coins']) - len(self.coins_remaining)}",
            True, COLOR_TEXT)
        right = font.render(f"Steps: {self.steps}", True, COLOR_TEXT)
        mid_y = (HUD_HEIGHT - left.get_height()) // 2
        screen.blit(left, (12, mid_y))
        screen.blit(center, (WINDOW_SIZE[0] // 2 - center.get_width() // 2, mid_y))
        screen.blit(right, (WINDOW_SIZE[0] - right.get_width() - 12, mid_y))


# ---------------- Day 4: Q-learning agent ----------------

class QLearningAgent:
    """
    Tabular Q-learning with epsilon-greedy exploration.

    Q-table: defaultdict mapping state -> [q_a0, q_a1, q_a2, q_a3]
    State from Env is a hashable tuple.
    """

    def __init__(self, num_actions=4, alpha=QL_ALPHA, gamma=QL_GAMMA,
                 epsilon=QL_EPSILON_START, epsilon_min=QL_EPSILON_MIN,
                 epsilon_decay=1.0):
        self.num_actions = num_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.q = defaultdict(lambda: [0.0] * num_actions)

    def act(self, state, rng, explore=True):
        if explore and rng.random() < self.epsilon:
            return rng.randint(0, self.num_actions - 1)
        values = self.q[state]
        best = max(range(self.num_actions), key=lambda a: values[a])
        return best

    def update(self, state, action, reward, next_state, done):
        best_next = 0.0 if done else max(self.q[next_state])
        td_target = reward + self.gamma * best_next
        td_error = td_target - self.q[state][action]
        self.q[state][action] += self.alpha * td_error

    def schedule_epsilon(self, episode, total_episodes):
        decay_episodes = max(1, int(total_episodes * QL_EPSILON_DECAY_FRAC))
        if episode >= decay_episodes:
            self.epsilon = self.epsilon_min
        else:
            frac = episode / decay_episodes
            self.epsilon = QL_EPSILON_START + frac * (QL_EPSILON_MIN - QL_EPSILON_START)

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump({
                "q": dict(self.q),
                "num_actions": self.num_actions,
                "alpha": self.alpha,
                "gamma": self.gamma,
            }, f)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            data = pickle.load(f)
        agent = cls(num_actions=data["num_actions"],
                    alpha=data["alpha"], gamma=data["gamma"])
        for k, v in data["q"].items():
            agent.q[k] = v
        return agent


def evaluate(env, agent, rng, num_episodes=30):
    """Greedy evaluation (no exploration)."""
    rewards, successes, steps_list = [], [], []
    caught, timeouts = 0, 0
    for _ in range(num_episodes):
        state = env.reset()
        total = 0.0
        done = False
        steps = 0
        info = None
        while not done:
            action = agent.act(state, rng, explore=False)
            state, reward, done, info = env.step(action)
            total += reward
            steps += 1
        rewards.append(total)
        steps_list.append(steps)
        successes.append(1 if info["success"] else 0)
        caught += 1 if info["caught"] else 0
        timeouts += 1 if info["timeout"] else 0
    n = num_episodes
    return {
        "avg_reward": sum(rewards) / n,
        "success_rate": sum(successes) / n,
        "avg_steps": sum(steps_list) / n,
        "caught_rate": caught / n,
        "timeout_rate": timeouts / n,
    }


def train_q_learning(level_index, episodes, seed=0,
                     eval_every=200, log_every=100,
                     eval_episodes=30, save_path=None):
    env = Env(level_index)
    agent = QLearningAgent()
    rng = random.Random(seed)

    train_rewards = []
    eval_data = []

    print(f"\n=== Training Q-learning on Level {level_index} ({LEVELS[level_index]['name']}) ===")
    print(f"Episodes: {episodes} | alpha={agent.alpha} | gamma={agent.gamma} "
          f"| eps {QL_EPSILON_START} -> {QL_EPSILON_MIN} over {int(episodes*QL_EPSILON_DECAY_FRAC)} eps\n")

    for ep in range(1, episodes + 1):
        agent.schedule_epsilon(ep - 1, episodes)
        state = env.reset()
        total = 0.0
        done = False
        while not done:
            action = agent.act(state, rng, explore=True)
            next_state, reward, done, info = env.step(action)
            agent.update(state, action, reward, next_state, done)
            state = next_state
            total += reward
        train_rewards.append(total)

        if ep % log_every == 0:
            recent = train_rewards[-log_every:]
            avg = sum(recent) / len(recent)
            print(f"Ep {ep:5d} | eps={agent.epsilon:.3f} | "
                  f"avg reward (last {log_every})={avg:+7.2f} | "
                  f"|Q|={len(agent.q):,}")

        if ep % eval_every == 0:
            result = evaluate(env, agent, rng, num_episodes=eval_episodes)
            eval_data.append({
                "episode": ep,
                "avg_reward": result["avg_reward"],
                "success_rate": result["success_rate"],
                "avg_steps": result["avg_steps"],
                "caught_rate": result["caught_rate"],
                "timeout_rate": result["timeout_rate"],
            })
            print(f"   >>> EVAL @ ep {ep}: reward={result['avg_reward']:+6.2f}, "
                  f"success={result['success_rate']*100:5.1f}%, "
                  f"steps={result['avg_steps']:5.1f}, "
                  f"caught={result['caught_rate']*100:5.1f}%")

    if save_path:
        agent.save(save_path)
        print(f"\nSaved Q-table to {save_path}")

    return agent, train_rewards, eval_data


def run_random_baseline(level_index, episodes, seed=None):
    env = Env(level_index)
    rng = random.Random(seed)
    results = []
    for _ in range(episodes):
        env.reset()
        total_reward = 0.0
        done = False
        steps = 0
        info = None
        while not done:
            action = rng.randint(0, 3)
            _, reward, done, info = env.step(action)
            total_reward += reward
            steps += 1
        results.append({
            "reward": total_reward,
            "steps": steps,
            "success": info["success"],
            "caught": info["caught"],
            "timeout": info["timeout"],
        })
    return results


def plot_learning(train_rewards, eval_data, random_baseline_avg, save_path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed — skipping plot. `pip install matplotlib`")
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    window = 50
    if len(train_rewards) > window:
        smoothed = [sum(train_rewards[i:i+window]) / window
                    for i in range(len(train_rewards) - window + 1)]
    else:
        smoothed = train_rewards
    axes[0].plot(smoothed, color="tab:blue")
    axes[0].axhline(random_baseline_avg, color="tab:red", linestyle="--",
                    linewidth=1, label=f"random baseline ({random_baseline_avg:+.2f})")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel(f"Reward (avg over {window})")
    axes[0].set_title("Training reward")
    axes[0].legend(loc="lower right", fontsize=9)
    axes[0].axhline(0, color="gray", linewidth=0.5)

    eps = [d["episode"] for d in eval_data]
    rewards = [d["avg_reward"] for d in eval_data]
    succ = [d["success_rate"] * 100 for d in eval_data]

    axes[1].plot(eps, rewards, marker="o", color="tab:green")
    axes[1].axhline(random_baseline_avg, color="tab:red", linestyle="--",
                    linewidth=1)
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Avg reward (greedy)")
    axes[1].set_title("Evaluation reward")
    axes[1].axhline(0, color="gray", linewidth=0.5)

    axes[2].plot(eps, succ, marker="o", color="tab:orange")
    axes[2].set_xlabel("Episode")
    axes[2].set_ylabel("Success rate (%)")
    axes[2].set_title("Evaluation success rate")
    axes[2].set_ylim(-5, 105)

    plt.tight_layout()
    plt.savefig(save_path, dpi=110)
    print(f"Saved plot to {save_path}")
    plt.close(fig)


# ---------------- Keyboard / render modes ----------------

class GameState:
    def __init__(self):
        self.reset()

    def reset(self):
        self.steps = 0
        self.coins_collected = 0
        load_level(self, 0)


def load_level(state, index):
    level = LEVELS[index]
    state.level_index = index
    state.row, state.col = level["player_start"]
    state.coins_remaining = set(level["coins"])
    state.enemy_positions = []
    for e in level["enemies"]:
        path_idx = 0
        if e["path"] and e["spawn"] in e["path"]:
            path_idx = e["path"].index(e["spawn"])
        state.enemy_positions.append({
            "type": e["type"],
            "pos": e["spawn"],
            "path": e["path"],
            "path_idx": path_idx,
        })
    state.facing = 1
    state.state = "playing"
    state.overlay_timer = 0


def try_move(state, dr, dc):
    if state.state != "playing":
        return False
    state.steps += 1
    if dc:
        state.facing = dc
    walls = LEVELS[state.level_index]["walls"]
    target = (state.row + dr, state.col + dc)
    if not can_enter(target, walls):
        return False
    state.row, state.col = target
    return True


def handle_turn(state, dr, dc):
    if state.state != "playing":
        return
    level = LEVELS[state.level_index]
    moved = try_move(state, dr, dc)
    if moved:
        cell = (state.row, state.col)
        if cell in state.coins_remaining:
            state.coins_remaining.discard(cell)
            state.coins_collected += 1
        if cell == level["door_cell"]:
            state.state = "level_complete"
            state.overlay_timer = 0
            return
    walls = level["walls"]
    for enemy in state.enemy_positions:
        if enemy["type"] == "patrol":
            step_patroller(enemy, walls)
        else:
            step_chaser(enemy, (state.row, state.col), walls)
    for enemy in state.enemy_positions:
        if enemy["pos"] == (state.row, state.col):
            state.state = "caught"
            state.overlay_timer = 0
            return


def draw_overlay(screen, assets, state):
    overlay = pygame.Surface(WINDOW_SIZE, pygame.SRCALPHA)
    overlay.fill((0, 0, 0, 180))
    screen.blit(overlay, (0, 0))
    cx, cy = WINDOW_SIZE[0] // 2, WINDOW_SIZE[1] // 2
    fonts = assets["fonts"]
    if state.state == "caught":
        title = render_outlined(fonts["title"], "CAUGHT!", COLOR_CAUGHT)
        sub = fonts["small"].render("Restarting level...", True, COLOR_TEXT)
        screen.blit(title, title.get_rect(center=(cx, cy - 20)))
        screen.blit(sub, sub.get_rect(center=(cx, cy + 40)))
    elif state.state == "level_complete":
        title = render_outlined(fonts["title"], "LEVEL COMPLETE", COLOR_GOLD)
        sub = fonts["small"].render(LEVELS[state.level_index]["name"], True, COLOR_TEXT)
        screen.blit(title, title.get_rect(center=(cx, cy - 20)))
        screen.blit(sub, sub.get_rect(center=(cx, cy + 40)))
    elif state.state == "won":
        title = render_outlined(fonts["title"], "YOU ESCAPED!", COLOR_GOLD)
        score = fonts["small"].render(
            f"Final: {state.coins_collected} coins in {state.steps} steps",
            True, COLOR_TEXT)
        hint = fonts["small"].render("Press R to play again", True, COLOR_TEXT)
        screen.blit(title, title.get_rect(center=(cx, cy - 40)))
        screen.blit(score, score.get_rect(center=(cx, cy + 20)))
        screen.blit(hint, hint.get_rect(center=(cx, cy + 60)))


def draw_scene(screen, assets, state, ticks):
    screen.blit(assets["backgrounds"][state.level_index], (0, 0))
    level = LEVELS[state.level_index]
    screen.blit(assets["door"], cell_origin(*level["door_cell"]))
    coin_frame = assets["coin"][(ticks // 500) % len(assets["coin"])]
    coin_off = (CELL_SIZE - COIN_SIZE) // 2
    for cell in state.coins_remaining:
        x, y = cell_origin(*cell)
        screen.blit(coin_frame, (x + coin_off, y + coin_off))
    enemy_off = (CELL_SIZE - ENEMY_SIZE) // 2
    for enemy in state.enemy_positions:
        sprites = assets["patroller"] if enemy["type"] == "patrol" else assets["chaser"]
        frame = sprites[(ticks // 400) % len(sprites)]
        x, y = cell_origin(*enemy["pos"])
        screen.blit(frame, (x + enemy_off, y + enemy_off))
    bob = -1 if (ticks // 500) % 2 else 0
    x, y = cell_origin(state.row, state.col)
    inset = (CELL_SIZE - SPRITE_SIZE) // 2
    screen.blit(assets["player"][state.facing], (x + inset, y + inset + bob))
    screen.blit(assets["hud"], (0, 0))
    font = assets["fonts"]["hud"]
    left = font.render(
        f"L{state.level_index + 1}/3  {level['name']}", True, COLOR_TEXT)
    center = font.render(f"Coins: {state.coins_collected}", True, COLOR_TEXT)
    right = font.render(f"Steps: {state.steps}", True, COLOR_TEXT)
    mid_y = (HUD_HEIGHT - left.get_height()) // 2
    screen.blit(left, (12, mid_y))
    screen.blit(center, (WINDOW_SIZE[0] // 2 - center.get_width() // 2, mid_y))
    screen.blit(right, (WINDOW_SIZE[0] - right.get_width() - 12, mid_y))
    if state.state != "playing":
        draw_overlay(screen, assets, state)


def play_keyboard_mode(screen, assets, clock):
    state = GameState()
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r:
                    state.reset()
                elif event.key in MOVES:
                    handle_turn(state, *MOVES[event.key])
        if state.state in ("caught", "level_complete"):
            state.overlay_timer += 1
            if state.overlay_timer >= OVERLAY_FRAMES:
                if state.state == "caught":
                    load_level(state, state.level_index)
                else:
                    if state.level_index == len(LEVELS) - 1:
                        state.state = "won"
                        state.overlay_timer = 0
                    else:
                        load_level(state, state.level_index + 1)
        draw_scene(screen, assets, state, pygame.time.get_ticks())
        pygame.display.flip()
        clock.tick(FPS)


def render_agent_mode(screen, assets, clock, level_index, qtable_path, seed, explore=0.0):
    agent = QLearningAgent.load(qtable_path)
    env = Env(level_index)
    env.reset()
    rng = random.Random(seed)
    cooldown = 0
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
        if cooldown <= 0:
            if env.done:
                env.reset()
                cooldown = 30
            else:
                if explore > 0 and rng.random() < explore:
                    action = rng.randint(0, 3)
                else:
                    action = agent.act(env._state(), rng, explore=False)
                env.step(action)
                cooldown = 6
        else:
            cooldown -= 1
        env.render(screen, assets, pygame.time.get_ticks(), hud_label="Q-agent")
        pygame.display.flip()
        clock.tick(FPS)


# ---------------- main ----------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true",
                        help="Random-policy baseline (no display)")
    parser.add_argument("--train", action="store_true",
                        help="Train Q-learning")
    parser.add_argument("--episodes", type=int, default=5000,
                        help="Training episodes (default 5000)")
    parser.add_argument("--level", type=int, default=0, choices=[0, 1, 2])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--eval-episodes", type=int, default=30)
    parser.add_argument("--load", type=str, default=None,
                        help="Load Q-table from path")
    parser.add_argument("--save", type=str, default=None,
                        help="Save Q-table to path")
    parser.add_argument("--plot", type=str, default=None,
                        help="Save learning curve plot to this path (PNG)")
    parser.add_argument("--render-agent", action="store_true",
                        help="Render a trained agent playing (requires --load)")
    parser.add_argument("--explore", type=float, default=0.0,
                        help="Fraction of random actions (0=deterministic)")
    args = parser.parse_args()

    if args.headless:
        results = run_random_baseline(args.level, args.episodes, seed=args.seed)
        n = len(results)
        print(f"\n=== Random policy — Level {args.level} ===")
        print(f"Episodes: {n}")
        print(f"Avg reward: {sum(r['reward'] for r in results)/n:+.3f}")
        print(f"Avg steps:  {sum(r['steps'] for r in results)/n:.1f}")
        print(f"Success:    {sum(r['success'] for r in results)/n*100:.1f}%")
        print(f"Caught:     {sum(r['caught'] for r in results)/n*100:.1f}%")
        print(f"Timeout:    {sum(r['timeout'] for r in results)/n*100:.1f}%\n")
        return

    if args.train:
        random_results = run_random_baseline(args.level, args.eval_episodes, seed=args.seed)
        random_avg = sum(r["reward"] for r in random_results) / len(random_results)
        print(f"Random baseline avg reward (for reference): {random_avg:+.3f}")

        agent, train_rewards, eval_data = train_q_learning(
            args.level, args.episodes, seed=args.seed,
            eval_every=args.eval_every, eval_episodes=args.eval_episodes,
            save_path=args.save,
        )

        print(f"\n=== Summary — Level {args.level} ===")
        if eval_data:
            final = eval_data[-1]
            print(f"Final eval reward:  {final['avg_reward']:+.3f}  "
                  f"(random baseline: {random_avg:+.3f})")
            print(f"Final success rate: {final['success_rate']*100:.1f}%")
            print(f"Final avg steps:    {final['avg_steps']:.1f}")
            print(f"Final caught rate:  {final['caught_rate']*100:.1f}%")
        print(f"Q-table size: {len(agent.q):,} states")

        if args.plot:
            plot_learning(train_rewards, eval_data, random_avg, args.plot)
            metrics_path = args.plot.rsplit(".", 1)[0] + "_metrics.json"
            with open(metrics_path, "w") as f:
                json.dump({
                    "level": args.level,
                    "episodes": args.episodes,
                    "random_baseline_avg": random_avg,
                    "train_rewards": train_rewards,
                    "eval_data": eval_data,
                }, f, indent=2)
            print(f"Saved metrics to {metrics_path}")
        return

    # pygame modes below
    pygame.init()
    screen = pygame.display.set_mode(WINDOW_SIZE)
    pygame.display.set_caption("Key-Door Escape")
    clock = pygame.time.Clock()

    for i, level in enumerate(LEVELS):
        if bfs_path(level["player_start"], level["door_cell"], level["walls"]) is None:
            raise RuntimeError(f"Level {i} has no path from start to door!")
        print(f"[level {i}] path ok")

    assets = build_assets()

    if args.render_agent:
        if not args.load:
            raise SystemExit("--render-agent requires --load <qtable.pkl>")
        render_agent_mode(screen, assets, clock, args.level, args.load, args.seed,
                          explore=args.explore)
    else:
        play_keyboard_mode(screen, assets, clock)

    pygame.quit()


if __name__ == "__main__":
    main()