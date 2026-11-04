import math
import random

import pygame

from game_config import (
    CELL_SIZE,
    COIN_SIZE,
    COLOR_BG,
    COLOR_BLUSH,
    COLOR_BELT,
    COLOR_BOOT,
    COLOR_CAUGHT,
    COLOR_COLLAR,
    COLOR_DOOR_DARK,
    COLOR_DOOR_FRAME,
    COLOR_DOOR_WOOD,
    COLOR_EYE,
    COLOR_FLOOR_A,
    COLOR_FLOOR_B,
    COLOR_GOLD,
    COLOR_GRASS,
    COLOR_GOBLIN,
    COLOR_GOBLIN_DARK,
    COLOR_HAIR,
    COLOR_IRON,
    COLOR_LINE,
    COLOR_OUTLINE,
    COLOR_PACK,
    COLOR_SKIN,
    COLOR_SLIME,
    COLOR_SLIME_DARK,
    COLOR_TEXT,
    COLOR_TUNIC,
    COLOR_WALL,
    COLOR_WALL_EDGE,
    ENEMY_SIZE,
    FPS,
    GRID_SIZE,
    HUD_HEIGHT,
    LEVELS,
    MOVES,
    OVERLAY_FRAMES,
    SHADOW_HEIGHT,
    SPRITE_SCALE,
    SPRITE_SIZE,
    WINDOW_SIZE,
    cell_origin,
    shade,
)
from gameplay import AStarAgent, Env, QLearningAgent, GameState, handle_turn, load_level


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
    fringe = [(11, 17), (12, 9), (24, 3), (36, 9), (37, 17), (32, 12), (27, 16), (22, 11), (17, 16), (14, 12)]
    pygame.draw.polygon(art, COLOR_HAIR, [p(*pt) for pt in fringe])
    pygame.draw.ellipse(art, COLOR_EYE, p(17, 18, 5, 6))
    pygame.draw.ellipse(art, COLOR_EYE, p(26, 18, 5, 6))
    pygame.draw.circle(art, (255, 255, 255), p(19.3, 20), k)
    pygame.draw.circle(art, (255, 255, 255), p(28.3, 20), k)
    pygame.draw.ellipse(art, COLOR_BLUSH, p(16, 24.5, 4, 3))
    pygame.draw.ellipse(art, COLOR_BLUSH, p(28, 24.5, 4, 3))
    pygame.draw.arc(art, COLOR_EYE, p(21.5, 24.5, 5, 3.5), math.pi, 2 * math.pi, k)
    line = pygame.mask.from_surface(art).to_surface(setcolor=(*COLOR_LINE, 255), unsetcolor=(0, 0, 0, 0))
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
    cols = WINDOW_SIZE[0] // 32
    rows = (WINDOW_SIZE[1] - HUD_HEIGHT) // 32
    for i in range(cols):
        for j in range(rows):
            if 0 < i < cols - 1 and 0 < j < rows - 1:
                continue
            frame.blit(build_wall_tile(i + 50, j + 50, 32), (i * 32, HUD_HEIGHT + j * 32))
    return frame


def build_background(level, floor_tiles, frame_surface):
    bg = pygame.Surface(WINDOW_SIZE)
    bg.fill(COLOR_BG)
    walls = level["walls"]
    for row in range(GRID_SIZE):
        for col in range(GRID_SIZE):
            tile = build_wall_tile(row, col) if (row, col) in walls else floor_tiles[(row * 5 + col * 3 + row * col) % len(floor_tiles)]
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
    line = pygame.mask.from_surface(art).to_surface(setcolor=(20, 20, 20, 255), unsetcolor=(0, 0, 0, 0))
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
    line = pygame.mask.from_surface(art).to_surface(setcolor=(20, 10, 10, 255), unsetcolor=(0, 0, 0, 0))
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
    pygame.draw.rect(s, COLOR_DOOR_FRAME, (dx - 3, dy - 3, door_w + 6, door_h + 4), border_radius=3)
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
        pygame.draw.circle(s, (255, 255, 255), (c[0] + glint[0], c[1] + glint[1]), 2)
        frames.append(s)
    return frames


def build_hud_bar():
    bar = pygame.Surface((WINDOW_SIZE[0], HUD_HEIGHT), pygame.SRCALPHA)
    bar.fill((0, 0, 0, 160))
    pygame.draw.line(bar, (*COLOR_GOLD, 120), (0, HUD_HEIGHT - 1), (WINDOW_SIZE[0], HUD_HEIGHT - 1))
    return bar


def render_outlined(font, text, color):
    face = font.render(text, True, color)
    edge = font.render(text, True, COLOR_OUTLINE)
    surf = pygame.Surface((face.get_width() + 2, face.get_height() + 2), pygame.SRCALPHA)
    surf.blit(edge, (2, 2))
    surf.blit(face, (0, 0))
    return surf


def build_assets():
    fonts = {"hud": pygame.font.SysFont("consolas", 22, bold=True), "title": pygame.font.SysFont("consolas", 56, bold=True), "small": pygame.font.SysFont("consolas", 24, bold=True)}
    player = build_player_sprite()
    floor_tiles = build_floor_tiles()
    frame_surface = build_frame_surface()
    backgrounds = [build_background(lvl, floor_tiles, frame_surface) for lvl in LEVELS]
    return {"fonts": fonts, "player": {1: player, -1: pygame.transform.flip(player, True, False)}, "backgrounds": backgrounds, "patroller": build_enemy_patroller(), "chaser": build_enemy_chaser(), "door": build_door_surface(), "coin": build_coin_surface(), "hud": build_hud_bar()}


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
        score = fonts["small"].render(f"Final: {state.coins_collected} coins in {state.steps} steps", True, COLOR_TEXT)
        hint = fonts["small"].render("Press R to play again", True, COLOR_TEXT)
        screen.blit(title, title.get_rect(center=(cx, cy - 40)))
        screen.blit(score, score.get_rect(center=(cx, cy + 20)))
        screen.blit(hint, hint.get_rect(center=(cx, cy + 60)))


def draw_scene(screen, assets, state, ticks):
    screen.blit(assets["backgrounds"][state.level_index], (0, 0))
    level = LEVELS[state.level_index]
    screen.blit(assets["door"], cell_origin(*level["door_cell"]))
    coin_frame = assets["coin"][(ticks // 500) % len(assets["coin"])]; coin_off = (CELL_SIZE - COIN_SIZE) // 2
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
    left = font.render(f"L{state.level_index + 1}/3  {level['name']}", True, COLOR_TEXT)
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
                env.reset(); cooldown = 30
            else:
                action = rng.randint(0, 3) if explore > 0 and rng.random() < explore else agent.act(env._state(), rng, explore=False)
                env.step(action)
                cooldown = 6
        else:
            cooldown -= 1
        env.render(screen, assets, pygame.time.get_ticks(), hud_label="Q-agent")
        pygame.display.flip()
        clock.tick(FPS)


def render_astar_mode(screen, assets, clock, level_index, seed):
    level = LEVELS[level_index]
    agent = AStarAgent(level)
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
                env.reset(); cooldown = 30
            else:
                action = agent.act(env._state(), rng)
                env.step(action)
                cooldown = 6
        else:
            cooldown -= 1
        env.render(screen, assets, pygame.time.get_ticks(), hud_label="A*")
        pygame.display.flip()
        clock.tick(FPS)


__all__ = [
    "build_player_sprite", "build_wall_tile", "build_floor_tiles", "build_frame_surface",
    "build_background", "build_enemy_patroller", "build_enemy_chaser", "build_door_surface",
    "build_coin_surface", "build_hud_bar", "render_outlined", "build_assets",
    "draw_overlay", "draw_scene", "play_keyboard_mode", "render_agent_mode", "render_astar_mode",
]
