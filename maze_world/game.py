import math
import random
import sys
import pygame

from environment import MazeEnv
from game_config import (
    CELL_SIZE, FPS, HUD_HEIGHT, HUMAN_MOVE_COOLDOWN_TICKS, LEVELS, RANDOM_SEED, TICK_MS, WAIT,
)

# ---------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------

# Movement keys come first so a held movement key wins over a held WAIT key.
KEY_TO_ACTION = {
    pygame.K_UP: 0, pygame.K_w: 0,
    pygame.K_DOWN: 1, pygame.K_s: 1,
    pygame.K_LEFT: 2, pygame.K_a: 2,
    pygame.K_RIGHT: 3, pygame.K_d: 3,
    pygame.K_SPACE: WAIT, pygame.K_x: WAIT,
}

SIZE = CELL_SIZE

# Largest frame time we will simulate in one go (e.g. after dragging the window)
MAX_FRAME_MS = 250

CREAM = (244, 237, 214)
INK = (29, 35, 32)
GOLD = (255, 207, 82)

THEMES = [
    {
        "grass": (91, 145, 68),
        "grass_light": (120, 169, 84),
        "grass_dark": (65, 119, 59),
        "wall": (105, 111, 119),
        "wall_light": (160, 165, 168),
        "wall_dark": (51, 59, 66),
        "accent": (194, 213, 135),
        "hud": (27, 45, 36),
    },
    {
        "grass": (78, 125, 73),
        "grass_light": (111, 155, 91),
        "grass_dark": (49, 94, 57),
        "wall": (113, 111, 94),
        "wall_light": (164, 157, 125),
        "wall_dark": (57, 61, 49),
        "accent": (183, 204, 132),
        "hud": (36, 44, 34),
    },
    {
        "grass": (65, 105, 75),
        "grass_light": (93, 135, 93),
        "grass_dark": (39, 78, 59),
        "wall": (86, 91, 105),
        "wall_light": (137, 143, 157),
        "wall_dark": (39, 44, 57),
        "accent": (169, 192, 173),
        "hud": (29, 35, 48),
    },
]


class MazeGame:

    def __init__(self, env_kwargs=None, level_index=0, create_display=True):
        # Extra MazeEnv keyword arguments (game version, see --version at the bottom).
        self.env_kwargs = dict(env_kwargs or {})
        pygame.init()
        self.level_index = level_index
        self.seed = RANDOM_SEED
        self.env = MazeEnv(self.level_index, seed=self.seed, **self.env_kwargs)
        self.cell_size = SIZE
        self.create_display = create_display
        self.window = None
        self.display_scale = 1.0
        self._set_canvas_size()
        pygame.display.set_caption(
            "Maze World | Learning to Play by Imagining"
        )

        self.clock = pygame.time.Clock()

        self.title_font = pygame.font.SysFont(
            "georgia", 23, bold=True
        )
        self.font = pygame.font.SysFont(
            "arial", 16, bold=True
        )
        self.small_font = pygame.font.SysFont(
            "arial", 12
        )

        self.running = True
        self.time = 0

        # Fixed-timestep clock state
        self.accumulator = 0.0        # real ms not yet turned into ticks
        self.alpha = 1.0              # 0..1 progress between two ticks (rendering only)
        self.paused = True
        self.awaiting_start = True    # clock starts on the first key press
        self.queued_action = None     # latest key press waiting for the next tick
        self.move_cooldown = 0        # human move rate limiter (in ticks)
        self.prev_player = self.env.player
        self.prev_enemies = [e["pos"] for e in self.env.enemies]

        self.grass_details = self.make_grass_details()

    def _set_canvas_size(self):
        layout = self.env.level["layout"]
        self.window_width = len(layout[0]) * self.cell_size
        self.window_height = HUD_HEIGHT + len(layout) * self.cell_size
        if not self.create_display:
            self.screen = None
            return

        info = pygame.display.Info()
        screen_width = info.current_w or 1920
        screen_height = info.current_h or 1080
        available_width = max(1, screen_width - 32)
        available_height = max(1, screen_height - 80)
        self.display_scale = min(
            1.0,
            available_width / self.window_width,
            available_height / self.window_height,
        )
        display_size = (
            round(self.window_width * self.display_scale),
            round(self.window_height * self.display_scale),
        )
        self.window = pygame.display.set_mode(display_size)
        self.screen = pygame.Surface(
            (self.window_width, self.window_height)).convert()

    # -----------------------------------------------------
    # GENERAL HELPERS
    # -----------------------------------------------------

    def text(self, value, x, y, color=CREAM, font=None):
        surface = (font or self.font).render(
            str(value), True, color
        )
        self.screen.blit(surface, (x, y))

    def tile_position(self, row, col):
        return (
            col * self.cell_size,
            HUD_HEIGHT + row * self.cell_size
        )

    def center_position(self, row, col):
        return (
            col * self.cell_size + self.cell_size // 2,
            HUD_HEIGHT + row * self.cell_size + self.cell_size // 2
        )

    def visual_center(self, prev, current):
        """Pixel centre between the previous and current tile (smooth sliding)."""
        a = self.alpha
        row = prev[0] + (current[0] - prev[0]) * a
        col = prev[1] + (current[1] - prev[1]) * a
        x, y = self.center_position(row, col)
        return round(x), round(y)

    def palette(self):
        return THEMES[self.level_index % len(THEMES)]

    # -----------------------------------------------------
    # GRASS GENERATION
    # -----------------------------------------------------

    def make_grass_details(self):
        details = {}

        for row, line in enumerate(self.env.level["layout"]):
            for col in range(len(line)):

                rng = random.Random(
                    row * 1009 + col * 917 + RANDOM_SEED
                )

                marks = []

                for _ in range(15):
                    marks.append((
                        rng.randint(5, 59),
                        rng.randint(5, 59),
                        rng.choice(["grass", "flower", "stone"]),
                        rng.randint(1, 3)
                    ))

                details[(row, col)] = marks

        return details

    def draw_grass(self, row, col):

        x, y = self.tile_position(row, col)
        p = self.palette()

        pygame.draw.rect(
            self.screen, p["grass"],
            (x, y, self.cell_size, self.cell_size)
        )

        # Natural colour variation
        for dx, dy, kind, radius in self.grass_details[(row, col)]:

            if kind == "grass":

                pygame.draw.line(
                    self.screen,
                    p["grass_light"],
                    (x + dx, y + dy),
                    (x + dx + 3, y + dy - 5),
                    1
                )

            elif kind == "flower":

                if self.level_index == 0:
                    color = (222, 209, 151)
                elif self.level_index == 1:
                    color = (180, 194, 132)
                else:
                    color = (133, 157, 173)

                pygame.draw.circle(
                    self.screen,
                    color,
                    (x + dx, y + dy),
                    1
                )

            else:

                pygame.draw.circle(
                    self.screen,
                    p["grass_dark"],
                    (x + dx, y + dy),
                    radius
                )

        # Small grass patches
        pygame.draw.line(
            self.screen,
            p["grass_light"],
            (x + 12, y + 48),
            (x + 15, y + 43),
            2
        )

        pygame.draw.line(
            self.screen,
            p["grass_light"],
            (x + 17, y + 49),
            (x + 20, y + 44),
            2
        )

        # Subtle tile edges
        pygame.draw.line(
            self.screen,
            p["grass_dark"],
            (x, y + self.cell_size - 1),
            (x + self.cell_size, y + self.cell_size - 1),
            1
        )

    # -----------------------------------------------------
    # STONE WALLS
    # -----------------------------------------------------

    def draw_wall(self, row, col):

        x, y = self.tile_position(row, col)
        p = self.palette()

        # Wall base
        pygame.draw.rect(
            self.screen,
            p["wall_dark"],
            (x, y, self.cell_size, self.cell_size)
        )

        # Four stone blocks with staggered joints
        blocks = [
            (x + 3, y + 3, 28, 17),
            (x + 33, y + 3, 28, 17),
            (x + 3, y + 23, 18, 17),
            (x + 23, y + 23, 38, 17),
            (x + 3, y + 43, 28, 17),
            (x + 33, y + 43, 28, 17),
        ]

        for bx, by, bw, bh in blocks:

            pygame.draw.rect(
                self.screen,
                p["wall"],
                (bx, by, bw, bh),
                border_radius=3
            )

            # Raised top edge
            pygame.draw.line(
                self.screen,
                p["wall_light"],
                (bx + 3, by + 2),
                (bx + bw - 4, by + 2),
                2
            )

            # Dark bottom edge
            pygame.draw.line(
                self.screen,
                p["wall_dark"],
                (bx + 3, by + bh - 2),
                (bx + bw - 3, by + bh - 2),
                2
            )

        # Stone cracks
        pygame.draw.line(
            self.screen,
            p["wall_dark"],
            (x + 43, y + 27),
            (x + 39, y + 33),
            1
        )

        pygame.draw.line(
            self.screen,
            p["wall_dark"],
            (x + 11, y + 48),
            (x + 15, y + 53),
            1
        )

        # Moss
        if self.level_index > 0:

            moss = (91, 125, 74)

            pygame.draw.line(
                self.screen,
                moss,
                (x + 5, y + 19),
                (x + 15, y + 19),
                2
            )

            pygame.draw.circle(
                self.screen,
                moss,
                (x + 54, y + 40),
                2
            )

    # -----------------------------------------------------
    # SHADOW HELPER
    # -----------------------------------------------------

    def draw_shadow(self, x, y, width=30):

        pygame.draw.ellipse(
            self.screen,
            (34, 57, 39),
            (x - width // 2, y + 13, width, 9)
        )

    # -----------------------------------------------------
    # PLAYER CHARACTER
    # -----------------------------------------------------

    def draw_player(self, center):

        x, y = center

        bob = math.sin(self.time * 0.006) * 1.5
        step = math.sin(self.time * 0.012) * 2

        y = int(y + bob)

        self.draw_shadow(x, y)

        # Backpack
        pygame.draw.rect(
            self.screen,
            (111, 67, 37),
            (x + 8, y - 7, 11, 17),
            border_radius=4
        )

        pygame.draw.rect(
            self.screen,
            (166, 111, 58),
            (x + 10, y - 5, 6, 9),
            border_radius=2
        )

        # Legs
        pygame.draw.line(
            self.screen,
            (48, 47, 43),
            (x - 5, y + 8),
            (x - 7 - step, y + 16),
            5
        )

        pygame.draw.line(
            self.screen,
            (48, 47, 43),
            (x + 5, y + 8),
            (x + 7 + step, y + 16),
            5
        )

        # Boots
        pygame.draw.ellipse(
            self.screen,
            (58, 39, 29),
            (x - 13 - step, y + 12, 10, 6)
        )

        pygame.draw.ellipse(
            self.screen,
            (58, 39, 29),
            (x + 3 + step, y + 12, 10, 6)
        )

        # Arms
        pygame.draw.line(
            self.screen,
            (221, 166, 119),
            (x - 10, y - 4),
            (x - 14, y + 6 + step),
            5
        )

        pygame.draw.line(
            self.screen,
            (221, 166, 119),
            (x + 10, y - 4),
            (x + 14, y + 6 - step),
            5
        )

        # Green tunic
        pygame.draw.ellipse(
            self.screen,
            (36, 99, 67),
            (x - 12, y - 9, 24, 24)
        )

        pygame.draw.ellipse(
            self.screen,
            (66, 148, 91),
            (x - 10, y - 9, 20, 17)
        )

        # Belt
        pygame.draw.line(
            self.screen,
            (113, 76, 42),
            (x - 9, y + 5),
            (x + 9, y + 5),
            3
        )

        pygame.draw.rect(
            self.screen,
            GOLD,
            (x - 2, y + 3, 5, 5),
            border_radius=1
        )

        # Neck
        pygame.draw.rect(
            self.screen,
            (218, 158, 113),
            (x - 4, y - 14, 8, 8)
        )

        # Face
        pygame.draw.ellipse(
            self.screen,
            (235, 184, 139),
            (x - 9, y - 27, 18, 19)
        )

        # Hair
        pygame.draw.arc(
            self.screen,
            (66, 43, 29),
            (x - 10, y - 29, 20, 18),
            math.pi,
            math.tau,
            6
        )

        pygame.draw.polygon(
            self.screen,
            (66, 43, 29),
            [
                (x - 9, y - 20),
                (x - 7, y - 28),
                (x + 2, y - 29),
                (x + 10, y - 22),
                (x + 5, y - 24),
                (x - 4, y - 23),
            ]
        )

        # Eyes
        pygame.draw.circle(
            self.screen,
            (37, 35, 30),
            (x - 4, y - 17),
            1
        )

        pygame.draw.circle(
            self.screen,
            (37, 35, 30),
            (x + 4, y - 17),
            1
        )

        # Red scarf
        pygame.draw.polygon(
            self.screen,
            (194, 58, 48),
            [
                (x - 8, y - 9),
                (x + 8, y - 9),
                (x + 5, y - 3),
                (x - 5, y - 3)
            ]
        )

        pygame.draw.polygon(
            self.screen,
            (158, 42, 39),
            [
                (x + 4, y - 4),
                (x + 10, y + 5),
                (x + 5, y + 2)
            ]
        )

    # -----------------------------------------------------
    # PATROL GUARD: ARMOURED KNIGHT
    # -----------------------------------------------------

    def draw_patrol(self, center):

        x, y = center

        bob = math.sin(self.time * 0.005 + 2) * 1.2
        y = int(y + bob)

        self.draw_shadow(x, y, 34)

        # Spear
        pygame.draw.line(
            self.screen,
            (105, 68, 39),
            (x + 17, y - 27),
            (x + 17, y + 17),
            4
        )

        pygame.draw.polygon(
            self.screen,
            (211, 216, 221),
            [
                (x + 17, y - 34),
                (x + 10, y - 23),
                (x + 24, y - 23)
            ]
        )

        pygame.draw.line(
            self.screen,
            (244, 246, 238),
            (x + 17, y - 31),
            (x + 17, y - 24),
            1
        )

        # Shield
        pygame.draw.ellipse(
            self.screen,
            (106, 40, 35),
            (x - 21, y - 6, 14, 24)
        )

        pygame.draw.ellipse(
            self.screen,
            (199, 151, 63),
            (x - 19, y - 3, 10, 18),
            2
        )

        pygame.draw.line(
            self.screen,
            (232, 199, 108),
            (x - 14, y - 1),
            (x - 14, y + 12),
            2
        )

        # Boots
        pygame.draw.ellipse(
            self.screen,
            (42, 43, 47),
            (x - 10, y + 10, 9, 7)
        )

        pygame.draw.ellipse(
            self.screen,
            (42, 43, 47),
            (x + 2, y + 10, 9, 7)
        )

        # Armour body
        pygame.draw.ellipse(
            self.screen,
            (63, 78, 100),
            (x - 13, y - 10, 26, 27)
        )

        pygame.draw.ellipse(
            self.screen,
            (143, 158, 177),
            (x - 11, y - 10, 22, 19)
        )

        pygame.draw.polygon(
            self.screen,
            (178, 190, 201),
            [
                (x, y - 8),
                (x - 7, y + 3),
                (x, y + 7),
                (x + 7, y + 3)
            ]
        )

        # Armour emblem
        pygame.draw.circle(
            self.screen,
            (187, 52, 44),
            (x, y + 1),
            4
        )

        pygame.draw.line(
            self.screen,
            GOLD,
            (x, y - 3),
            (x, y + 5),
            2
        )

        # Helmet
        pygame.draw.circle(
            self.screen,
            (188, 198, 207),
            (x, y - 16),
            10
        )

        pygame.draw.rect(
            self.screen,
            (122, 137, 150),
            (x - 9, y - 16, 18, 8),
            border_radius=2
        )

        # Helmet visor
        pygame.draw.line(
            self.screen,
            (39, 48, 57),
            (x - 7, y - 15),
            (x + 7, y - 15),
            3
        )

        # Helmet crest
        pygame.draw.polygon(
            self.screen,
            (185, 48, 43),
            [
                (x, y - 30),
                (x - 5, y - 21),
                (x + 5, y - 21)
            ]
        )

    # -----------------------------------------------------
    # CHASER: MONSTER
    # -----------------------------------------------------

    def draw_chaser(self, center):

        x, y = center

        pulse = math.sin(self.time * 0.007) * 1.5
        y = int(y + pulse)

        self.draw_shadow(x, y, 38)

        # Back spikes
        pygame.draw.polygon(
            self.screen,
            (104, 35, 48),
            [
                (x - 12, y - 7),
                (x - 23, y - 22),
                (x - 19, y - 3)
            ]
        )

        pygame.draw.polygon(
            self.screen,
            (104, 35, 48),
            [
                (x + 12, y - 7),
                (x + 23, y - 22),
                (x + 19, y - 3)
            ]
        )

        # Arms and claws
        pygame.draw.line(
            self.screen,
            (123, 43, 57),
            (x - 12, y + 1),
            (x - 22, y + 12),
            7
        )

        pygame.draw.line(
            self.screen,
            (123, 43, 57),
            (x + 12, y + 1),
            (x + 22, y + 12),
            7
        )

        # Claws
        for side in [-1, 1]:

            pygame.draw.line(
                self.screen,
                (213, 197, 181),
                (x + side * 21, y + 10),
                (x + side * 26, y + 15),
                2
            )

        # Feet
        pygame.draw.ellipse(
            self.screen,
            (66, 27, 48),
            (x - 15, y + 9, 13, 8)
        )

        pygame.draw.ellipse(
            self.screen,
            (66, 27, 48),
            (x + 2, y + 9, 13, 8)
        )

        # Main body
        pygame.draw.ellipse(
            self.screen,
            (111, 35, 67),
            (x - 17, y - 13, 34, 34)
        )

        pygame.draw.ellipse(
            self.screen,
            (166, 51, 91),
            (x - 13, y - 15, 26, 26)
        )

        # Belly
        pygame.draw.ellipse(
            self.screen,
            (190, 85, 112),
            (x - 9, y - 2, 18, 14)
        )

        # Horns
        pygame.draw.polygon(
            self.screen,
            (49, 34, 51),
            [
                (x - 11, y - 12),
                (x - 21, y - 32),
                (x - 4, y - 20)
            ]
        )

        pygame.draw.polygon(
            self.screen,
            (49, 34, 51),
            [
                (x + 11, y - 12),
                (x + 21, y - 32),
                (x + 4, y - 20)
            ]
        )

        # Horn highlights
        pygame.draw.line(
            self.screen,
            (166, 139, 144),
            (x - 17, y - 26),
            (x - 9, y - 17),
            2
        )

        pygame.draw.line(
            self.screen,
            (166, 139, 144),
            (x + 17, y - 26),
            (x + 9, y - 17),
            2
        )

        # Glowing eyes
        pygame.draw.circle(
            self.screen,
            (255, 75, 45),
            (x - 6, y - 6),
            4
        )

        pygame.draw.circle(
            self.screen,
            (255, 220, 132),
            (x - 6, y - 6),
            1
        )

        pygame.draw.circle(
            self.screen,
            (255, 75, 45),
            (x + 6, y - 6),
            4
        )

        pygame.draw.circle(
            self.screen,
            (255, 220, 132),
            (x + 6, y - 6),
            1
        )

        # Mouth
        pygame.draw.arc(
            self.screen,
            (46, 17, 32),
            (x - 7, y - 1, 14, 11),
            0,
            math.pi,
            2
        )

        # Teeth
        pygame.draw.polygon(
            self.screen,
            (240, 226, 207),
            [
                (x - 4, y + 5),
                (x - 1, y + 5),
                (x - 3, y + 9)
            ]
        )

        pygame.draw.polygon(
            self.screen,
            (240, 226, 207),
            [
                (x + 2, y + 5),
                (x + 5, y + 5),
                (x + 3, y + 9)
            ]
        )

    # -----------------------------------------------------
    # COINS
    # -----------------------------------------------------

    def draw_coin(self, center):

        x, y = center

        float_y = math.sin(self.time * 0.004 + x) * 3
        y = int(y + float_y)

        pygame.draw.ellipse(
            self.screen,
            (43, 81, 45),
            (x - 11, y + 11, 22, 6)
        )

        pygame.draw.circle(
            self.screen,
            (153, 104, 23),
            (x, y),
            11
        )

        pygame.draw.circle(
            self.screen,
            GOLD,
            (x, y - 1),
            9
        )

        pygame.draw.circle(
            self.screen,
            (255, 235, 158),
            (x - 3, y - 4),
            3
        )

        pygame.draw.line(
            self.screen,
            (188, 125, 22),
            (x, y - 5),
            (x, y + 5),
            2
        )

    # -----------------------------------------------------
    # EXIT
    # -----------------------------------------------------

    def draw_exit(self, row, col):

        x, y = self.tile_position(row, col)

        pygame.draw.ellipse(
            self.screen,
            (39, 70, 44),
            (x + 7, y + 51, 50, 9)
        )

        # Outer stone arch
        pygame.draw.rect(
            self.screen,
            (62, 53, 45),
            (x + 10, y + 7, 44, 53),
            border_radius=15
        )

        pygame.draw.rect(
            self.screen,
            (182, 146, 82),
            (x + 14, y + 11, 36, 49),
            border_radius=13
        )

        # Dark doorway
        pygame.draw.rect(
            self.screen,
            (30, 44, 39),
            (x + 19, y + 19, 26, 40),
            border_radius=10
        )

        # Door wooden panels
        pygame.draw.line(
            self.screen,
            (94, 75, 48),
            (x + 25, y + 25),
            (x + 25, y + 53),
            2
        )

        pygame.draw.line(
            self.screen,
            (94, 75, 48),
            (x + 38, y + 25),
            (x + 38, y + 53),
            2
        )

        # Handle
        pygame.draw.circle(
            self.screen,
            GOLD,
            (x + 39, y + 41),
            3
        )

        # Arch light
        pygame.draw.arc(
            self.screen,
            (232, 201, 131),
            (x + 15, y + 11, 34, 35),
            math.pi,
            math.tau,
            2
        )

    # -----------------------------------------------------
    # HUD
    # -----------------------------------------------------

    def draw_hud(self):

        p = self.palette()

        pygame.draw.rect(
            self.screen,
            p["hud"],
            (0, 0, self.window_width, HUD_HEIGHT)
        )

        pygame.draw.line(
            self.screen,
            p["accent"],
            (0, HUD_HEIGHT - 2),
            (self.window_width, HUD_HEIGHT - 2),
            2
        )

        info = self.env._info()

        self.text(
            "MAZE WORLD",
            16, 8,
            p["accent"],
            self.small_font
        )

        self.text(
            f"SEED {self.seed}   TICK {self.env.steps}",
            self.window_width - 170, 8,
            (187, 202, 178),
            self.small_font
        )

        self.text(
            self.env.level["name"],
            16, 27,
            CREAM,
            self.title_font
        )

        self.text(
            f"LEVEL {self.level_index + 1}",
            17, 57,
            (187, 202, 178),
            self.small_font
        )

        self.text(
            f"COINS  {info['coins_collected']}/{len(self.env.level['coins'])}",
            150, 58,
            GOLD,
            self.small_font
        )

        elapsed = self.env.steps * TICK_MS / 1000
        limit = self.env.max_steps * TICK_MS / 1000
        self.text(
            f"TIME  {elapsed:.1f}/{limit:.0f}s",
            280, 58,
            (217, 227, 210),
            self.small_font
        )

        self.text(
            "WASD / ARROWS: MOVE     SPACE: WAIT",
            16, 77,
            (178, 194, 177),
            self.small_font
        )

        self.text(
            "R: RESTART  N: NEW SEED  P: PAUSE  ESC: QUIT",
            250, 77,
            (178, 194, 177),
            self.small_font
        )

    # -----------------------------------------------------
    # OVERLAY
    # -----------------------------------------------------

    def draw_overlay(self, title, hint):

        overlay = pygame.Surface(
            (self.window_width, self.window_height),
            pygame.SRCALPHA
        )

        overlay.fill((10, 15, 19, 190))

        self.screen.blit(overlay, (0, 0))

        title_surface = self.title_font.render(
            title, True, CREAM
        )

        self.screen.blit(
            title_surface,
            title_surface.get_rect(
                center=(
                    self.window_width // 2,
                    self.window_height // 2
                )
            )
        )

        hint_surface = self.small_font.render(
            hint,
            True,
            (210, 224, 202)
        )

        self.screen.blit(
            hint_surface,
            hint_surface.get_rect(
                center=(
                    self.window_width // 2,
                    self.window_height // 2 + 35
                )
            )
        )

    # -----------------------------------------------------
    # MAIN DRAW
    # -----------------------------------------------------

    def draw(self):

        self.time = pygame.time.get_ticks()

        self.screen.fill(INK)

        self.draw_hud()

        # Environment
        for row, line in enumerate(self.env.level["layout"]):

            for col, cell in enumerate(line):

                if cell == "#":
                    self.draw_wall(row, col)
                else:
                    self.draw_grass(row, col)

        # Exit
        erow, ecol = self.env.level["exit"]
        self.draw_exit(erow, ecol)

        # Coins
        for row, col in self.env.coins_remaining:

            self.draw_coin(
                self.center_position(row, col)
            )

        # Enemies (slide smoothly from their previous tile)
        for enemy, prev_pos in zip(self.env.enemies, self.prev_enemies):

            center = self.visual_center(prev_pos, enemy["pos"])

            if enemy["type"] == "patrol":
                self.draw_patrol(center)
            else:
                self.draw_chaser(center)

        # Player
        self.draw_player(
            self.visual_center(self.prev_player, self.env.player)
        )

        # Overlays
        if self.env.terminated or self.env.truncated:

            result = {
                "success": "LEVEL COMPLETE!",
                "caught": "CAUGHT BY A GUARD!",
                "timeout": "TIME LIMIT REACHED",
            }.get(self.env.outcome, "GAME OVER")

            self.draw_overlay(
                result,
                "Press R to restart, N for a new seed, or 1-3 to change level"
            )

        elif self.awaiting_start:

            self.draw_overlay(
                "GET READY",
                "Press a move key or SPACE to start - the clock keeps running even if you stand still"
            )

        elif self.paused:

            self.draw_overlay("PAUSED", "Press P to resume")

        self.present()

    def present(self):
        if self.display_scale == 1.0:
            self.window.blit(self.screen, (0, 0))
        else:
            pygame.transform.smoothscale(
                self.screen, self.window.get_size(), self.window)
        pygame.display.flip()

    # -----------------------------------------------------
    # SIMULATION CLOCK
    # -----------------------------------------------------

    def sync_visuals(self):
        """Snap drawing positions to the current simulation state."""
        self.prev_player = self.env.player
        self.prev_enemies = [e["pos"] for e in self.env.enemies]
        self.alpha = 1.0

    def reset_clock(self):
        """Back to the 'get ready' state after a restart or level change."""
        self.accumulator = 0.0
        self.paused = True
        self.awaiting_start = True
        self.queued_action = None
        self.move_cooldown = 0
        self.sync_visuals()

    def start_clock(self):
        if self.awaiting_start:
            self.awaiting_start = False
            self.paused = False

    def held_action(self):
        pressed = pygame.key.get_pressed()
        for key, action in KEY_TO_ACTION.items():
            if pressed[key]:
                return action
        return None

    def next_action(self):
        """Choose the action for this tick: queued press, held key, or WAIT."""
        if self.move_cooldown > 0:
            # Human move rate limit. A key pressed meanwhile stays queued.
            self.move_cooldown -= 1
            return WAIT

        action = self.queued_action
        self.queued_action = None

        if action is None:
            action = self.held_action()
        if action is None:
            action = WAIT

        if action != WAIT:
            self.move_cooldown = HUMAN_MOVE_COOLDOWN_TICKS - 1
        return action

    def tick(self):
        """Advance the simulation by exactly one tick."""
        self.prev_player = self.env.player
        self.prev_enemies = [e["pos"] for e in self.env.enemies]
        self.env.step(self.next_action())

    def update(self, dt_ms):
        """Turn real elapsed time into fixed 100 ms simulation ticks."""
        finished = self.env.terminated or self.env.truncated

        if self.paused or finished:
            self.accumulator = 0.0
            self.alpha = 1.0
            return

        self.accumulator += min(dt_ms, MAX_FRAME_MS)

        while self.accumulator >= TICK_MS:
            self.accumulator -= TICK_MS
            self.tick()
            if self.env.terminated or self.env.truncated:
                self.accumulator = 0.0
                self.alpha = 1.0
                return

        self.alpha = self.accumulator / TICK_MS

    # -----------------------------------------------------
    # GAME CONTROLS
    # -----------------------------------------------------

    def restart(self):

        self.env.reset(seed=self.seed)
        self.reset_clock()

    def new_seed(self):

        self.seed = random.randrange(1, 10_000)
        self.restart()

    def change_level(self, index):

        self.level_index = index

        self.env = MazeEnv(
            index,
            seed=self.seed,
            **self.env_kwargs
        )
        self._set_canvas_size()
        self.grass_details = self.make_grass_details()
        self.reset_clock()

    def handle_events(self):

        for event in pygame.event.get():

            if event.type == pygame.QUIT:
                self.running = False

            elif event.type == pygame.KEYDOWN:

                if event.key == pygame.K_ESCAPE:
                    self.running = False

                elif event.key == pygame.K_r:
                    self.restart()

                elif event.key == pygame.K_n:
                    self.new_seed()

                elif event.key == pygame.K_p:
                    if not self.awaiting_start:
                        self.paused = not self.paused

                elif event.key in (
                    pygame.K_1,
                    pygame.K_2,
                    pygame.K_3
                ):
                    self.change_level(event.key - pygame.K_1)

                elif event.key in KEY_TO_ACTION:

                    if not (
                        self.env.terminated
                        or self.env.truncated
                        or (self.paused and not self.awaiting_start)
                    ):
                        self.queued_action = KEY_TO_ACTION[event.key]
                        self.start_clock()

    def run(self):

        while self.running:

            dt_ms = self.clock.tick(FPS)

            self.handle_events()
            self.update(dt_ms)
            self.draw()

        pygame.quit()
        sys.exit()


if __name__ == "__main__":
    import argparse

    from poe.big_levels import register
    from version_args import add_version_args, resolve_env_kwargs

    register()
    parser = argparse.ArgumentParser(description="Maze World (human player)")
    add_version_args(parser, default="v1")
    parser.add_argument(
        "--level",
        choices=tuple(level["name"] for level in LEVELS),
        default=LEVELS[0]["name"],
        help="level name (includes Fresh20x2x2)",
    )
    cli_args = parser.parse_args()
    cli_kwargs, cli_version = resolve_env_kwargs(cli_args)
    print("game version:", cli_version)
    level_index = next(
        index for index, level in enumerate(LEVELS)
        if level["name"] == cli_args.level
    )
    print("level:", cli_args.level)
    MazeGame(env_kwargs=cli_kwargs, level_index=level_index).run()