"""Watch any agent play in the pygame window (reuses game.py's drawing code).

Run from the maze_world directory, for example:
    python -m learning.watch_agent --agent true_dynamics --level 1 --seed 10003 --speed 5
    python -m learning.watch_agent --agent wm_rule --level 2 --seed 10010
    python -m learning.watch_agent --agent wm_rule --level 2 --panel bottom --scale 0.7

The viewer plays the game (its environment settings are fixed; there is no game flag).
Agents: random, astar, q_learning (the Q agent of the level), true_dynamics (K clone futures per
action), wm_rule and wm_v2_or_rule (world model uniform_ce_all_e30_game2 + reward head
reward_done_v2_game2, detector rule or "v2_or_rule"). The planners use the parameters (alpha, beta,
alpha_c, K) tuned for the game in results/planner_params_game.json (the "world_model" entry for
both world-model agents, the "true_dynamics" entry for true_dynamics); --alpha, --beta, --alpha-c
and --samples override single values. The panel shows the models and the parameters.

Keys: SPACE pause / resume, RIGHT one step while paused, R restart the same seed, ESC quit.
The mouse is not used.

Layout (--panel)
  right (default)  the info panel is a column to the RIGHT of the maze, as tall as the maze,
                   so the text can be large. Logical canvas: (640 + SIDE_PANEL_WIDTH) x 732.
  bottom           the panel is a strip below the maze (the earlier layout), 640 x (732 + panel).

Window size (--scale)
  Everything is drawn to an off-screen canvas of the logical size and each frame is scaled
  with pygame.transform.smoothscale to the real window. --scale auto (default) reads the
  desktop size before the window is created and takes the largest scale <= 1.0 for which
  the canvas fits BOTH the width (90% of the screen width) and the height (90% of the screen
  height minus 80 px for the title bar). --scale 1.0 is full size; any other number is used
  as given. Font sizes grow as the scale shrinks so that the on-screen size stays readable.

On screen
  * panel for --agent q_learning: the Q-values of the current state (greedy action marked,
    "tied best" on ties), whether the state is in the Q-table (if not, the agent defaults to
    UP), the guards inside the agent's guard radius as offsets from the player (what the state
    key contains; Q-values and guards describe the state the agent acted in, i.e. BEFORE the
    step, while the maze shows the positions after it), the training facts from q_learning_level{N}.json, and the actual outcome.
    There is no world model, so there is no predicted-vs-actual block.
  * panel: for planner agents, the score of each of the 5 actions with the chosen one marked
    and the decision time. For world-model agents also a PREDICTED vs ACTUAL block (player,
    patrol, chaser and outcome, compared per type), the running count of correct predictions,
    and a legend for the faint rings drawn on the maze (predicted cells of the chosen action:
    blue player, orange patrol, red chaser). Key controls are listed at the bottom.
  * at the end of the episode a banner replaces the HUD with the outcome (success, caught by
    a patrol or chaser, timeout).

--screenshot FILE.png runs a few steps, saves the real window to FILE and exits; with
SDL_VIDEODRIVER=dummy no window opens. Use it to check the layout at a given --scale.

Checks against results/planner_comparison_game.json (headless, no window opens):
  --check-recorded N   replays the first N recorded episodes per level of wm_rule, wm_v2_or_rule
                       and true_dynamics (--check-agents to change) through this viewer's own code
                       and compares outcome and number of steps with the recording; also checks
                       how the reward head's classes are decoded.
  --demo-seeds         prints, per level, seeds where wm_rule won, where it lost to the chaser,
                       and where it lost but q_learning and true_dynamics both won.

game.py is not modified; this file subclasses MazeGame and only adds the viewer logic.
"""

import argparse
import json
import math
import os
import time

import pygame

from environment import MazeEnv
from game import FPS, INK, MAX_FRAME_MS, MazeGame
from game_config import CELL_SIZE, HUD_HEIGHT, LEVELS, TICK_MS, WINDOW_HEIGHT, WINDOW_WIDTH
from learning.results_io import RESULTS_DIR
from learning.viewer_agents import (
    ACTION_NAMES, AGENT_NAMES, actual_outcome, build_agent, compare_prediction, game_env_kwargs,
    guard_types_for_prediction, load_game_params, outcome_title)

CREAM = (244, 237, 214)
GOLD = (255, 207, 82)
GREEN = (140, 220, 140)
RED = (240, 110, 110)
MUTED = (178, 194, 177)
PLAYER_RING = (75, 190, 255)
PATROL_RING = (255, 174, 66)
CHASER_RING = (242, 83, 100)
OUTCOME_COLORS = {"success": (60, 140, 80), "caught": (150, 50, 55), "timeout": (130, 110, 50)}

# --- window fitting ---------------------------------------------------------------------
TITLE_BAR_PX = 80            # allowance for the window's title bar and borders
SCREEN_FRACTION = 0.9        # the window may use this share of the screen width / height
MIN_SCALE = 0.35
SIDE_PANEL_WIDTH = 460       # logical width of the right-hand panel

# --- HUD fonts and the bottom panel (as before): on-screen size targets ------------------
TARGET_SMALL_PX = 11.5
TARGET_BODY_PX = 14.0
TARGET_TITLE_PX = 17.0
SMALL_RANGE, BODY_RANGE, TITLE_RANGE = (12, 17), (16, 21), (23, 27)
PAD = 6
PANEL_MIN = 128              # bottom panel height of the original viewer
RIGHT_X = 232                # bottom panel: scores left, prediction comparison right

# --- side panel fonts ---------------------------------------------------------------------
# The panel uses the largest font (up to SIDE_MAX_PX on screen) for which both the widest
# comparison row fits the panel width and all sections fit the panel height. The smallest
# size tried first is the one that gives SIDE_MIN_PX on screen (13 px requested); the search
# only goes below that if nothing larger fits, e.g. on very small screens.
SIDE_MAX_PX = 17.0
SIDE_MIN_PX = 13.5
SIDE_LOGICAL_LIMITS = (14, 26)
SIDE_MARGIN = 18

_FONT_CACHE = {}


def get_font(name, size, bold=False):
    key = (name, size, bold)
    if key not in _FONT_CACHE:
        _FONT_CACHE[key] = pygame.font.SysFont(name, size, bold=bold)
    return _FONT_CACHE[key]


def fonts_for(scale):
    """HUD / bottom-panel font sizes (logical px) near the on-screen targets at this scale."""
    def pick(target, limits):
        return max(limits[0], min(limits[1], math.ceil(target / scale)))
    return {"small": pick(TARGET_SMALL_PX, SMALL_RANGE),
            "body": pick(TARGET_BODY_PX, BODY_RANGE),
            "title": pick(TARGET_TITLE_PX, TITLE_RANGE)}


def wrap_text(text, font, max_width):
    """Greedy word wrap. Leading spaces of the text are kept on the first line."""
    indent = len(text) - len(text.lstrip(" "))
    words = text.split()
    if not words:
        return [text]
    lines, current = [], " " * indent + words[0]
    for word in words[1:]:
        trial = current + " " + word
        if font.size(trial)[0] <= max_width:
            current = trial
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def cells_text(cells):
    return " ".join(f"({r},{c})" for r, c in cells)


def comparison_rows(c):
    """[(label, predicted text, actual text, ok)] for player, each guard type present, outcome."""
    rows = [("player", cells_text([c["pred_player"]]), cells_text([c["actual_player"]]),
             c["player_ok"])]
    for kind in ("patrol", "chaser"):
        d = c["by_type"].get(kind)
        if d:
            rows.append((kind, cells_text(d["pred"]), cells_text(d["actual"]), d["ok"]))
    rows.append(("outcome", c["pred_outcome"], c["actual_outcome"],
                 c["pred_outcome"] == c["actual_outcome"]))
    return rows


def counts_text(counts, kinds):
    n = counts["steps"]
    parts = [f"player {counts['player_ok']}/{n}", f"patrol {counts['patrol_ok']}/{n}"]
    if "chaser" in kinds:
        parts.append(f"chaser {counts['chaser_ok']}/{n}")
    return "correct: " + "  ".join(parts)


# ------------------------------------------------------------------------------------------
# Bottom-panel measurements (the earlier layout)
# ------------------------------------------------------------------------------------------
PANEL_TITLE = "rings = predicted: blue player, orange patrol, red chaser"
WORST_CASE_RIGHT = [
    PANEL_TITLE,
    "player  pred (9,9)  actual (9,9)  MISS",
    "patrol  pred (9,9) (9,9)  actual (9,9) (9,9)  MISS",
    "chaser  pred (9,9)  actual (9,9)  MISS",
    "outcome pred continue  actual continue  MISS",
    "correct: player 999/999  patrol 999/999  chaser 999/999",
]
HINT_TEXT = "SPACE pause/resume   RIGHT step (paused)   R restart   ESC quit"
NO_MODEL_TEXT = "No world model: picks the action with the highest learned value"
Q_WORST_CASE_RIGHT = [
    "state seen in training: no (defaults to UP)",
    NO_MODEL_TEXT,
    "outcome actual continue",
]


WORST_CASE_INFO = ("world model: uniform_ce_all_e30_game2 | reward head: reward_done_v2_game2 | "
                   "detector: v2_or_rule | alpha 0.05   beta 0.25   alpha_c 0.05")


def panel_height_for(scale, kind="default", map_width=WINDOW_WIDTH):
    """Logical height of the BOTTOM panel that holds the worst-case text at this scale.
    kind "q" measures the Q-learning texts instead of the prediction block; kind "planner" adds
    the lines with the models and parameters under the action scores."""
    sizes = fonts_for(scale)
    small, body = get_font("arial", sizes["small"]), get_font("arial", sizes["body"], True)
    line = small.get_linesize() + 1
    worst = Q_WORST_CASE_RIGHT if kind == "q" else WORST_CASE_RIGHT
    right_width = map_width - RIGHT_X - 12
    right = sum(len(wrap_text(t, small, right_width)) for t in worst) * line
    left = body.get_linesize() + 5 * line
    if kind == "planner":
        left += len(wrap_text(WORST_CASE_INFO, small, RIGHT_X - PAD - 16)) * line
    hint = len(wrap_text(HINT_TEXT, small, map_width - 2 * PAD)) * line
    return max(PANEL_MIN, PAD + max(left, right) + 4 + hint + PAD)


# ------------------------------------------------------------------------------------------
# Side-panel measurements
# ------------------------------------------------------------------------------------------
def _side_layout_at(size):
    """Fonts, row height and table columns of the side panel for one font size."""
    inner = SIDE_PANEL_WIDTH - 2 * SIDE_MARGIN
    gap = 12
    small = get_font("arial", size)
    body = get_font("arial", round(size * 1.2), True)
    head = get_font("arial", round(size * 1.5), True)
    label_w = max(small.size(t)[0] for t in ("player", "patrol", "chaser", "outcome"))
    status_w = small.size("MISS")[0]
    cell_w = (inner - label_w - status_w - 3 * gap) // 2
    widest = max(small.size("actual (9,9) (9,9)")[0], small.size("actual continue")[0],
                 small.size("pred (9,9) (9,9)")[0])
    return {"size": size, "small": small, "body": body, "head": head, "gap": gap,
            "row_h": round(small.get_linesize() * 1.3), "width_ok": widest <= cell_w,
            "label_x": SIDE_MARGIN, "pred_x": SIDE_MARGIN + label_w + gap,
            "actual_x": SIDE_MARGIN + label_w + gap + cell_w + gap,
            "status_x": SIDE_MARGIN + label_w + 2 * gap + 2 * cell_w + gap}


def side_sizes(scale):
    """Candidate font sizes (logical px) for the side panel, largest first: on-screen size at
    most SIDE_MAX_PX, at least SIDE_LOGICAL_LIMITS[0] logical px, down to 12 px. The viewer
    takes the first whose widest table row fits the width AND whose measured content fits
    the panel height (AgentViewer.fit_side_layout)."""
    hi = max(SIDE_LOGICAL_LIMITS[0], min(SIDE_LOGICAL_LIMITS[1], math.floor(SIDE_MAX_PX / scale)))
    return list(range(hi, 11, -1))


def map_canvas_size(level):
    layout = LEVELS[level]["layout"]
    return len(layout[0]) * CELL_SIZE, HUD_HEIGHT + len(layout) * CELL_SIZE


def canvas_size_for(panel, scale, kind="default", map_width=WINDOW_WIDTH,
                    map_height=WINDOW_HEIGHT):
    if panel == "right":
        return (map_width + SIDE_PANEL_WIDTH, map_height)
    return (map_width, map_height + panel_height_for(scale, kind, map_width))


def choose_scale(requested, screen_width, screen_height, panel, kind="default",
                 map_width=WINDOW_WIDTH, map_height=WINDOW_HEIGHT):
    """requested: 'auto' or a number. Auto = the largest scale <= 1.0 for which the canvas
    fits within SCREEN_FRACTION of the screen width and (SCREEN_FRACTION of the screen
    height minus the title-bar allowance)."""
    if requested != "auto":
        return float(requested)
    budget_w = SCREEN_FRACTION * screen_width
    budget_h = SCREEN_FRACTION * screen_height - TITLE_BAR_PX
    scale = 1.0
    while scale > MIN_SCALE:
        w, h = canvas_size_for(panel, scale, kind, map_width, map_height)
        if w * scale <= budget_w and h * scale <= budget_h:
            return round(scale, 2)
        scale = round(scale - 0.01, 2)
    return MIN_SCALE


class AgentViewer(MazeGame):

    def __init__(self, agent, level, seed, speed, scale=1.0, panel="right", env_kwargs=None):
        env_kwargs = dict(env_kwargs) if env_kwargs else game_env_kwargs()
        super().__init__(env_kwargs=env_kwargs, level_index=level, create_display=False)
        self.scale = scale
        self.panel = panel
        sizes = fonts_for(scale)
        self.small_font = get_font("arial", sizes["small"])
        self.font = get_font("arial", sizes["body"], True)
        self.title_font = get_font("georgia", sizes["title"], True)
        self.kind = "q" if agent.is_q else "planner" if agent.info_lines() else "default"
        self.side = None
        self.right_width = self.window_width - RIGHT_X - 12
        self.panel_height = (
            panel_height_for(scale, self.kind, self.window_width) if panel == "bottom" else 0
        )
        self.canvas_size = canvas_size_for(
            panel, scale, self.kind, self.window_width, self.window_height)
        self.window_size = (round(self.canvas_size[0] * scale), round(self.canvas_size[1] * scale))
        self.window = pygame.display.set_mode(self.window_size)
        self.game_info = {"patrol_random_p": env_kwargs.get("patrol_random_p", 0.0),
                          "coin_reward": env_kwargs.get("coin_reward", 1.0)}
        pygame.display.set_caption(f"Maze World | watching {agent.name}")
        # Every game.py draw_* method draws to self.screen: point it at the off-screen canvas.
        self.canvas = pygame.Surface(self.canvas_size).convert()
        self.screen = self.canvas

        self.viewed = agent
        self.level_index = level
        self.seed = seed
        self.speed = speed
        self.step_ms = 1000.0 / speed
        self.env = MazeEnv(level, seed=seed, **self.env_kwargs)
        self.guard_kinds = guard_types_for_prediction(level)
        self.paused = True
        self.started = False
        self.last = None
        self.pred_counts = self.new_counts()
        self.sync_visuals()
        if panel == "right":
            self.side = self.fit_side_layout()

    @staticmethod
    def new_counts():
        return {"steps": 0, "player_ok": 0, "patrol_ok": 0, "chaser_ok": 0, "guards_ok": 0}

    # ------------------------------------------------------------------
    # Simulation
    # ------------------------------------------------------------------
    def finished(self):
        return self.env.terminated or self.env.truncated

    def do_step(self):
        """The agent chooses an action and the real environment advances one tick."""
        if self.finished():
            return
        self.prev_player = self.env.player
        self.prev_enemies = [e["pos"] for e in self.env.enemies]
        q_info = self.viewed.q_state(self.env) if self.viewed.is_q else None   # state BEFORE the step
        t0 = time.perf_counter()
        action, scores, steps = self.viewed.decide(self.env)
        decision_ms = 1000.0 * (time.perf_counter() - t0)
        tick = self.env.steps
        self.env.step(action)
        self.last = {"tick": tick, "action": action, "scores": scores,
                     "decision_ms": decision_ms, "comparison": None, "q": q_info,
                     "actual_outcome": actual_outcome(self.env)}
        if steps is not None and self.viewed.has_prediction:
            chosen = steps[action]
            c = compare_prediction(chosen, self.env)
            self.last["comparison"], self.last["pred_step"] = c, chosen
            n = self.pred_counts
            n["steps"] += 1
            n["player_ok"] += c["player_ok"]
            n["guards_ok"] += c["guards_ok"]
            for kind, d in c["by_type"].items():
                n[f"{kind}_ok"] += d["ok"]

    def restart(self):
        self.env.reset(seed=self.seed)
        self.viewed.reset()
        self.last = None
        self.pred_counts = self.new_counts()
        self.paused, self.started = True, False
        self.accumulator = 0.0
        self.sync_visuals()

    def toggle_pause(self):
        self.started = True
        self.paused = not self.paused

    def update(self, dt_ms):
        if self.paused or self.finished():
            self.accumulator = 0.0
            self.alpha = 1.0
            return
        self.accumulator += min(dt_ms, MAX_FRAME_MS)
        while self.accumulator >= self.step_ms and not self.finished():
            self.accumulator -= self.step_ms
            self.do_step()
        self.alpha = 1.0 if self.finished() else min(1.0, self.accumulator / self.step_ms)

    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.running = False
                elif event.key == pygame.K_r:
                    self.restart()
                elif event.key == pygame.K_SPACE:
                    if not self.finished():
                        self.toggle_pause()
                elif event.key == pygame.K_RIGHT:
                    if self.paused and not self.finished():
                        self.started = True
                        self.do_step()
                        self.alpha = 1.0

    # ------------------------------------------------------------------
    # Drawing on the logical canvas (game.py's draw_* methods draw the maze and the sprites)
    # ------------------------------------------------------------------
    def text_width(self, value, font):
        return font.size(str(value))[0]

    def draw_hud(self):
        """Own HUD layout (the maze-wide strip at the top): the same information as game.py's,
        laid out with measured widths so larger fonts at small scales still fit."""
        p = self.palette()
        pygame.draw.rect(self.screen, p["hud"], (0, 0, self.window_width, HUD_HEIGHT))
        pygame.draw.line(self.screen, p["accent"], (0, HUD_HEIGHT - 2),
                         (self.window_width, HUD_HEIGHT - 2), 2)
        if self.finished():
            self.draw_outcome_banner()
            return
        small = self.small_font
        small_h = small.get_linesize()

        state = "PAUSED" if self.paused else "RUNNING"
        self.text(f"{self.viewed.name} | {self.speed:g} steps/s | {state}", 12, 4, GOLD, small)
        right = f"SEED {self.seed}   TICK {self.env.steps}"
        self.text(right, self.window_width - 12 - self.text_width(right, small), 4,
                  (187, 202, 178), small)

        self.text(self.env.level["name"], 12, 4 + small_h, CREAM, self.title_font)

        info = self.env._info()
        y = HUD_HEIGHT - small_h - 7
        x = 12
        for value, color in ((f"LEVEL {self.level_index + 1}", (187, 202, 178)),
                             (f"COINS {info['coins_collected']}/{len(self.env.level['coins'])}", GOLD),
                             (f"TIME {self.env.steps * TICK_MS / 1000:.1f}/"
                              f"{self.env.max_steps * TICK_MS / 1000:.0f}s", (217, 227, 210))):
            self.text(value, x, y, color, small)
            x += self.text_width(value, small) + 22
        if self.panel == "bottom" and self.last is not None:
            ms = f"decision {self.last['decision_ms']:.2f} ms"
            self.text(ms, self.window_width - 12 - self.text_width(ms, small), y,
                      (187, 202, 178), small)

    def draw_outcome_banner(self):
        color = OUTCOME_COLORS.get(self.env.outcome, (90, 90, 90))
        pygame.draw.rect(self.screen, color, (0, 0, self.window_width, HUD_HEIGHT - 2))
        title = self.title_font.render(outcome_title(self.env), True, CREAM)
        self.screen.blit(title, title.get_rect(midtop=(self.window_width // 2, 6)))
        info = self.env._info()
        line = (f"tick {self.env.steps}   return {self.env.total_reward:.2f}   "
                f"coins {info['coins_collected']}/{len(self.env.level['coins'])}   "
                f"seed {self.seed}   |   R: restart   ESC: quit")
        surface = self.small_font.render(line, True, CREAM)
        self.screen.blit(surface, surface.get_rect(
            midtop=(self.window_width // 2, 6 + self.title_font.get_linesize() + 4)))

    def draw_prediction_overlay(self):
        """Faint rings at the cells the world model predicted for the chosen action."""
        if not (self.viewed.has_prediction and self.last and self.last.get("pred_step")):
            return
        step = self.last["pred_step"]
        layer = pygame.Surface((self.window_width, self.window_height), pygame.SRCALPHA)
        rings = [(step.player, PLAYER_RING, 24)]
        for cell, kind in zip(step.guards, self.guard_kinds):
            rings.append((cell, PATROL_RING if kind == "patrol" else CHASER_RING, 18))
        for (row, col), color, radius in rings:
            x, y = self.center_position(row, col)
            pygame.draw.circle(layer, (*color, 45), (x, y), radius)
            pygame.draw.circle(layer, (*color, 150), (x, y), radius, 3)
        self.screen.blit(layer, (0, 0))

    def draw_wrapped(self, value, x, y, color, font, width):
        """Draws word-wrapped text; returns the y below the last line."""
        for line in wrap_text(value, font, width):
            self.text(line, x, y, color, font)
            y += font.get_linesize() + 1
        return y

    # ---------------------------- right-hand panel --------------------------------------
    def side_section(self, title, y):
        """Section title with an underline; returns the y below it."""
        lay = self.side
        x0, margin = self.window_width, SIDE_MARGIN
        accent = self.palette()["accent"]
        self.text(title, x0 + margin, y, accent, lay["small"])
        y += lay["row_h"] - 4
        pygame.draw.line(self.screen, accent, (x0 + margin, y),
                         (x0 + SIDE_PANEL_WIDTH - margin, y), 1)
        return y + 6

    def draw_value_rows(self, values, chosen, y):
        """The 5 action values (planner scores or Q-values), chosen action highlighted.
        Returns the y below the rows."""
        lay = self.side
        small, row_h = lay["small"], lay["row_h"]
        x0, margin = self.window_width, SIDE_MARGIN
        inner = SIDE_PANEL_WIDTH - 2 * margin
        highlight = tuple(min(255, c + 26) for c in self.palette()["hud"])
        best = max(values)
        value_right = x0 + margin + 200
        for a, value in enumerate(values):
            is_chosen = a == chosen
            if is_chosen:
                pygame.draw.rect(self.screen, highlight, (x0 + margin - 8, y - 2, inner + 16, row_h))
            color = GOLD if is_chosen else CREAM
            self.text(">" if is_chosen else " ", x0 + margin, y, color, small)
            self.text(ACTION_NAMES[a], x0 + margin + 22, y, color, small)
            text = f"{value:+.2f}"
            self.text(text, value_right - self.text_width(text, small), y, color, small)
            if not is_chosen and value >= best - 1e-9:
                self.text("tied best", value_right + 14, y, MUTED, small)
            y += row_h
        return y

    def game_text(self):
        g = self.game_info
        return (f"the game: patrols take a random step with probability "
                f"{g['patrol_random_p']:g}, coin reward {g['coin_reward']:g}")

    def draw_agent_section(self, y):
        """Models and parameters of a planner agent (side panel); returns the y below it."""
        lines = self.viewed.info_lines()
        if not lines:
            return y
        lay = self.side
        x0, margin = self.window_width, SIDE_MARGIN
        inner = SIDE_PANEL_WIDTH - 2 * margin
        y = self.side_section("AGENT", y)
        for text in lines:
            y = self.draw_wrapped(text, x0 + margin, y, CREAM, lay["small"], inner)
        y = self.draw_wrapped(self.game_text(), x0 + margin, y, MUTED, lay["small"], inner)
        return y + lay["gap"] // 2

    def draw_q_sections(self, y, chosen):
        """Side-panel sections for the Q-learning agent; returns the y below them."""
        lay = self.side
        small, row_h, gap = lay["small"], lay["row_h"], lay["gap"]
        x0, margin = self.window_width, SIDE_MARGIN
        inner = SIDE_PANEL_WIDTH - 2 * margin
        last, q, training = self.last, self.last["q"], self.viewed.training

        y = self.side_section("Q-VALUES (chosen action marked)", y)
        if q["values"] is not None:
            y = self.draw_value_rows(q["values"], chosen, y)
            self.text("state seen in training: yes", x0 + margin, y, GREEN, small)
            y += row_h
        else:
            y = self.draw_wrapped("state seen in training: no. It is not in the Q-table, so the "
                                  "agent defaults to UP.", x0 + margin, y, RED, small, inner)
        y += gap // 2

        y = self.side_section(f"SEEN BEFORE THE STEP (guards within {q['radius']} cells)", y)
        if q["guards"]:
            for g in q["guards"]:
                y = self.draw_wrapped(f"{g['type']}  offset ({g['dr']:+d},{g['dc']:+d})  {g['state']}",
                                      x0 + margin, y, CREAM, small, inner)
        else:
            self.text("no guard in range", x0 + margin, y, MUTED, small)
            y += row_h
        y += gap // 2

        # Which agent is loaded and the game it plays.
        y = self.side_section("Q AGENT AND THE GAME", y)
        y = self.draw_wrapped("Q agent: the best agent of this level, trained on the game",
                              x0 + margin, y, CREAM, small, inner)
        y = self.draw_wrapped(self.game_text(), x0 + margin, y, GREEN, small, inner)
        y += gap // 2

        if training is None:
            y = self.side_section("TRAINING", y)
            y = self.draw_wrapped(f"training results not found: {self.viewed.training_path}",
                                  x0 + margin, y, MUTED, small, inner)
        else:
            y = self.side_section("TRAINING (Q-learning run of this level)", y)
            for text, color in (
                    (f"trained on level {training['level']}: {training['level_name']}", CREAM),
                    (f"{training['states']:,} states in the Q-table, {training['episodes']:,} "
                     f"training episodes", CREAM),
                    (f"validation success {training['val_first']:.2f} (episode "
                     f"{training['val_first_episode']:,}) -> {training['val_last']:.2f} (episode "
                     f"{training['val_last_episode']:,})", CREAM),
                    (f"{training['which']}; {training['validation_seeds']} validation seeds", MUTED)):
                y = self.draw_wrapped(text, x0 + margin, y, color, small, inner)
        y += gap // 2

        y = self.draw_wrapped(NO_MODEL_TEXT, x0 + margin, y, MUTED, small, inner)
        outcome = last["actual_outcome"]
        self.text("outcome", x0 + lay["label_x"], y, CREAM, small)
        self.text(f"actual {outcome}", x0 + lay["pred_x"], y,
                  GREEN if outcome == "exit" else RED if outcome == "caught" else CREAM, small)
        return y + row_h

    def draw_side_panel(self):
        """Draws the right-hand panel from self.last. Returns (y where the content ends,
        y where the key block starts); the content must end above the key block."""
        lay = self.side
        small, head = lay["small"], lay["head"]
        row_h, gap = lay["row_h"], lay["gap"]
        x0, margin = self.window_width, SIDE_MARGIN
        p = self.palette()
        pygame.draw.rect(
            self.screen, p["hud"], (x0, 0, SIDE_PANEL_WIDTH, self.window_height))
        pygame.draw.line(
            self.screen, p["accent"], (x0, 0), (x0, self.window_height), 2)
        inner = SIDE_PANEL_WIDTH - 2 * margin
        keys_top = self.window_height - 14 - (row_h + 2) - 2 * row_h

        last = self.last
        y = 16
        if last is None:
            self.text("READY", x0 + margin, y, GOLD, head)
            y += head.get_linesize() + 6
            y = self.draw_wrapped("No step taken yet. Press SPACE to start or RIGHT for one step.",
                                  x0 + margin, y, MUTED, small, inner)
        else:
            chosen = last["action"]
            self.text(f"STEP {last['tick']}: {ACTION_NAMES[chosen]}", x0 + margin, y, GOLD, head)
            ms = f"{last['decision_ms']:.2f} ms"
            self.text(ms, x0 + SIDE_PANEL_WIDTH - margin - self.text_width(ms, small),
                      y + head.get_linesize() - small.get_linesize() - 2, MUTED, small)
            y += head.get_linesize() + gap

            if self.viewed.is_q:
                y = self.draw_q_sections(y, chosen)
            else:
                if last["scores"] is not None:
                    y = self.side_section("ACTION SCORES (chosen action marked)", y)
                    y = self.draw_value_rows(last["scores"], chosen, y)
                else:
                    y = self.side_section("ACTION SCORES", y)
                    y = self.draw_wrapped("This agent is not a planner: it does not expose "
                                          "action scores.", x0 + margin, y, MUTED, small, inner)
                y += gap
                y = self.draw_agent_section(y)

                if self.viewed.has_prediction and last["comparison"]:
                    y = self.side_section("PREDICTED vs ACTUAL (chosen action)", y)
                    for label, pred, actual, ok in comparison_rows(last["comparison"]):
                        color = GREEN if ok else RED
                        self.text(label, x0 + lay["label_x"], y, CREAM, small)
                        self.text(f"pred {pred}", x0 + lay["pred_x"], y, color, small)
                        self.text(f"actual {actual}", x0 + lay["actual_x"], y, color, small)
                        self.text("OK" if ok else "MISS", x0 + lay["status_x"], y, color, small)
                        y += row_h
                    y += 4
                    y = self.draw_wrapped(counts_text(self.pred_counts, self.guard_kinds),
                                          x0 + margin, y, MUTED, small, inner)
                    y += gap // 2
                    # Legend for the rings on the maze.
                    lx, ly = x0 + margin, y + small.get_linesize() // 2
                    legend = [(PLAYER_RING, "player"), (PATROL_RING, "patrol")]
                    if "chaser" in self.guard_kinds:
                        legend.append((CHASER_RING, "chaser"))
                    for color, label in legend:
                        pygame.draw.circle(self.screen, color, (lx + 8, ly), 8, 3)
                        self.text(label, lx + 22, y, MUTED, small)
                        lx += 22 + self.text_width(label, small) + 22
                    self.text("= predicted rings", lx, y, MUTED, small)
                    y += small.get_linesize()
                elif self.viewed.has_scores:
                    y = self.side_section("PREDICTION", y)
                    y = self.draw_wrapped("True dynamics: the simulated next state is exact, so "
                                          "there is no prediction error to show.", x0 + margin, y,
                                          MUTED, small, inner)

        # Key controls: two per row, anchored to the bottom of the panel.
        y_keys = self.side_section("KEYS", keys_top)
        keys = (("SPACE", "pause / resume"), ("RIGHT", "one step (paused)"),
                ("R", "restart same seed"), ("ESC", "quit"))
        for i, (key, description) in enumerate(keys):
            x = x0 + margin + (i % 2) * (inner // 2)
            y_row = y_keys + (i // 2) * row_h
            self.text(key, x, y_row, GOLD, small)
            self.text(description, x + self.text_width(key, small) + 10, y_row, CREAM, small)
        return y, keys_top

    def worst_case_lasts(self):
        """Fullest possible content of the side panel, used to measure which font fits."""
        base = {"tick": 999, "action": 3, "decision_ms": 99.99, "comparison": None, "q": None,
                "scores": None, "actual_outcome": "continue"}
        if self.viewed.is_q:
            radius = 4
            guards = [{"type": "patrol", "dr": -4, "dc": 4, "state": "moving -1"},
                      {"type": "patrol", "dr": 4, "dc": -4, "state": "moving +1"},
                      {"type": "chaser", "dr": -4, "dc": -4, "state": "not chasing"}]
            seen = dict(base, q={"values": [12.34, -11.11, -12.0, 12.34, 0.0], "seen": True,
                                 "guards": guards, "radius": radius})
            unseen = dict(base, q={"values": None, "seen": False, "guards": guards, "radius": radius})
            return [seen, unseen]
        scores = [-12.34] * 5
        if not (self.viewed.has_prediction):
            return [dict(base, scores=scores if self.viewed.has_scores else None)]
        cells = [(9, 9), (9, 8)]
        comparison = {
            "pred_player": (9, 9), "actual_player": (9, 8), "player_ok": False,
            "by_type": {"patrol": {"pred": cells, "actual": cells, "ok": False},
                        "chaser": {"pred": [(9, 9)], "actual": [(9, 8)], "ok": False}},
            "pred_outcome": "continue", "actual_outcome": "caught"}
        return [dict(base, scores=scores, comparison=comparison)]

    def fit_side_layout(self):
        """Largest font (side_sizes) whose widest row fits the width and whose fullest content
        (measured by really drawing it on a scratch surface) ends above the key block."""
        real_screen, real_last, real_counts = self.screen, self.last, self.pred_counts
        scratch = pygame.Surface(self.canvas_size)
        chosen_layout = None
        try:
            self.screen = scratch
            self.pred_counts = {"steps": 999, "player_ok": 999, "patrol_ok": 999,
                                "chaser_ok": 999, "guards_ok": 999}
            for size in side_sizes(self.scale):
                layout = _side_layout_at(size)
                if not layout["width_ok"]:
                    continue
                self.side = layout
                fits = True
                for last in self.worst_case_lasts():
                    self.last = last
                    end_y, keys_top = self.draw_side_panel()
                    if end_y > keys_top - 4:
                        fits = False
                        break
                if fits:
                    chosen_layout = layout
                    break
            if chosen_layout is None:
                chosen_layout = _side_layout_at(12)
        finally:
            self.screen, self.last, self.pred_counts = real_screen, real_last, real_counts
        return chosen_layout

    # ---------------------------- bottom panel (earlier layout) --------------------------
    def draw_bottom_panel(self):
        top = self.window_height
        p = self.palette()
        small, body = self.small_font, self.font
        pygame.draw.rect(
            self.screen, p["hud"], (0, top, self.window_width, self.panel_height))
        pygame.draw.line(
            self.screen, p["accent"], (0, top), (self.window_width, top), 2)
        line = small.get_linesize() + 1
        full = self.window_width - 2 * PAD
        reserved = len(wrap_text(HINT_TEXT, small, full)) * line
        self.draw_wrapped(HINT_TEXT, PAD + 4, top + self.panel_height - PAD - reserved, MUTED,
                          small, full)

        last = self.last
        y0 = top + PAD
        if last is None:
            self.draw_wrapped("No step taken yet. SPACE starts, RIGHT takes one step.",
                              PAD + 4, y0, MUTED, small, full)
            return

        chosen = last["action"]
        self.text(f"STEP {last['tick']}: chose {ACTION_NAMES[chosen]}", PAD + 4, y0, GOLD, body)
        y = y0 + body.get_linesize()
        if self.viewed.is_q:
            q = last["q"]
            if q["values"] is not None:
                best = max(q["values"])
                for a, value in enumerate(q["values"]):
                    is_chosen = a == chosen
                    tie = "" if is_chosen or value < best - 1e-9 else " (tie)"
                    self.text(f"{'>' if is_chosen else ' '} {ACTION_NAMES[a]:<5}{value:+8.2f}{tie}",
                              PAD + 4, y, GOLD if is_chosen else CREAM, small)
                    y += line
            else:
                self.draw_wrapped("Q-values unknown", PAD + 4, y, RED, small, RIGHT_X - PAD - 16)
            outcome = last["actual_outcome"]
            ry = y0
            ry = self.draw_wrapped("state seen in training: yes" if q["seen"] else
                                   "state seen in training: no (defaults to UP)", RIGHT_X, ry,
                                   GREEN if q["seen"] else RED, small, self.right_width)
            ry = self.draw_wrapped("Q agent: the best agent of this level, trained on the game",
                                   RIGHT_X, ry, GREEN, small, self.right_width)
            ry = self.draw_wrapped(NO_MODEL_TEXT, RIGHT_X, ry, MUTED, small,
                                  self.right_width)
            self.text(f"outcome actual {outcome}", RIGHT_X, ry,
                      GREEN if outcome == "exit" else RED if outcome == "caught" else CREAM, small)
            return
        if last["scores"] is None:
            self.draw_wrapped("This agent is not a planner: it does not expose action scores.",
                              PAD + 4, y, MUTED, small, RIGHT_X - PAD - 16)
        else:
            best = max(last["scores"])
            for a, score in enumerate(last["scores"]):
                is_chosen = a == chosen
                tie = "" if is_chosen or score < best - 1e-6 else " (tie)"
                marker = ">" if is_chosen else " "
                self.text(f"{marker} {ACTION_NAMES[a]:<5}{score:+8.2f}{tie}", PAD + 4, y,
                          GOLD if is_chosen else CREAM, small)
                y += line
            if self.viewed.info_lines():
                self.draw_wrapped(" | ".join(self.viewed.info_lines()), PAD + 4, y, MUTED, small,
                                  RIGHT_X - PAD - 16)

        if self.viewed.has_prediction and last["comparison"]:
            y = y0
            y = self.draw_wrapped(PANEL_TITLE, RIGHT_X, y, GOLD, small, self.right_width)
            for label, pred, actual, ok in comparison_rows(last["comparison"]):
                color = GREEN if ok else RED
                y = self.draw_wrapped(f"{label:<7} pred {pred}  actual {actual}  "
                                      f"{'OK' if ok else 'MISS'}", RIGHT_X, y, color, small,
                                      self.right_width)
            self.draw_wrapped(counts_text(self.pred_counts, self.guard_kinds), RIGHT_X, y, MUTED,
                              small, self.right_width)
        elif self.viewed.has_scores:
            self.draw_wrapped("True dynamics: the simulated next state is exact, no prediction "
                              "error.", RIGHT_X, y0, MUTED, small, self.right_width)

    def draw(self):
        self.time = pygame.time.get_ticks()
        self.screen.fill(INK)
        self.draw_hud()
        for row, line in enumerate(self.env.level["layout"]):
            for col, cell in enumerate(line):
                if cell == "#":
                    self.draw_wall(row, col)
                else:
                    self.draw_grass(row, col)
        erow, ecol = self.env.level["exit"]
        self.draw_exit(erow, ecol)
        for row, col in self.env.coins_remaining:
            self.draw_coin(self.center_position(row, col))
        for enemy, prev_pos in zip(self.env.enemies, self.prev_enemies):
            center = self.visual_center(prev_pos, enemy["pos"])
            (self.draw_patrol if enemy["type"] == "patrol" else self.draw_chaser)(center)
        self.draw_player(self.visual_center(self.prev_player, self.env.player))
        self.draw_prediction_overlay()
        if self.panel == "right":
            self.draw_side_panel()
        else:
            self.draw_bottom_panel()
        self.present()

    def present(self):
        """Scale the off-screen canvas to the real window and show it."""
        if self.scale == 1.0:
            self.window.blit(self.canvas, (0, 0))
        else:
            try:
                pygame.transform.smoothscale(self.canvas, self.window_size, self.window)
            except (ValueError, TypeError):
                self.window.blit(pygame.transform.smoothscale(self.canvas, self.window_size),
                                 (0, 0))
        pygame.display.flip()

    def run(self):
        while self.running:
            dt_ms = self.clock.tick(FPS)
            self.handle_events()
            self.update(dt_ms)
            self.draw()
        pygame.quit()


def scale_argument(text):
    if text == "auto":
        return "auto"
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError("--scale must be 'auto' or a number such as 0.7")
    if not 0.3 <= value <= 3.0:
        raise argparse.ArgumentTypeError("--scale must be between 0.3 and 3.0")
    return value


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--agent", choices=AGENT_NAMES, default="true_dynamics")
    parser.add_argument("--level", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--seed", type=int, default=10_000)
    parser.add_argument("--speed", type=float, default=5.0, help="agent steps per second")
    parser.add_argument("--scale", type=scale_argument, default="auto",
                        help="'auto' (fit the screen, <= 1.0) or a number; 1.0 = full size")
    parser.add_argument("--panel", choices=("right", "bottom"), default="right",
                        help="info panel to the right of the maze (default) or below it")
    parser.add_argument("--alpha", type=float, default=None,
                        help="override the tuned alpha of a planner agent")
    parser.add_argument("--beta", type=float, default=None, help="override the tuned beta")
    parser.add_argument("--alpha-c", type=float, default=None, help="override the tuned alpha_c")
    parser.add_argument("--samples", type=int, default=None,
                        help="override K, the clone futures per action of true_dynamics")
    parser.add_argument("--check-recorded", type=int, default=None, metavar="N",
                        help="headless: replay the first N recorded episodes per level and "
                             "compare outcome and steps (see the module docstring)")
    parser.add_argument("--check-agents", nargs="*", default=["wm_rule", "wm_v2_or_rule",
                                                               "true_dynamics"],
                        choices=AGENT_NAMES, help="agents for --check-recorded")
    parser.add_argument("--demo-seeds", action="store_true",
                        help="print demo seeds from the recorded comparison and exit")
    parser.add_argument("--screenshot", default=None,
                        help="save the window to this PNG after --screenshot-steps steps, then exit")
    parser.add_argument("--screenshot-steps", type=int, default=12)
    args = parser.parse_args(argv)
    if args.speed <= 0:
        parser.error("--speed must be positive")
    return args


COMPARISON_FILE = RESULTS_DIR / "planner_comparison_game.json"
CONFIG_OF = {"wm_rule": "world_model+rule", "wm_v2_or_rule": "world_model+v2_or_rule",
             "true_dynamics": "true_dynamics", "q_learning": "q_learning", "astar": "astar",
             "random": "random"}


def load_comparison():
    if not COMPARISON_FILE.exists():
        raise SystemExit(f"{COMPARISON_FILE} not found")
    return json.loads(COMPARISON_FILE.read_text())


def decode_check(params):
    """The reward head's classes are decoded with the head's own values: every reward a world-model
    simulator reports is one of the head's classes, and stepping onto a coin is predicted as the
    game's coin transition (coin reward plus step cost)."""
    from game_config import REWARDS
    agent = build_agent("wm_rule", 0, params)
    sim = agent.planner.simulator
    env = MazeEnv(0, seed=10000, **game_env_kwargs())
    env.player = (1, 3)                            # one step left of the coin at (1, 4)
    steps = sim.expand(env)
    classes = set(round(v, 2) for v in sim.reward_values)
    coin = round(env.coin_reward + REWARDS["step"], 2)
    in_classes = all(round(s.reward, 2) in classes for s in steps)
    print(f"decode check: reward classes {tuple(sim.reward_values)}")
    print(f"  all 5 predicted rewards are head classes: {in_classes}; stepping RIGHT onto the "
          f"coin is predicted as {steps[3].reward:+.2f} (coin transition {coin:+.2f}); "
          f"non-terminal classes {[sim.reward_values[i] for i in sim.non_terminal_idx]}")
    return in_classes and abs(steps[3].reward - coin) < 1e-6


def check_recorded(per_level, agent_names):
    """Replays recorded episodes through the viewer (headless) and compares outcome and steps."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    data = load_comparison()
    params = load_game_params()
    recorded = data.get("planner_parameters", {})
    for key, sim in (("world_model", "world_model"), ("true_dynamics", "true_dynamics")):
        if recorded.get(key) and recorded[key] != params[sim]:
            print(f"WARNING: the parameters in {COMPARISON_FILE.name} for {key} differ from the "
                  "current parameter file; replays may differ")
    ok_decode = decode_check(params)
    print(f"\n{'agent':<15}{'level':>6}{'seed':>7}  {'recorded':<14}{'replay':<14}{'same':>5}")
    matches = total = 0
    for name in agent_names:
        for level in (0, 1, 2):
            episodes = sorted((e for e in data["results"][CONFIG_OF[name]]["episodes"]
                               if e["level"] == level), key=lambda e: e["seed"])[:per_level]
            agent = build_agent(name, level, params)
            viewer = AgentViewer(agent, level, episodes[0]["seed"], 5.0, 1.0, "right")
            for e in episodes:
                viewer.seed = e["seed"]
                viewer.restart()
                while not viewer.finished():
                    viewer.do_step()
                got = (viewer.env.outcome, viewer.env.steps)
                want = (e["outcome"], e["steps"])
                total += 1
                matches += got == want
                print(f"{name:<15}{level + 1:>6}{e['seed']:>7}  {want[0] + '/' + str(want[1]):<14}"
                      f"{got[0] + '/' + str(got[1]):<14}{'yes' if got == want else 'NO':>5}")
    pygame.quit()
    print(f"\n{matches} of {total} replays equal the recording (outcome and steps); "
          f"reward-class decode check {'passed' if ok_decode else 'FAILED'}")
    return matches == total and ok_decode


def print_demo_seeds(count=3):
    """Per level: seeds where wm_rule won, lost to the chaser, and lost while q_learning and
    true_dynamics both won (from the recorded comparison)."""
    data = load_comparison()
    by = {name: {(e["level"], e["seed"]): e for e in data["results"][cfg]["episodes"]}
          for name, cfg in CONFIG_OF.items() if cfg in data["results"]}
    wm = by["wm_rule"]
    print("Demo seeds (from results/planner_comparison_game.json). Command: "
          "python -m learning.watch_agent --agent wm_rule --level <1-3> --seed <seed>")
    for level in (0, 1, 2):
        rows = sorted((e for (lv, _), e in wm.items() if lv == level), key=lambda e: e["seed"])
        won = [e["seed"] for e in rows if e["outcome"] == "success"][:count]
        chaser = [e["seed"] for e in rows if e["outcome"] == "caught"
                  and "chaser" in (e.get("killed_by") or "")][:count]
        both = [e["seed"] for e in rows if e["outcome"] == "caught"
                and by["q_learning"][(level, e["seed"])]["outcome"] == "success"
                and by["true_dynamics"][(level, e["seed"])]["outcome"] == "success"][:count]
        print(f"  level {level + 1}: wm_rule won {won}")
        print(f"           wm_rule lost to the chaser {chaser if chaser else 'none (no chaser on this level)' if level == 0 else chaser}")
        print(f"           wm_rule lost, q_learning and true_dynamics both won {both}")


def main(argv=None):
    args = parse_args(argv)
    if args.demo_seeds:
        print_demo_seeds()
        return
    if args.check_recorded:
        raise SystemExit(0 if check_recorded(args.check_recorded, args.check_agents) else 1)
    params = load_game_params() if args.agent in ("true_dynamics", "wm_rule", "wm_v2_or_rule") else None
    overrides = {"alpha": args.alpha, "beta": args.beta, "alpha_c": args.alpha_c,
                 "samples": args.samples}
    try:
        agent = build_agent(args.agent, args.level, params, overrides)
    except FileNotFoundError as error:                  # e.g. a Q agent that was never trained
        raise SystemExit(f"ERROR: {error} No other agent is used instead.")
    env_kwargs = game_env_kwargs()
    if agent.is_q:
        print("Q agent: the best agent of this level, trained on the game.")
    for line in agent.info_lines():
        print(" ", line)

    # Desktop size BEFORE any window exists (display.Info() then reports the desktop).
    pygame.display.init()
    pygame.font.init()
    info = pygame.display.Info()
    screen_w, screen_h = info.current_w, info.current_h
    if not screen_w or screen_w <= 0 or not screen_h or screen_h <= 0:
        screen_w, screen_h = 1920, 1080
    kind = "q" if agent.is_q else "planner" if agent.info_lines() else "default"
    map_width, map_height = map_canvas_size(args.level)
    scale = choose_scale(
        args.scale, screen_w, screen_h, args.panel, kind, map_width, map_height)
    canvas = canvas_size_for(
        args.panel, scale, kind, map_width, map_height)
    window = (round(canvas[0] * scale), round(canvas[1] * scale))
    print(f"Watching {args.agent} on level {args.level}, seed {args.seed}, {args.speed:g} steps/s.")
    if args.panel == "right":
        text_info = "side-panel font chosen after measuring the content (see below)"
    else:
        fonts = fonts_for(scale)
        text_info = (f"small text {fonts['small']} px logical = {fonts['small'] * scale:.1f} px on screen")
    print(f"Desktop {screen_w}x{screen_h}; panel {args.panel}; scale {scale} "
          f"({'auto' if args.scale == 'auto' else 'given'}); canvas {canvas[0]}x{canvas[1]} -> "
          f"window {window[0]}x{window[1]}; {text_info}.")

    viewer = AgentViewer(agent, args.level, args.seed, args.speed, scale, args.panel,
                         env_kwargs=env_kwargs)
    if args.panel == "right":
        size = viewer.side["size"]
        print(f"Side-panel small text {size} px logical = {size * scale:.1f} px on screen.")
    if args.screenshot:
        viewer.paused = False
        for _ in range(args.screenshot_steps):
            viewer.do_step()
        viewer.alpha = 1.0
        viewer.sync_visuals()
        viewer.draw()
        pygame.image.save(viewer.window, args.screenshot)
        print(f"Saved {args.screenshot} ({viewer.window_size[0]}x{viewer.window_size[1]})")
        pygame.quit()
        return
    viewer.run()


if __name__ == "__main__":
    main()
