"""Watch any agent play in the pygame window (reuses game.py's drawing code).

Run from the maze_world directory, for example:
    python -m learning.watch_agent --agent true_dynamics --level 1 --seed 10003 --speed 5
    python -m learning.watch_agent --agent uniform_wm_rule --level 2 --seed 10010

Agents: random, astar, q_learning (level 0 only), true_dynamics, uniform_wm_rule,
        uniform_wm_v2_or_rule, weighted_wm_rule, weighted_wm_v2_or_rule.
Planners use the frozen alpha / beta from results/planner_alpha_beta_search.json
(or --alpha / --beta) and the same models as learning/run_planner_depth1.py.

Keys: SPACE pause / resume, RIGHT one step while paused, R restart the same seed, ESC quit.

On screen
  * panel below the maze: for planner agents, the score of each of the 5 actions for the
    last step and which one was chosen.
  * world-model agents: faint rings show the PREDICTED next positions of the player (blue),
    patrols (orange) and the chaser (red) for the chosen action. After the step the real
    sprites are at the actual positions, so the two can be compared; the panel lists
    predicted vs actual and keeps a running count of correct predictions.
  * at the end of the episode a banner shows the outcome (success, caught by a patrol or
    chaser, timeout).

game.py is not modified; this file subclasses MazeGame and only adds the viewer logic.
"""

import argparse
import time

import pygame

from environment import MazeEnv
from game import FPS, INK, MAX_FRAME_MS, MazeGame
from game_config import HUD_HEIGHT, TICK_MS, WINDOW_HEIGHT, WINDOW_WIDTH
from learning.viewer_agents import (
    ACTION_NAMES, AGENT_NAMES, build_agent, compare_prediction, guard_types_for_prediction,
    load_alpha_beta, outcome_title)

PANEL_HEIGHT = 128
CREAM = (244, 237, 214)
GOLD = (255, 207, 82)
GREEN = (140, 220, 140)
RED = (240, 110, 110)
MUTED = (178, 194, 177)
PLAYER_RING = (75, 190, 255)
PATROL_RING = (255, 174, 66)
CHASER_RING = (242, 83, 100)
OUTCOME_COLORS = {"success": (60, 140, 80), "caught": (150, 50, 55), "timeout": (130, 110, 50)}


def cells_text(cells, limit=3):
    shown = ", ".join(f"({r},{c})" for r, c in cells[:limit])
    return shown + (", ..." if len(cells) > limit else "")


class AgentViewer(MazeGame):

    def __init__(self, agent, level, seed, speed):
        super().__init__()
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT + PANEL_HEIGHT))
        pygame.display.set_caption(f"Maze World | watching {agent.name}")
        self.viewed = agent
        self.level_index = level
        self.seed = seed
        self.speed = speed
        self.step_ms = 1000.0 / speed
        self.env = MazeEnv(level, seed=seed)
        self.guard_kinds = guard_types_for_prediction(level)
        self.paused = True
        self.started = False
        self.last = None
        self.pred_counts = {"steps": 0, "player_ok": 0, "guards_ok": 0}
        self.sync_visuals()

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
        t0 = time.perf_counter()
        action, scores, steps = self.viewed.decide(self.env)
        decision_ms = 1000.0 * (time.perf_counter() - t0)
        tick = self.env.steps
        self.env.step(action)
        self.last = {"tick": tick, "action": action, "scores": scores,
                     "decision_ms": decision_ms, "comparison": None}
        if steps is not None and self.viewed.has_prediction:
            chosen = steps[action]
            self.last["comparison"] = compare_prediction(chosen, self.env)
            self.last["pred_step"] = chosen
            self.pred_counts["steps"] += 1
            self.pred_counts["player_ok"] += self.last["comparison"]["player_ok"]
            self.pred_counts["guards_ok"] += self.last["comparison"]["guards_ok"]

    def restart(self):
        self.env.reset(seed=self.seed)
        self.viewed.reset()
        self.last = None
        self.pred_counts = {"steps": 0, "player_ok": 0, "guards_ok": 0}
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
    # Drawing (game.py's own draw_* methods draw the maze and the sprites)
    # ------------------------------------------------------------------
    def draw_hud(self):
        super().draw_hud()
        p = self.palette()
        # Replace the human-control hints with the viewer's own.
        pygame.draw.rect(self.screen, p["hud"], (0, 72, WINDOW_WIDTH, 18))
        self.text("SPACE: PAUSE/RESUME   RIGHT: STEP (PAUSED)   R: RESTART   ESC: QUIT",
                  16, 77, MUTED, self.small_font)
        state = "FINISHED" if self.finished() else ("PAUSED" if self.paused else "RUNNING")
        self.text(f"{self.viewed.name} | {self.speed:g} steps/s | {state}",
                  WINDOW_WIDTH - 250, 27, GOLD, self.small_font)
        if self.finished():
            self.draw_outcome_banner()

    def draw_outcome_banner(self):
        color = OUTCOME_COLORS.get(self.env.outcome, (90, 90, 90))
        pygame.draw.rect(self.screen, color, (0, 0, WINDOW_WIDTH, HUD_HEIGHT - 2))
        title = self.title_font.render(outcome_title(self.env), True, CREAM)
        self.screen.blit(title, title.get_rect(center=(WINDOW_WIDTH // 2, 28)))
        info = self.env._info()
        self.text(f"tick {self.env.steps}   return {self.env.total_reward:.2f}   "
                  f"coins {info['coins_collected']}/{len(self.env.level['coins'])}   "
                  f"seed {self.seed}", 150, 56, CREAM, self.small_font)
        self.text("R: restart the same seed     ESC: quit", 200, 74, CREAM, self.small_font)

    def draw_prediction_overlay(self):
        """Faint rings at the cells the world model predicted for the chosen action."""
        if not (self.viewed.has_prediction and self.last and self.last.get("pred_step")):
            return
        step = self.last["pred_step"]
        layer = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT), pygame.SRCALPHA)
        rings = [(step.player, PLAYER_RING, 24)]
        for cell, kind in zip(step.guards, self.guard_kinds):
            rings.append((cell, PATROL_RING if kind == "patrol" else CHASER_RING, 18))
        for (row, col), color, radius in rings:
            x, y = self.center_position(row, col)
            pygame.draw.circle(layer, (*color, 45), (x, y), radius)
            pygame.draw.circle(layer, (*color, 150), (x, y), radius, 3)
        self.screen.blit(layer, (0, 0))

    def draw_panel(self):
        top = WINDOW_HEIGHT
        p = self.palette()
        pygame.draw.rect(self.screen, p["hud"], (0, top, WINDOW_WIDTH, PANEL_HEIGHT))
        pygame.draw.line(self.screen, p["accent"], (0, top), (WINDOW_WIDTH, top), 2)
        last = self.last
        if last is None:
            self.text("No step taken yet. SPACE starts, RIGHT takes one step.",
                      16, top + 10, MUTED, self.small_font)
            return

        chosen = last["action"]
        self.text(f"STEP {last['tick']}: chose {ACTION_NAMES[chosen]}   "
                  f"({last['decision_ms']:.2f} ms)", 16, top + 8, GOLD, self.font)
        if last["scores"] is None:
            self.text("This agent is not a planner: it does not expose action scores.",
                      16, top + 36, MUTED, self.small_font)
        else:
            best = max(last["scores"])
            for a, score in enumerate(last["scores"]):
                is_chosen = a == chosen
                tie = "" if is_chosen or score < best - 1e-6 else "  (tied best)"
                marker = ">" if is_chosen else " "
                self.text(f"{marker} {ACTION_NAMES[a]:<6}{score:+8.2f}{tie}",
                          16, top + 34 + 17 * a, GOLD if is_chosen else CREAM, self.small_font)

        x = 300
        if self.viewed.has_prediction and last["comparison"]:
            c, n = last["comparison"], self.pred_counts
            self.text("PREDICTED vs ACTUAL (chosen action)", x, top + 12, GOLD, self.small_font)
            ok = lambda flag: ("OK", GREEN) if flag else ("MISS", RED)
            label, color = ok(c["player_ok"])
            self.text(f"player  pred {c['pred_player']}  actual {c['actual_player']}  {label}",
                      x, top + 34, color, self.small_font)
            label, color = ok(c["guards_ok"])
            self.text(f"guards  pred {cells_text(c['pred_guards'])}", x, top + 51, color,
                      self.small_font)
            self.text(f"        actual {cells_text(c['actual_guards'])}  {label}", x, top + 66,
                      color, self.small_font)
            label, color = ok(c["pred_outcome"] == c["actual_outcome"])
            self.text(f"outcome pred {c['pred_outcome']}  actual {c['actual_outcome']}  {label}",
                      x, top + 83, color, self.small_font)
            self.text(f"correct so far: player {n['player_ok']}/{n['steps']}, "
                      f"guards {n['guards_ok']}/{n['steps']}", x, top + 100, MUTED,
                      self.small_font)
            self.text("rings: predicted blue=player orange=patrol red=chaser", x, top + 114,
                      MUTED, self.small_font)
        elif self.viewed.has_scores:
            self.text("True dynamics: the simulated next state is exact, no prediction error.",
                      x, top + 34, MUTED, self.small_font)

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
        self.draw_panel()
        pygame.display.flip()

    def run(self):
        while self.running:
            dt_ms = self.clock.tick(FPS)
            self.handle_events()
            self.update(dt_ms)
            self.draw()
        pygame.quit()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--agent", choices=AGENT_NAMES, default="true_dynamics")
    parser.add_argument("--level", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--seed", type=int, default=10_000)
    parser.add_argument("--speed", type=float, default=5.0, help="agent steps per second")
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--beta", type=float, default=None)
    args = parser.parse_args(argv)
    if args.speed <= 0:
        parser.error("--speed must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    alpha, beta = load_alpha_beta(args.alpha, args.beta)
    agent = build_agent(args.agent, args.level, alpha, beta)
    print(f"Watching {args.agent} on level {args.level}, seed {args.seed}, "
          f"{args.speed:g} steps/s (alpha={alpha}, beta={beta}). "
          f"Game tick = {TICK_MS} ms of game time per step.")
    AgentViewer(agent, args.level, args.seed, args.speed).run()


if __name__ == "__main__":
    main()
