import heapq
import json
import pickle
import random
import time
from collections import defaultdict, deque

import pygame

from game_config import (
    DEFAULT_MAX_STEPS,
    GRID_SIZE,
    LEVELS,
    QL_ALPHA,
    QL_EPSILON_DECAY_FRAC,
    QL_EPSILON_MIN,
    QL_EPSILON_START,
    QL_GAMMA,
    REWARD_CAUGHT,
    REWARD_COIN,
    REWARD_DOOR,
    REWARD_STEP,
    REWARD_TIMEOUT,
    can_enter,
)


def heuristic(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def astar_path(start, goal, walls, dynamic_obstacles=None):
    if start == goal:
        return [start]

    blocked = set(walls)
    if dynamic_obstacles:
        blocked.update(dynamic_obstacles)

    open_set = []
    heapq.heappush(open_set, (0, start))

    came_from = {}
    g_score = {start: 0}
    f_score = {start: heuristic(start, goal)}

    while open_set:
        _, current = heapq.heappop(open_set)

        if current == goal:
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            return list(reversed(path))

        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            neighbor = (current[0] + dr, current[1] + dc)

            if not (0 <= neighbor[0] < GRID_SIZE and 0 <= neighbor[1] < GRID_SIZE):
                continue
            if neighbor in blocked:
                continue

            tentative_g = g_score[current] + 1
            if neighbor not in g_score or tentative_g < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                f_score[neighbor] = tentative_g + heuristic(neighbor, goal)
                heapq.heappush(open_set, (f_score[neighbor], neighbor))

    return None


class AStarAgent:
    def __init__(self, level):
        self.level = level

    def act(self, state, rng, explore=False):
        row, col, enemies, coins = state
        pos = (row, col)

        targets = list(coins)
        if not targets:
            targets = [self.level["door_cell"]]

        best_path = None
        for target in targets:
            path = astar_path(pos, target, self.level["walls"], enemies)
            if path is not None:
                if best_path is None or len(path) < len(best_path):
                    best_path = path

        if best_path and len(best_path) > 1:
            next_step = best_path[1]
            dr = next_step[0] - pos[0]
            dc = next_step[1] - pos[1]
            if dr == -1:
                return 0
            if dr == 1:
                return 1
            if dc == -1:
                return 2
            if dc == 1:
                return 3

        valid_actions = []
        for action, (dr, dc) in Env.ACTIONS.items():
            nxt = (row + dr, col + dc)
            if can_enter(nxt, self.level["walls"]) and nxt not in enemies:
                valid_actions.append(action)
        if valid_actions:
            return rng.choice(valid_actions)
        return 0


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
    for cand in [(pos[0] + dr, pos[1]) if dr else None, (pos[0], pos[1] + dc) if dc else None]:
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
            self.enemies.append({"type": e["type"], "pos": e["spawn"], "path": e["path"], "path_idx": path_idx})
        self.steps = 0
        self.done = False
        self.info = {"success": False, "caught": False, "timeout": False}

    def reset(self):
        self._reset_state()
        return self._state()

    def _state(self):
        return (self.row, self.col, tuple(e["pos"] for e in self.enemies), tuple(sorted(self.coins_remaining)))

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


class QLearningAgent:
    def __init__(self, num_actions=4, alpha=QL_ALPHA, gamma=QL_GAMMA, epsilon=QL_EPSILON_START, epsilon_min=QL_EPSILON_MIN, epsilon_decay=1.0):
        self.num_actions, self.alpha, self.gamma = num_actions, alpha, gamma
        self.epsilon, self.epsilon_min, self.epsilon_decay = epsilon, epsilon_min, epsilon_decay
        self.q = defaultdict(lambda: [0.0] * num_actions)

    def act(self, state, rng, explore=True):
        if explore and rng.random() < self.epsilon:
            return rng.randint(0, self.num_actions - 1)
        values = self.q[state]
        return max(range(self.num_actions), key=lambda a: values[a])

    def update(self, state, action, reward, next_state, done):
        best_next = 0.0 if done else max(self.q[next_state])
        self.q[state][action] += self.alpha * (reward + self.gamma * best_next - self.q[state][action])

    def schedule_epsilon(self, episode, total_episodes):
        decay_episodes = max(1, int(total_episodes * QL_EPSILON_DECAY_FRAC))
        self.epsilon = self.epsilon_min if episode >= decay_episodes else QL_EPSILON_START + (episode / decay_episodes) * (QL_EPSILON_MIN - QL_EPSILON_START)

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump({"q": dict(self.q), "num_actions": self.num_actions, "alpha": self.alpha, "gamma": self.gamma}, f)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            data = pickle.load(f)
        agent = cls(num_actions=data["num_actions"], alpha=data["alpha"], gamma=data["gamma"])
        for k, v in data["q"].items():
            agent.q[k] = v
        return agent


def evaluate_agent(env, agent, rng, num_episodes=30):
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


def train_q_learning(level_index, episodes, seed=0, eval_every=200, log_every=100, eval_episodes=30, save_path=None):
    env = Env(level_index)
    agent = QLearningAgent()
    rng = random.Random(seed)
    train_rewards, eval_data = [], []
    print(f"\n=== Training Q-learning on Level {level_index} ({LEVELS[level_index]['name']}) ===")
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
            print(f"Ep {ep:5d} | eps={agent.epsilon:.3f} | avg reward (last {log_every})={sum(train_rewards[-log_every:])/log_every:+7.2f} | |Q|={len(agent.q):,}")
        if ep % eval_every == 0:
            result = evaluate_agent(env, agent, rng, num_episodes=eval_episodes)
            eval_data.append({"episode": ep, **result})
            print(f"   >>> EVAL @ ep {ep}: reward={result['avg_reward']:+6.2f}, success={result['success_rate']*100:5.1f}%, steps={result['avg_steps']:5.1f}, caught={result['caught_rate']*100:5.1f}%")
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
        total_reward, done, steps = 0.0, False, 0
        info = None
        while not done:
            _, reward, done, info = env.step(rng.randint(0, 3))
            total_reward += reward
            steps += 1
        results.append({"reward": total_reward, "steps": steps, "success": info["success"], "caught": info["caught"], "timeout": info["timeout"]})
    return results


def plot_learning(train_rewards, eval_data, random_baseline_avg, save_path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed — skipping plot.")
        return
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    window = 50
    smoothed = [sum(train_rewards[i:i + window]) / window for i in range(len(train_rewards) - window + 1)] if len(train_rewards) > window else train_rewards
    axes[0].plot(smoothed, color="tab:blue")
    axes[0].axhline(random_baseline_avg, color="tab:red", linestyle="--", linewidth=1, label=f"random baseline ({random_baseline_avg:+.2f})")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel(f"Reward (avg over {window})")
    axes[0].set_title("Training reward")
    axes[0].legend(loc="lower right", fontsize=9)
    axes[0].axhline(0, color="gray", linewidth=0.5)
    eps = [d["episode"] for d in eval_data]
    rewards = [d["avg_reward"] for d in eval_data]
    succ = [d["success_rate"] * 100 for d in eval_data]
    axes[1].plot(eps, rewards, marker="o", color="tab:green")
    axes[1].axhline(random_baseline_avg, color="tab:red", linestyle="--", linewidth=1)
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
        state.enemy_positions.append({"type": e["type"], "pos": e["spawn"], "path": e["path"], "path_idx": path_idx})
    state.facing = 1
    state.state = "playing"
    state.overlay_timer = 0


def try_move(state, dr, dc):
    if state.state != "playing":
        return False
    state.steps += 1
    if dc:
        state.facing = dc
    target = (state.row + dr, state.col + dc)
    if not can_enter(target, LEVELS[state.level_index]["walls"]):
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
    for enemy in state.enemy_positions:
        if enemy["type"] == "patrol":
            step_patroller(enemy, level["walls"])
        else:
            step_chaser(enemy, (state.row, state.col), level["walls"])
    for enemy in state.enemy_positions:
        if enemy["pos"] == (state.row, state.col):
            state.state = "caught"
            state.overlay_timer = 0
            return


__all__ = [
    "heuristic", "astar_path", "AStarAgent", "bfs_path", "step_patroller", "step_chaser",
    "Env", "QLearningAgent", "evaluate_agent", "train_q_learning", "run_random_baseline",
    "plot_learning", "GameState", "load_level", "try_move", "handle_turn",
]
