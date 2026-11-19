"""q_learning.py - Experiment 2: learning-based agent (tabular Q-learning).

The agent learns ONLY from interaction (observation, reward). It has no model
of the game and does no planning.

State abstraction (why it is not the raw observation):
    The raw observation holds every enemy's hidden bookkeeping, so a Q-table
    keyed on it would almost never see the same state twice. We keep what a
    player needs:
        (player cell, bitmask of coins still present,
         per enemy: (cell, patrol direction) or (cell, chaser_is_active),
         tick phase modulo PATROL_MOVE_EVERY)
    On Level 1 (one patrol, three coins) that is a few tens of thousands of
    states, which tabular Q-learning can handle. Levels 2 and 3 add a chaser
    and more patrols, so the table gets much larger (limitation to report).

Run:  python q_learning.py        (trains 5 seeds, saves figures + raw numbers)
"""

import os
import pickle
import time

import numpy as np

from environment import MazeEnv
from evaluate import EVAL_SEEDS, evaluate
from game_config import LEVELS, NUM_ACTIONS, PATROL_MOVE_EVERY
from learning.plots import plot_learning_curves, save_json

# Seed ranges (see evaluate.py): training uses 0..4999, validation 5000.., test 10000..
VAL_SEEDS = list(range(5_000, 5_030))


def state_key(obs, level_index):
    """Abstract an env observation tuple into a small hashable Q-table key."""
    player, coins, enemy_states, phase = obs
    remaining = set(coins)
    bits = 0
    for i, coin in enumerate(LEVELS[level_index]["coins"]):
        if tuple(coin) in remaining:
            bits |= 1 << i
    enemies = []
    for etype, pos, _path_index, direction, last_seen, _memory in enemy_states:
        if etype == "patrol":
            enemies.append((pos, direction))
        else:
            enemies.append((pos, last_seen is not None))
    return (player, bits, tuple(enemies), phase % PATROL_MOVE_EVERY)


class QAgent:
    """Tabular Q-learning agent. Callable as agent(env) -> greedy action,
    so it plugs straight into evaluate()."""

    def __init__(self, level_index=0, alpha=0.2, gamma=0.97, seed=0):
        self.level_index = level_index
        self.alpha = alpha
        self.gamma = gamma
        self.q = {}                                   # state key -> array of 5 values
        self.rng = np.random.default_rng(seed)        # agent's own randomness

    def _values(self, key):
        values = self.q.get(key)
        if values is None:
            values = np.zeros(NUM_ACTIONS)
            self.q[key] = values
        return values

    def key(self, obs):
        return state_key(obs, self.level_index)

    def act_epsilon_greedy(self, obs, epsilon):
        if self.rng.random() < epsilon:
            return int(self.rng.integers(NUM_ACTIONS))
        values = self._values(self.key(obs))
        best = np.flatnonzero(values == values.max())
        return int(self.rng.choice(best))             # random tie-break

    def update(self, key, action, reward, next_key, terminated):
        """Q(s,a) += alpha * (target - Q(s,a)).

        A true terminal (exit / caught) has no future. A timeout is a
        truncation, not a real end, so we still bootstrap from the next state.
        """
        values = self._values(key)
        target = reward
        if not terminated:
            target += self.gamma * self._values(next_key).max()
        values[action] += self.alpha * (target - values[action])

    def __call__(self, env):
        """Greedy policy (no exploration, does not grow the table)."""
        values = self.q.get(self.key(env._observation()))
        return 0 if values is None else int(np.argmax(values))

    def save(self, path):
        folder = os.path.dirname(path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"q": self.q, "level": self.level_index,
                         "alpha": self.alpha, "gamma": self.gamma}, f)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            data = pickle.load(f)
        agent = cls(data["level"], data["alpha"], data["gamma"])
        agent.q = data["q"]
        return agent


def train(level_index=0, episodes=3000, alpha=0.5, gamma=0.97,
          eps_start=1.0, eps_end=0.05, explore_fraction=0.3,
          agent_seed=0, base_seed=0, eval_every=100, val_seeds=VAL_SEEDS):
    """Train one agent. Returns (agent, history).

    Exploration: epsilon falls linearly from eps_start to eps_end over the
    first `explore_fraction` of training, then stays at eps_end.
    Every `eval_every` episodes the GREEDY policy is evaluated on validation
    seeds (never on the final test seeds).
    """
    agent = QAgent(level_index, alpha, gamma, seed=agent_seed)
    env = MazeEnv(level_index, seed=base_seed)

    history = {
        "episode_reward": [], "episode_outcome": [], "episode_steps": [],
        "eval_episode": [], "eval_env_steps": [],
        "eval_success": [], "eval_reward": [],
        "config": {"level": level_index, "episodes": episodes, "alpha": alpha,
                   "gamma": gamma, "eps_start": eps_start, "eps_end": eps_end,
                   "explore_fraction": explore_fraction, "agent_seed": agent_seed,
                   "eval_every": eval_every},
    }

    total_env_steps = 0
    decay_episodes = max(1, int(explore_fraction * episodes))

    for episode in range(1, episodes + 1):
        frac = min(1.0, (episode - 1) / decay_episodes)
        epsilon = eps_start + frac * (eps_end - eps_start)

        obs, _ = env.reset(seed=(base_seed + episode) % 5_000)
        key = agent.key(obs)
        done = False
        while not done:
            action = agent.act_epsilon_greedy(obs, epsilon)
            obs, reward, terminated, truncated, info = env.step(action)
            next_key = agent.key(obs)
            agent.update(key, action, reward, next_key, terminated)
            key = next_key
            done = terminated or truncated

        total_env_steps += env.steps
        history["episode_reward"].append(env.total_reward)
        history["episode_outcome"].append(info["outcome"])
        history["episode_steps"].append(env.steps)

        if episode % eval_every == 0:
            result = evaluate(agent, levels=(level_index,), seeds=val_seeds)["overall"]
            history["eval_episode"].append(episode)
            history["eval_env_steps"].append(total_env_steps)
            history["eval_success"].append(result["success_rate"])
            history["eval_reward"].append(result["mean_reward"])

    history["q_table_size"] = len(agent.q)
    history["total_env_steps"] = total_env_steps
    return agent, history


def steps_to_threshold(history, threshold=0.9):
    """Environment steps until greedy success stays >= threshold.

    "Stays" means every later evaluation is also >= threshold, which avoids
    crediting a lucky spike. Returns None if it never stabilises.
    """
    success = history["eval_success"]
    for i in range(len(success)):
        if all(s >= threshold for s in success[i:]):
            return history["eval_env_steps"][i]
    return None


def run_experiment(level_index=0, agent_seeds=(0, 1, 2, 3, 4), episodes=3000,
                   out_dir="results", reference_success=None, **train_kwargs):
    """Train several seeds, evaluate on the TEST seeds, save figure + JSON."""
    histories, finals = [], []
    best_agent, best_score = None, -1.0

    for seed in agent_seeds:
        t0 = time.perf_counter()
        agent, history = train(level_index, episodes, agent_seed=seed, **train_kwargs)
        history["train_seconds"] = time.perf_counter() - t0
        test = evaluate(agent, levels=(level_index,), seeds=EVAL_SEEDS)["overall"]
        history["test"] = test
        histories.append(history)
        finals.append(test)
        if test["success_rate"] + 1e-6 * test["mean_reward"] > best_score:
            best_agent, best_score = agent, test["success_rate"] + 1e-6 * test["mean_reward"]
        print(f"seed {seed}: test success {test['success_rate']:.2f}, "
              f"reward {test['mean_reward']:.2f}, Q-table {history['q_table_size']}, "
              f"steps to 90% = {steps_to_threshold(history)}, "
              f"{history['train_seconds']:.1f}s")

    name = f"q_learning_level{level_index + 1}"
    plot_learning_curves(
        histories, os.path.join(out_dir, f"{name}_learning_curve.png"),
        f"Q-learning on {LEVELS[level_index]['name']} ({len(agent_seeds)} training seeds)",
        reference=reference_success,
    )
    summary = {
        "steps_to_90pct_success": [steps_to_threshold(h) for h in histories],
        "test_success_mean": float(np.mean([f["success_rate"] for f in finals])),
        "test_success_std": float(np.std([f["success_rate"] for f in finals])),
        "test_reward_mean": float(np.mean([f["mean_reward"] for f in finals])),
        "test_reward_std": float(np.std([f["mean_reward"] for f in finals])),
        "q_table_sizes": [h["q_table_size"] for h in histories],
        "train_seconds": [h["train_seconds"] for h in histories],
    }
    save_json({"summary": summary, "histories": histories},
              os.path.join(out_dir, f"{name}.json"))
    best_agent.save(os.path.join(out_dir, f"{name}_best_agent.pkl"))
    return summary, histories, best_agent


if __name__ == "__main__":
    from learning.astar_agent import AStarAgent
    astar = evaluate(AStarAgent(), levels=(0,), seeds=EVAL_SEEDS)["overall"]
    summary, _, _ = run_experiment(
        level_index=0, reference_success=astar["success_rate"]
    )
    print("\nA* reference (test seeds): success", astar["success_rate"],
          "reward", round(astar["mean_reward"], 2))
    for key, value in summary.items():
        print(f"{key}: {value}")