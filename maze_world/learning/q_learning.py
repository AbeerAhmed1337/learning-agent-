"""q_learning.py - Experiment 2: learning-based agent (tabular Q-learning).

The agent learns ONLY from interaction (observation, reward). It has no model
of the game and does no planning.

State abstraction (why it is not the raw observation):
    The raw observation holds every enemy's hidden bookkeeping, so a Q-table
    keyed on it would almost never see the same state twice. The key keeps what
    a player needs to decide:
        (player cell,
         bitmask of coins still present,
         per guard: its offset (dr, dc) from the player plus its patrol
                    direction / chaser-is-active flag, or None if it is
                    farther than GUARD_RADIUS cells away,
         tick phase)
    Describing guards RELATIVE to the player and ignoring far ones lets the
    agent reuse what it learned in one place somewhere else, which is what
    makes Levels 2 and 3 learnable (absolute guard positions give a table
    about 3x bigger that learns more slowly).
    Tick phase is taken modulo the number of ticks after which the guard
    schedule repeats (patrol period only on levels without a chaser).

Run:  python q_learning.py     (all three levels; ~10 minutes in total)
"""

import os
import pickle
import sys
import time

import numpy as np

# Allow this script to run directly from the learning directory.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from environment import MazeEnv
from evaluate import EVAL_SEEDS, evaluate
from game_config import LEVELS, NUM_ACTIONS, PATROL_MOVE_EVERY, TICK_PERIOD
from learning.plots import plot_comparison, plot_learning_curves, save_json

# Seed ranges (see evaluate.py): training uses 0..4999, validation 5000.., test 10000..
VAL_SEEDS = list(range(5_000, 5_030))
GUARD_RADIUS = 4
EPISODES_PER_LEVEL = {0: 3_000, 1: 30_000, 2: 80_000}


def phase_period_for(env):
    """Ticks after which everything that matters repeats."""
    has_chaser = any(e["type"] == "chaser" for e in env.level["enemies"])
    return TICK_PERIOD if has_chaser else PATROL_MOVE_EVERY


def state_key(obs, level_index, phase_period):
    """Abstract an env observation tuple into a small hashable Q-table key."""
    player, coins, enemy_states, phase = obs
    remaining = set(coins)
    bits = 0
    for i, coin in enumerate(LEVELS[level_index]["coins"]):
        if tuple(coin) in remaining:
            bits |= 1 << i
    guards = []
    for etype, pos, _path_index, direction, last_seen, _memory in enemy_states:
        dr, dc = pos[0] - player[0], pos[1] - player[1]
        if abs(dr) + abs(dc) <= GUARD_RADIUS:
            extra = direction if etype == "patrol" else (last_seen is not None)
            guards.append((dr, dc, extra))
        else:
            guards.append(None)
    return (player, bits, tuple(guards), phase % phase_period)


class QAgent:
    """Tabular Q-learning agent. Callable as agent(env) -> greedy action,
    so it plugs straight into evaluate()."""

    def __init__(self, level_index=0, alpha=0.5, gamma=0.97, seed=0, phase_period=None,
                 env_kwargs=None):
        self.level_index = level_index
        self.phase_period = phase_period or phase_period_for(
            MazeEnv(level_index, **(env_kwargs or {})))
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
        return state_key(obs, self.level_index, self.phase_period)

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
            pickle.dump({"q": self.q, "level": self.level_index, "alpha": self.alpha,
                         "gamma": self.gamma, "phase_period": self.phase_period}, f)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            data = pickle.load(f)
        agent = cls(data["level"], data["alpha"], data["gamma"],
                    phase_period=data.get("phase_period"))
        agent.q = data["q"]
        return agent


def train(level_index=0, episodes=3000, alpha=0.5, alpha_end=0.05, gamma=0.97,
          eps_start=1.0, eps_end=0.05, explore_fraction=0.3,
          agent_seed=0, base_seed=0, eval_every=100, val_seeds=VAL_SEEDS, env_kwargs=None, progress=None):
    """Train one agent. Returns (agent, history).

    env_kwargs: optional extra MazeEnv keyword arguments (default None = the v1 game); used
    for the training environment and the validation evaluations.
    progress: optional callback progress(episode, history) called after every episode (and
    after that episode's validation, if any). It must only read; training is unchanged.

    Exploration: epsilon falls linearly from eps_start to eps_end over the
    first `explore_fraction` of training, then stays at eps_end.
    Learning rate: constant `alpha`, or linear decay to `alpha_end` if given.
    Every `eval_every` episodes the GREEDY policy is evaluated on validation
    seeds (never on the final test seeds).
    """
    env = MazeEnv(level_index, seed=base_seed, **(env_kwargs or {}))
    agent = QAgent(level_index, alpha, gamma, seed=agent_seed,
                   phase_period=phase_period_for(env), env_kwargs=env_kwargs)

    history = {
        "episode_reward": [], "episode_outcome": [], "episode_steps": [],
        "eval_episode": [], "eval_env_steps": [],
        "eval_success": [], "eval_reward": [],
        "config": {"level": level_index, "episodes": episodes, "alpha": alpha,
                   "alpha_end": alpha_end, "gamma": gamma, "eps_start": eps_start,
                   "eps_end": eps_end, "explore_fraction": explore_fraction,
                   "agent_seed": agent_seed, "eval_every": eval_every,
                   "guard_radius": GUARD_RADIUS},
    }

    total_env_steps = 0
    decay_episodes = max(1, int(explore_fraction * episodes))

    for episode in range(1, episodes + 1):
        frac = min(1.0, (episode - 1) / decay_episodes)
        epsilon = eps_start + frac * (eps_end - eps_start)
        if alpha_end is not None:
            agent.alpha = alpha + (alpha_end - alpha) * (episode - 1) / max(1, episodes - 1)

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
            result = evaluate(agent, levels=(level_index,), seeds=val_seeds,
                              env_kwargs=env_kwargs)["overall"]
            history["eval_episode"].append(episode)
            history["eval_env_steps"].append(total_env_steps)
            history["eval_success"].append(result["success_rate"])
            history["eval_reward"].append(result["mean_reward"])

        if progress is not None:
            progress(episode, history)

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


def run_experiment(level_index=0, agent_seeds=(0, 1, 2), episodes=None,
                   out_dir="results", reference_success=None, **train_kwargs):
    """Train several seeds, evaluate on the TEST seeds, save figure + JSON.

    The saved "best agent" is chosen by its final VALIDATION score, never by
    the test seeds (choosing on the test set would leak it).
    """
    episodes = episodes or EPISODES_PER_LEVEL[level_index]
    train_kwargs.setdefault("eval_every", max(1, episodes // 30))
    histories, finals = [], []
    best_agent, best_val = None, -float("inf")

    for seed in agent_seeds:
        t0 = time.perf_counter()
        agent, history = train(level_index, episodes, agent_seed=seed, **train_kwargs)
        history["train_seconds"] = time.perf_counter() - t0
        test = evaluate(agent, levels=(level_index,), seeds=EVAL_SEEDS)["overall"]
        history["test"] = test
        histories.append(history)
        finals.append(test)
        val_score = history["eval_success"][-1] + 1e-3 * history["eval_reward"][-1]
        if val_score > best_val:
            best_agent, best_val = agent, val_score
        print(f"L{level_index + 1} seed {seed}: test success {test['success_rate']:.2f}, "
              f"reward {test['mean_reward']:.2f}, Q-table {history['q_table_size']}, "
              f"steps to 90% = {steps_to_threshold(history)}, "
              f"{history['train_seconds']:.0f}s", flush=True)

    name = f"q_learning_level{level_index + 1}"
    plot_learning_curves(
        histories, os.path.join(out_dir, f"{name}_learning_curve.png"),
        f"Q-learning on {LEVELS[level_index]['name']} ({len(agent_seeds)} training seeds)",
        reference=reference_success,
        smooth=max(10, episodes // 60),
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
    import sys

    from learning.astar_agent import AStarAgent, RandomAgent

    levels = [int(a) - 1 for a in sys.argv[1:]] or [0, 1, 2]     # e.g.  python q_learning.py 2 3
    q_by_level, astar_by_level, random_by_level = {}, {}, {}
    for level in levels:
        astar = evaluate(AStarAgent(), levels=(level,), seeds=EVAL_SEEDS)
        summary, _, best = run_experiment(
            level_index=level, reference_success=astar["overall"]["success_rate"]
        )
        print(f"\nLevel {level + 1} summary:")
        for key, value in summary.items():
            print(f"  {key}: {value}")
        print()
        q_by_level[level] = evaluate(best, levels=(level,), seeds=EVAL_SEEDS)["by_level"][level]
        astar_by_level[level] = astar["by_level"][level]
        random_by_level[level] = evaluate(RandomAgent(0), levels=(level,), seeds=EVAL_SEEDS)["by_level"][level]

    plot_comparison(
        {"random": {"by_level": random_by_level}, "A*": {"by_level": astar_by_level},
         "Q-learning (best seed)": {"by_level": q_by_level}},
        os.path.join("results", "q_learning_comparison.png"),
        "Q-learning vs baselines (test seeds)",
    )