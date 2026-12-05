"""evaluate.py - one evaluation harness for EVERY agent (A*, Q-learning,
planners, world-model agents), so all comparisons use identical conditions.

An agent is any callable  agent(env) -> action  (0..4).
Optional: if the agent has a .reset() method it is called before each episode.

Seed convention (keep it, and say so in the report):
    training / data collection : seeds 0 .. 9_999
    evaluation                 : EVAL_SEEDS (10_000 ..), never used for training
"""

import time

import numpy as np

from environment import MazeEnv

EVAL_SEEDS = list(range(10_000, 10_050))


def run_episode(agent, env, seed):
    """Play one episode with env.reset(seed=seed). Returns a result dict."""
    env.reset(seed=seed)
    if hasattr(agent, "reset"):
        agent.reset()

    decision_time = 0.0
    n_decisions = 0
    done = False
    info = None
    while not done:
        t0 = time.perf_counter()
        action = agent(env)
        decision_time += time.perf_counter() - t0
        n_decisions += 1
        _, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated

    # Optional hook (added for the planner experiments): lets an agent or a logging
    # wrapper inspect the final state, e.g. which enemy type caught the player.
    # Agents without an episode_end method are unaffected; results are unchanged.
    if hasattr(agent, "episode_end"):
        agent.episode_end(env, info)

    return {
        "outcome": info["outcome"],              # success | caught | timeout
        "reward": env.total_reward,
        "steps": env.steps,
        "coins": info["coins_collected"],
        "decision_ms": 1000.0 * decision_time / max(1, n_decisions),
    }


def aggregate(episodes):
    """Summary metrics over a list of episode results."""
    n = len(episodes)
    rewards = np.array([e["reward"] for e in episodes], dtype=float)

    def rate(name):
        return sum(e["outcome"] == name for e in episodes) / n

    return {
        "episodes": n,
        "success_rate": rate("success"),
        "caught_rate": rate("caught"),
        "timeout_rate": rate("timeout"),
        "mean_reward": float(rewards.mean()),
        "std_reward": float(rewards.std()),
        "mean_steps": float(np.mean([e["steps"] for e in episodes])),
        "mean_coins": float(np.mean([e["coins"] for e in episodes])),
        "mean_decision_ms": float(np.mean([e["decision_ms"] for e in episodes])),
    }


def evaluate(agent, levels=(0, 1, 2), seeds=EVAL_SEEDS, max_steps=None, env_kwargs=None):
    """Evaluate an agent on every (level, seed) pair.

    env_kwargs: optional extra MazeEnv keyword arguments (e.g. game_config.env_kwargs("v2")).
    Returns {"episodes": [...], "by_level": {level: metrics}, "overall": metrics}.
    """
    episodes = []
    for level in levels:
        kwargs = dict(env_kwargs or {})
        if max_steps is not None:
            kwargs["max_steps"] = max_steps
        env = MazeEnv(level, seed=seeds[0], **kwargs)
        for seed in seeds:
            result = run_episode(agent, env, seed)
            result["level"] = level
            result["seed"] = seed
            episodes.append(result)

    by_level = {
        level: aggregate([e for e in episodes if e["level"] == level])
        for level in levels
    }
    return {"episodes": episodes, "by_level": by_level, "overall": aggregate(episodes)}


def format_table(named_results):
    """Pretty-print {agent_name: evaluate(...) result} per level."""
    header = f"{'agent':<14}{'level':>6}{'success':>9}{'caught':>8}{'timeout':>9}{'reward':>16}{'ms/step':>9}"
    lines = [header, "-" * len(header)]
    for name, res in named_results.items():
        for level, m in res["by_level"].items():
            lines.append(
                f"{name:<14}{level + 1:>6}{m['success_rate']:>9.2f}{m['caught_rate']:>8.2f}"
                f"{m['timeout_rate']:>9.2f}"
                f"{m['mean_reward']:>10.2f} +/-{m['std_reward']:>4.1f}"
                f"{m['mean_decision_ms']:>9.3f}"
            )
    return "\n".join(lines)


if __name__ == "__main__":
    from learning.astar_agent import AStarAgent, RandomAgent

    results = {
        "random": evaluate(RandomAgent(seed=0)),
        "astar": evaluate(AStarAgent()),
    }
    print(format_table(results))