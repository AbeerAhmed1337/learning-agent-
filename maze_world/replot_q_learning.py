"""replot_q_learning.py - redraw all Q-learning figures from the saved JSON files.

No retraining: reads available learning/results/q_learning_level{1,2,3}.json
files (written by q_learning.py) and their saved best agents, then rebuilds
    results/q_learning_level{1,2,3}_learning_curve.png
    results/q_learning_sample_efficiency.png
    results/q_learning_comparison.png
and prints the numbers to quote in the report. Levels without both result
files are skipped with a warning.
"""

import json
import os

import numpy as np

from learning.astar_agent import AStarAgent, RandomAgent
from evaluate import evaluate
from game_config import LEVELS
from learning.plots import plot_comparison, plot_learning_curves, plot_sample_efficiency
from learning.q_learning import QAgent, steps_to_threshold

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "learning", "results")

histories_by_level = {}
agent_paths = {}
for level in range(3):
    history_path = os.path.join(OUT, f"q_learning_level{level + 1}.json")
    agent_path = os.path.join(OUT, f"q_learning_level{level + 1}_best_agent.pkl")
    missing = [path for path in (history_path, agent_path) if not os.path.isfile(path)]
    if missing:
        print(f"Skipping Level {level + 1}: missing {', '.join(os.path.basename(p) for p in missing)}")
        continue

    with open(history_path) as f:
        histories = json.load(f)["histories"]
    if not histories:
        raise ValueError(f"No training histories found in {history_path}")

    histories_by_level[level] = histories
    agent_paths[level] = agent_path

    astar = evaluate(AStarAgent(), levels=(level,))["by_level"][level]
    episodes = histories[0]["config"]["episodes"]
    plot_learning_curves(
        histories, os.path.join(OUT, f"q_learning_level{level + 1}_learning_curve.png"),
        f"Q-learning on {LEVELS[level]['name']} ({len(histories)} training seeds)",
        reference=astar["success_rate"], smooth=max(10, episodes // 60),
    )

    steps = [steps_to_threshold(h) for h in histories]
    done = [s for s in steps if s is not None]
    test = [h["test"]["success_rate"] for h in histories]
    print(f"Level {level + 1}: test success {np.mean(test):.2f} +/- {np.std(test):.2f} | "
          f"steps to stable 90%: {steps} "
          f"(mean {np.mean(done):,.0f} over {len(done)}/{len(steps)} seeds)")

if not histories_by_level:
    raise FileNotFoundError(f"No complete Q-learning results found in {OUT}")

plot_sample_efficiency(
    histories_by_level, os.path.join(OUT, "q_learning_sample_efficiency.png"),
    "Q-learning: real environment steps needed",
)

best_by_level = {}
for level in histories_by_level:
    agent = QAgent.load(agent_paths[level])
    best_by_level[level] = evaluate(agent, levels=(level,))["by_level"][level]
available_levels = tuple(histories_by_level)
results = {
    "random": evaluate(RandomAgent(0), levels=available_levels),
    "A*": evaluate(AStarAgent(), levels=available_levels),
    "Q-learning (best seed by validation)": {"by_level": best_by_level},
}
plot_comparison(results, os.path.join(OUT, "q_learning_comparison.png"),
                "Q-learning vs baselines (test seeds)")
print(f"figures written to {OUT} for levels {[level + 1 for level in available_levels]}")
