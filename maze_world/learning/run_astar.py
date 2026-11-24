"""run_astar.py - Experiment 1: classical search baseline on all three levels.

A* has no training, so its evidence is an evaluation: success rate, reward and
how episodes end, against the random agent as a floor. Uses the shared
evaluate() on the test seeds, so the numbers are directly comparable with
Q-learning, the planners and the world-model agents.

Run:  python run_astar.py
Writes results/astar_baseline.json, astar_comparison.png, astar_outcomes.png
"""

import os
import sys

# Allow this script to run directly from the learning directory.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from learning.astar_agent import AStarAgent, RandomAgent
from evaluate import EVAL_SEEDS, evaluate, format_table
from learning.plots import plot_comparison, plot_outcomes, save_json

OUT = "results"

astar = AStarAgent()
results = {
    "random": evaluate(RandomAgent(seed=0), seeds=EVAL_SEEDS),
    "A*": evaluate(astar, seeds=EVAL_SEEDS),
}

print(format_table(results))
plot_comparison(results, os.path.join(OUT, "astar_comparison.png"),
                "Experiment 1: A* vs random (test seeds)")
plot_outcomes(results, os.path.join(OUT, "astar_outcomes.png"),
              "Experiment 1: how episodes end (test seeds)")
save_json(
    {
        "agent_settings": {"danger_radius": astar.danger_radius,
                           "danger_cost": astar.danger_cost,
                           "wait_if_blocked": astar.wait_if_blocked},
        "test_seeds": [EVAL_SEEDS[0], EVAL_SEEDS[-1]],
        "results": {name: {"by_level": r["by_level"], "overall": r["overall"],
                           "episodes": r["episodes"]} for name, r in results.items()},
    },
    os.path.join(OUT, "astar_baseline.json"),
)
print("saved to", OUT)