"""Comparison of all agents on the game: 100 episodes per level on evaluation seeds 10,000-10,099
(the same seeds for every agent), through the shared evaluate.py harness with the game created by
game_config.env_kwargs("v2").

Agents
    random            RandomAgent(seed 0)
    astar             AStarAgent (no model of guard movement)
    q_learning        the best Q agent per level from results_v2/ (loaded with the helper the
                      viewer uses), greedy; decisions in states missing from the Q-table are counted
    true_dynamics     depth-1 planner, env.clone(), K clones per action (default: the K of the tuning)
    world_model+rule  depth-1 planner, uniform_ce_all_e30_game2 + reward_done_v2_game2, detector rule
    world_model+v2_or_rule   the same models, detector "v2_or_rule" (the rule OR the termination head)
    world_model+rule+chaser_expert  same as world_model+rule, but exact chaser-rule positions
    world_model+rule+sampled_patrol  same as world_model+rule, but samples patrol futures from
                                    the known game rule and averages their scores
    world_model+rule+sampled_patrol+chaser_expert
                                    sampled patrol futures plus exact chaser-rule positions
The planners use the parameters (alpha, beta, alpha_c) chosen by learning.tune_planner_game on
validation seeds, separately per simulator (the detector v2_or_rule uses the world model's values).
The sampled-patrol and combined hybrid planners reuse the ordinary world-model planner's
parameters. Both are opt-in through --only; existing default comparisons are unchanged.

Per-episode records: config, level, seed, outcome, return (also "reward"), steps, coins, killed_by,
decision_ms, plus waits / back_and_forth / distinct_cells. Per level and overall: success, caught,
timeout, mean return, mean coins, mean steps, decision time, and where agents die.
Paired comparisons by (level, seed): the world-model planner against the true-dynamics planner and
against Q-learning, rule against v2_or_rule, and the chaser expert against the learned-chaser
baseline; sampled patrol against both the learned-patrol baseline and true dynamics. The expert
and sampled-patrol comparisons reuse the baseline's tuned parameters to isolate the prediction
change. Only the initial state is shared between two paired episodes; once two agents choose
different actions the episodes diverge.

Run from the maze_world directory:
    python -m learning.run_planner_game
Writes results/planner_comparison_game.json; refuses to overwrite it.
"""

import argparse
import json
import time
from datetime import date
from pathlib import Path

from evaluate import aggregate, evaluate
from game_config import env_kwargs
from learning.astar_agent import AStarAgent, RandomAgent
from learning.planner import (
    DepthOnePlanner, LoggedAgent, TrueDynamicsSimulator, WorldModelSimulator)
from learning.results_io import RESULTS_DIR
from learning.run_planner_depth1 import GreedyQ, paired, summarize_logs
from learning.viewer_agents import load_q_agent, q_agent_path

EVAL_START = 10_000
LEVEL_LABELS = ("level_0", "level_1", "level_2")
CONFIG_ORDER = ("random", "astar", "q_learning", "true_dynamics", "world_model+rule",
                "world_model+v2_or_rule", "world_model+rule+chaser_expert",
                "world_model+rule+sampled_patrol",
                "world_model+rule+sampled_patrol+chaser_expert")
AGENT_WIDTH = max(map(len, CONFIG_ORDER)) + 1
PAIRS = (("world_model+rule", "true_dynamics"), ("world_model+v2_or_rule", "true_dynamics"),
         ("world_model+rule", "q_learning"), ("world_model+v2_or_rule", "q_learning"),
         ("world_model+rule", "world_model+v2_or_rule"),
         ("world_model+rule+chaser_expert", "world_model+rule"),
         ("world_model+rule+chaser_expert", "true_dynamics"),
         ("world_model+rule+sampled_patrol", "world_model+rule"),
         ("world_model+rule+sampled_patrol", "true_dynamics"),
         ("world_model+rule+sampled_patrol+chaser_expert",
          "world_model+rule+sampled_patrol"),
         ("world_model+rule+sampled_patrol+chaser_expert",
          "world_model+rule+chaser_expert"))


def load_params(files=None):
    """Chosen planner parameters per simulator, from results/planner_params_game.json or, if the
    two simulators were tuned separately, from planner_params_game_<simulator>.json (or from the
    given files)."""
    chosen, samples = {}, None
    for path in files or [RESULTS_DIR / name for name in (
            "planner_params_game.json", "planner_params_game_true_dynamics.json",
            "planner_params_game_world_model.json")]:
        path = Path(path)
        if path.exists():
            data = json.loads(path.read_text())
            for sim, values in data["chosen"].items():
                chosen.setdefault(sim, values)
            samples = samples or data.get("true_dynamics_samples")
    missing = {"true_dynamics", "world_model"} - set(chosen)
    if missing:
        raise SystemExit(f"no tuned parameters for {sorted(missing)}; run "
                         "python -m learning.tune_planner_game first")
    return chosen, samples


def build_agents(chosen, samples, world, reward, coin_reward, patrol_samples=8,
                 include_sampled_patrol=False, include_sampled_patrol_chaser=False):
    td, wm = chosen["true_dynamics"], chosen["world_model"]

    def world_planner(detector, chaser_expert=False, sampled_patrols=1):
        sim = WorldModelSimulator(world, reward, detector=detector, coin_reward=coin_reward,
                                  chaser_expert=chaser_expert,
                                  patrol_samples=sampled_patrols)
        return DepthOnePlanner(sim, wm["alpha"], wm["beta"], seed=0, alpha_c=wm["alpha_c"])

    agents = {
        "random": RandomAgent(seed=0),
        "astar": AStarAgent(),
        "true_dynamics": DepthOnePlanner(TrueDynamicsSimulator(n_samples=samples), td["alpha"],
                                         td["beta"], seed=0, alpha_c=td["alpha_c"]),
        "world_model+rule": world_planner("rule"),
        "world_model+v2_or_rule": world_planner("v2_or_rule"),
        "world_model+rule+chaser_expert": world_planner("rule", chaser_expert=True),
    }
    if include_sampled_patrol:
        agents["world_model+rule+sampled_patrol"] = world_planner(
            "rule", sampled_patrols=patrol_samples)
    if include_sampled_patrol_chaser:
        agents["world_model+rule+sampled_patrol+chaser_expert"] = world_planner(
            "rule", chaser_expert=True, sampled_patrols=patrol_samples)
    return agents


def tag_episodes(res, logged, name):
    for e in res["episodes"]:
        e.update(logged.log[(e["level"], e["seed"])])
        e["config"] = name
        e["return"] = e["reward"]
    return res


def evaluate_q_learning(seeds, kwargs):
    """The best Q agent of every level (results_v2), greedy, one agent per level, same seeds."""
    episodes, by_level, unseen, paths = [], {}, {}, {}
    t0 = time.perf_counter()
    for level in (0, 1, 2):
        agent = GreedyQ(load_q_agent(level, "v2"))
        paths[str(level)] = str(q_agent_path(level, "v2"))
        logged = LoggedAgent(agent, "q_learning")
        res = tag_episodes(evaluate(logged, levels=(level,), seeds=seeds, env_kwargs=kwargs),
                           logged, "q_learning")
        episodes += res["episodes"]
        by_level[level] = res["by_level"][level]
        unseen[str(level)] = {"decisions": agent.n_calls, "unseen_state_decisions": agent.n_unseen,
                              "unseen_fraction": agent.n_unseen / max(1, agent.n_calls),
                              "q_table_states": len(agent.agent.q)}
    return {"episodes": episodes, "by_level": by_level, "overall": aggregate(episodes),
            "log_summary": summarize_logs(episodes), "unseen_state_stats": unseen,
            "source_files": paths, "wall_seconds": time.perf_counter() - t0}


def print_table(results):
    print(f"\n{'agent':<{AGENT_WIDTH}}{'scope':<9}{'success':>8}{'caught':>8}{'timeout':>9}{'return':>8}"
          f"{'coins':>7}{'steps':>7}{'ms/step':>9}")
    for name in CONFIG_ORDER:
        if name not in results:
            continue
        res = results[name]
        rows = [("overall", res["overall"])] + [(f"level {l + 1}", res["by_level"][l])
                                                for l in (0, 1, 2)]
        for scope, m in rows:
            print(f"{name:<{AGENT_WIDTH}}{scope:<9}{m['success_rate']:>8.2f}{m['caught_rate']:>8.2f}"
                  f"{m['timeout_rate']:>9.2f}{m['mean_reward']:>8.2f}{m['mean_coins']:>7.2f}"
                  f"{m['mean_steps']:>7.1f}{m['mean_decision_ms']:>9.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--episodes", type=int, default=100, help="per level")
    parser.add_argument("--eval-start", type=int, default=EVAL_START,
                        help="first evaluation seed (default: 10000)")
    parser.add_argument("--samples", type=int, default=None,
                        help="K for the true-dynamics planner (default: the tuned K)")
    parser.add_argument("--patrol-samples", type=int, default=8,
                        help="sampled patrol futures per action for the sampled-patrol planner")
    parser.add_argument("--world", default="uniform_ce_all_e30_game2")
    parser.add_argument("--reward", default="reward_done_v2_game2")
    parser.add_argument("--only", nargs="*", default=None, choices=CONFIG_ORDER,
                        help="subset of agents; new sampled-patrol variants run only when selected")
    parser.add_argument("--params", nargs="*", default=None,
                        help="tuned-parameter file(s) (default: results/planner_params_game*.json)")
    parser.add_argument("--out", default=str(RESULTS_DIR / "planner_comparison_game.json"))
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} already exists; not overwriting")

    kwargs = env_kwargs("v2")
    chosen, tuned_samples = load_params(args.params)
    samples = args.samples or tuned_samples or 8
    seeds = list(range(args.eval_start, args.eval_start + args.episodes))
    print("game:", {"patrol_random_p": kwargs["patrol_random_p"],
                    "coin_reward": kwargs["coin_reward"]}, f"| evaluation seeds {seeds[0]}-{seeds[-1]}")
    print("planner parameters:", chosen, f"| true-dynamics K = {samples}")
    print("sampled-patrol futures per action:", args.patrol_samples)

    wanted = (set(args.only) if args.only
              else set(CONFIG_ORDER) - {"world_model+rule+sampled_patrol",
                                        "world_model+rule+sampled_patrol+chaser_expert"})
    agents = build_agents(chosen, samples, args.world, args.reward, kwargs["coin_reward"],
                          patrol_samples=args.patrol_samples,
                          include_sampled_patrol="world_model+rule+sampled_patrol" in wanted,
                          include_sampled_patrol_chaser=(
                              "world_model+rule+sampled_patrol+chaser_expert" in wanted))
    results = {}
    for name, agent in agents.items():
        if name not in wanted:
            continue
        logged = LoggedAgent(agent, name)
        t0 = time.perf_counter()
        res = tag_episodes(evaluate(logged, seeds=seeds, env_kwargs=kwargs), logged, name)
        res["wall_seconds"] = time.perf_counter() - t0
        res["log_summary"] = summarize_logs(res["episodes"])
        results[name] = res
        print(f"{name}: done in {res['wall_seconds']:.0f}s", flush=True)
    if "q_learning" in wanted:
        results["q_learning"] = evaluate_q_learning(seeds, kwargs)
        print(f"q_learning: done in {results['q_learning']['wall_seconds']:.0f}s")
        for level, s in results["q_learning"]["unseen_state_stats"].items():
            print(f"  level index {level}: {s['unseen_state_decisions']} of {s['decisions']} "
                  f"decisions in states missing from the Q-table ({100 * s['unseen_fraction']:.2f}%)")

    print_table(results)
    print("\nWHERE AGENTS DIE (caught episodes by enemy type) and timeouts")
    for name in CONFIG_ORDER:
        if name in results:
            for scope, s in results[name]["log_summary"].items():
                print(f"  {name:<{AGENT_WIDTH}}{scope:<9} killed_by={s['killed_by']} "
                      f"timeouts={s['timeout_episodes']}")

    comparisons = {f"{a} vs {b}": paired(results[a]["episodes"], results[b]["episodes"])
                   for a, b in PAIRS if a in results and b in results}
    print("\nPAIRED COMPARISONS by (level, seed): A vs B (success: only A / only B, p; "
          "return: mean A-B, A higher / B higher, p)")
    for key, scopes in comparisons.items():
        for scope, d in scopes.items():
            print(f"  {key:<46}{scope:<9} success only-A {d['success_only_a']} only-B "
                  f"{d['success_only_b']} (p={d['success_sign_test_p']:.3f}); return diff "
                  f"{d['return_mean_diff_a_minus_b']:+.2f}, A> {d['return_a_higher']} B> "
                  f"{d['return_b_higher']} (p={d['return_sign_test_p']:.3f})")

    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({
        "date": date.today().isoformat(),
        "game": {"patrol_random_p": kwargs["patrol_random_p"], "coin_reward": kwargs["coin_reward"]},
        "eval_seeds": [seeds[0], seeds[-1]], "episodes_per_level": args.episodes,
        "harness": "evaluate.evaluate (shared), same seeds for every agent",
        "planner_parameters": chosen, "true_dynamics_samples": samples,
        "sampled_patrol_futures": args.patrol_samples,
        "world_model": {"world": args.world, "reward_head": args.reward},
        "q_learning": None if "q_learning" not in results else {
            "source_files": results["q_learning"]["source_files"],
            "unseen_state_stats": results["q_learning"]["unseen_state_stats"],
            "agent_selection": "best agent per level, chosen on validation seeds 5000-5029; greedy"},
        "results": {k: {"overall": v["overall"],
                        "by_level": {str(l): m for l, m in v["by_level"].items()},
                        "log_summary": v["log_summary"], "wall_seconds": v["wall_seconds"],
                        "episodes": v["episodes"]} for k, v in results.items()},
        "paired_comparisons": comparisons,
        "notes": ["one model seed per world model / reward head",
                  "paired = same initial state per (level, seed); trajectories diverge",
                  "terminal scoring: exit = +10 and caught = -10 replace the predicted reward; "
                  "true dynamics excludes the -5 timeout reward from its score",
                  "world_model+rule+chaser_expert replaces only the predicted chaser cells with "
                  "the exact game rule and uses the same tuned parameters as world_model+rule",
                  "world_model+rule+sampled_patrol uses sampled patrol positions from env.clone() "
                  "and the same parameters as world_model+rule",
                  "world_model+rule+sampled_patrol+chaser_expert adds exact chaser-rule positions "
                  "to sampled patrol positions and uses the same parameters as world_model+rule",
                  "the world-model planner with the detector v2_or_rule uses the parameters tuned "
                  "with the rule detector"],
    }, indent=2) + "\n")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
