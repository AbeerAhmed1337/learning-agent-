import argparse
import json
import time

import pygame

from game_config import LEVELS, WINDOW_SIZE
from gameplay import AStarAgent, Env, QLearningAgent, evaluate_agent, plot_learning, run_random_baseline, train_q_learning
from rendering import build_assets, play_keyboard_mode, render_agent_mode, render_astar_mode

from game_config import *
from gameplay import *
from rendering import *


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--astar", action="store_true", help="Evaluate A* baseline")
    parser.add_argument("--episodes", type=int, default=5000)
    parser.add_argument("--level", type=int, default=0, choices=[0, 1, 2])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--eval-episodes", type=int, default=30)
    parser.add_argument("--load", type=str, default=None)
    parser.add_argument("--save", type=str, default=None)
    parser.add_argument("--plot", type=str, default=None)
    parser.add_argument("--render-agent", action="store_true")
    parser.add_argument("--render-astar", action="store_true")
    parser.add_argument("--explore", type=float, default=0.0)
    args = parser.parse_args()

    if args.headless:
        results = run_random_baseline(args.level, args.episodes, seed=args.seed)
        n = len(results)
        print(f"\n=== Random policy - Level {args.level} ===")
        print(f"Episodes: {n}")
        print(f"Avg reward: {sum(r['reward'] for r in results)/n:+.3f}")
        print(f"Avg steps:  {sum(r['steps'] for r in results)/n:.1f}")
        print(f"Success:    {sum(r['success'] for r in results)/n*100:.1f}%")
        print(f"Caught:     {sum(r['caught'] for r in results)/n*100:.1f}%")
        print(f"Timeout:    {sum(r['timeout'] for r in results)/n*100:.1f}%\n")
        return

    if args.astar:
        env = Env(args.level)
        agent = AStarAgent(LEVELS[args.level])
        rng = __import__('random').Random(args.seed)

        start_time = time.time()
        result = evaluate_agent(env, agent, rng, num_episodes=args.episodes)
        elapsed = time.time() - start_time

        print(f"\n=== A* Baseline - Level {args.level} ({LEVELS[args.level]['name']}) ===")
        print(f"Episodes:   {args.episodes}")
        print(f"Avg reward: {result['avg_reward']:+.3f}")
        print(f"Success:    {result['success_rate']*100:.1f}%")
        print(f"Avg steps:  {result['avg_steps']:.1f}")
        print(f"Caught:     {result['caught_rate']*100:.1f}%")
        print(f"Timeout:    {result['timeout_rate']*100:.1f}%")
        print(f"Eval time:  {elapsed:.2f}s ({elapsed/args.episodes*1000:.2f}ms per episode)\n")
        return

    if args.train:
        random_results = run_random_baseline(args.level, args.eval_episodes, seed=args.seed)
        random_avg = sum(r["reward"] for r in random_results) / len(random_results)
        print(f"Random baseline avg reward (for reference): {random_avg:+.3f}")
        agent, train_rewards, eval_data = train_q_learning(args.level, args.episodes, seed=args.seed, eval_every=args.eval_every, eval_episodes=args.eval_episodes, save_path=args.save)
        print(f"\n=== Summary - Level {args.level} ===")
        if eval_data:
            final = eval_data[-1]
            print(f"Final eval reward:  {final['avg_reward']:+.3f}  (random baseline: {random_avg:+.3f})")
            print(f"Final success rate: {final['success_rate']*100:.1f}%")
            print(f"Final avg steps:    {final['avg_steps']:.1f}")
            print(f"Final caught rate:  {final['caught_rate']*100:.1f}%")
        print(f"Q-table size: {len(agent.q):,} states")
        if args.plot:
            plot_learning(train_rewards, eval_data, random_avg, args.plot)
            with open(args.plot.rsplit('.', 1)[0] + '_metrics.json', 'w') as f:
                json.dump({"level": args.level, "episodes": args.episodes, "random_baseline_avg": random_avg, "train_rewards": train_rewards, "eval_data": eval_data}, f, indent=2)
        return

    pygame.init()
    screen = pygame.display.set_mode(WINDOW_SIZE)
    pygame.display.set_caption("Key-Door Escape")
    clock = pygame.time.Clock()
    for i, level in enumerate(LEVELS):
        from gameplay import bfs_path
        if bfs_path(level["player_start"], level["door_cell"], level["walls"]) is None:
            raise RuntimeError(f"Level {i} has no path!")
        print(f"[level {i}] path ok")
    assets = build_assets()

    if args.render_astar:
        render_astar_mode(screen, assets, clock, args.level, args.seed)
    elif args.render_agent:
        if not args.load:
            raise SystemExit("--render-agent requires --load <qtable.pkl>")
        render_agent_mode(screen, assets, clock, args.level, args.load, args.seed, explore=args.explore)
    else:
        play_keyboard_mode(screen, assets, clock)
    pygame.quit()


if __name__ == "__main__":
    main()
