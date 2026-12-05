# Game v2: changes and how to use them

Branch `game-v2`, written 2026-11-30. **v1 is still the default and is unchanged.** v2 is selected with explicit parameters (`--version v2`), not with environment variables.
Sources: the implementation and test reports, the saved results in `results_v2/`, and the partner's v1 JSON files. Where a statement comes from a report and not from reading the code, it says so.

## 1. Why v2

In v1 the game is deterministic after `reset(seed)`. Randomness only picks each patrol's start waypoint and direction, so each level has only 8, 6 and 36 distinct starting games (counted from `MazeEnv.reset` over seeds 0-19,999), and every test game also occurs in training. A tabular Q-learning agent can memorise all of them (100% on every level), and a held-out test cannot tell memorisation from learning. v2 adds randomness during play and a stronger coin incentive.

## 2. What changes

| | v1 (default) | v2 |
|---|---|---|
| Patrol movement | Follows its route | On each patrol move, with probability `p = 0.2` it steps to a uniformly random walkable neighbour instead |
| Patrol timing | Every 5th tick | Unchanged |
| Chaser | Deterministic (detects within 5 cells, remembers 12 ticks, moves every 3rd tick) | Unchanged, still deterministic by design |
| Coin reward | +1.0 (+0.98 net of the step cost) | +2.0 (+1.98 net) |
| Other rewards, actions, observation format, levels | - | Unchanged |
| `env.clone()` | Copies the random state | Gets its own generator and never replays the real future (see section 4) |

## 3. How to use

```
python game.py --version v2                         # play it
python -m learning.watch_agent --agent q_learning --level 1 --seed 10001 --version v2
python -m learning.run_q_learning_v2 --levels 1 2   # default version is v2
python test_game_v2.py                              # tests
```

Flags (shared through `version_args.py`): `--version {v1,v2}`, `--patrol-p P`, `--coin-reward R` override the preset values. In code:

```python
from game_config import env_kwargs
env = MazeEnv(level, seed=seed, **env_kwargs("v2"))   # v1 -> {} ; v2 -> {"coin_reward": 2.0, "patrol_random_p": 0.2}
```

## 4. Implementation

- `MazeEnv(..., patrol_random_p=0.0, coin_reward=None)`. `coin_reward=None` means `REWARDS["coin"]` (1.0). Both are stored on the instance and copied by `clone()`.
- The patrol draw uses a **separate generator** (`step_rng`) seeded from the reset seed. It does not touch the generator used in `reset()`, so v2 start states equal v1 start states, and the same seed with the same actions gives the same v2 episode. v1 makes no extra random draws.
- After a random step the patrol keeps heading for its current target waypoint. If the random step lands on that waypoint, the path index advances as usual.
- **v2 `clone()`:** the clone's generator is seeded from the reset seed, the current tick and a per-env clone counter. It does not copy or consume the parent's generator. v1 `clone()` still copies the random state, so a planner that clones in v2 cannot see the real future random draws.
- The old environment-variable mechanism (`MAZE_VERSION`, `COIN_REWARD`, `PATROL_RANDOM_P`) was removed. The only remaining `os.environ` use is in a test, to set `PYTHONHASHSEED`.

## 4b. Files changed

| File | Change | Owner |
|---|---|---|
| `environment.py` | The two arguments, `step_rng`, v2 `clone()` | Partner file, backward compatible |
| `game_config.py` | `V2` preset, `env_kwargs()`; docstring note that determinism is a v1 property | Partner file |
| `game.py` | `--version` flag, `MazeGame(env_kwargs=...)` | Partner file |
| `evaluate.py`, `env_utils.py` | Optional `env_kwargs=None` on `evaluate()` and `collect_transitions()` | Partner files (before this, they only passed `max_steps`) |
| `learning/q_learning.py` | Optional `env_kwargs=None` and `progress=None` on `train()`; `env_kwargs` on `QAgent` | Partner file; defaults keep the old behaviour |
| `version_args.py` | New: shared flags | New |
| `learning/run_q_learning_v2.py` | New: v2 Q-learning runner (calls the partner's `train()` and `QAgent`) | New |
| `learning/make_q_figures_v2.py` | New: figures from the saved JSON | New |
| `learning/watch_agent.py`, `learning/viewer_agents.py` | `--version`, `--q-agent`, v2 agent loading | Ours |
| `learning/collect_chaser_data.py` | `--version`; writes `<out>.meta.json` | Partner file |
| `record_golden_v1.py`, `golden_v1_trajectories.pkl`, `test_game_v2.py` | New: golden recording (made before any edit) and tests | New |

## 5. Tests (`python test_game_v2.py`)

| Test | Checks | Result |
|---|---|---|
| a | v1 reproduces the golden games: 90 episodes, 9,327 steps, identical | PASS |
| b, b2 | v2: same seed and actions give the same episode, in-process and in a separate process | PASS |
| c | v2 start states equal v1 start states (seeds 0-29, all levels) | PASS |
| d | 24,000 patrol moves, 3,530 off-route (raw share 0.1471). A random step can coincide with the route step, so the estimated p is 0.2036 (target 0.2 +/- 0.015) | PASS |
| e | Clones differ from each other, do not replay the real future, and leave the parent's stream untouched | PASS |
| f | `multistep_error --self-check`: 29,930 identical. It only checks stored transitions, so it does not exercise the v2 dynamics | PASS |
| g | Coin reward is 2.0 in v2 and `clone()` copies it | PASS |

`test_enviroment.py` (the partner's tests): 17/17 under both versions.

## 6. Q-learning on v2

**Setup.** `learning/run_q_learning_v2.py` uses the partner's hyperparameters and code. Episodes per level: 9,000 / 90,000 / 240,000 (v1: 3,000 / 30,000 / 80,000, about 3x). Training seeds below 5,000, best agent chosen on validation seeds 5,000-5,029, final test greedy on seeds 10,000-10,099 (100 episodes). Outputs go to `results_v2/` with the prefix `q_learning_v2_`, and never into the v1 folders.
**Agent seeds:** Level 1 has 3, Levels 2 and 3 have 1 each (a laptop failure interrupted the first runs).

**Test success** (100 episodes, one agent seed on Levels 2 and 3):

| Level | v2-trained Q | v1-trained Q on v2 | A* on v2 | v1-trained Q on v1 |
|---|---|---|---|---|
| 1 Courtyard | 100% | 99% | 100% | 100% |
| 2 Warrens | 98% | 77% | 32% | 100% |
| 3 Gauntlet | 93% | 56% | 70% | 100% |

"v1-trained Q on v2" is the partner's original agent tested on the v2 game without retraining. It is the evidence that part of the old 100% came from memorising the deterministic games.

**Cost and behaviour of the v2-trained agents:**

| | Level 2 | Level 3 |
|---|---|---|
| Steps to 90% validation success, v1 (partner's 3 seeds) | 0.50M - 1.47M | 1.63M - 3.67M |
| Steps to 90%, v2 (1 seed) | 2.42M | 11.10M |
| Q-table states | 144,798 | 477,683 |
| Decisions in states missing from the table | 7 of 6,099 (0.11%) | 70 of 4,046 (1.7%) |
| Mean coins / mean steps | 3.99 of 4 / 61 | 3.94 of 6 / 40 |
| Training time (one seed, this laptop) | 379 s | 779 s |

Level 1 values (3 seeds) are in `results_v2/q_learning_v2_summary.json`.

## 7. Viewer

`--version v2` loads `results_v2/q_learning_v2_level{N}_best_agent.pkl` and reads the training facts from `results_v2/q_learning_v2_level{N}.json`. A missing file stops the viewer with the path searched; it never falls back to a v1 agent. `--q-agent {auto,v1,v2}` lets you run a v1 agent on the v2 game on purpose. The panel shows which agent is loaded and which game is played. The world-model agents in the viewer still load v1-trained models.

## 8. Not yet v2 (important)

The game and Q-learning are v2. **The world-model stack is still v1:**
- All transition datasets (`transitions_*.pkl`) and all world models, reward models and results were generated under v1.
- `learning/reward_model.py` hard-codes the reward classes; the coin class (0.98) becomes 1.98 under v2.
- `rollout.py`, `evaluate_world_model.py` and `multistep_error.py` assume a fixed patrol route. With p = 0.2, even a perfect model has a patrol exact-match ceiling of about 97% (my own arithmetic), so a probability-based metric is needed.
- The planners that call `env.clone()` (`planner.py`, `true_planner.py`, `astar_agent.py`, `diag_chaser_mix.py`) assume the clone predicts the real future. Under v2 it does not, by design, so the true-dynamics planner needs to average over several clone futures.
- Scripts that call `evaluate()` or `collect_transitions()` run v1 unless given the flag: `run_planner_depth1.py`, `tune_planner.py`, `tune_tempo_beta.py`, `generalization_holdout.py`, `run_astar.py`, `replot_q_learning.py`, `evaluate_world_model.py`; also the `__main__` block of `q_learning.py`.

## 9. Caveats and open decisions

- **p = 0.2 and coin = 2.0 are design choices, not tuned.** With p = 0.2 a Warrens episode of about 25-30 ticks has about one random patrol step. Higher values are available with `--patrol-p`.
- **Level 3 was still improving at the end:** 90% validation success came at episode 224,000 of 240,000, so 93% is probably below its plateau.
- Levels 2 and 3 have a single training seed, so there is no spread.
- v1 used 50 test episodes per seed and v2 uses 100, and v2 trained 3x as many episodes.
- Training seeds repeat every 5,000 episodes, and in v2 each seed also repeats the same patrol noise. The Q-table key does not contain the seed, so the effect is probably small, but it was not tested.
- The chaser stays deterministic on purpose: its detect / remember / forget rule is what makes the game rule-based.
- `git tag v1-results` marks the last v1 state.
