# Maze World: learning a world model and planning with it

Status: 2026-12-01. Sections 1–13 preserve the original report; the game2 TEMPO-inspired follow-up
is appended at the end. Every number carries a `(source: <file>.json)` tag; the files are in
`maze_world/results/` unless they start with `learning/results/`. Numbers are copied from the saved
JSON files; nothing here was recomputed, except the starting-configuration counts in section 2,
which were counted from the environment and say so. **Every result comes from one model seed per
model** (torch seed 0), so small differences between models can be seed noise. Levels are numbered
1 to 3 in this text; the code and JSON files use the indices 0, 1, 2 (Level 1 = The Courtyard =
index 0, Level 2 = The Warrens = index 1, Level 3 = The Gauntlet = index 2).

Figures are in `results/figures/` (see `results/figures/FIGURES.md`).

---

## 1. Overview

**Pipeline.**

1. A random player plays episodes in the Maze World; every step is logged as a record
   (observation, action, next observation, reward, flags). (source: `env_utils.py`)
2. Each state is encoded as 9 grids of 10x10 (wall, exit, coin, player, patrol, patrol_dir,
   patrol_target, chaser, chaser_target) plus a 15-number one-hot tick phase = 915 numbers; the
   action adds a 5-number one-hot, so the model input is 920 numbers. (source: `env_utils.py`,
   `learning/world_model.py`)
3. **World model:** an MLP 920 -> 256 -> 256 -> 700 predicts the 7 channels that can change (coin,
   player, patrol, patrol_dir, patrol_target, chaser, chaser_target). (source:
   `learning/world_model.py`)
4. **Reward/termination model:** an MLP 920 -> 128 -> 128 with two heads, termination (continue /
   reached_exit / caught) and reward (7 classes). (source: `reward_done_v2.json`)
5. **Planner:** from the real state, try all 5 actions with a simulator, score each result, play
   the best action, repeat (depth 1). Simulators: the true dynamics (`env.clone()`), the uniform
   world model, the critical-weighted world model. (source: `planner_depth1.json`)
6. All agents are evaluated with one shared harness on the same episode seeds.

**Final models.**

| Name | What it is |
|---|---|
| `uniform_ce_all_e30` | world model, loss `ce_all`, 30 epochs, uniform weights, seed 0 (source: `uniform_ce_all_e30.json`) |
| `critical3_ce_all_e30` | same, critical transitions weighted x3 (source: `critical3_ce_all_e30.json`) |
| `reward_done_v2` | reward/termination model with class weights capped at 20 (source: `reward_done_v2.json`) |

**Main findings.**

- One-step prediction on held-out episodes is very accurate for the player (99.86%), patrol (99.82%)
  and patrol target (99.94%), and weaker for the chaser (95.11%; 82.95% on critical transitions).
  (source: `uniform_ce_all_e30_guard_channels.json`)
- Running the model on its own predictions for 10 steps keeps player accuracy at 98.30% and patrol at
  99.70%, but the chaser falls to 85.22%. (source: `multistep_error.json`)
- A depth-1 planner with the true dynamics wins 100% of its games on every level. With the uniform
  world model it wins 91%, 20% and 12% on Levels 1, 2 and 3. (source: `planner_depth1.json`)
- A separate validation-selected guard penalty (beta = 0.25) raises the TEMPO-model planner from
  126/300 to 212/300 successes on the held-out planner seeds. This is a planner-scoring change, not
  an improvement to world-model prediction; at that same beta the TEMPO planner is not significantly
  better than the uniform-model planner. (section 6; sources: `planner_beta_tempo_vdiff_search.json`,
  `planner_depth1_tempo_beta.json`)
- Critical weighting gave no clear improvement over uniform weights. (section 7)
- Leaving a level out of training lowers accuracy sharply, most of all when the level has a new wall
  layout. (section 8)
- Q-learning reaches 100% success on all three levels, but the test set contains only a handful of
  distinct starting configurations (section 2), so this is not evidence of generalization.

---

## 2. Data and evaluation setup

**Training data.** 150,445 transitions from a random policy: 500 episodes per level, seeds 0 to 1,499
(Level 1 uses seeds 0-499, Level 2 seeds 500-999, Level 3 seeds 1,000-1,499). Transitions per level:
77,883 / 35,700 / 36,862 (source: `transitions_uniform.pkl`, counted). 11.8% are critical (source:
`uniform_ce_all_e30.json`).

**Held-out episodes** (never used for training): 300 random-policy episodes, 100 per level, seeds
10,000 to 10,299; 30,230 transitions (16,231 / 6,665 / 7,334 per level); 3,587 are critical (source:
`uniform_ce_all_e30_guard_channels.json`). The planner and the reference agents are evaluated on
100 held-out episodes per level, seeds 10,000 to 10,099 (source: `planner_depth1.json`). The Q-learning
agents were trained on seeds below 5,000 and selected on validation seeds 5,000-5,029 (source:
`learning/q_learning.py`); the planner parameters were chosen on the same validation seeds (source:
`planner_alpha_beta_search.json`).

**Critical transition** (definition in `env_utils.is_critical`): after the step a guard is within 2
cells of the player, or a chaser has just detected the player, or the player was caught.

**Metrics.** All one-step and multi-step numbers are exact match per transition. Player: the
highest-scoring cell equals the true next player cell. Patrol, patrol target, chaser: the model's k
highest-scoring cells (k = number of true occupied cells) must equal the true set exactly. Any single
wrong cell makes the whole transition wrong. The chaser exists only in Levels 2 and 3. (source:
`learning/evaluate_world_model.py`)

**Limitation: few distinct starting configurations.** After `reset()` the environment is
deterministic; randomness only picks each patrol's starting waypoint and direction. So each level has
only a handful of distinct starting configurations, and every configuration in the held-out episodes
also occurs in training:

| Level | Possible configurations | In world-model training data | In held-out world-model episodes | In planner seeds 10,000-10,099 | Held-out configurations also in training |
|---|---|---|---|---|---|
| 1 (Courtyard) | 8 | 8 | 8 | 8 | 8 of 8 |
| 2 (Warrens) | 6 | 6 | 6 | 6 | 6 of 6 |
| 3 (Gauntlet) | 36 | 36 | 35 | 35 | 35 of 35 |

*How this was counted (not stored in a JSON):* for each level I called `MazeEnv(level).reset(seed)` and
counted the distinct observations it returns (player, coins, enemy states including patrol waypoint
and direction, tick phase). Seeds 0-19,999 give 8, 6 and 36 distinct values, so these are all the
configurations that exist. I also counted the stored first observations of every episode in
`transitions_uniform.pkl` and `transitions_eval.pkl` and got the same numbers.

*What this means.* "Held-out" means new seeds and new action sequences, not new configurations. The
one-step and multi-step accuracies are measured on many different transitions (random actions), so
they are less affected. Agent success rates are much more affected: a deterministic agent plays the
same game every time it meets the same starting configuration, so 100 episodes per level contain only
8, 6 and 35 distinct games, and a tabular agent that has seen all of them can simply remember them.

---

## 3. World-model iterations

**Loss types.** `mse`: flat mean squared error over all 700 outputs. `ce`: 100-way cross-entropy on the
player channel, MSE on the rest. `ce_all`: cross-entropy on the player, binary cross-entropy per cell
on coin, patrol, patrol target and chaser (several cells can be active), MSE on patrol direction and
chaser target; BCE and MSE are summed over cells so that the few active cells are not diluted.
(source: `learning/world_model.py`)

| Version | Loss | Epochs | Final train loss | Player all (critical) | Patrol all (critical) | Patrol target all (critical) | Chaser all (critical) |
|---|---|---|---|---|---|---|---|
| 1 | `mse` | 10 | 0.0012 | 47.3 (not split) | not measured | not measured | not measured |
| 2 | `ce` | 10 | 0.00616 | 100.0 (100.0) | 42.35 (26.93) | 92.24 (90.35) | 86.44 (56.48) |
| 3 | `ce_all` | 10 | 1.4327 | 96.26 (86.03) | 96.94 (94.09) | 99.22 (98.27) | 92.91 (76.55) |
| 4 (final) | `ce_all` | 30 | 0.3413 | 99.86 (99.19) | 99.82 (98.72) | 99.94 (99.55) | 95.11 (82.95) |

Sources: row 1 `uniform_mse.json` (measured on the **training** set, no weights were saved, filled in
by hand from console output); row 2 `uniform_ce_guard_channels.json` and `uniform_ce.json`; row 3
`uniform_ce_all_guard_channels.json` and `uniform_ce_all.json`; row 4
`uniform_ce_all_e30_guard_channels.json` and `uniform_ce_all_e30.json`. Rows 2-4 are measured on the
held-out episodes. Final train losses of different loss types cannot be compared with each other.

What each step showed:

- **`mse`** learned to copy the player's position and ignore the action: per-level accuracy was 42.0%,
  52.8% and 53.3% (source: `uniform_mse.json`). Almost every output cell is 0, so "copy the
  current state" gives a low loss.
- **`ce`** fixed the player completely (100.0%) but the patrol channel stayed poor (42.35%)
  because it was still trained with MSE.
- **`ce_all`, 10 epochs** fixed the patrol and the patrol target; the player fell to 96.26% and the
  loss was still dropping.
- **`ce_all`, 30 epochs** (final): the training loss was still falling by 14.6% over the last 5 epochs
  (source: `uniform_ce_all_e30_guard_channels.json`), so the final model is probably not fully
  converged. This is a measured trend; that more epochs would help is not tested.

**Final model per level (held-out, all transitions, accuracy %).**
(source: `uniform_ce_all_e30_guard_channels.json`)

| Channel | Level 1 | Level 2 | Level 3 |
|---|---|---|---|
| player | 99.98 | 99.82 | 99.63 |
| patrol | 99.91 | 99.86 | 99.60 |
| patrol target | 99.96 | 99.94 | 99.89 |
| chaser | n/a (no chaser) | 95.08 | 95.15 |
| player, critical only | 99.83 | 99.22 | 98.57 |
| patrol, critical only | 99.06 | 99.22 | 97.94 |
| chaser, critical only | n/a | 84.04 | 81.95 |

**Chaser target.** On the 2,140 transitions that have a chaser target, the model picks the right cell
50.47% of the time (52.72% on critical transitions). The presence check is not informative: the model
says "target present" on every sample (recall 100.0%, specificity 0.17%). So the model has not learned
this channel. (source: `uniform_ce_all_e30_guard_channels.json`)

**File naming.** The `ce` model's weights are stored as `world_model_uniform.pth`, while its JSON
points to `world_model_uniform_ce.pth` (source: `uniform_ce.json`, note field).

---

## 4. Reward/termination model and the four "caught" detectors

**Design.** Input: the same 920 numbers as the world model, so the model can run on imagined states.
Heads: termination (continue / reached_exit / caught) and reward as a 7-way classification over the
values -10.07, -10.02, -9.02, -0.07, -0.02, +0.98, +9.98; these are the only non-timeout rewards the
rules allow. (source: `reward_done_v2.json`)

**Timeout is not predicted.** The 300-tick timeout cannot be read from the state, which holds only
the tick phase (step count modulo 15). I checked on the training data that identical state-action pairs
occur both with and without a timeout (script `learning/inspect_reward_data.py`; this check is not
saved in a JSON). Timeout transitions count as "continue" for termination and are excluded from the
reward loss: 78 training rows (source: `reward_done_v2.json`).

**Training data labels:** continue 149,023, reached_exit 56, caught 1,366 (source:
`reward_done_v2.json`). `reward_done_v1` used uniform weights. `reward_done_v2` weights each class by
min(20, n_max / n_c): continue 1.0, reached_exit 20, caught 20; reward classes -0.02 weight 1.0, -0.07
weight 2.60, all rare classes 20 (source: `reward_done_v2.json`).

**v1 against v2 on the held-out episodes** (30,230 transitions, 272 caught, 13 reached_exit; all 13 exits
are in Level 1):

| | v1 (uniform) | v2 (class-weighted) |
|---|---|---|
| Termination accuracy | 99.43% | 99.06% |
| Caught: recall (found / true) | 59.6% (162 / 272) | 75.7% (206 / 272) |
| Caught: precision | 73.0% (162 / 222 predicted) | 48.6% (206 / 424 predicted) |
| Exit: recall | 100% (13 / 13) | 92.3% (12 / 13) |
| Exit: precision | 92.9% | 100% |
| Reward value accuracy / mean absolute error | 99.41% / 0.0556 | 98.80% / 0.0941 |

(source: `reward_done_v1.json`, `reward_done_v2.json`). Weighting the classes raised the recall of
"caught" and lowered its precision; overall accuracy fell slightly because "continue" dominates.
Only 13 exit transitions exist in the held-out set, so the exit figures are very coarse. The two heads
of v2 disagree on 29 of 30,215 non-timeout rows (source: `reward_done_v2.json`).

**Four detectors for "caught"** (source: `reward_done_v2_comparison.json`). The collision rule uses the
uniform world model (`uniform_ce_all_e30`): "caught" when the predicted player cell equals a predicted
guard cell; guards are the top-k cells per guard type with k from the level config. "v2 OR rule" says
caught if either the v2 head or the rule does.

| Detector | Recall | Precision | False "caught" alarms on continuing steps |
|---|---|---|---|
| v1 head | 59.6% | 73.0% | 60 |
| v2 head | 75.7% | 48.6% | 218 |
| Collision rule | 69.9% | 94.1% | 12 |
| v2 OR rule | 90.1% | 51.8% | 228 |

Recall per level (Level 1 / 2 / 3): v1 70.8 / 60.0 / 51.0; v2 88.9 / 84.0 / 58.0; rule 84.7 / 67.0 / 62.0;
v2 OR rule 100.0 / 91.0 / 82.0 (source: `reward_done_v2_comparison.json`). All 272 caught transitions are
critical. Applying the same rule to the **true** next state finds all 272 with no false alarm, so the
rule logic is sound; its misses come from errors in the world model's predicted positions (source:
`reward_done_v2_comparison.json`, entry `rule_true_next_state`; a diagnostic, not a usable detector).

Where the v2 reward head is weak (reward value accuracy by event, v2): caught 77.7% (238 transitions),
caught with a wall bump 40.9% (22), exit 76.9% (13), coin 93.9% (347), plain step 98.9% (21,628)
(source: `reward_done_v2.json`).

---

## 5. Multi-step prediction

**Method.** To run a world model on its own predictions, each 700-number prediction is decoded into a
valid next input: player = argmax cell; patrols and chaser = the top-k cells with k from the level;
coins = probability above 0.5; patrol direction = sign at each patrol cell; patrol target = top-k;
chaser target = one cell at the argmax with the value rounded to a multiple of 1/12, or empty if
the peak is below 0.5/12 (this channel is unreliable, so it is hard-decoded to keep the input valid);
walls and exit come from the level; the tick phase advances by one. Starting from real held-out states,
the recorded random actions are replayed for k = 1..10 steps. A start point is used for step k only if
its episode has at least k transitions left: 30,230 start points at k = 1 down to 27,530 at k = 10.
(source: `multistep_error.json`, `learning/rollout.py`)

**Checks.** Decoding the true next state reproduces the true next input exactly in 29,930 of 29,930
consecutive transitions, and the k = 1 results equal the one-step results (source:
`multistep_error.json`, fields `decoder_self_check`, `k1_vs_guard_channels_json`).

**Accuracy (%) by steps ahead k, all held-out start points** (source: `multistep_error.json`):

| Channel | Model | k=1 | k=2 | k=3 | k=5 | k=10 |
|---|---|---|---|---|---|---|
| player | uniform | 99.86 | 99.64 | 99.34 | 98.88 | 98.30 |
| player | weighted | 99.86 | 99.66 | 99.46 | 99.11 | 98.62 |
| patrol | uniform | 99.82 | 99.79 | 99.76 | 99.74 | 99.70 |
| patrol | weighted | 99.82 | 99.78 | 99.75 | 99.69 | 99.65 |
| chaser | uniform | 95.11 | 91.80 | 89.11 | 87.51 | 85.22 |
| chaser | weighted | 94.99 | 92.14 | 89.94 | 88.06 | 85.47 |

At k = 10 per level (uniform / weighted): player Level 1 99.83 / 99.78, Level 2 96.41 / 96.43, Level 3
96.33 / 97.81; patrol 99.90 / 99.84, 99.84 / 99.83, 99.10 / 99.05; chaser Level 2 84.22 / 84.09, Level 3
86.12 / 86.71 (source: `multistep_error.json`).

*Reading.* Player and patrol errors grow slowly; the chaser loses about 10 points over 10 steps. The
two models are within a point of each other at every k. The recorded actions come from a random policy,
so a planner's own trajectories may behave differently (not measured).

---

## 6. Planner (Experiments 3, 4, 5, with A*, Q-learning and random for reference)

**Setup.** Depth 1: for each of the 5 actions the simulator predicts the next state; an action's score is
+10 if the outcome is "reached exit", -10 if "caught" (these replace the predicted reward), otherwise the
predicted reward minus alpha times the BFS distance to the exit minus beta times the number of guards
within Manhattan distance 1. Ties are broken by a seeded random choice. World-model simulators take the
reward from `reward_done_v2` (restricted to non-terminal values when the outcome is "continue"), exit =
predicted player cell on the exit cell, and caught from the detector: "rule" or "v2 OR rule". Experiment
3 = true dynamics, Experiment 4 = uniform world model, Experiment 5 = weighted world model.
Seeds 10,000-10,099, 100 episodes per level, the same seeds for every agent.
(source: `planner_depth1.json`)

**Parameters.** alpha = 0.05 and beta = 0.0, chosen with the true-dynamics planner on validation seeds
5,000-5,029 (30 episodes per level, 20 grid points); four grid points (all with beta = 0) reached 100%
success, three of them tied on mean return (10.95), and the smallest alpha of those three was taken. Because beta = 0, the "guards next to the player" term is not
used by any planner. (source: `planner_alpha_beta_search.json`)

**Results per level.** Success, caught and timeout are percentages of 100 games. Return and steps are
means. ms/step is the mean decision time of that run. (source: `planner_depth1.json` for every agent
except Q-learning; Q-learning from `planner_depth1_qlearning_all_levels.json`)

| Agent | Level | Success | Caught | Timeout | Return | Steps | ms/step |
|---|---|---|---|---|---|---|---|
| random | 1 | 12 | 67 | 21 | -10.43 | 172.1 | 0.004 |
| random | 2 | 1 | 99 | 0 | -11.68 | 74.7 | 0.004 |
| random | 3 | 0 | 100 | 0 | -11.42 | 72.4 | 0.004 |
| A* | 1 | 100 | 0 | 0 | 9.71 | 14.8 | 0.167 |
| A* | 2 | 31 | 69 | 0 | -2.96 | 49.9 | 0.296 |
| A* | 3 | 70 | 30 | 0 | 5.86 | 28.9 | 0.286 |
| Q-learning | 1 | 100 | 0 | 0 | 11.45 | 26.5 | 0.013 |
| Q-learning | 2 | 100 | 0 | 0 | 11.45 | 39.1 | 0.015 |
| Q-learning | 3 | 100 | 0 | 0 | 12.51 | 40.1 | 0.021 |
| True dynamics | 1 | 100 | 0 | 0 | 10.69 | 14.1 | 0.255 |
| True dynamics | 2 | 100 | 0 | 0 | 10.77 | 22.5 | 0.299 |
| True dynamics | 3 | 100 | 0 | 0 | 11.61 | 21.7 | 0.330 |
| Uniform WM + rule | 1 | 91 | 9 | 0 | 8.89 | 13.8 | 1.347 |
| Uniform WM + rule | 2 | 20 | 80 | 0 | -5.51 | 12.6 | 1.094 |
| Uniform WM + rule | 3 | 12 | 88 | 0 | -6.22 | 13.6 | 1.101 |
| Uniform WM + v2 OR rule | 1 | 96 | 4 | 0 | 9.89 | 14.1 | 1.059 |
| Uniform WM + v2 OR rule | 2 | 7 | 93 | 0 | -8.01 | 17.5 | 1.046 |
| Uniform WM + v2 OR rule | 3 | 11 | 89 | 0 | -6.42 | 16.9 | 1.055 |
| Weighted WM + rule | 1 | 91 | 9 | 0 | 8.89 | 13.8 | 1.012 |
| Weighted WM + rule | 2 | 22 | 78 | 0 | -5.14 | 12.6 | 1.132 |
| Weighted WM + rule | 3 | 14 | 86 | 0 | -5.80 | 13.9 | 1.086 |
| Weighted WM + v2 OR rule | 1 | 96 | 4 | 0 | 9.89 | 14.1 | 0.999 |
| Weighted WM + v2 OR rule | 2 | 10 | 90 | 0 | -7.43 | 17.8 | 1.117 |
| Weighted WM + v2 OR rule | 3 | 9 | 91 | 0 | -6.81 | 16.3 | 1.085 |

**Where the games are lost** (caught episodes by the enemy standing on the player; source:
`planner_depth1.json`, `log_summary`):

| Agent | Level 1 | Level 2 | Level 3 |
|---|---|---|---|
| Uniform WM + rule | 9 patrol | 41 chaser, 39 patrol | 42 patrol, 46 chaser |
| Uniform WM + v2 OR rule | 4 patrol | 79 chaser, 13 patrol, 1 both | 60 chaser, 29 patrol |
| Weighted WM + rule | 9 patrol | 39 chaser, 39 patrol | 38 patrol, 48 chaser |
| Weighted WM + v2 OR rule | 4 patrol | 78 chaser, 12 patrol | 59 chaser, 31 patrol, 1 both |
| A* | 0 | 69 chaser | 18 chaser, 12 patrol |
| Random | 67 patrol (+21 timeouts) | 48 chaser, 51 patrol | 47 chaser, 52 patrol, 1 both |
| True dynamics, Q-learning | 0 | 0 | 0 |

With the "rule" detector the world-model planner loses about equally to patrols and chasers; with "v2
OR rule" it loses mostly to the chaser. No world-model planner times out. (Why the detector changes
this is not tested.)

**Paired comparisons by episode seed** (same starting configuration; trajectories diverge once actions
differ; exact sign test on success, source `planner_depth1.json` and
`planner_depth1_qlearning_all_levels.json`):

- Uniform vs weighted world model (rule): the uniform planner won 9 games the weighted one lost, the
  weighted won 13 the uniform lost (p = 0.52). With "v2 OR rule": 5 vs 6 (p = 1.0). No difference that
  separates from noise.
- World-model planner vs true dynamics (rule): true dynamics won 177 (uniform) and 173 (weighted) games
  of 300 that the world-model planner lost, and the world-model planner won none that true dynamics lost
  (p < 0.001).
- Q-learning vs true dynamics: identical success on every level; Q-learning's mean return is higher by
  0.78 (p < 0.001). Q-learning vs the uniform world model (rule): Q-learning won 177 games the world
  model lost and lost none.

**Notes.**

- **Q-learning's return is higher than the true-dynamics planner's because it collects more coins**:
  mean coins per game 2.00 / 2.32 / 3.35 for Q-learning against 0.97 / 1.22 / 2.04 for the true-dynamics
  planner on Levels 1 / 2 / 3 (source: `planner_depth1_qlearning_all_levels.json`). The planner's score
  collects coins only when they are one step away.
- **Decision times vary between runs.** The same planners were run twice (the second run is in
  `planner_depth1_qlearning_all_levels.json`): true dynamics 0.255 / 0.299 / 0.330 ms per step in the
  first run and 0.546 / 0.620 / 0.485 in the second; uniform world model (rule) 1.347 / 1.094 / 1.101
  against 2.909 / 1.659 / 1.742. Outcomes were identical in both runs. Compare decision times only within
  one run.
- A world-model planner wins on Level 1 but not on Levels 2 and 3, where the chaser is present and
  chaser accuracy is lowest; a causal link between the two is not tested here.
- The partner's earlier Experiment 3 sweep of planning horizons chose horizon 1 (source:
  `learning/results/exp3_true_planner.json`); the A* baseline is in `learning/results/astar_baseline.json`.

**Follow-up: validation-selected guard penalty** (separate from the frozen beta = 0 results above;
sources `planner_beta_tempo_vdiff_search.json` and `planner_depth1_tempo_beta.json`). Holding
alpha = 0.05, beta = 0.25 was selected on validation seeds 5,000-5,029: it tied beta = 0.5 at
67/90 successes and mean return, and the tuner chose the smaller beta. On the untouched held-out
seeds 10,000-10,099, the TEMPO-model planner's success increased from 126/300 (42.0%) at beta = 0
to 212/300 (70.7%) at beta = 0.25. Paired by seed, beta = 0.25 won 99 episodes that beta = 0 lost,
while beta = 0 won 13 that beta = 0.25 lost (sign-test p = 1.50e-17). Per-level TEMPO successes
were 91 / 21 / 14 at beta = 0 and 100 / 68 / 44 at beta = 0.25.

The held-out comparison applied beta = 0.25 to every planner: true dynamics 244/300 (81.3%),
uniform world model 203/300 (67.7%), critical-x3 model 192/300 (64.0%), and TEMPO value-difference
model 212/300 (70.7%). TEMPO versus uniform was not significant on paired success (24 wins only
for uniform versus 33 only for TEMPO, p = 0.289); the model-specific improvement over uniform is
therefore not established. The true-dynamics planner timed out in 37/300 games (12.3%) at beta =
0.25; those timeouts averaged 91 back-and-forth moves and 102 waits, consistent with dithering.
Do not treat its 81.3% as its beta-zero baseline. This result is evidence for tuning planner
scoring on the TEMPO model, not higher model accuracy or a general true-dynamics result. It uses
one training seed per model.

---

## 7. TEMPO-inspired weighting experiments

**Implemented.** A fixed multiplicative loss weight of 3 on every transition flagged "critical" by the
hand-written rule in section 2 (17,753 of 150,445 training records, 11.8%); all other records have
weight 1. The loss is the mean over a batch of `per-sample loss x weight`, not divided by the sum of
the weights, so the mean weight is 1.236 and the overall loss is larger (source:
`critical3_ce_all_e30_guard_channels.json`, `critical3_ce_all_e30.json`). Everything else equals
`uniform_ce_all_e30`.

**Value-difference variant.** `tempo_vdiff_ce_all_e30` weights each training transition by the
absolute difference between the Q-value of its true next state and the Q-value of the next state
predicted by the reference world model. Q-value is the maximum action value in the saved, per-level
tabular Q agent. Differences are scaled by their 95th percentile among positive values and mapped
to weights in [0.75, 1.25]; unseen Q-table states are assigned value zero. The reference model is
`uniform_ce_all_e30`; only training transitions are used to calculate weights. This is a fixed
TEMPO-inspired value-difference weighting, not TEMPO's learned meta-weighter or bi-level
optimization. The reference Q tables lacked the true next state for 16,204 of 150,445 transitions;
33,135 of 187,307 imagined-state assignments also lacked a table entry.

**Result** (held-out, critical transitions, accuracy %; source:
`uniform_ce_all_e30_guard_channels.json`, `critical3_ce_all_e30_guard_channels.json`):

| Channel | Uniform | Weighted |
|---|---|---|
| player | 99.19 | 99.44 |
| patrol | 98.72 | 98.75 |
| patrol target | 99.55 | 99.55 |
| chaser | 82.95 | 83.36 |
| chaser target cell | 52.72 | 55.57 |

On all transitions the two are equal for player (99.86) and patrol (99.82), and weighted is slightly lower
for the chaser (94.99 against 95.11). Planner success differs by at most 3 games per 100 on any level (rule: 0 / 2 / 2; v2 OR rule: 0 / 3 / 2) and
the paired tests give p = 0.52 (rule) and p = 1.0 (v2 OR rule) (source: `planner_depth1.json`,
section 6). Multi-step accuracy differs by under 0.4 points for the player at k = 10 (section 5).

**Conclusion.** With one seed per model, critical weighting made no clear difference; the small
gains on critical transitions are within what a different training seed could change (not measured).

**Value-difference result** (same held-out episodes and planner seeds; source:
`tempo_vdiff_ce_all_e30.json`, `tempo_vdiff_ce_all_e30_guard_channels.json`,
`planner_depth1_tempo_vdiff.json`, `multistep_error_tempo_vdiff.json`):

| Metric | Uniform | Critical x3 | Value difference |
|---|---:|---:|---:|
| Critical player accuracy | 99.19 | 99.44 | 99.25 |
| Critical patrol accuracy | 98.72 | 98.75 | 98.86 |
| Critical patrol-target accuracy | 99.55 | 99.55 | 99.55 |
| Critical chaser accuracy | 82.95 | 83.36 | 82.87 |
| Critical chaser-target-cell accuracy | 52.72 | 55.57 | 51.30 |
| Planner successes, all levels (of 300) | 123 | 127 | 126 |

The value-difference model's planner success by level was 91 / 21 / 14 of 100 games, versus
91 / 20 / 12 for uniform and 91 / 22 / 14 for critical x3. Paired success tests found 2 games
won only by uniform versus 5 only by value difference (p = 0.453), and 13 won only by critical
x3 versus 12 only by value difference (p = 1.0). These are not measurable gains. The model
slightly improved critical patrol accuracy but did not improve critical chaser accuracy or
chaser-target-cell accuracy. At k = 10, player / patrol / chaser accuracy was 98.22 / 99.67 /
85.34%, compared with 98.30 / 99.70 / 85.22% for uniform. The weighted model took 117.1 seconds
to train; it has one training seed.

---

## 7B. Chaser-focused training data experiment

**Method.** A separate collector generated 112,691 targeted transitions on Levels 2 and 3 and
combined them with the existing 150,445-transition uniform dataset, for 263,136 mixed transitions
(source: `transitions_chaser_mix.pkl`, `learning/collect_chaser_data.py`). Episodes were split across
approach, flee, wait, orbit and phase-mix policies. Records include targeted-mode and chaser-situation
labels for diagnosis. The model is `uniform_chaser_mix_ce_all_e30`, a 30-epoch `ce_all` MLP with the
same 920 -> 256 -> 256 -> 700 interface and torch seed 0.

**One-step result.** Against the unchanged held-out seed range 10,000-10,299:

| Metric | Uniform | Chaser-mixed |
|---|---:|---:|
| Chaser exact-set, all | 95.11% | 97.01% |
| Chaser exact-set, critical | 82.95% | 88.23% |
| Chaser exact-set, non-critical | 97.66% | 98.84% |
| Chaser target-cell accuracy | 50.47% | 52.85% |
| Chaser target presence recall | 100.00% | 99.86% |
| Chaser target presence specificity | 0.17% | 62.21% |
| Chaser target balanced accuracy | 50.08% | 81.03% |

Sources: `uniform_ce_all_e30_guard_channels.json`,
`uniform_chaser_mix_ce_all_e30_guard_channels.json`.

**Multi-step result.** The mixed model improved chaser accuracy slightly at k = 1 (95.20% to
97.12%) and k = 5 (87.77% to 88.57%), but was slightly worse at k = 10 (85.53% to 85.31%) on the
overall result. Player accuracy improved from 99.86% to 99.88% at k = 1 and 98.34% to 98.76% at
k = 10. Source: `results/multistep_error_chaser_mix.json`.

**Planner result.** The mixed model did not improve planning. It scored 102/300 successes with the
rule detector and 105/300 with v2-OR-rule, versus 123/300 and 114/300 for the uniform model. Per-level
rule successes were 91 / 2 / 10 for the mixed model versus 91 / 20 / 12 for uniform. Paired rule
comparisons found 28 uniform-only successes versus 8 mixed-only successes (p = 0.001); v2-OR-rule
found 15 versus 5 (p = 0.041). Source: `planner_depth1_chaser_mix_paired.json`.

**Conclusion.** Targeted data substantially reduced the chaser target-presence error and improved
critical chaser position accuracy, but the gains did not transfer to depth-1 planner success. The
results are not evidence that collecting more chaser transitions is harmful in general: they show
that this first broad mixture is not sufficient and may introduce distribution or prediction
confidence changes. One model seed was used, and no overtraining checkpoint was tested.

---

## 8. Generalization: leaving one level out

Each fold trains the world model and the reward model (same settings as the final models, class weights
recomputed on the smaller data) without one level, and evaluates on that level only. Evaluation uses the
same held-out episodes and planner seeds as before. (source: `generalization_holdout2.json`,
`generalization_holdout0.json`)

| | Fold A: Level 3 (The Gauntlet) held out | Fold B: Level 1 (The Courtyard) held out |
|---|---|---|
| Trained on | Levels 1 and 2: 113,583 of 150,445 transitions (75.5%) | Levels 2 and 3: 72,562 of 150,445 transitions (48.2%) |
| What is new | a second patrol, other coins and routes, **same wall layout as Level 2** | a **different wall layout**, no chaser |
| Test | unseen enemy configuration on a seen layout | unseen map |

**One-step accuracy on the held-out level, all (critical) transitions, % (holdout model / full model):**

| Channel | Fold A: The Gauntlet | Fold B: The Courtyard |
|---|---|---|
| player | 96.73 (93.90) / 99.63 (98.57) | 66.85 (21.80) / 99.98 (99.83) |
| patrol | 8.48 (9.03) / 99.60 (97.94) | 65.08 (64.64) / 99.91 (99.06) |
| chaser | 93.73 (78.46) / 95.15 (81.95) | not applicable |

**Multi-step accuracy at k = 1 / 5 / 10, holdout model:** Fold A: player 96.7 / 88.8 / 82.3, patrol 8.5 / 1.3 /
0.2, chaser 93.7 / 81.0 / 76.0. Fold B: player 66.8 / 46.5 / 36.4, patrol 65.1 / 4.2 / 4.3. The full model on
Fold A stays at player 99.6 / 97.6 / 96.3 and patrol 99.6 / 99.3 / 99.1 (source: the generalization JSONs).

**Planner on the held-out level** (rule detector, 100 games, seeds 10,000-10,099):

| Agent | Fold A: success / caught / timeout | Fold B: success / caught / timeout |
|---|---|---|
| Held-out world model + held-out reward model | 11 / 89 / 0 | 57 / 20 / 23 |
| Full world model + `reward_done_v2` | 12 / 88 / 0 | 91 / 9 / 0 |
| True dynamics | 100 / 0 / 0 | 100 / 0 / 0 |
| A* | 70 / 30 / 0 | 100 / 0 / 0 |
| Random | 0 / 99 / 1 | 12 / 67 / 21 |

Paired by seed, held-out against full world model: Fold A 9 vs 10 games (p = 1.0), no difference; Fold B
3 vs 37 games (p < 0.001). On Fold B the held-out model needed a mean of 98.3 steps, against 13.8 for the
full model; 23 of its games ended in a timeout. Deaths of the held-out planner: Fold A 47 patrol, 42
chaser; Fold B 20 patrol (source: the generalization JSONs).

**Notes that limit what these folds show.**

- Fold A: The Gauntlet has the **same wall layout as The Warrens**, which stays in training. The fold
  tests an unseen enemy configuration on a seen layout, so it is milder than "unseen level" suggests.
  Level 3 has two patrols; the training levels have at most one, so the model never saw two patrol
  cells, two patrol targets or two directions in one state. That is the likely reason patrol accuracy
  collapses to 8.48% while player accuracy stays high (reasoned, not tested).
- Fold B: The Courtyard has a **different wall layout** from Levels 2 and 3 (which are identical to each
  other), so the fold tests an unseen map. This holdout model also saw only about half the data (48.2%),
  so its drop mixes "new map" with "less data"; the two effects are not separated. The held-out reward
  model was trained with only 3 exit examples (source: `generalization_holdout0.json`).
- alpha and beta were tuned with the true-dynamics planner on validation seeds of all levels, including
  the held-out one, so the planner parameters have seen those levels (the held-out models were not
  involved).
- The two folds do not have the same kind of difficulty and should not be compared as if they did.
  One seed per model; a weighted-model holdout run was not done.

---

## 9. Q-learning (partner)

Tabular Q-learning, one agent per level, state key = player cell, coin bitmask, the guards within 4
cells as offsets from the player, and the tick phase. The saved best agent of each level is chosen on
validation seeds 5,000-5,029 and acts greedily. (source: `learning/q_learning.py`,
`learning/results/q_learning_level{1,2,3}.json`)

| | Level 1 | Level 2 | Level 3 |
|---|---|---|---|
| Training episodes | 3,000 | 30,000 | 80,000 |
| Steps to 90% validation success (3 training seeds) | 40,295 / 40,753 / 74,894 | 721,529 / 1,468,839 / 495,696 | 1,627,557 / 2,558,451 / 3,669,506 |
| Training seconds (3 seeds) | 4.5 / 4.0 / 4.8 | 48.3 / 57.7 / 36.8 | 144.8 / 140.8 / 146.1 |
| Q-table size (3 seeds) | 7,770 / 7,699 / 8,018 | 69,566 / 83,022 / 61,557 | 155,108 / 163,702 / 162,073 |
| Partner's test: success / mean return (50 episodes per seed, mean of 3 seeds) | 100% / 11.38 | 100% / 11.41 | 100% / 12.42 |
| Our evaluation of the saved best agent (100 games, seeds 10,000-10,099): success / return / steps | 100% / 11.45 / 26.5 | 100% / 11.45 / 39.1 | 100% / 12.51 / 40.1 |

Sources: `learning/results/q_learning_level{1,2,3}.json` (rows 1-5) and
`planner_depth1_qlearning_all_levels.json` (last row). The saved best agent is the training run whose
Q-table size matches (seed 1 on every level: 7,699 / 83,022 / 163,702 states). The first validation
evaluation reached 0.00 success on every level and the last reached 1.00 (same JSON files).

**Caveat (memorisation).** The agent made 0 decisions in a state missing from its table over 2,653 /
3,906 / 4,015 decisions (source: `planner_depth1_qlearning_all_levels.json`), and the test episodes
contain only 8, 6 and 35 distinct starting configurations, all of which occur in training (section 2).
A deterministic tabular agent therefore replays games it has already learned, and 100% success says that
it learned those games well, not that it would handle new situations. The same applies to every agent
evaluated on these seeds. A test with starting configurations removed from training was not done.

---

## 10. Computational cost

Wall-clock training times that were recorded (CPU, one run each):

| Run | Training seconds | Source |
|---|---|---|
| World model, Level 3 held out (`uniform_ce_all_e30_holdout2`) | 258.3 | `uniform_ce_all_e30_holdout2.json` |
| Reward model, Level 3 held out (`reward_done_v2_holdout2`) | 113.0 | `reward_done_v2_holdout2.json` |
| Whole script for that fold (data loading, both models) | 395.5 | `uniform_ce_all_e30_holdout2.json` |
| World model, Level 1 held out (`uniform_ce_all_e30_holdout0`) | 134.6 | `uniform_ce_all_e30_holdout0.json` |
| Reward model, Level 1 held out (`reward_done_v2_holdout0`) | 44.5 | `reward_done_v2_holdout0.json` |
| Whole script for that fold | 196.0 | `uniform_ce_all_e30_holdout0.json` |
| Q-learning Level 1, 3 seeds (3,000 episodes) | 4.5 / 4.0 / 4.8 | `learning/results/q_learning_level1.json` |
| Q-learning Level 2, 3 seeds (30,000 episodes) | 48.3 / 57.7 / 36.8 | `learning/results/q_learning_level2.json` |
| Q-learning Level 3, 3 seeds (80,000 episodes) | 144.8 / 140.8 / 146.1 | `learning/results/q_learning_level3.json` |

**Runs with no training time recorded:** `uniform_mse`, `uniform_ce`, `uniform_ce_all` (10 epochs),
`uniform_ce_all_e30`, `critical3_ce_all_e30`, `reward_done_v1`, `reward_done_v2`. Their JSON files have no
timing field. The full-data models trained on 150,445 transitions, against 113,583 and 72,562 for the
folds, but I do not estimate their times from that.

Evaluation time: 300 episodes took 1.9 s (true dynamics), 2.9 s (A*), 4.5 to 5.4 s (world-model planners)
and 0.5 s (random) (source: `planner_depth1.json`, `wall_seconds`). Mean decision time per step is in
section 6 and varies between runs.

---

## 11. Viewer

Run from `maze_world/` with the project's virtual environment:

```powershell
..\.venv\Scripts\python.exe -m learning.watch_agent --agent uniform_wm_rule --level 2 --seed 10010
..\.venv\Scripts\python.exe -m learning.watch_agent --agent q_learning --level 1 --seed 10003 --speed 8
..\.venv\Scripts\python.exe -m learning.watch_agent --agent true_dynamics --level 0 --panel bottom --scale 0.8
..\.venv\Scripts\python.exe -m learning.watch_agent --agent uniform_wm_rule --level 2 --screenshot view.png
```

`--agent` is one of random, astar, q_learning, true_dynamics, uniform_wm_rule, uniform_wm_v2_or_rule,
weighted_wm_rule, weighted_wm_v2_or_rule (`--level` 0 to 2; the numbers differ from the 1-based level
numbers in this file). `--speed` is steps per second; `--scale auto` (default) fits the window to the
screen, `--panel right|bottom` places the info panel, `--screenshot` saves the window to a PNG.
Keys: SPACE pause/resume, RIGHT one step while paused, R restart the same seed, ESC quit.

What the panel shows, by agent:

| Agent | Panel |
|---|---|
| random, A* | the chosen action and decision time; "not a planner" (no scores) |
| true dynamics | the score of each of the 5 actions with the chosen one marked, decision time; no prediction error exists |
| world-model planners | the 5 action scores; a PREDICTED vs ACTUAL block for player, patrol, chaser (compared per guard type) and outcome, with running counts of correct predictions; faint rings on the maze show the predicted cells (blue player, orange patrol, red chaser) |
| Q-learning | the 5 Q-values of the current state with the greedy action marked and "tied best" on ties; "state seen in training" yes/no (if no, the agent defaults to UP); the guards within 4 cells as offsets from the player; training facts from the partner's JSON; the actual outcome; no prediction block (no world model) |

At the end of an episode a banner shows success, "caught by a patrol/chaser" or timeout.
(source: `learning/watch_agent.py`, `learning/viewer_agents.py`)

---

## 12. Not done, and options to try

- **Cautious planner.** No planner uses the guard-proximity term (beta = 0, section 6). A planner that
- **Further cautious-planner validation.** Beta = 0.25 was tested and improved held-out TEMPO planner
  success, but the improvement over the uniform model was not significant and the shared beta caused
  timeouts for the true-dynamics planner (section 6). Additional model seeds and validation of the
  guard penalty on other models/setups remain undone.
- **CNN world model.** `learning/cnn_world_model.py` exists, but there is no result file for it in
  `results/`, so it was not trained and evaluated as part of this work.
- **TEMPO's learned meta-weighter and bi-level optimization.** Not implemented. The fixed
  Q-value-difference experiment (section 7) did not measurably improve planner success.
- **More training seeds.** All results use one seed per model, so differences of a few points or a few
  games cannot be separated from seed noise.
- **Weighted holdout run.** The generalization folds were run only with uniform weights.
- **Per-configuration breakdown.** With only 8, 6 and 36 starting configurations per level, results
  could be reported per configuration (which configurations the world-model planner loses); this was
  not done.
- **Held-out configurations.** Training agents and models on a subset of the starting configurations
  and testing on the rest would test generalization that the current seeds cannot (section 2).
- **Longer training.** The final world model's loss was still falling (section 3).

---

## 13. File index

- **Figures:** `results/figures/FIGURES.md` lists each figure and its source JSON; they are produced by
  `python -m learning.make_figures`. The partner's Q-learning figures are in `learning/results/`.
- **No separate files-and-how-to-run document exists in the repository.** `maze_world/README.md`
  describes the game and the environment API only. The commands for this work are listed below.

**Results (`maze_world/results/`).**

| File | Content |
|---|---|
| `uniform_mse.json`, `uniform_ce.json`, `uniform_ce_all.json` | the three earlier world-model runs (the first two backfilled by hand) |
| `uniform_ce_guard_channels.json`, `uniform_ce_all_guard_channels.json` | held-out evaluation of the `ce` and 10-epoch `ce_all` models |
| `uniform_ce_all_e30.json`, `uniform_ce_all_e30_guard_channels.json` | final uniform world model: training record and held-out evaluation |
| `critical3_ce_all_e30.json`, `critical3_ce_all_e30_guard_channels.json` | critical-weighted model: same |
| `tempo_vdiff_ce_all_e30.json`, `tempo_vdiff_ce_all_e30_guard_channels.json` | fixed Q-value-difference-weighted model: training record and held-out evaluation |
| `reward_done_v1.json`, `reward_done_v2.json` | reward/termination models: training and held-out evaluation |
| `reward_done_v2_comparison.json` | the four "caught" detectors |
| `multistep_error.json` (and `.png`) | accuracy for k = 1..10 for the original two world models |
| `multistep_error_tempo_vdiff.json` (and `.png`) | multi-step accuracy including the value-difference model |
| `planner_alpha_beta_search.json` | choice of alpha and beta |
| `planner_depth1.json`, `planner_depth1_qlearning_all_levels.json` | planner results, per-episode records, paired tests |
| `planner_depth1_tempo_vdiff.json` | paired planner comparison including the value-difference model |
| `planner_depth1_chaser_mix_paired.json` | chaser-mixed held-out planner comparison and paired uniform/mixed tests |
| `uniform_chaser_mix_ce_all_e30.json`, `uniform_chaser_mix_ce_all_e30_guard_channels.json` | chaser-mixed training record and held-out prediction evaluation |
| `multistep_error_chaser_mix.json` (and `.png`) | 10-step accuracy including the chaser-mixed model |
| `planner_beta_tempo_vdiff_search.json`, `planner_depth1_tempo_beta.json` | validation beta selection and held-out beta comparison |
| `generalization_holdout2.json`, `generalization_holdout0.json` (and `.png`) | leave-one-level-out folds |
| `uniform_ce_all_e30_holdout{2,0}.json`, `reward_done_v2_holdout{2,0}.json` | training records of the fold models |
| `figures/` | report figures |

**Learning results (`maze_world/learning/results/`).** `q_learning_level{1,2,3}.json` and
`..._best_agent.pkl` (partner), learning-curve figures, `astar_baseline.json`, `exp3_true_planner.json`.

**Weights in `maze_world/`.** `world_model_uniform.pth` (the `ce` run), `world_model_uniform_ce_all.pth`
(10 epochs), `world_model_uniform_ce_all_e30.pth`, `world_model_critical3_ce_all_e30.pth`,
`world_model_tempo_vdiff_ce_all_e30.pth`,
`reward_done_v1.pth`, `reward_done_v2.pth`, `world_model_uniform_ce_all_e30_holdout{2,0}.pth`,
`reward_done_v2_holdout{2,0}.pth`. There is no saved model for the flat-MSE run.

**Data.** `transitions_uniform.pkl` (training), `transitions_eval.pkl` (held-out episodes).

**Commands** (from `maze_world/`, with `..\.venv\Scripts\python.exe -m ...`):

| Purpose | Module and options |
|---|---|
| world model | `learning.world_model --variant NAME --loss ce_all --epochs 30 [--critical-weight 3] [--tempo-value-weighting]` |
| evaluate a world model | `learning.evaluate_world_model --variant NAME --guard-channels` |
| reward model | `learning.reward_model --variant NAME [--class-weights]`; evaluate with `learning.evaluate_reward_model` |
| caught detectors | `learning.compare_caught_detectors` |
| multi-step error | `learning.multistep_error` (the TEMPO run used `--out-prefix results/multistep_error_tempo_vdiff`) |
| planner | `learning.tune_planner`, then `learning.run_planner_depth1` (`--q-all-levels` for Q-learning) |
| generalization | `learning.train_holdout --holdout-level L`, then `learning.generalization_holdout --holdout-level L` |
| figures | `learning.make_figures`; TEMPO comparison only: `learning.make_figures --tempo-only` |
| viewer | `learning.watch_agent` (section 11) |

Source code: `env_utils.py`, `environment.py`, `learning/world_model.py`, `learning/reward_model.py`,
`learning/rollout.py`, `learning/planner.py`, `learning/viewer_agents.py`, `learning/watch_agent.py`, and
the scripts named above.

---

*Note on comparisons with "do nothing".* Every evaluation script also computed a "no-change baseline"
(the current state used as the prediction of the next state). Those numbers are saved in the JSON files
listed above and are deliberately left out of the tables in this file.

---

## Game2 follow-up: TEMPO-inspired weighting and multi-step evaluation (2026-12-01)

This follow-up applies the repository's fixed Q-value-difference weighting to the game2 dataset.
It is **TEMPO-inspired, not a full TEMPO implementation**: the weighting is not learned through a
meta-weighter or bilevel optimization.

**Training setup.** The weighted model used all 479,036 transitions from
`transitions_game2_train.pkl`, with `ce_all`, 30 epochs, batch size 256, learning rate 0.001,
hidden size 256 and seed 0. The reference model was `uniform_ce_all_e30_game2`; the Q tables were
the three v2 agents. The resulting weights ranged from 0.75 to 1.25 and averaged 0.7706. Only
9.43% of transitions had a positive Q-value difference; unseen Q-table states were assigned value
zero. The true next state was missing from its Q table for 75,481 transitions, and 164,446 of
635,403 imagined-state assignments were missing. These coverage limitations matter when
interpreting the weighting result. (source: `tempo_vdiff_ce_all_e30_game2.json`)

**One-step accuracy on the held-out game2 file.** The same 52,517 transitions (seeds 10,000–10,199)
were used for both models. Accuracy is exact-match percentage. Chaser accuracy is over the 28,683
transitions on levels with a chaser; chaser-target cell accuracy is over the 6,028 transitions
where a target exists.

| Channel | Uniform | TEMPO-inspired |
|---|---:|---:|
| Player | 99.981 | 99.983 |
| Patrol | 96.673 | 96.679 |
| Patrol target | 99.090 | 99.115 |
| Chaser | 99.568 | 99.508 |
| Chaser target cell | 57.979 | 58.311 |

(source: `tempo_vdiff_ce_all_e30_game2_guard_channels.json`)

**Multi-step accuracy** (model fed its own decoded predictions, compared with the recorded
trajectory; exact-match percentage):

| Channel | Uniform k=1 | Weighted k=1 | Uniform k=5 | Weighted k=5 | Uniform k=10 | Weighted k=10 |
|---|---:|---:|---:|---:|---:|---:|
| Player | 99.98 | 99.98 | 99.72 | 99.70 | 99.39 | 99.41 |
| Patrol | 96.67 | 96.68 | 83.55 | 83.45 | 71.84 | 71.54 |
| Chaser | 99.57 | 99.51 | 94.09 | 95.01 | 88.92 | 90.85 |
| Coin | 99.88 | 99.85 | 99.56 | 99.29 | 99.22 | 98.76 |

At k=10, the weighted model is 1.93 points higher on chaser but 0.30 points lower on patrol and
0.46 points lower on coin; player differs by only 0.02 points. The chaser sample counts are
27,083 at k=5 and 25,089 at k=10; all other channels use 50,117 and 47,123 starts respectively.
For both models, k=1 matched the existing one-step report exactly (zero difference), and the decoder
self-check reproduced all 51,917 consecutive game2 state pairs exactly. (source:
`multistep_game2_tempo.json`)

**Conclusion and limits.** The one-step changes are small and mixed; multi-step chaser accuracy
improved while patrol and coin accuracy declined. With one seed per model, this does not establish
an overall improvement. The evaluation uses the existing three maps, not new validation levels;
new-level generalization is deferred.

**Artifacts:** `world_model_tempo_vdiff_ce_all_e30_game2.pth`,
`tempo_vdiff_ce_all_e30_game2.json`,
`tempo_vdiff_ce_all_e30_game2_guard_channels.json`, and
`multistep_game2_tempo.json` / `.png`.
