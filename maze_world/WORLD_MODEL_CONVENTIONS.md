# World-model conventions

Verified on 2026-11-25 against commit `4687f08` (branch `world-model`), plus uncommitted working-tree files:
`learning/make_figures.py`, `results/figures/`, and edits to `results/WORLD_MODEL_SUMMARY.md`.
A CNN draft exists only on AJ's machine. It is not in the repository (section 10).
**If this file disagrees with the code, the code wins. Fix this file.**
Statements I could not check are marked "unverified". Numbers live in `results/WORLD_MODEL_SUMMARY.md`, not here.

## 0. Rules for an AI assistant

1. Read this whole file before you change anything.
2. Follow sections 2, 5, 6 and 9. If a task would break one of them, stop and ask the human.
3. Never overwrite existing weights, result JSONs or figures. Use a new variant name.
4. Never claim an improvement without counts on the same held-out data against the reference model.
5. Separate what was measured from what was only reasoned. Write "unverified" when you did not check.
6. Write all code, comments, strings and printed text in English.
7. Run scripts from `maze_world/`, not from the repository root.

## 1. Project in short

- **Game:** 3 levels, 10x10 grid, 5 actions (UP, DOWN, LEFT, RIGHT, WAIT). Each level has a different enemy set: Level 1 one patrol; Level 2 one patrol and one chaser; Level 3 two patrols and one chaser (`game_config.LEVELS`). One `step()` is one tick. After `reset(seed)` the game is deterministic.
- **World model:** an MLP, 920 inputs, 256, 256, 700 outputs (`learning/world_model.py`). It predicts the next state from state and action.
- **Reward/termination model:** a separate MLP (`learning/reward_model.py`). It reads the same 920 inputs. It predicts termination (continue, reached_exit, caught) and one of 7 reward values. Timeout is not predicted.
- **Depth-1 planner** (`learning/planner.py`): try 5 actions from the real state, score each, play the best. Simulators: true dynamics (`env.clone()`), uniform world model, weighted world model. Exit = predicted player cell on the exit. Caught = detector `rule` (predicted player cell equals a predicted guard cell) or `v2_or_rule`.
- **Other agents:** A*, tabular Q-learning (partner), random.
- **Reference models:** `uniform_ce_all_e30`, `critical3_ce_all_e30` (critical transitions weighted x3), `reward_done_v2` (class weights, cap 20).
- **Frozen planner parameters:** `results/planner_alpha_beta_search.json`, key `chosen` (alpha 0.05, beta 0.0).
- **Central question (from the assignment):** does a more accurate world model necessarily lead to better decisions?
- **Current weak point:** the chaser (section 11).

## 2. Interface contract (do not change without agreement)

**Input X, 920 numbers** (built by `world_model.build_dataset`; constants `INPUT_SIZE`, `STATE_SIZE`, `ACTION_SIZE` in `world_model.py`):

| Positions | Content |
|---|---|
| 0-899 | 9 grids x 100 cells, row-major (cell = row*10 + col), in `env_utils.CHANNELS` order: wall, exit, coin, player, patrol, patrol_dir, patrol_target, chaser, chaser_target |
| 900-914 | tick phase, one-hot of `steps % TICK_PERIOD` (15) |
| 915-919 | action one-hot |

**Output Y, 700 numbers:** the 7 dynamic channels, 100 cells each, in this order: coin (0-99), player (100-199), patrol (200-299), patrol_dir (300-399), patrol_target (400-499), chaser (500-599), chaser_target (600-699). Wall and exit are not predicted.
Scale (loss `ce_all`, `world_model.sample_losses`): raw logits for coin, player, patrol, patrol_target, chaser. Raw values for patrol_dir (+1/-1) and chaser_target (memory_left/12).
Models trained with loss `ce` give plain values (MSE) on every channel except the player; `mse` gives plain values on all. The coin decode in `rollout.py` assumes logits. Do not use `ce`/`mse` models in the rollout without changing it.

**Functions that build them:** `env_utils.encode_observation(obs, level)`, `env_utils.flatten_state(grid, aux)`, `env_utils.encode_state(env)`, `world_model.build_dataset(records)`, `world_model.dynamic_part`.

**Decoding for rollout and planner:**

- `rollout.decode_next_state(pred, prev_state, levels)` turns an output into the next 915-number state. Walls and exit are copied from the previous input. The tick phase is rolled by one. Player = argmax. Coin = sigmoid above 0.5. Patrol and chaser = top-k cells, k from the level config. Patrol direction = sign at each patrol cell. Patrol target = top-k. Chaser target = one cell at the argmax with the value rounded to a multiple of 1/12, or empty if the peak is below 0.5/12.
- `planner.decode_player` and `planner.decode_guards` read positions from an output row (argmax, top-k).
- Check after any change: `learning.multistep_error --self-check` must report 0 differing transitions.

**Files that depend on this interface:** `env_utils`, `world_model`, `reward_model`, `rollout`, `planner` (and through it `viewer_agents`, `watch_agent`), `evaluate_world_model` (it hard-codes `PLAYER_INPUT_SLICE`), `multistep_error`, `compare_caught_detectors`, `generalization_holdout`, `train_holdout`. Any new architecture must keep this interface too.
**A change to the input encoding forces:** new training of every world model and the reward model, updates to `rollout` and `planner`, and re-running every evaluation. Old results stop being comparable.
`AUX_SIZE = 15` in `world_model.py` is hard-coded. If a move period in `game_config.py` changes, `TICK_PERIOD` changes and `AUX_SIZE` must be changed by hand.

## 3. What can change freely and what needs agreement

| Item | Rule |
|---|---|
| Architecture of a new world model | Free on your own branch, but it must keep the 920-in, 700-out contract. Tell the other teammate before merging (section 10). |
| Loss, weighting, epochs, learning rate, batch size | Free. Use a new variant name and record them (section 5). |
| Training data | Free, if you record it. Do not replace `transitions_uniform.pkl` or `transitions_eval.pkl`. |
| Planner scoring, alpha/beta, detector | Needs agreement. These are shared by every planner comparison. |
| Game rules, `environment.py`, `game_config.py`, `env_utils.py` | Needs agreement. They are the partner's files. |
| Input or output encoding | Needs agreement (section 2). |
| `evaluate.py`, partner agents (`astar_agent`, `q_learning`, `true_planner`, `run_astar`, `plots`, `replot_q_learning`) | Do not edit without agreement. |
| Seeds and the held-out set | Needs agreement (section 6). |

## 4. Where things live

Partner files are marked (P). Everything else was written for the world-model work.

| File | Purpose |
|---|---|
| `environment.py`, `game_config.py`, `game.py` (P) | game rules, levels, pygame game |
| `env_utils.py` (P) | state encoding, critical flag, `collect_transitions`, load/save |
| `evaluate.py` (P) | shared harness `evaluate(agent, levels, seeds)` |
| `test_enviroment.py`, `README.md`, `replot_q_learning.py` (P) | environment tests, game README, Q-learning figures |
| `learning/world_model.py` | `WorldModel`, losses, trainer |
| `learning/evaluate_world_model.py` | one-step metrics, critical split, paired comparison |
| `learning/reward_model.py`, `evaluate_reward_model.py` | reward/termination model and its evaluation |
| `learning/compare_caught_detectors.py` | v1, v2, rule and v2-OR-rule detectors |
| `learning/rollout.py`, `multistep_error.py` | decoder, multi-step error k = 1..10 |
| `learning/planner.py`, `tune_planner.py`, `run_planner_depth1.py` | planner, alpha/beta search, planner evaluation |
| `learning/train_holdout.py`, `generalization_holdout.py` | leave-one-level-out folds |
| `learning/viewer_agents.py`, `watch_agent.py` | agent factory and pygame viewer |
| `learning/make_figures.py`, `inspect_reward_data.py`, `results_io.py` | figures, data inspection, file naming |
| `learning/astar_agent.py`, `q_learning.py`, `true_planner.py`, `run_astar.py`, `plots.py` (P) | A*, Q-learning, known-dynamics planner, A* run, plot helpers |
| `results/`, `learning/results/` | our results; partner's Q-learning and A* results |
| `results/WORLD_MODEL_SUMMARY.md`, `results/figures/FIGURES.md` | numbers for the report; figure index |

**Commands.** Run from `maze_world/` as `..\.venv\Scripts\python.exe -m learning.<module> <flags>`. Flags below were checked with `--help`.

| Task | Module and flags |
|---|---|
| Train a world model | `world_model --variant NAME [--loss ce\|ce_all\|mse] [--epochs N] [--critical-weight W] [--seed S] [--lr] [--batch-size] [--hidden-size] [--data]` |
| Evaluate a world model | `evaluate_world_model --variant NAME --guard-channels [--compare-variant OTHER] [--hidden-size]` |
| Train / evaluate the reward model | `reward_model --variant NAME [--class-weights] [--epochs] [--seed]`; `evaluate_reward_model --variant NAME` |
| Caught detectors | `compare_caught_detectors [--v1 --v2 --world-model --head-hidden --world-hidden]` |
| Multi-step error | `multistep_error [--out-prefix P] [--limit N] [--self-check]` |
| Planner | `tune_planner [--episodes N --out F]`; `run_planner_depth1 [--q-all-levels] [--only NAMES] [--episodes N] [--alpha --beta] [--out F]` |
| Generalization | `train_holdout --holdout-level L [--world-variant --reward-variant --epochs --seed]`; `generalization_holdout --holdout-level L [--world-variant --reward-variant --episodes --out-prefix]` |
| Figures, data check | `make_figures [--force]`; `inspect_reward_data [--data]` |
| Viewer | `watch_agent --agent A --level L --seed S [--speed --scale --panel right\|bottom --screenshot F]` |

**Defaults that bite:** `world_model` defaults to `--loss ce` and `--epochs 10`. The reference models need `--loss ce_all --epochs 30` (weighted: add `--critical-weight 3`). The reward model reference needs `--class-weights`.
**Partner scripts (unverified, not run, no `--help`):** `python -m learning.q_learning [levels]` reads levels from `sys.argv` (source). `learning/run_astar.py` runs its experiment at import; `learning/true_planner.py` runs it when executed. Both write under `results/` relative to the current directory (source). The partner's JSONs sit in `learning/results/`; where they were run from is unverified.

## 5. Naming and saving

| Artifact | Path (`results_io.py`, `reward_model.py`) |
|---|---|
| World-model weights | `maze_world/world_model_<variant>.pth` |
| Training and evaluation record | `maze_world/results/<variant>.json` (sections `hyperparameters`, `dataset`, `training`, `evaluation`; merged by `update_result`) |
| Guard-channel evaluation | `results/<variant>_guard_channels.json` |
| Reward-model weights | `maze_world/<variant>.pth` (no `world_model_` prefix), record in `results/<variant>.json` |
| Other results | `results/planner_depth1.json`, `multistep_error.json`, `generalization_holdout<L>.json/.png`, `figures/` |

**Pattern so far:** `<recipe>_<loss>_e<epochs>` (`uniform_ce_all_e30`, `critical3_ce_all_e30`); older runs without epochs (`uniform_mse`, `uniform_ce`, `uniform_ce_all`; 10 epochs each, per their JSONs); folds `..._holdout<L>` (L = level index 0 to 2); reward models `reward_done_v<N>`. **Every run needs a NEW variant name.**

**Overwrite behaviour (read from the code):**
- Refuse if the weights exist: `world_model` (weights only; a leftover JSON is merged into, not refused).
- Refuse if weights or JSON exist: `reward_model`; `train_holdout` (all four files).
- Refuse if the output exists: `compare_caught_detectors`, `multistep_error`, `tune_planner`, `run_planner_depth1`, `generalization_holdout`, `evaluate_reward_model` (if an `evaluation` section exists), `make_figures` (unless `--force`).
- **`evaluate_world_model` has no check.** `--guard-channels` rewrites `results/<variant>_guard_channels.json`; the plain mode replaces the `evaluation` section. Do not re-run it for an existing variant.

**A training run must record:** model type, epochs, learning rate, batch size, seed, loss, critical weight, dataset sizes, **and the wall-clock training time**.
`world_model.py` records epochs, learning rate, batch size, hidden size, loss, seed, critical weight, sample weights, dataset sizes and loss curve. It does **not** record model type or time. Add both by hand or in your trainer. `reward_model.py` records an `architecture` string but no time. Only `train_holdout.py` records time.
**No training time exists for:** `uniform_mse`, `uniform_ce`, `uniform_ce_all`, `uniform_ce_all_e30`, `critical3_ce_all_e30`, `reward_done_v1`, `reward_done_v2` (checked in their JSONs).

## 6. Seeds and evaluation protocol

| Use | Seeds (code and data) |
|---|---|
| World-model and reward-model training data | 0-1,499: Level 1 uses 0-499, Level 2 500-999, Level 3 1,000-1,499 (read from `transitions_uniform.pkl`) |
| Q-learning training | below 5,000 (`reset(seed=(base_seed + episode) % 5_000)` in `q_learning.py`) |
| Validation (Q-learning selection, alpha/beta search) | 5,000-5,029 (`VAL_SEEDS`; `tune_planner.VAL_START = 5000`) |
| Held-out episodes for models | 10,000-10,299 in `transitions_eval.pkl` (100 per level: 10,000-10,099, 10,100-10,199, 10,200-10,299) |
| Planner and agent evaluation | 10,000-10,099 on every level, 100 episodes (`run_planner_depth1.EVAL_START`) |

- `transitions_eval.pkl` is made by `evaluate_world_model.load_eval_records()`: if the file is missing, `collect_transitions(levels=[0,1,2], episodes_per_level=100, base_seed=10000)` with a random policy, then saved. If the file exists it is loaded. Do not delete it.
- How `transitions_uniform.pkl` was created is unverified (no script or command in the repository). Its seeds and episode counts are verified from the file.
- **Docstring mismatch:** `evaluate.py` says training uses seeds 0-9,999 and evaluation starts at 10,000. In practice 5,000-5,029 are validation seeds. `EVAL_SEEDS` is only 10,000-10,049; our scripts pass 100 seeds explicitly.
- The world model and the reward model have no validation split. How 30 epochs was chosen beyond the loss trend is unverified.
- **Never tune or select on seeds 10,000 and above.** Choose parameters and checkpoints on validation seeds.
- Compare every new model with `uniform_ce_all_e30` on the same held-out data: `evaluate_world_model --guard-channels --variant NEW --compare-variant uniform_ce_all_e30` writes a paired comparison.
- All planner comparisons use the same episode seeds, the frozen alpha/beta and the shared harness. Use the uniform-model recipe (`rule` detector, `reward_done_v2`).
- **One training seed per model so far.** `evaluate_world_model.HANDFUL = 10`: a net difference of 10 transitions or fewer is "a handful". A difference of a handful of transitions or games is not evidence. Extra training seeds are the way to check.

## 7. Checklist for reporting a new world model

1. One-step accuracy for player, patrol, patrol target, chaser; all, critical and non-critical: `evaluate_world_model --guard-channels`.
2. Multi-step k = 1..10: `multistep_error` (add the variant to `VARIANTS` first).
3. Planner success, caught and timeout per level, rule detector: `run_planner_depth1` (add a configuration first).
4. Both generalization folds (`--holdout-level 2` and `0`): `train_holdout`, then `generalization_holdout`.
5. Training time, recorded in the JSON.
6. Figures and `WORLD_MODEL_SUMMARY.md` updated with source tags.

## 8. Honest-reporting rules

- Say "held-out episodes". Never say "unseen games".
- Randomness only picks each patrol's start waypoint and direction. Each level has only 8, 6 and 36 distinct starting configurations (counted from `MazeEnv.reset` over seeds 0-19,999; `WORLD_MODEL_SUMMARY.md` section 2). Every test configuration also occurs in training (held-out world-model episodes contain 8, 6 and 35).
- Q-learning's 100% therefore means it solved all possible games, not that it generalizes. A deterministic tabular agent replays games it has learned.
- Documents and slides show model results only. The evaluation scripts keep their no-change reference inside the JSON files (AJ's choice for documents and slides; discuss if you disagree).
- Report errors and counts. Do not round them away.

## 9. Git workflow

- Work on `feature/<short-name>`. Never commit directly to `main`. Pull `main` before branching. Open a pull request. (Branch protection on the remote is unverified.)
- Commit code, weights (`.pth`, already tracked), result JSONs and figures.
- Never commit `transitions_*.pkl` (untracked now), zip files or `.venv`. At the time of writing, `.gitignore` covers only `.venv/`, `venv/`, `__pycache__/`, `*.pyc` and editor/env files, so these are not protected. **Never use `git add .`. Add files by name.**
- The partner's Q-learning `*_best_agent.pkl` files are tracked. Leave them.
- `evaluate.py` (partner file) has one hook added by us: `if hasattr(agent, "episode_end"): agent.episode_end(env, info)` after the episode loop, with a 3-line comment. Results are unchanged for agents without that method. It is 6 added lines in total, not 4.
- Do not edit `environment.py`, `game_config.py`, `env_utils.py` or the partner's agent files without agreement.

## 10. How to add a new world-model variant

Same architecture, new recipe: run `world_model` with a new `--variant` and `--hidden-size` 256. Then do these steps on your own branch.
New architecture: it needs its own class, trainer and the places below. Do not refactor to a shared loader. Update the places on your branch and tell the other teammate before merging.

| Where | What is hard-coded |
|---|---|
| `world_model.py` line 219 | `WorldModel(hidden_size=args.hidden_size)` in the trainer |
| `evaluate_world_model.py` lines 622, 640 | `WorldModel(hidden_size=args.hidden_size)` for `--variant` and `--compare-variant` (one `--hidden-size` for both) |
| `planner.py` line 152 | `WorldModelSimulator(world_variant, ..., world_hidden=256)` builds and loads `WorldModel` |
| `multistep_error.py` line 108 and `VARIANTS` (line 39) | `WorldModel(hidden_size=256)`; `VARIANTS = ("uniform_ce_all_e30", "critical3_ce_all_e30")` |
| `generalization_holdout.py` line 272 | `WorldModel(hidden_size=256)`; full model name `uniform_ce_all_e30` |
| `train_holdout.py` line 80 | `WorldModel(hidden_size=256)` (reward model 128 on line 116) |
| `compare_caught_detectors.py` line 131 | `WorldModel(hidden_size=args.world_hidden)`, default 256 |
| `viewer_agents.py` | `WORLD_MODELS = {"uniform": "uniform_ce_all_e30", "weighted": "critical3_ce_all_e30"}`, `AGENT_NAMES` |
| `run_planner_depth1.py` `build_configs` | the four world-model planner configurations |
| `make_figures.py` | variant and JSON names in each `fig_*` function |

Flags: `--variant` (trainers and `evaluate_world_model`), `--compare-variant` (`evaluate_world_model`), `--world-variant` and `--reward-variant` (`train_holdout`, `generalization_holdout`). In `planner.py` the same choices are the arguments `world_variant` and `reward_variant` of `WorldModelSimulator`. Line numbers above are for commit `4687f08` plus the working tree.
Steps: (1) train under a new name; (2) evaluate one-step with `--compare-variant uniform_ce_all_e30`; (3) add the name to `VARIANTS` and to the planner configurations; (4) run the checklist in section 7; (5) update the figures and the summary.
**CNN:** a CNN draft exists only on AJ's machine. It was never trained or run, and it is not in the repository. If you build a CNN, it must take the 920-number input (planner, rollout and reward model pass 920 numbers) and give 700 outputs: build the 9 grids from the first 900 numbers, broadcast the tick phase and the action over the grid inside `forward()`, and flatten the output. Do not make the trainer or dataset use a different input.

## 11. Known weaknesses, ideas and pitfalls

**The chaser is not learned.** Held-out one-step accuracy, all / critical / non-critical (`uniform_ce_all_e30_guard_channels.json`): uniform 95.11 / 82.95 / 97.66 percent; weighted 94.99 / 83.36 / 97.42 (n = 13,999 / 2,422 / 11,577). Chaser target cell: 50.47 percent uniform, 52.52 percent weighted (n = 2,140); the presence check is always "yes" (specificity 0.17 percent).
- The chaser moves at most once every 3 ticks, and only while it remembers the player (`CHASER_MOVE_EVERY = 3`, `_move_chaser` in `environment.py`). Copying its position is already right most of the time (reference fields in the JSON), so a model gains little by learning it.
- The chaser detects the player within Manhattan distance 5 (`CHASER_DETECTION_RANGE`). A CNN needs a receptive field of at least 5 cells in each direction. Three plain 3x3 layers see only 3 cells, so use more layers or dilation.

**Ideas not yet tried:** a CNN world model; a cautious planner (beta > 0, tuned on validation seeds; beta is 0 now); TEMPO value-disparity weighting; training data generated by a planner; extra training seeds; a weighted holdout run.

**Pitfalls found:**
- MSE on one-hot grids made the model copy the player (`uniform_mse.json`: player 47.3 percent on the training set).
- The loss was still falling at 10 epochs (last epoch -14.4 percent, `uniform_ce_all.json`) and still fell 14.6 percent over the last 5 of 30 epochs (`uniform_ce_all_e30_guard_channels.json`).
- Weighting was compared only for `critical3_ce_all_e30`, at equal settings to `uniform_ce_all_e30` (one weight, 3). Other weights are untested.
- Evaluation scripts that overwrite silently (section 5).
- `world_model` defaults (`ce`, 10 epochs) are not the reference recipe.

## Open decisions (both teammates)

1. May a new architecture change the 920/700 interface, and who retrains the reward model if so?
2. Which seeds count as validation and test? Fix the `evaluate.py` docstring.
3. Will we add training seeds, and how many, before claiming any difference?
4. Add the `.gitignore` entries for `transitions_*.pkl`, zip files and figures, or keep adding files by name?
5. Who builds a CNN world model, and when does a first draft go into the repository?
6. May planner scoring or the detector change, given every planner comparison depends on them?
