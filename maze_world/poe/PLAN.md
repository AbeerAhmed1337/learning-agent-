# PoE-World plan and progress log

Last updated: 2 December 2026. Presentation: Saturday 5 December. Everything is to be finished by 3 December.

This file is the single source of truth for the PoE-World work. It is updated after every step. Anything marked **measured** was run and the number comes from a saved output; **reasoned** means not tested; **not done** means not started.

All new code lives in this folder (`maze_world/poe/`). No existing file of the project is edited.

---

## 1. Idea

A world model made of small rules ("experts") instead of a neural network. An LLM writes the experts from game transitions. Only one weight per expert is fitted from data. The result is compared with the MLP world model and tested on larger maps, where the MLP cannot run (its input is a fixed 920-number layout for 10x10).

Base paper: PoE-World (Piriyakulkij et al., NeurIPS 2025). The model, per object feature (for example "next cell of patrol j"):

$$p(x\mid o,a)=\frac1Z\prod_i p_i(x\mid o,a)^{w_i},\qquad Z=\sum_{x'}\prod_i p_i(x'\mid o,a)^{w_i}$$

- `x` ranges over the walkable cells of the level (hard constraint: walls have probability 0).
- An expert is a Python function `f(scene, me, action) -> cell | list of cells | None`. `None` means no opinion (uniform, no effect on the product).
- Weights are fitted by maximum likelihood with L-BFGS and an L1 penalty (weight 1), then weights below 0.01 are pruned (paper, section 3.2 and appendix A.1).

Deviations from the paper (disclose in the report):
1. An expert may return several cells (equal mass on each). Needed for a patrol's random step.
2. Noise is a fixed per-cell likelihood ratio (`R = 1/nu`, default `nu = 0.01`), not a total mass spread over all cells. This keeps an expert's strength independent of the map size, so fitted weights transfer to larger maps.
3. We keep our depth-1 planner. The paper's hierarchical planner is out of scope.
4. Caught/exit come from the position rule and reward from the existing reward head. These two parts are not PoE.
5. No separate "hard constraint" synthesis by an LLM. The hard constraint is the support of every prediction: the object's own cell plus its walkable 4-neighbours (at most 5 cells). This encodes "an object moves at most one cell per tick", which holds in this game (measured on the training data, see Step 1) and is an assumption to disclose. The all-walkable-cells support is kept as a secondary measurement.

## 2. Rules for everyone (including the partner's agent)

- Do not run any git command that changes the repository. The user does the commits, adding files by name, never `git add .`. The `.pkl` data files and `maze_world.zip` are never committed.
- Put every new file in `maze_world/poe/`. Do not edit existing project files (`game_config.py`, `environment.py`, `env_utils.py`, `learning/*`, ...). If a change to an existing file seems necessary, stop and ask the user.
- Code, comments, strings and printed text in English.
- Data is frozen. Use exactly these files (confirmed by the partner on 2 December):
  - `transitions_game2_train.pkl` (479,036 records)
  - `transitions_game2_planner_augmented_train.pkl` (532,915)
  - `transitions_game2_eval.pkl` (52,517)
  - `transitions_game2_planner_eval.pkl` (6,636)
- Never fit on an eval file or on the test seeds 10,000 and 13,000. Planner parameters are tuned on validation seeds 12,000 only.
- The LLM that writes experts must not see the repository or the game source, only transitions written as text plus the helper names in section 5. The chaser oracle in `learning/chaser_expert.py` is a hand-written copy of the game rules and is never to be shown to that LLM or called PoE-World.
- Report every result with its data file and record count (the JSON written by `run_fit.py` does this).
- Say plainly what is measured, what is reasoned, what is not tested. No guesses stated as facts.
- Commands run from `maze_world/` with the venv active (`..\.venv\Scripts\Activate.ps1` from the repo root), as `python -m poe.<module>`.

## 3. Status

| Step | What | Status |
|---|---|---|
| 0 | Feasibility checks (record format, larger maps, planner tables) | done |
| 1 | Framework: objects, runner, weight fit, big levels, tests | done |
| 2 | LLM writes the experts | not done |
| 3 | Comparison with the MLP (accuracy, likelihood, sample efficiency) | not done |
| 4 | PoE planner (`PoEWorldSimulator`) and planner results | not done |
| 5 | Larger-map generalization test | not done |
| 6 | Slides, viewer agent, report and AI disclosure | not done |

If time runs short, cut from the end: first the viewer agent, then the CNN extra, then the third larger map. Steps 1 to 4 give the core result.

## 4. Steps in detail

### Step 0: feasibility checks (done, 2 Dec)

What was checked:
- Records are plain tuples: `obs = (player, coins, enemy_states, tick_phase)`, where an enemy state is `(type, pos, path_index, direction, last_seen, memory_left)`. A record also has `level`, `episode`, `t`, `seed`, `action`, `reward`, `next_obs`, `terminated`, `truncated`, `critical`, `outcome`, `events` and more. No decoding of grids is needed.
- `environment.py` reads everything from `level["layout"]` strings, so it runs any size. `GRID_SIZE = 10` is only used for the window size. **Measured:** a 15x15 level ran reset, step, clone and chaser pathfinding.
- The planner's distance tables (`DIST_MAPS`, `ALL_PAIRS` in `learning/planner.py`) are generic BFS. **Measured:** the true-dynamics planner won 10/10 games on a 15x15 and 10/10 on a 20x20 probe level (tiny sample, made-up maps).
- Hardcoded 10 exists only on the MLP side: `GRID_CELLS = 10 * 10` in `learning/world_model.py`, `divmod(index, 10)` in `learning/planner.py`, offsets in `learning/rollout.py`. The PoE code does not use any of them.
- The planner builds its tables once at import from `LEVELS`, so new levels must be registered before `learning.planner` is imported.
- `WALL_DISTANCE = 40` in `learning/planner.py` is the fallback distance for unreachable cells. The longest path to the exit on the 20x20 probe was 34. Raise it if a larger map gets close to 40 (not done; it would be an edit to an existing file, so ask the user first).

### Step 1: framework (done, 2 Dec)

Files (all in `maze_world/poe/`):

| File | Purpose |
|---|---|
| `objects.py` | Turns an observation into a `Scene` with named objects and helpers. Size-independent. |
| `framework.py` | Loads experts, runs them over transitions, exact likelihood, L-BFGS fit with L1 and pruning, evaluation, per-expert report. |
| `big_levels.py` | Three larger test levels (Big15, Big20, Big20x2) with validation; `register()` appends them to `LEVELS`. |
| `run_fit.py` | Command line: fit and evaluate, write a JSON with provenance. |
| `trivial_experts.py` | Hand-typed experts used only to test the code. Not results. |
| `test_framework.py` | Nine checks for the code. |
| `check_local_support.py` | Read-only measurement: does every object stay within its own cell plus walkable neighbours? |
| `check_size_effect.py` | Measurement with the hand-typed test experts: does the choice of support change a fitted model's confidence on other map sizes? |

How the fit works (see the docstring at the top of `framework.py`):
- Expert output for one object and transition is a set `S` of `m` walkable cells. The unnormalised log-score of a cell is the sum over experts of `w_i * a_i` for the experts that list it, with `a_i = log((1/nu)/m_i)`. Cells nobody lists have score 0, so `Z` is exact and cheap.
- Weights are `w = theta**2` (non-negative). Loss = summed negative log-likelihood + `l1 * sum(w)` (divided by the sample count inside the optimiser for conditioning). LBFGS, strong Wolfe line search, 4 epochs of up to 50 iterations. Experts with weight below 0.01 are removed and the rest are refitted once.
- Each kind (`player`, `patrol`, `chaser`) is fitted separately.
- Evaluation: top-1 accuracy with shared ties (credit `1/ties` if the true cell is among the tied best cells, so "no opinion" scores about `1/K`), mean negative log-likelihood against the uniform baseline, per-level breakdown, and per-expert coverage and precision.

**Measured on 2 December:**
- `python -m poe.test_framework`: all 11 checks pass (about 13 s; the first version had 7, see the update log). The tests read no project data file: they generate their own random-play transitions with env seeds from 70,000 upward (a range no training, validation, planner or test set uses). They verify: scene patrol targets equal the MLP encoding's patrol-target channel; `bfs_path` and `neighbors` equal the environment's (test-only comparison); an always-abstaining expert changes nothing; an expert that raises is counted and skipped; a good expert gets a large weight and a bad one 0; the no-opinion model scores about `1/K`; an expert that lists more than 25 cells is rejected and a negative score is clamped to 0; `run_fit.py` refuses the same file as train and eval and eval-named training files; big levels validate, ragged layouts are rejected, random play on them runs.

Policy for long expert outputs (`framework.py`): an output of more than `MAX_LIST_CELLS = 25` cells is invalid (counted in the `invalid` column, ignored). The per-cell strength `a = log((1/nu)/m)` is clamped at 0, because for `m > 1/nu` it would be negative and a long list would lower the score of the cells it names.
- End-to-end run on 50,000 train records with the hand-typed test experts took 15 s (the full 479,036 file is estimated at about 2.5 minutes with 6 experts and longer with ~30; reasoned). Test-expert numbers are not results: player "moves as commanded" 100% on train and eval subsets, patrol "stays put" about 80% (a patrol moves every 5th tick), chaser "stays put" 84% train and 94% on a 10,000-record eval subset (different mix of situations). Output: `poe/results/trivial_check.json`.

Bigger levels (`big_levels.py`): Big15 (15x15, 1 patrol, 1 chaser), Big20 (20x20, 1 patrol, 1 chaser), Big20x2 (20x20, 2 patrols, 1 chaser), plus two unseen 10x10 layouts Fresh10A and Fresh10B (1 patrol, 1 chaser each; their walls and routes differ from the three training levels, checked by a test). `register()` returns indices 3, 4, 5, 6, 7. Patrol routes are rectangles whose edges are free of walls (checked by `validate_level`).

### Step 2: the LLM writes the experts (not done)

Goal: a pool of experts for `player_*`, `patrol_*`, `chaser_*`, written by an LLM that sees only transitions.

How to do it:
1. Use a chat model that has not seen this repository (the paper used GPT-4o; any strong chat model is fine). Record the model name, the date and the prompts: they go into the AI disclosure in the report.
2. Prepare the prompt text from the transition examples (this step writes `poe/prompts/` and a small script `poe/make_prompt_batches.py`; not written yet). Each example shows: the objects before (positions, patrol direction and next waypoint, chaser position, last seen cell and memory, tick), the action, and the objects after. Follow the paper's two-stage idea: first ask the LLM for short causal explanations in words, then ask it to turn each into a function.
3. Choose batches on purpose, from `transitions_game2_train.pkl` only: chaser moves toward the player, chaser detecting, chaser forgetting (memory runs out), chaser idle ticks, patrol following its route, patrol random steps, patrol idle ticks, player wall bumps, player moves.
4. Give the LLM the API of section 5 and nothing else about the game. Do not tell it the move intervals; it has to infer them from the `tick` in the examples.
5. Save each LLM answer as a `.py` file in `poe/experts/` (for example `poe/experts/batch01.py`). Functions must follow the naming and signature in section 5.
6. Run every expert over a sample of the training data: `python -m poe.run_fit --data transitions_game2_train.pkl --experts poe/experts/batch01.py --max-records 20000 --out poe/results/<new_name>.json`. Delete experts that crash (the `errors` column) or that never fire (coverage 0). Keep a note of what was removed and why.
7. Experts are untrusted code written by an LLM; read them before running a large job.

Done when: at least one working expert per kind, the pool has been run on a sample, and the removed experts are listed here.

### Step 3: comparison with the MLP (not done)

- Fit PoE on the full train file and on the planner-augmented file (two fits, reported separately). Report under the local support (primary, `--support local`, the default of `run_fit.py`) and, as a secondary measurement, under all walkable cells (`--support walkable`).
- Evaluate on `transitions_game2_eval.pkl` and `transitions_game2_planner_eval.pkl`. Metrics: top-1 accuracy per kind, mean log-likelihood, patrol calibration (probability of following the route against the observed 0.873), and multi-step error.
- Comparison metric caution: the MLP's patrol and chaser accuracy is an exact top-k set match per transition, while PoE here is per object. Make the two comparable before putting them in one table (for example by evaluating PoE as an exact set per transition, or the MLP per object) and say which was used.
- Sample-efficiency curve: fit PoE and the MLP on 100, 1,000, 10,000 and all transitions (`--max-records`). Retrain the MLP with `learning.world_model` using new variant names (it refuses to overwrite saved weights).
- MLP reference numbers (from `results/WORLD_MODEL_SUMMARY.md` and `CHASER_EXPERT.md`, measured by the partner): chaser 99.57% on the evaluation file, 95.38% within three cells on planner-visited states, 99.78% after planner-augmented training.

### Step 4: planner (not done)

- Add `poe/simulator.py` with a `PoEWorldSimulator` that has the same `expand(env)` interface as `WorldModelSimulator` in `learning/planner.py` (imports from it; no edit to it). For each of the 5 actions: player = most probable cell; each guard = samples from its PoE distribution (K = 8, as in the sampled-patrol mode). Outcome from the position rule; reward from the existing reward head (`reward_done_v2_game2`).
- The PoE planner samples from the PoE distribution. It must not call `env.clone()` for guard positions (that would make it a rule-based hybrid like the oracle).
- Tune alpha, beta, alpha_c on validation seeds 12,000 (same grid as the partner: alpha 0.05, beta in {0, 0.25, 0.5}, alpha_c in {0, 0.05, 0.1}). Test on seeds 13,000 and 10,000, 100 episodes per level, untouched.
- Baselines to report on the same seeds: MLP planner-augmented model with retuned parameters (partner measured 86.7% on seeds 13,000), true dynamics, A*, Q-learning. Oracle chaser hybrids are labelled "known rules, not learned".

### Step 5: larger-map generalization (not done)

- `from poe.big_levels import register; register()` before importing `learning.planner`.
- Fit PoE on 10x10 data, test it unchanged on Big15, Big20 and Big20x2: one-step accuracy and planner success.
- References on the same maps: true-dynamics planner and A*. The MLP and Q-learning cannot run there (fixed 10x10 input; per-level table). State this limit in the report.
- Optional: the CNN world model (`learning/cnn_world_model.py`, no trained results exist yet) trained on 10x10 and tested on the large maps.
- Not tested yet, reasoned only: that rules written without absolute coordinates transfer to new maps. This is what the experiment tests, and it can fail. New enemy types or new rules would need new experts.
- The viewer window uses `GRID_SIZE = 10`; large maps need a small fix there before they can be watched (that file is the partner's: ask first).

### Step 6: slides, viewer, report (not done)

- Slides: the base paper (PoE-World) in depth, then the project.
- Viewer: a `poe_wm` agent with the predicted-versus-actual overlay (in `poe/`, not by editing `viewer_agents.py`).
- Report: AI-use disclosure (which LLM wrote the experts, the dates), the deviations in section 1, and the limitations.

### Changes from the outside review

1. **Zero-shot protocol (DECIDED, 2 Dec):** in zero-shot rows every learned number (expert weights, `nu`, `l1`, prune threshold, planner parameters) stays frozen on unseen maps and is chosen using training maps and validation seeds only. Fitting weights on an unseen map is reported separately as map-specific adaptation (state the adaptation data amount; test on other episodes of that map). LLM-written experts must not be edited after looking at unseen-map results.
2. **Size dependence (measured part done, implementation not decided):**
   - Under the current model (all walkable cells as the support, per-cell noise ratio `R = 1/nu`), an expert that lists `m` cells with weight `w`, with no other expert voting, gives each listed cell the probability
     `P = (R/m)^w / ( m (R/m)^w + K - m )`,
     where `K` is the number of walkable cells. With several experts their weighted scores add. So confidence depends on `m`, `w` and `K`, and falls as `K` grows. (An earlier version of this file wrote `R/(R+K-1)`; that is only the special case `m = 1`, `w = 1`.) That the confidence changes with map size is reasoned, not yet measured on maps of different sizes.
   - **Measured (2 Dec, `poe/check_local_support.py`, output `poe/results/local_support_check.json`):** in `transitions_game2_train.pkl` (479,036 records) and `transitions_game2_planner_augmented_train.pkl` (532,915 records), 0 objects ended outside "own cell or walkable 4-neighbour": player 0 of 479,036 and 532,915; patrol 0 of 635,403 and 708,874; chaser 0 of 313,836 and 367,715. Every Manhattan displacement is 0 or 1. So restricting each prediction to the local support (at most 5 cells) would lose no true next cell on the training data.
   - **ADOPTED (2 Dec, after the second outside review approved the plan):** the local support (own cell plus walkable neighbours, 2 to 5 cells) is the primary support in `framework.py` (`support="local"`, the default) and in `run_fit.py`; all walkable cells is the secondary (`support="walkable"`). The assumption "an object moves at most one cell per tick" must be disclosed. A transition whose true next cell lies outside the support is skipped and counted (`skipped_outside`); it was 0 on all measured data.
   - **Measured (2 Dec, `poe/check_size_effect.py`, output `poe/results/size_effect_trivial.json`):** weights fitted once on fresh random-play transitions of the three training levels (seeds 72,000+), 5 hand-typed test experts (not the LLM experts), 60 episodes per level, one run. Evaluated unchanged on other training-level seeds (73,000+) and on Big15, Big20, Big20x2, Fresh10A, Fresh10B (74,000+). Mean support size: local 3.6 to 5.0 on every map; walkable 52 to 58 on 10x10 maps, 160 on Big15, 314 on Big20.
     - Chaser (single-cell test expert `chaser_stays_put`), mean probability of the true cell, walkable support: 0.905 on training levels, 0.841 on Big15, 0.754 on Big20, 0.755 on Big20x2, 0.881 and 0.896 on Fresh10A and B. Local support: 0.905, 0.928, 0.945, 0.945, 0.884, 0.901. So under the walkable support confidence fell as the map grew, as the formula predicts; under the local support it did not fall. The local-support differences between maps come mainly from the mix of situations in the random-play data (the chaser idles more on large maps), which this test cannot separate from size.
     - Patrol: the same probability of the true cell under both supports (0.659 on training levels, 0.628 on Big15, 0.625 on Big20). Reason (reasoned from the formula): with a multi-cell test expert that lists the whole local set, the fitted weight is large and almost no mass is left outside the local set, so the support choice hardly matters. This matches the corrected formula: the size effect depends on `m` and `w`, and is strongest for single-cell experts with a moderate weight.
     - Player: probability 1.000 everywhere (the test expert is exact).
     - Do not compare "gain over uniform" across supports: the uniform baseline is much worse under the walkable support simply because it has more cells.
     - Limits: hand-typed experts, random-play data, one run, no repeated seeds.
3. **Reward on large maps:** the existing reward head is an MLP with a fixed 10x10 input and cannot run on larger maps. For large-map planning use a rule (step cost, wall bump, coin reward when the next cell holds a coin), labelled non-PoE. Step 4 above says the reward head is used; that holds for 10x10 only.
4. **Unseen 10x10 maps (DONE, 2 Dec):** Fresh10A and Fresh10B added to `big_levels.py` (indices 6 and 7).
5. **Reporting:** per map; each map has only a few distinct start configurations, so 100 episodes are not 100 independent games. For the stochastic patrol report log-likelihood and calibration, not only top-1 (exact-match ceiling about 97%).

## 5. Expert API (what the LLM may use)

An expert is a function whose name starts with `player_`, `patrol_` or `chaser_` and has the signature `f(scene, me, action)`.
- `me` is the object being predicted: the player, one patrol, or one chaser. The function must return where `me` will be after the action: a cell `(row, col)`, a list of cells, or `None` for no opinion. Cells that are walls or outside the map are dropped.
- Actions: `UP=0, DOWN=1, LEFT=2, RIGHT=3, WAIT=4` (constants in `poe.objects`).
- `scene.player.pos`
- `scene.patrols`: each has `.pos`, `.direction` (+1 or -1), `.route` (waypoints), `.route_index` (last waypoint reached), `.target` (waypoint it is walking to)
- `scene.chasers`: each has `.pos`, `.last_seen` (cell or `None`), `.memory_left` (ticks of memory, 0 if none)
- `scene.coins`, `scene.exit`, `scene.rows`, `scene.cols`
- `scene.tick`: tick phase of the current state (0 to `scene.tick_period - 1`; the state after the action has tick `tick + 1`)
- Helpers: `scene.is_wall(cell)`, `scene.neighbors(cell)` (walkable 4-neighbours in the order UP, DOWN, LEFT, RIGHT), `scene.step_cell(cell, action)` (the cell a move leads to, or the same cell if blocked), `scene.bfs_path(a, b)` (shortest path including both ends, `[]` if unreachable), `scene.distance(a, b)`, `scene.manhattan(a, b)`.
- Experts see only the scene, never the environment.

## 6. Instructions for the partner's agent

Use this section to continue or repeat the work in another Claude Code session.

1. Read sections 1, 2 and 5 of this file first, then the docstrings at the top of `poe/objects.py` and `poe/framework.py`. Check the state of the code with `python -m poe.test_framework` (should print `all PoE framework checks passed`).
2. Take the first step in section 3 that is not done and follow its detailed instructions in section 4. Do the steps in order.
3. Work only inside `maze_world/poe/`. For anything that needs a change to an existing file (for example `WALL_DISTANCE` in `learning/planner.py`, the viewer's `GRID_SIZE`), stop and ask the user instead of editing.
4. Never fit on eval files or on the test seeds. Never write over an existing result file; use a new name.
5. Before running a job that may take more than two minutes, say so and run it in the background; the user's laptop is fragile (11.9 GB RAM). The full train file needs a few GB for the MLP tensors, so subsample (`--max-records`) first.
6. When a step is finished: update the status table in section 3, write what was measured (with file names of the result JSONs and the data file and counts) in the step's section in section 4, add a line to the update log in section 7, and tell the user. Keep measured, reasoned and not-tested apart.
7. Commands (PowerShell, from `maze_world/`, venv active):

```powershell
python -m poe.test_framework
python -m poe.run_fit --data transitions_game2_train.pkl --experts poe.trivial_experts --max-records 50000 --eval-data transitions_game2_eval.pkl --eval-max-records 10000 --out poe/results/<new_name>.json
```

8. To use an LLM-written expert file, pass its path to `--experts` (for example `poe/experts/batch01.py`); a dotted module name also works.
9. The partner's own earlier work (planner-visited data, retuned planner, the chaser oracle) is described in `CHASER_EXPERT.md` and `results/WORLD_MODEL_SUMMARY.md`. Treat it as the MLP baseline and as reference rows, not as part of PoE.

## 7. Update log

- 2 Dec 2026: plan written. Step 0 checks done. Step 1 built and tested (7 checks pass); trivial-expert run saved as `poe/results/trivial_check.json` (code check only).
- 2 Dec 2026 (review fixes): an outside review of the pushed files found three problems, all confirmed and fixed. (1) `test_framework.py` read `transitions_game2_eval.pkl` and fitted on it, against our own rule; it now generates fresh transitions (seeds 70,000+) and reads no project data file. (2) `run_fit.py` only checked the file name; it now also refuses when `--data` and `--eval-data` are the same file (`os.path.samefile`) or missing. (3) Experts listing more than 100 cells got a negative score with the default `nu`; see the long-output policy in Step 1. Two new checks added (9 in total), all pass.
- 2 Dec 2026 (plan approved, changes done): the second outside review approved the combined plan. Implemented: local support as primary support (`framework.py`, `run_fit.py --support`); skipped-outside counting; two unseen 10x10 levels (Fresh10A, Fresh10B); `check_size_effect.py` and its measurement (see the review section); 11 checks in `test_framework.py`, all pass (new: exact 1/K per sample under both supports, support sizes and outside-skipping, the peak-probability formula, Fresh10 levels are 10x10 and unseen). Not done yet, as planned: the rule-based reward for large-map planning (Step 4) and the LLM experts (Step 2).
- 2 Dec 2026 (size dependence): the second review round asked to settle the zero-shot protocol and the size-dependence claim. Protocol marked decided. The peak-probability formula in the proposals section was only valid for one expert, one cell, weight 1; replaced by the general expression (depends on `m`, `w`, `K`). Measured with `poe/check_local_support.py` that 0 objects leave their local support in both training files (see the proposals section). Local support as the primary support is proposed, not yet adopted. The separate `too_long` counter was reverted by the user and is not part of the code.
- 2 Dec 2026: the user re-ran `python -m poe.test_framework` on their own machine; same 7 checks passed with the same output (player w_good=3.00, w_bad=0.00; no-opinion top1=0.0186; big level indices 3, 4, 5).
