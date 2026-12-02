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
- Save PoE fit reports and any presentation/report figures under `poe/results/`. Make plots only from clearly labelled measured outputs; do not present the initial weak sample-fit result as a final performance figure.
- Say plainly what is measured, what is reasoned, what is not tested. No guesses stated as facts.
- Commands run from `maze_world/` with the venv active (`..\.venv\Scripts\Activate.ps1` from the repo root), as `python -m poe.<module>`.

## 3. Status

| Step | What | Status |
|---|---|---|
| 0 | Feasibility checks (record format, larger maps, planner tables) | done |
| 1 | Framework: objects, runner, weight fit, big levels, tests | done |
| 2 | LLM writes the experts | done (2 Dec; training-sample fit) |
| 3 | Comparison with the MLP (accuracy, likelihood, sample efficiency) | done (2 Dec; multi-step measured) |
| 4 | PoE planner (`PoEWorldSimulator`) and planner results | done (2 Dec; tuned and evaluated) |
| 5 | Larger-map generalization test | done (2 Dec; zero-shot on Big15, Big20, Big20x2) |
| 6 | Slides, viewer agent, report and AI disclosure | in progress (presentation figures done) |

If time runs short, cut from the end: first the viewer agent, then the optional CNN extra. Steps 1 to 5 now give the measured core result.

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
| `test_framework.py` | Eleven checks for the code. |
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

### Step 2: the LLM writes the experts (done, 2 Dec)

Goal: a pool of experts for `player_*`, `patrol_*`, `chaser_*`, written by an LLM that sees only transitions.

How to do it:
1. Use a **fresh, context-isolated chat** with a model that has not seen this repository or game source. Do not use a chat carrying prior project context to write the experts. Give that fresh chat only the generated transition prompt(s) and the expert API below; do not include repository files, source code, this plan, other conversation history, or extra game explanations. Record the model name, date and exact prompts for the AI disclosure.
2. `poe/make_prompt_batches.py` prepares local prompt files under `poe/prompts/` from transition examples. It does not contact a model or send data anywhere. Each example shows the objects before (positions, patrol direction and next waypoint, chaser position, last seen cell and memory, tick), the action, and the objects after. Follow the paper's two-stage idea: first ask the fresh chat for short causal explanations in words, then provide the relevant examples and reviewed hypotheses to that same fresh chat to write functions.
3. Choose batches on purpose, from `transitions_game2_train.pkl` only: chaser moves toward the player, chaser detecting, chaser forgetting (memory runs out), chaser idle ticks, patrol following its route, patrol random steps, patrol idle ticks, player wall bumps, player moves.
4. Give the LLM the API of section 5 and nothing else about the game. Do not tell it the move intervals; it has to infer them from the `tick` in the examples.
5. Save each LLM answer as a `.py` file in `poe/experts/` (for example `poe/experts/batch01.py`). Functions must follow the naming and signature in section 5.
6. Run every expert over a sample of the training data: `python -m poe.run_fit --data transitions_game2_train.pkl --experts poe/experts/batch02.py --max-records 20000 --out poe/results/<new_name>.json`. Record experts that crash (the `errors` column), never fire (coverage 0), or are pruned to zero; do not erase earlier candidate files needed for audit.
7. Experts are untrusted code written by an LLM; read them before running a large job.

Done when: at least one working expert per kind, the pool has been run on a training sample, and any unused or pruned candidates are documented here.

Current result (2 Dec): `poe.make_prompt_batches` generated nine Stage 1 prompt files with 12 examples each (108 total) from the 479,036-record training file; the manifest records the seed and candidate counts. The recorded protocol says a context-isolated fresh chat used the prompt workspace, expert API and transition-grounded hypotheses, with no repository files or game source provided. The exact chat transcript/payload was not archived. The full-data movement-phase report was generated before `batch02.py`'s final revision, so whether its aggregate rates were also shared cannot be verified from repository artifacts. Do not claim those rates were withheld or independently inferred until the original chat history is checked. The latest module is saved unchanged as `poe/experts/batch02.py`, including WAIT handling and phase-aware patrol/chaser functions.

Before fitting, `poe.measure_movement_phases` measured positions in all 479,036 training transitions and saved `poe/results/movement_phase_check.json` and `poe/results/movement_phase_rates.png`. Patrol movement occurred only at tick phases 4, 9 and 14 (98.4-98.6% moved at those phases); chaser movement occurred only at phases 2, 5, 8, 11 and 14 (42.2-57.1% moved at those phases). These are observed transition patterns, not proof of the underlying cause.

`poe/experts/batch02.py` was fitted on the same reproducible 20,000-record training subset (seed 420), local support, `nu=0.01`, `l1=1.0`, prune `0.01`; report: `poe/results/batch02_sample.json`. Player: weight 2.694, coverage/precision 1.000/1.000, errors 0, top-1 1.000. Patrol: stay weight 2.739 (coverage 0.799, precision 1.000), waypoint weight 0.630 (coverage 0.201, precision 0.860), errors 0, top-1 0.9665. Chaser: stay weight 2.569 (coverage 0.661, precision 1.000), memory-progress weight 0.760 (coverage 0.161, precision 0.929), errors 0, top-1 0.8269. All five batch02 experts retained nonzero weights. The initial `batch01.py` remains as an audit record; its patrol and chaser candidates were pruned to zero and are not part of this candidate pool. Step 2 meets its sample-fit completion criterion; this does not establish held-out accuracy, unseen-map transfer, or planner performance (Steps 3-5). Model attribution: the user identifies the fresh-chat model as GPT 6 Luna; this is user-confirmed but not independently verified from that chat's metadata. The assistant updating this plan did not author the LLM experts.

### Step 3: comparison with the MLP (done, 2 Dec)

**Measured, one-step held-out comparison (2 Dec):**
- `poe/results/step3_comparable_metrics.json` records matched exact-set scores and patrol route calibration. Eight PoE fits cover base and planner-augmented training data (479,036 and 532,915 records), both supports, and both held-out files (`transitions_game2_eval.pkl`, 52,517 records; `transitions_game2_planner_eval.pkl`, 6,636 records). The PoE fit reports also contain one-step top-1 and NLL.
- On the standard eval file, base/local PoE exact-set accuracy is player 1.0000, patrol 0.9644, chaser 0.7320; the base MLP reference is 0.9998, 0.9667, 0.9957. On planner-eval states, base/local PoE is 1.0000, 0.9658, 0.8183; base MLP is 0.9989, 0.9643, 0.9681. The MLP's exact-set metric selects top-k using the true number of occupied cells; this is a generous oracle input, unlike PoE's per-object MAP prediction.
- Base/local PoE one-step NLL on standard eval: player 0.00000046, patrol 0.1118, chaser 0.4581. These are PoE likelihoods, not an apples-to-apples MLP likelihood comparison.
- Patrol route calibration: on standard eval, observed route-follow is 0.8732, PoE's mean route-cell probability is 0.8265, and MLP's is 0.8476. On planner-eval, observed is 0.8780; base/local PoE is 0.8442 and MLP is 0.8245.
- Planner-augmented training barely changes PoE exact-set scores; the augmented MLP chaser score on planner-eval rises to 0.9952 from 0.9681. Walkable-support PoE is similar for player and patrol, and slightly lower for chaser (0.7290 standard eval, 0.8143 planner-eval versus local 0.7320 and 0.8183).

**Measured sample efficiency (one subset seed, 420; MLP torch seed 0):**
- `poe/results/step3_sample_efficiency_metrics.json` and `poe/results/step3_sample_efficiency.png` compare 100, 1,000, 10,000 and 479,036 training transitions on the standard held-out set. The same deterministic nested subset sequence is used at each size; this is one run, not a repeated-seed estimate.
- MLP exact-set scores (player / patrol / chaser): at 100 records, 0.0741 / 0.0619 / 0.7876; at 1,000, 0.0740 / 0.0664 / 0.7876; at 10,000, 0.2870 / 0.6212 / 0.8412; at 479,036, 0.9998 / 0.9667 / 0.9957.
- PoE local-support scores at 100, 1,000 and 10,000 records remain 1.0000 / 0.9644 / 0.7320; full-data scores are the same. Walkable support gives the same player and patrol scores and chaser 0.7290 at each sample size. These results show that this expert pool reaches its measured plateau with little fit data; they do not establish robustness across other expert pools or random subsets.
- Sample-size MLP reports and weights are saved as `poe/results/step3_mlp_sample_{100,1000,10000}.{json,pth}`. `poe/train_sample_mlp.py` reproduces these runs; `poe/evaluate_step3.py` creates the comparable metrics JSON and plot.

**Measured multi-step rollout (2 Dec):**
- `poe/results/step3_multistep_metrics.json` evaluates the base/local PoE fit for k=1..10 on all 52,517 held-out transitions. Each rollout starts from a real observation, replays recorded actions, and feeds the PoE's per-object MAP cells into the next prediction. Remaining observation fields are updated with the game's deterministic rules; future observations are targets only. The one-step exact-set scores match `step3_comparable_metrics.json` exactly (absolute difference 0 for player, patrol and chaser).
- Overall exact-set accuracy at k=1 / 5 / 10 (PoE vs MLP): player 1.0000 / 1.0000 / 1.0000 vs 0.9998 / 0.9972 / 0.9939; patrol 0.9644 / 0.8225 / 0.7170 vs 0.9667 / 0.8355 / 0.7184; chaser 0.7320 / 0.1598 / 0.1106 vs 0.9957 / 0.9409 / 0.8892. At k=10, n=47,123 player/patrol transitions and 25,089 chaser transitions remain.
- The MLP figures come from `results/multistep_game2_tempo.json` on the same held-out episodes. This is not a perfectly matched decoding comparison: MLP uses top-k with the true occupied-cell count, while PoE selects each object's MAP cell. PoE also collapses the v2 stochastic patrol distribution to its MAP prediction; sampled-rollout variance is not measured. Predicted catches/exits do not stop the rollout; scoring windows are limited by the actual episode's remaining transitions.
- `poe/multistep_error.py` reproduces the measurement. This is an autoregressive error evaluation, not the `PoEWorldSimulator`/planner work in Step 4.

**Remaining limits:** sample-efficiency MLP values retain the true-k metric caveat above and are one run, not repeated-seed estimates. Multi-step results are also one fitted expert pool on recorded random-policy action sequences; they do not measure planner-state performance or stochastic PoE rollout variance.

### Step 4: planner (done, 2 Dec)

- Added `poe/simulator.py` with `PoEWorldSimulator.expand(env)`, consumed directly by `DepthOnePlanner`; `learning/planner.py` was not changed. For each action the player takes its PoE MAP cell and each guard is independently sampled from its fitted PoE categorical distribution. Eight joint guard samples are scored per action. Outcomes use the position rule (caught before exit); non-terminal reward comes from `reward_done_v2_game2`. The simulator never calls `env.clone()` for PoE guard positions.
- `poe/tune_planner.py` tuned on validation seeds 12,000-12,029, 30 episodes per level, using the partner's grid. Selected alpha=0.05, beta=0.5, alpha_c=0.1 (90.0% success; mean return 14.61). Full grid: `poe/results/step4_tuning.json`.
- `poe/evaluate_planner.py` compared PoE to the planner-augmented MLP, true dynamics, A*, and greedy Q-learning on the same untouched 100-episode-per-level seed ranges. Overall success:

  | Seeds | PoE | MLP planner-aug | True dynamics | A* | Q-learning |
  |---|---:|---:|---:|---:|---:|
  | 10,000-10,099 | 85.7% | 86.0% | 93.0% | 67.3% | 97.0% |
  | 13,000-13,099 | 83.3% | 86.7% | 92.7% | 65.7% | 94.3% |

  Full per-level, return, and paired-comparison results are in `poe/results/step4_eval_10000.json` and `poe/results/step4_eval_13000.json`. The 13,000 MLP result reproduces the partner's 86.7%. Paired success sign tests for PoE vs. MLP are not significant (p=1.000 on 10,000; p=0.253 on 13,000); PoE is significantly below true dynamics (p=0.0032 and p=0.00039) and Q-learning (p<0.00001 on both ranges).
- Tests verify the five-action interface, K=8 samples, local-support guard positions, planner score averaging, and zero environment clones. The result is one fitted expert pool and one PoE sampling seed; it does not estimate variability across expert fits or sampling seeds.

### Step 5: larger-map generalization (done, 2 Dec)

- `poe/evaluate_generalization.py` registers Big15, Big20 and Big20x2 before importing `learning.planner`.
- Zero-shot protocol: PoE expert weights, support, `nu`, and planner parameters were loaded unchanged from the Step 3/4 reports. No fitting or tuning used large-map data. The 10x10 reward MLP was replaced with the explicitly non-PoE rule reward (step cost, wall bump, coin reward).
- One-step prediction used 60 uniform-random episodes per map, producing 32,766 transitions. Planner evaluation used 60 paired seeds per map (75,000-75,059), or 180 episodes per agent. Results are in `poe/results/step5_generalization.json`.
- Per-map PoE one-step top-1 / planner success:

  | Map | Player | Patrol | Chaser | PoE success | True-dynamics success | A* success |
  |---|---:|---:|---:|---:|---:|---:|
  | Big15 | 100.0% | 95.4% | 74.6% | 48.3% | 100.0% | 88.3% |
  | Big20 | 100.0% | 95.1% | 73.5% | 1.7% | 90.0% | 100.0% |
  | Big20x2 | 100.0% | 95.4% | 73.6% | 0.0% | 90.0% | 100.0% |

- Interpretation: local one-step prediction transfers reasonably on these maps, but this did not translate into reliable long-horizon planning. PoE's timeout rate was 33.3%, 81.7%, and 83.3% respectively. Do not claim successful planner generalization from the one-step scores.
- The MLP and Q-learning cannot run there (fixed 10x10 input; per-level table). Compare only with true dynamics and A*, and disclose the non-PoE reward.
- Limit: one expert pool, one PoE sampling seed, and one 60-seed planner batch per map; results do not estimate variability across model fits or seed ranges.
- Post-result diagnosis reused the same planner seeds, so these are **not independent test results** and must not replace the zero-shot row above. A 2x2 model/parameter ablation found success rates of PoE model + PoE parameters (`alpha=.05, beta=.5, alpha_c=.1`): 16.7%; true dynamics + those same parameters: 16.7%; PoE model + true-dynamics parameters (`.05, 0, .05`): 52.2%; true dynamics + its parameters: 93.3%. Thus the original low success is not attributable to the PoE model alone.
- A one-factor PoE check further implicated the coin-distance weight: with `beta=.5`, reducing `alpha_c` from `.1` to `.05` changed success from 16.7% to 88.9% (timeouts 66.1% to 6.7%). With `beta=0`, `alpha_c=.1` gave 30.0% success versus 52.2% at `.05`. This is consistent with the larger coefficient over-prioritizing proximity to coins; the `beta`/`alpha_c` interaction also matters. The `.05, .5, .05` result is diagnostic only, not a validated improvement.
- A guard-oracle ablation isolated that model-side gap. With `.05, 0, .05`, exact chaser positions raised PoE success from 52.2% to 91.1% and reduced catches from 47.2% to 3.9%; exact patrol positions alone changed success only to 53.3%. Exact chaser plus patrol gave 93.3%. This identifies the chaser prediction as the main model-side weakness in that parameter setting.
- Under the original failing settings (`.05, .5, .1`), exact chaser positions reduced catches from 17.2% to 2.2% but success only moved from 16.7% to 17.8%; timeouts rose from 66.1% to 80.0%. So the original Step 5 failure is primarily the planner-parameter/coin-distance issue, and fixing the chaser alone does not solve it. The chaser model is a separate weakness that becomes important once the planner parameters permit progress.
- These oracle diagnostics reuse the Step 5 seeds and use future ground-truth positions unavailable at runtime. They are causal probes only, not deployable results or independent tests. Reports: `poe/results/step5_ablation_diagnostic.json`, `poe/results/step5_parameter_component_diagnostic.json`, `poe/results/step5_guard_oracle_diagnostic.json`, and `poe/results/step5_original_chaser_oracle_diagnostic.json`.
- Added explicit `--alpha`, `--beta`, and `--alpha-c` overrides to `poe/evaluate_generalization.py`; the report labels overrides as map-adapted, while the default still reproduces the frozen Step 4 zero-shot parameters. This keeps the original result intact and makes parameter provenance explicit.
- Evaluated the diagnostic candidate (`alpha=.05, beta=.5, alpha_c=.05`) on fresh seeds 76,000-76,059 per map and fresh random-transition seeds 76,000-76,179. PoE success was 91.7% / 85.0% / 91.7% on Big15 / Big20 / Big20x2 (89.4% overall), versus true dynamics 92.2% overall and A* 95.6%. PoE catches were 5.0% and timeouts 5.6%. The unchanged batch02 chaser score remained about 73.5% one-step.
- This is a **map-adapted parameter result**, not strict zero-shot or unseen-layout generalization: the same three map layouts had already informed the post-result diagnosis, although this seed range is new. It is a useful recovery result, not a clean replacement for the original zero-shot measurement. Full report: `poe/results/step5_adapted_params_seed76000.json`.
- Paired batch02/batch03 follow-up: with identical adapted parameters (`.05, .5, .05`), one-step transition seeds 79,000-79,179, and 60 planner seeds per map starting at 79,000, batch03 raised chaser top-1 from 74.0% to 99.5% on Big15, 73.7% to 99.7% on Big20, and 73.6% to 99.9% on Big20x2. Player and patrol metrics were unchanged. However, PoE planner success was identical by map (98.3%, 83.3%, 85.0%; 88.9% overall), and all 180 paired PoE episode outcomes matched. True dynamics scored 91.1% overall and A* 95.0%.
- This measures a large chaser-prediction improvement without a success-rate improvement in this paired run; it does not prove chaser accuracy is generally irrelevant. The expert candidate was trained from 10x10 training data, but these are known map layouts and parameter-adapted planner settings, not strict zero-shot or unseen-layout results. Reports: `poe/results/step5_batch02_adapted_seed79000.json` and `poe/results/step5_batch03_adapted_seed79000.json`.
- Optional: the CNN world model (`learning/cnn_world_model.py`, no trained results exist yet) trained on 10x10 and tested on the large maps.
- The viewer window uses `GRID_SIZE = 10`; large maps need a small fix there before they can be watched (that file is the partner's: ask first).

### Step 6: slides, viewer, report (in progress)

- Presentation figures generated from saved experiment reports: `poe/results/step4_architecture.png`, `poe/results/poe_evaluation_map.png`, `poe/results/step3_multistep_accuracy.png`, `poe/results/step4_success_comparison.png`, and `poe/results/step4_tuning_heatmap.png` (SVG versions are alongside them). Recreate with `python -m poe.make_presentation_figures` from `maze_world/`.
- Explanations, interpretations, level-wise PoE/Q-learning results, and presentation caveats are collected in `poe/PRESENTATION_GUIDE.md`.
- Suggested presentation order: architecture, evaluation map, multi-step accuracy, planner success, then validation tuning. Keep the metric caveats printed on the figures when presenting.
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
- 2 Dec 2026: verified all 11 current framework checks; corrected the Step 1 file list from nine checks to eleven. Step 2 started: added `poe/make_prompt_batches.py`, generated nine local Stage 1 prompt batches (12 examples each) and a Stage 2 template from the training file only. No external model was used. Expert generation is reserved for a new, context-free chat that receives only transition prompts and the expert API.
- 2 Dec 2026: the prompt-only fresh chat completed the Stage 1 causal-hypothesis pass. Its conclusions and uncertainty are recorded in Step 2 above. The same chat has been asked to generate the expert module using only those prompts, hypotheses and the Stage 2 template; code has not yet been received or tested.
- 2 Dec 2026: ran the fresh-chat module on a 20,000-record training-only sample (seed 420). The player expert fit with nonzero weight; the patrol and chaser movement experts were pruned to zero despite having no runtime errors. Saved `poe/results/batch01_sample.json`. Asked the same prompt-only chat for a revised module based on the observed weak patrol/chaser fit; no new module received yet.
- 2 Dec 2026: the fresh chat returned a second candidate module with separate stay-candidate experts for patrol and chaser. Before saving or running it, asked the same chat to compare tick values across its move and idle prompt examples and return a final replacement only if the examples support phase-aware rules.
- 2 Dec 2026: verified movement phases over all 479,036 training transitions and saved the JSON/plot under `poe/results/`. The fresh chat returned a final WAIT-aware, phase-aware candidate, saved unchanged as `poe/experts/batch02.py`. Its 20,000-record training-only fit gave nonzero weights to all five experts (player top-1 1.000, patrol 0.9665, chaser 0.8269; zero runtime errors); report saved as `poe/results/batch02_sample.json`. All 11 framework checks pass. Step 2's sample-fit criterion is met; no held-out/generalization or planner claim is made.
- 2 Dec 2026: completed Step 3's one-step held-out comparisons, 100/1,000/10,000/full sample-efficiency runs, and a 10-step base/local PoE MAP rollout on `transitions_game2_eval.pkl`. Added `poe/multistep_error.py`; its one-step exact-set scores match the saved Step 3 comparison exactly. Results and the MLP comparison are in `poe/results/step3_multistep_metrics.json`. The PoE rollout reconstructs unpredicted observation fields from deterministic game rules; Step 4's planner simulator remains separate and not done.
- 2 Dec 2026: user identified the fresh-chat expert-generation model as GPT 6 Luna. This attribution is recorded as user-confirmed and not independently verified from the original chat metadata.
- 2 Dec 2026: implemented `poe/simulator.py` and its `DepthOnePlanner` integration; tuned on validation seeds 12,000-12,029; evaluated against the planner-augmented MLP, true dynamics, A*, and Q-learning on seeds 10,000-10,099 and 13,000-13,099. Results: `poe/results/step4_tuning.json`, `poe/results/step4_eval_10000.json`, and `poe/results/step4_eval_13000.json`. Step 4 is complete; reported limits include one expert pool and one PoE sampling seed.
- 2 Dec 2026: generated five teacher-facing architecture/evaluation/results figures from the saved Step 3-4 JSON reports using `poe/make_presentation_figures.py`; presentation figures are done, while slides, viewer, and report remain.
- 2 Dec 2026: created `poe/PRESENTATION_GUIDE.md` with Roman Urdu explanations of PoE, figure interpretations, measured prediction/planner results, level-wise PoE/Q-learning success, and limitations. Slides, viewer, and final report remain.
- 2 Dec 2026: clarified the Step 2 provenance record: the original fresh-chat prompt/payload is unavailable, so whether the full-data movement-phase rates were supplied before final `batch02.py` cannot be verified from this repository.
- 2 Dec 2026: completed Step 5 with 60 episodes per large map. The frozen PoE model achieved 100% player, 95.1-95.4% patrol, and 73.5-74.6% chaser one-step top-1 accuracy, but planner success was 48.3% on Big15, 1.7% on Big20, and 0% on Big20x2. True-dynamics planner and A* results plus full metrics are saved in `poe/results/step5_generalization.json`; see the Step 5 caveats above.
