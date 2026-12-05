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
- Never fit on an eval file or on the test seeds 10,000, 13,000, 14,000, 81,000+ and 82,000+. Planner parameters are tuned on validation seeds 12,000 (Step 4) and 12,100-12,199 (Phase 1) only; see the Phase 1 protocol.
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

### Phase 1 protocol (pre-registered 3 Dec 2026, before any Phase 1 run)

Written before running anything in Phase 1. Phase 1 steps: 1 decision-relevant chaser accuracy, 2 `batch04` tracking-chaser expert (written by a fresh LLM chat run by the user), 3 Fresh10A/B strict zero-shot, 4 local vs walkable support on the larger maps, 5 beta sweep, 6 (optional) `batch03` multi-step rollout, 7 (optional, diagnostic) swapped planner parameters.

**Seed ranges. The ranges below, except 13,000-13,099, do not appear as seeds in any earlier saved result (full scan on 3 Dec, see "Seed overlap check" below); 13,000-13,099 does and is labelled accordingly.**

| Use | Seeds |
|---|---|
| Validation planner runs (10x10) | 12,100-12,199, 100 episodes per level |
| Validation one-step transitions (10x10) | base seed 12,200, 60 random episodes per level |
| 10x10 final test (primary, new) | 14,000-14,099, run once per pre-registered condition |
| 10x10 one-step transitions for that test | base seed 14,500, 60 episodes per level |
| 10x10 13,000-13,099 | **previously seen**: used by the Step 4 final evaluation and by earlier MLP planner runs. It may still be reported as a comparison row with this label, not as the clean test. |
| Fresh10A/B planner test | 81,000-81,099 per level |
| Fresh10A/B one-step transitions | base seed 81,500, 60 episodes per level |
| Larger-map planner test (Big15, Big20, Big20x2) | 82,000-82,059 per map |
| Larger-map one-step transitions | base seed 82,500, 60 episodes per map |

**Rules:**
- Planner selection rule: highest success, then smaller `alpha_c`, then smaller `beta`. Mean return is no longer a tie-break (the Step 4 rule used it).
- Each test range is run once per pre-registered condition. A bad result is reported, not re-run. Anything run on a test range that is not pre-registered here is labelled "diagnostic".
- The primary 10x10 test range is the new 14,000-14,099 (one-step base seed 14,500). Seeds 10,000-10,099 were used earlier to diagnose the MLP planner and 13,000-13,099 was already used in Step 4 and in earlier MLP planner runs, so both are "previously seen" and are not primary. Wherever a Phase 1 step says "13,000-13,099", read "14,000-14,099" as the primary test; 13,000-13,099 may be re-run only as a labelled comparison row.
- Nothing is fitted or selected on `transitions_game2_eval.pkl`, `transitions_game2_planner_eval.pkl`, or any test seed range above. Evaluation-only reads are allowed where a step says so.
- No expert function is written or edited by the assistant that runs these steps. Expert functions come only from the fresh, context-isolated LLM chat that the user runs (Step 2).
- Every Phase 1 result JSON records: data files and record counts, seed ranges, expert file, fit report, planner parameters, and the protocol (validation / test / diagnostic).
- Existing result JSONs, figures and expert files are never overwritten; Phase 1 output names start with `phase1_` or `batch04_`.

**Seed overlap check (3 Dec 2026, full scan, reasoned from saved files):** all 118 JSON files under `maze_world/` were scanned for every seed-like field (keys containing "seed", `eval_starts`, nested seed ranges, per-episode seeds), plus the dataset sidecar `.meta.json` files and the scripts' seed arguments.
- 12,100-12,199, 12,200-12,379, 14,000-14,099, 14,500-14,679, 81,000-81,619 and 82,000-82,679 appear as a seed in no saved result or sidecar. The only matches were the training files' `train_seed_range` of 0-64,308, which is the minimum and maximum over the training parts; the actual parts are 0-1,499, 40,001-44,991 and 60,000-64,308, so there is no real overlap.
- Seed ranges already used by earlier work, for reference: 0-1,499, 40,001-44,991, 60,000-64,308 (training); 20,000-20,199 (planner-visited training); 10,000-10,199 and 11,000-11,099 (eval and planner-eval files); 5,000-5,029 (earlier validation); 12,000-12,029 (validation for the Step 4 PoE tuning and the planner-augmented MLP parameters); 13,000-13,099 (Step 4 final evaluation and the partner's "fresh" MLP planner runs `planner_game2_tuning_fresh_*`); 70,000-74,999 (framework tests and the size-effect check); 75,000-79,999 (Step 5).
- The one overlap found is 13,000-13,099, handled above. `poe/tune_planner.py` still defaults to `VAL_START = 12000` and `poe/evaluate_planner.py` to `--eval-starts 10000 13000`, so Phase 1 runs must pass the new seeds explicitly. `poe/test_simulator.py` uses env seed 12,000 for a unit test only; it produces no result.
- Limits: this checks saved result files, sidecars and script arguments. It cannot detect a seed range that was used only in a run whose output was not saved.

Status: protocol written and amended. Phase 1 Step 1 done (below); Steps 2 to 7 not started.

#### Phase 1 Step 1: decision-relevant chaser accuracy (done, 3 Dec; measured)

- Script `poe/decision_metrics.py`; output `poe/results/phase1_decision_metrics.json`. Protocol: evaluation only on the two frozen held-out files `transitions_game2_eval.pkl` (52,517 records; 28,683 with a chaser) and `transitions_game2_planner_eval.pkl` (6,636 records, all with a chaser). Both were already used in Step 3, so they are previously seen evaluation data. Hard-coded file names; no fitting or selection. The script refuses a PoE fit report whose training file is not the full `transitions_game2_train.pkl` (479,036 records).
- Models: PoE `batch02` (`step3_base_local_eval.json`), PoE `batch03` (`batch03_train_fit.json`), the base MLP and the planner-augmented MLP, and a "chaser stays" reference. Metric: exact top-1 of the next chaser cell (PoE ties: lowest walkable-cell index; MLP: argmax of the chaser grid, equal to its top-k metric with k = 1). Subsets are defined on the BEFORE state; subset d conditions on the outcome (the chaser moved), so it is a diagnostic slice.
- Consistency checks against earlier results: subset a reproduces the Step 3 numbers (PoE batch02 0.7320 and 0.8183, base MLP 0.9957 and 0.9681, "stays" 0.9309 on the standard eval file).

| Subset (n: eval file / planner-eval file) | Stays | PoE b02 | PoE b03 | MLP base | MLP planner-aug |
|---|---:|---:|---:|---:|---:|
| **eval file** a all (28,683) | 0.931 | 0.732 | 0.991 | 0.996 | 0.996 |
| b within distance 3 (3,393) | 0.708 | 0.953 | 0.953 | 0.976 | 0.982 |
| c tracking, move tick (1,926) | 0.032 | 0.873 | 0.873 | 0.943 | 0.950 |
| d c, near, moved (991) | 0.000 | 0.888 | 0.888 | 0.942 | 0.959 |
| e not tracking, move tick (7,528) | 0.984 | 0.011 | 0.999 | 0.998 | 0.998 |
| **planner-eval file** a all (6,636) | 0.745 | 0.818 | 0.891 | 0.968 | 0.995 |
| b within distance 3 (4,051) | 0.677 | 0.834 | 0.834 | 0.954 | 0.998 |
| c tracking, move tick (1,677) | 0.010 | 0.571 | 0.571 | 0.876 | 0.982 |
| d c, near, moved (1,309) | 0.000 | 0.491 | 0.491 | 0.863 | 0.997 |
| e not tracking, move tick (513) | 0.942 | 0.051 | 0.992 | 0.992 | 0.996 |

- What the numbers show (measured): `batch03` fixes the not-tracking move-tick case (subset e) and nothing else. In subsets b, c and d it equals `batch02`; the reason is that its two new experts only act when `memory_left == 0`, and no transition within distance 3 is untracked on a move tick (b and e do not intersect: 0 records in both files). The large overall gain of `batch03` on the standard file comes from subset e (7,528 of 28,683 records). On planner-visited states the gap to the MLP stays large exactly where the planner needs the chaser: tracking on a move tick, PoE 0.571 vs MLP 0.876 (base) and 0.982 (planner-augmented).
- Earlier statements that `batch03` reached 99.5-99.9% chaser accuracy refer to uniform-random play on the large maps and the standard random-play eval file, where the not-tracking case dominates. They do not describe planner-visited states.
- Hypothesis, not tested here: when the chaser is tracking, its target on a move tick may be the player's cell after the action if the player is within detection range, not `last_seen` from the before state. This is what Phase 1 Step 2 is meant to let a fresh LLM chat discover from examples.
- Limits: one expert pool pair, previously seen evaluation files, one MLP per variant; the MLP numbers use the true-k top-k metric (k = 1 here, so no oracle advantage); no confidence intervals in this table (Wilson 95% intervals are in the JSON).

#### Phase 1 Step 2: scope of batch04 and provenance of batch03 (recorded 3 Dec, before the fresh chat is run)

- **Scope:** `batch04` covers only the tracking-chaser case (`memory_left > 0`). The Stage 2 prompt for it asks for `chaser_*` functions only (one added line, "Write only chaser_* functions."). Prompt files: `poe/prompts/batch04_stage1.txt`, `poe/prompts/batch04_stage2_template.txt`, `poe/prompts/batch04_manifest.json`; generator `poe/make_batch04_prompt.py` (recreates all three byte for byte; checked).
- **Final model if it is used:** "batch03 plus the batch04 tracking expert". `batch04.py` is `batch03.py` unchanged plus the returned chaser functions, so batch03's not-tracking experts are kept. The player and patrol experts are unchanged.
- **Provenance of batch03 (measured from the files):** the `batch03` Stage 2 prompt (`make_batch03_prompt.py`) contained written hypotheses: while the chaser has active memory it moves toward `last_seen`, and without memory it reacts to a newly detected player or stays. Step 1 shows the not-tracking part works (not-tracking move-tick top-1 0.992 and 0.999) and the tracking part does not (tracking move-tick top-1 0.571 on planner-visited states and 0.873 on the standard eval file, against 0.876-0.982 and 0.943-0.950 for the MLPs). So the not-tracking rule given to `batch03` is supported, and the tracking rule it was given is not supported by Step 1. Why the tracking rule falls short is not tested here. `batch03` was therefore not a hint-free discovery by the fresh chat; `batch04` uses hint-free prompts so that what it finds is independent evidence.

#### Phase 1 Step 2b-2d: batch04 fitted and evaluated (3 Dec; measured)

- **Provenance (user-recorded, `poe/prompts/batch04_provance.txt`, file name as saved):** written by Claude Opus 5.5 in a new chat, about 02:00-02:08 (Asia/Karachi) on 3 Dec; memory paused and "Search and reference chats" off; known leak: the account's artifact list (titles only) was visible, including two maze-project artifacts. Stage 1 and Stage 2 prompts pasted unedited; three chaser functions saved verbatim as `poe/experts/batch04.py`; no edits after generation. The saved `poe/prompts/batch04_stage2_template.txt` now holds the filled-in Stage 2 prompt (the chat's Stage 1 reply and the 45 examples), so it is the record of what the chat saw; the generator still recreates the blank template.
- **Experts (read before running; no imports or side effects):** `chaser_freeze_when_player_steps_onto_enemy`, `chaser_step_toward_visible_player`, `chaser_step_when_player_out_of_sight`. `batch04.py` is the chat's three functions only; it has no idle-tick expert, so on its own it is not a complete chaser model. The combined model named above ("batch03 plus the batch04 tracking expert") was not built or fitted yet.
- **Fit (2c):** `poe/results/batch04_train_fit.json`, full `transitions_game2_train.pkl` (479,036 records; 313,836 chaser transitions), local support, `nu` 0.01, `l1` 1.0, prune 0.01, no evaluation file. Weights: freeze 2.431 (coverage 0.016, precision 1.000), step-toward-visible 0.064 (coverage 0.359, precision 0.322), out-of-sight 0.100 (coverage 0.106, precision 0.394); none pruned, no errors. The low precision and weights follow from the missing idle-tick expert (the step experts also fire on idle ticks); train top-1 over all ticks is 0.276.
- **Evaluation (2d):** `poe/decision_metrics_batch04.py` (imports `poe/decision_metrics.py` unchanged, same frozen eval files, same subsets) -> `poe/results/phase1_decision_metrics_batch04.json`. Existing result files untouched. Chaser top-1 on the tracking subsets:

| Subset (n: eval / planner-eval) | PoE b03 | PoE b04 alone | MLP base | MLP planner-aug |
|---|---:|---:|---:|---:|
| c tracking, move tick (1,926 / 1,677), eval file | 0.873 | 0.964 | 0.943 | 0.950 |
| c, planner-eval file | 0.571 | 0.993 | 0.876 | 0.982 |
| d c, near, moved (991 / 1,309), eval file | 0.888 | 0.998 | 0.942 | 0.959 |
| d, planner-eval file | 0.491 | 0.999 | 0.863 | 0.997 |

- Reading (measured; interpretation reasoned): the chat's hypothesis H8 (the chaser heads for the player's cell after the player's move) is the rule that lifts the tracking subsets. It was derived from the hint-free prompt, subject to the leak recorded above. On subsets a, b and e `batch04` alone scores 0.07-0.32 as expected without an idle-tick expert; those numbers say nothing about the combined model. Not yet tested: the combined model's fit and one-step scores, the planner with it (Steps 2e-2f), and any large-map result.

#### Phase 1 Step 2: combined chaser model "batch03 plus batch04" (3 Dec; measured)

- **File:** `poe/experts/batch03_plus_batch04.py` = the bytes of `batch03.py`, one newline, then the bytes of `batch04.py`; no function edited; 10 functions, no name collisions (7 from batch03, 3 from batch04). The player and patrol experts are batch03's, unchanged.
- **Fit:** `poe/results/batch03_plus_batch04_train_fit.json`; full `transitions_game2_train.pkl` (479,036 records), local support, `nu` 0.01, `l1` 1.0, prune 0.01, no evaluation file. Player and patrol weights equal batch03's (3.383; 3.4286 and 0.6226). Chaser weights: stay 3.917, untracked-stay 2.993, freeze 2.345, detected-target 1.192, step-toward-visible 1.125, memory 0.414, out-of-sight 0.773; none pruned, no errors. Chaser train top-1 0.9976 (batch03: 0.9669).
- **Evaluation:** `poe/decision_metrics_combined.py` (imports `poe/decision_metrics.py` unchanged; same frozen eval files, previously seen) -> `poe/results/phase1_decision_metrics_combined.json`. Chaser top-1:

| Subset | n (eval / planner-eval) | batch03 | b03+b04 | MLP base | MLP aug |
|---|---|---:|---:|---:|---:|
| a all ticks, eval file | 28,683 | 0.991 | 0.999 | 0.996 | 0.996 |
| a all ticks, planner-eval | 6,636 | 0.891 | 0.999 | 0.968 | 0.995 |
| b within distance 3, eval | 3,393 | 0.953 | 0.992 | 0.976 | 0.982 |
| b within distance 3, planner-eval | 4,051 | 0.834 | 1.000 | 0.954 | 0.998 |
| c tracking, move tick, eval | 1,926 | 0.873 | 0.981 | 0.943 | 0.950 |
| c tracking, move tick, planner-eval | 1,677 | 0.571 | 0.994 | 0.876 | 0.982 |
| d tracking, near, moved, eval | 991 | 0.888 | 1.000 | 0.942 | 0.959 |
| d tracking, near, moved, planner-eval | 1,309 | 0.491 | 1.000 | 0.863 | 0.997 |
| e not tracking, move tick, eval | 7,528 | 0.999 | 1.000 | 0.998 | 0.998 |
| e not tracking, move tick, planner-eval | 513 | 0.992 | 1.000 | 0.992 | 0.996 |

- Reading: the chaser one-step top-1 of the combined model is at or above both MLPs on every subset in both files. The combined weights are fitted on training data only, and train top-1 (0.9976) is close to held-out top-1, so there is no sign of overfitting to the training set. Not yet tested: multi-step rollout, the planner with this model (Steps 2e-2f), larger maps, other seeds, and whether the chaser rule holds on layouts it was not fitted on. The expert code was written by the chat from 45 training examples of seeds below 12,100, subject to the leak recorded above.
- **Prompt files:** the filled Stage 2 prompt is saved as `poe/prompts/batch04_stage2_filled.txt` (byte-identical to the file the user saved, 42,967 bytes); `poe/prompts/batch04_stage2_template.txt` is the blank template again, regenerated by `poe/make_batch04_prompt.py` (Stage 1 file and manifest unchanged).

#### Phase 1 Step 3 (part 1): planner parameters for batch03 plus batch04, validation only (3 Dec; measured)

- **Script:** `poe/tune_planner_phase1.py` (reuses `poe/tune_planner.py` helpers; refuses any seed outside 12,100-12,199, checked by passing 14,000, which it rejected). **Output:** `poe/results/phase1_batch03_plus_batch04_tuning.json`.
- **Setup:** model = `poe/experts/batch03_plus_batch04.py` + `poe/results/batch03_plus_batch04_train_fit.json`; the three 10x10 training levels; validation seeds 12,100-12,199, 100 episodes per level (300 per configuration); alpha 0.05, beta in {0, 0.25, 0.5}, alpha_c in {0, 0.05, 0.1}; K = 8 guard samples, PoE sampling seed 0; reward head `reward_done_v2_game2`. Rule (pre-registered): highest success, then smaller alpha_c, then smaller beta. Run time 511 s. No test seed was used.
- **Result (overall success / caught / timeout):**

| beta | alpha_c | success | caught | timeout |
|---:|---:|---:|---:|---:|
| 0 | 0 | 0.820 | 0.180 | 0.000 |
| 0 | 0.05 | 0.747 | 0.253 | 0.000 |
| 0 | 0.10 | 0.587 | 0.413 | 0.000 |
| 0.25 | 0 | 0.813 | 0.103 | 0.083 |
| **0.25** | **0.05** | **0.937** | 0.057 | 0.007 |
| 0.25 | 0.10 | 0.863 | 0.093 | 0.043 |
| 0.50 | 0 | 0.820 | 0.097 | 0.083 |
| 0.50 | 0.05 | 0.937 | 0.053 | 0.010 |
| 0.50 | 0.10 | 0.863 | 0.087 | 0.050 |

- **Chosen: alpha 0.05, beta 0.25, alpha_c 0.05** (success 0.937; per-level 0.98 / 0.91 / 0.92). beta 0.5 with alpha_c 0.05 ties on success (0.937); the rule's beta tie-break picks 0.25. Mean return is not used. These parameters are now frozen for every Phase 1 test run of this model.
- **Reading:** alpha_c 0.05 is best at both beta 0.25 and 0.5, and alpha_c 0.10 is clearly worse on the 10x10 levels (0.863), in line with the Step 5 finding that the larger coin-distance weight hurts. With 300 episodes per configuration, differences of a few percentage points are within sampling noise; only the grid's large gaps (for example beta 0 against beta 0.25 at alpha_c 0.05) are clear. One expert fit and one sampling seed.
- **Not run yet:** any test seed (14,000-14,099, 81,000-81,099, 82,000+).

#### Phase 1 Step 3 (part 2): Fresh10A/B pre-registered expectation (written 3 Dec 2026, 02:44 on the machine clock, before any run on seeds 14,000-14,099 or 81,000-81,099)

- **Accepted:** the validation selection above (user accepted it on 3 Dec).
- **Frozen parameters for the combined PoE model** (`batch03_plus_batch04`): alpha 0.05, beta 0.25, alpha_c 0.05. No tuning and no refit on Fresh10A/B; the evaluation script refuses to start if the parameters read from the tuning file differ from these.
- **Expected result (a prediction, not a measurement):** overall PoE success on Fresh10A and Fresh10B (planner seeds 81,000-81,099 per level, 200 episodes) in the range **86-92%**, and **not above the true-dynamics planner**. Basis: validation success 93.7% on the three training levels (seeds 12,100-12,199), with some loss expected on layouts the weights and parameters were never fitted on. If the result falls outside this range, or above true dynamics, it is reported as measured; the range is not adjusted afterwards.
- **Other agents and their frozen parameters** (all read from files created before this test): PoE `batch02` from `poe/results/step4_tuning.json` (validation 12,000-12,029); planner-augmented MLP from `results/planner_params_game_world_model_planner_aug.json` (validation 12,000-12,029); true dynamics (K = 8) from `results/planner_params_game.json` (validation 5,000-5,029); A*. Q-learning is not applicable (one table per training level). Learned planners use the reward head `reward_done_v2_game2`.
- **Script:** `poe/evaluate_fresh10.py`. Test seeds 81,000-81,099 per level, same seeds for every agent, paired sign tests; one-step transitions from uniform-random play, base seed 81,500, 60 episodes per level, with exact-set and likelihood metrics and the Step 1 chaser subsets. Run once, and only with `--confirm-test-run`; any other seeds make it a scratch smoke test whose output must stay outside `poe/results/`.
- **Status:** script written and reviewed by the user. A scratch smoke test (planner seeds 71,000-71,002 per level, transition base seed 71,500, 3 episodes, output in the system temp folder, not in the project) ran with exit code 0 and no errors; all five agents (both PoE models, the MLP planner, true dynamics, A*) completed. Its numbers were deliberately not read or reported. The registered test run (81,000-81,099) has not been made.

#### Phase 1 Step 4: local vs walkable support on the larger maps (pre-registered 3 Dec 2026, 03:08 on the machine clock, before any run on seeds 82,000+)

- **Expected outcome (a prediction, reasoned, not measured):** with identical frozen planner parameters, the walkable-support model achieves lower planner success than the local-support model on each of Big15, Big20 and Big20x2, with the gap growing with map size, because under walkable support the weaker experts spread probability over all walkable cells (a single-expert vote of weight about 1 gives a listed cell roughly 40% of the mass over about 300 cells, against about 98% over at most 5 cells under local support).
- **Design:** model `poe/experts/batch03_plus_batch04.py`. Local model = the existing fit `poe/results/batch03_plus_batch04_train_fit.json`. Walkable model = one fit on the full `transitions_game2_train.pkl` (479,036 records), support walkable, `nu` 0.01, `l1` 1.0, prune 0.01, saved as `poe/results/phase1_batch03_plus_batch04_walkable_train_fit.json`. Planner parameters frozen at alpha 0.05, beta 0.25, alpha_c 0.05 for both; no tuning on any seed of 82,000 or above. Seeds: planner 82,000-82,059 per map, one-step transitions base seed 82,500 with 60 episodes per map. Reward: the non-PoE rule reward (the reward head cannot run on larger maps). Reference agents: true dynamics and A* (run inside `poe/evaluate_generalization.py`, which is used unchanged).
- **Label:** map-adapted parameters, new seeds. The parameter values come from the 10x10 validation selection, but alpha_c 0.05 is also the value that the post-result diagnosis on these same three layouts pointed to in Step 5, so these are not strict zero-shot rows.
- **Script:** `poe/run_phase1_larger_maps.py` (runs `poe/evaluate_generalization.py` once per support; needs `--confirm-test-run`).
- **Status:** the walkable fit is done (`poe/results/phase1_batch03_plus_batch04_walkable_train_fit.json`; full train file, 479,036 records, no evaluation file, nothing pruned, no errors; chaser train top-1 0.9976, same as the local fit) and the script is written; both are shown for review. Nothing has been run on seeds 82,000+.
- **Note added after reading the walkable fit (about 03:09 on the machine clock; the prediction above is left as registered):** the walkable fit compensates with larger weights than the local fit (for example step-toward-visible 1.499 against 1.125, memory 0.906 against 0.414, stay 4.302 against 3.917). The single-vote arithmetic in the sentence above used a weight of about 1; with the walkable fit's 1.499 a single vote gives a listed cell about 76% of the mass over about 300 cells (1.499 x ln 100 = 6.9, e^6.9 = about 1,000 against about 314 cells), not 40%. So the effect predicted above may be smaller than the sentence suggests; the registered prediction itself (walkable lower than local on each map, gap growing with map size) is unchanged and will be judged as written.
- **Dated note (3 Dec 2026, after the registered run finished once; the prediction above is not changed):** Result: prediction not supported as written (walkable was higher on Big15 and Big20, lower on Big20x2; overall 91.7% vs 92.2%); patrol NLL was about twice as high under walkable and rose with map size.
- **Result (measured, 3 Dec 2026; the registered run was made once; files `poe/results/phase1_larger_maps_local.json`, `poe/results/phase1_larger_maps_walkable.json`, `poe/results/phase1_larger_maps_support_summary.json`, log `poe/results/phase1_larger_maps_run_log.txt`).** 60 episodes per map, seeds 82,000-82,059, alpha 0.05, beta 0.25, alpha_c 0.05, non-PoE rule reward. Planner success:

| Map | PoE local | PoE walkable | True dynamics | A* |
|---|---:|---:|---:|---:|
| Big15 | 93.3% | 98.3% | 100.0% | 85.0% |
| Big20 | 91.7% | 93.3% | 91.7% | 100.0% |
| Big20x2 | 91.7% | 83.3% | 90.0% | 100.0% |
| Overall (180) | 92.2% | 91.7% | 93.9% | 95.0% |

  One-step (82,500 base): player and chaser top-1 1.000 under both supports on every map; patrol top-1 0.950 / 0.953 / 0.952 under both. Negative log-likelihood (lower is better), local vs walkable: patrol 0.151 / 0.144 / 0.147 vs 0.283 / 0.324 / 0.335; chaser 0.00025 / 0.00016 / 0.00014 vs 0.00049 / 0.00051 / 0.00027 (Big15 / Big20 / Big20x2).
- **Judgement against the registered prediction (measured, stated as written):** the prediction is NOT supported. Walkable was lower than local only on Big20x2 (83.3% vs 91.7%, 5 episodes); on Big15 (98.3% vs 93.3%) and Big20 (93.3% vs 91.7%) walkable was higher, and the gap did not grow with map size in a monotone way. Overall 91.7% vs 92.2% (1 episode of 180). With 60 episodes per map and few distinct start layouts, these differences are within what chance alone could produce; no significance test was run. What the one-step numbers do show: top-1 is the same under both supports, while the probability assigned to the true cell is worse under walkable (patrol NLL about 2x, chaser NLL about 2x). So the support affects calibration, not the planner's choices, in this run. Reasoned, not tested: the planner only needs the ranking of next cells, which both supports keep.
- Labels: map-adapted parameters, new seeds (not strict zero-shot). PoE was within 0 to 2 episodes of true dynamics on Big20 and Big20x2 (local) and below it on Big15 (local); A* is at or above PoE on Big20 and Big20x2.

#### Phase 1 10x10 final test: pre-registered expectation (written 3 Dec 2026, before the script was run; no seed of 14,000-14,099 or 14,500+ has been used in any run)

- **Expected result (a prediction, reasoned, not measured):** PoE `batch03_plus_batch04` (frozen alpha 0.05, beta 0.25, alpha_c 0.05) reaches an overall success of 88-96% on the three 10x10 training levels (point guess about 93%, from 93.7% on validation seeds 12,100-12,199 minus some selection optimism), not above true dynamics by more than sampling noise (about 3 points), and above PoE `batch02`. Chaser accuracy rose a lot in `batch04`, but the earlier paired run (`batch03`) showed that higher chaser accuracy did not by itself change planner outcomes, so the gap to `batch02` may be small; a gap of zero or a negative one would not contradict the central question. The MLP planner-aug, Q-learning and A* are compared as references; no ordering among them is predicted.
- **Design:** the three 10x10 training levels (Courtyard, Warrens, Gauntlet), planner seeds 14,000-14,099 per level, one-step transitions from uniform-random play with base seed 14,500 and 60 episodes per level. Agents: PoE `batch03_plus_batch04`, PoE `batch02`, MLP planner-aug, true dynamics, A*, Q-learning. All parameters frozen from the same files as in `poe/evaluate_fresh10.py`; no tuning, no refit. Script `poe/evaluate_final10.py`; run once with `--confirm-test-run`. The levels are training levels, so this is not zero-shot: the world models were fitted on these levels (other seeds), and the Q-learning tables were trained on them.
- **Status:** the registered run was made once by the user on 3 Dec 2026 (`python -m poe.evaluate_final10 --confirm-test-run`); outputs `poe/results/phase1_final10_test.json` and `poe/results/phase1_final10_run_log.txt`.
- **Result (measured, 3 Dec 2026; 100 episodes per level, seeds 14,000-14,099, 300 per agent; training levels, not zero-shot).** Planner success (caught / timeout in the JSON):

| Agent | Overall | Courtyard | Warrens | Gauntlet |
|---|---:|---:|---:|---:|
| PoE batch03_plus_batch04 | 94.0% | 99% | 96% | 87% |
| PoE batch02 | 84.3% | 89% | 92% | 72% |
| MLP planner-aug | 87.7% | 98% | 91% | 74% |
| True dynamics | 92.0% | 99% | 88% | 89% |
| A* | 65.7% | 100% | 33% | 64% |
| Q-learning | 97.7% | 100% | 99% | 94% |

  Paired (same level and seed) success of the combined PoE against: batch02 36 vs 7 episodes won only by one side (sign test p = 9e-6); MLP planner-aug 22 vs 3 (p = 0.0002); true dynamics 18 vs 12 (p = 0.36); A* 94 vs 9 (p < 1e-18); Q-learning 6 vs 17 (p = 0.035, Q-learning higher). Mean return: combined 14.10, batch02 13.51, MLP 12.82, true dynamics 12.77, A* 5.37, Q-learning 15.30. Combined PoE: caught 6.0%, timeout 0%.
  One-step on 18,852 fresh random-play records (base seed 14,500): top-1 player 1.000, patrol 0.968, chaser 0.9998 (batch02 chaser 0.767; MLP base 0.9985, planner-aug 0.9984). Chaser subsets (combined / batch02 / MLP base): tracking on a move tick 1.000 / 0.917 / 0.944 (n = 410); not tracking on a move tick 1.000 / 0.008 / 0.998 (n = 2,324).
- **Judgement against the registered prediction (measured, as written):** supported. Overall 94.0% is inside 88-96% and close to the 93% point guess; it is 2.0 points above true dynamics (18 vs 12 paired episodes, p = 0.36, i.e. within the registered 3-point noise allowance); it is above batch02 by 9.7 points. The gap to batch02 is larger than the registered "may be small"; that sentence allowed it. Not tested: which part of the combined model (batch03's not-tracking experts or batch04's tracking expert) causes the gain over batch02, because no run here separates them; the earlier paired run with batch03 alone showed identical outcomes to batch02, which is consistent with batch04 or the interaction, but is not a test of it. Q-learning (a table trained on these levels) is higher than PoE (6 vs 17, p = 0.035); that is expected on training levels and says nothing about generalization.

#### Phase 1 Step 5: beta sweep (range registered and expectation written 3 Dec 2026, before the script was run; no seed of 15,000-15,099 has been used in any run)

- **Range (new, registered here because none was registered for this sweep):** planner seeds 15,000-15,099 per level on the three 10x10 training levels (100 episodes per level, 300 per cell of the sweep). **Label: analysis sweep, not a validation range and not a test range.** Nothing is selected from it and no frozen parameter changes: the frozen Phase 1 parameters stay as registered, and a beta chosen from this sweep would not be used anywhere. (The Phase 1 plan text said "validation only"; this range is used instead of 12,100-12,199 so that the validation seeds that selected the frozen parameters are not reused, at the user's instruction.) Not run on any test seed.
- **Seed overlap check (3 Dec 2026, same method as the earlier full scan: all 131 JSON files under `maze_world/`, which include the dataset sidecars, plus a search of the `.py` files for 15,000-15,999 literals):** 15,000-15,099 is the seed in no saved result or sidecar and in no script. The only matches are the training-file bounding boxes `train_seed_range` 0-64,308 (actual parts 0-1,499, 40,001-44,991, 60,000-64,308, so no real overlap) and, for the older `uniform_chaser_mix_ce_all_e30.json`, a bounding box 0-20,599 whose actual parts I did not look up; that MLP file is not used by any Phase 1 model. Limit: a range used only in a run whose output was not saved cannot be detected.
- **Design:** models PoE `batch03_plus_batch04` (`poe/results/batch03_plus_batch04_train_fit.json`) and PoE `batch02` (`poe/results/step3_base_local_eval.json`); beta in {0, 0.25, 0.5}; alpha 0.05 and alpha_c 0.05 identical for both models, so only the chaser model (and, with it, the other experts of each file) differs; guard samples 8, sampling seed 0, reward head `reward_done_v2_game2`. Both models use their own fitted weights. Script `poe/beta_sweep.py`.
- **Expected outcome (a prediction, reasoned from validation rows, not measured):** with alpha_c 0.05, the combined model's validation success was 74.7% at beta 0 and 93.7% at beta 0.25 and 0.5 (100 episodes per level, seeds 12,100-12,199); `batch02`'s validation rows (30 episodes per level, seeds 12,000-12,029, so a weaker comparison) were 46.7% at beta 0, 88.9% at 0.25 and 90.0% at 0.5. So the prediction is: (1) for both models, beta 0 is clearly lower than beta 0.25 and 0.5; (2) the combined model at beta 0.25 and 0.5 lies in 88-96% and the two values are within 3 points of each other; (3) at beta 0.25 and 0.5 the combined model is at or above `batch02`. I make no prediction about whether the gap between the two models is larger or smaller at beta 0 than at beta 0.25; that is the open question the sweep addresses (the validation rows point to a larger gap at beta 0, but they are confounded by different seeds and sample sizes).

- **Result (3 Dec 2026, run once by the user; added by the reviewer at the user's request, numbers copied by script from `poe/results/phase1_beta_sweep.json`):** analysis sweep, seeds 15,000-15,099 per level, 300 episodes per cell, alpha 0.05 and alpha_c 0.05 for both models.

| Model | beta | Success | Courtyard | Warrens | Gauntlet | Mean return |
|---|---:|---:|---:|---:|---:|---:|
| PoE combined (batch03 + batch04) | 0.0 | 72.3% | 92% | 58% | 67% | 8.65 |
| PoE combined (batch03 + batch04) | 0.25 | 91.3% | 97% | 88% | 89% | 13.61 |
| PoE combined (batch03 + batch04) | 0.5 | 91.7% | 97% | 89% | 89% | 13.68 |
| PoE `batch02` | 0.0 | 45.7% | 92% | 8% | 37% | 3.20 |
| PoE `batch02` | 0.25 | 90.0% | 97% | 87% | 86% | 13.31 |
| PoE `batch02` | 0.5 | 90.3% | 97% | 88% | 86% | 13.38 |

  - Paired, combined against `batch02`, success: beta 0.0: combined-only wins 81, `batch02`-only wins 1, success sign test p=3.43e-23; return higher in 85 vs 21 episodes (p=2.58e-10); beta 0.25: combined-only wins 4, `batch02`-only wins 0, success sign test p=0.125; return higher in 7 vs 4 episodes (p=0.549); beta 0.5: combined-only wins 4, `batch02`-only wins 0, success sign test p=0.125; return higher in 17 vs 4 episodes (p=0.0072).
  - Paired, beta against beta 0 (success only-wins): combined, beta 0.25 vs 0: 68 vs 11 (p=3.5e-11); beta 0.5 vs 0: 68 vs 10 (p=9.7e-12); `batch02`, beta 0.25 vs 0: 138 vs 5 (p=8.6e-35); beta 0.5 vs 0: 139 vs 5 (p=4.5e-35).
  - **Predictions:** (1) beta 0 clearly lower than 0.25 and 0.5 for both models: held. (2) combined at beta 0.25 and 0.5 within 88-96% and within 3 points of each other: held (91.3% and 91.7%). (3) combined at or above `batch02` at beta 0.25 and 0.5: held in direction (+1.3 and +1.3 points) but not significant on success. The gap at beta 0 is +26.7 points; that was the open question, and the gap is much larger at beta 0 than at beta 0.25 or 0.5.
  - **Reading:** a guard-proximity penalty (beta) hides most of the chaser-model difference on these levels. At matched parameters the success gap between the two models is about 1.3 points and not significant at beta 0.25 and 0.5. So part of the 94.0% vs 84.3% gap in the 10x10 final test (where `batch02` ran with alpha_c 0.1, beta 0.5) probably comes from parameters, not from the model; this is an inference across different seed ranges. Courtyard is identical for both models in every cell (not checked here why). Each level has few distinct start configurations, so the p-values are optimistic.
  - **Interruption:** the first attempt of this run was interrupted by a laptop power loss before the result JSON was written (the script writes it only at the end). Five of six cells had finished and were printed to the log; the log was then deleted. The run was repeated once with identical seeds, parameters and command; the five printed cells matched exactly (deterministic). No result was selected from the first attempt.

#### Phase 1 Step 6: multi-step rollout for the combined model (written 3 Dec 2026, before any run of `poe/phase1_multistep.py`)

- **Why:** the project brief lists multi-step prediction error as a required metric; the saved rollout `poe/results/step3_multistep_metrics.json` is for the old `batch02` experts only, and the headline model is `batch03_plus_batch04` (decision recorded in the update log; `batch03` alone is not used).
- **Design:** `poe/phase1_multistep.py` imports the rollout code of `poe/multistep_error.py` unchanged (`load_model`, `evaluate`, `compare_mlp`), so the rollout is identical to the batch02 one. Evaluation only on `transitions_game2_eval.pkl` (52,517 records, read in full), experts `poe/experts/batch03_plus_batch04.py`, fit `poe/results/batch03_plus_batch04_train_fit.json` (local support, nu 0.01 from the report), MLP reference `results/multistep_game2_tempo.json`, k up to 10. Output `poe/results/phase1_multistep_combined.json` (refuses to overwrite). Protocol: evaluation only, no planner seeds. Nothing is fitted or selected.
- **k = 1 check (replaces `check_one_step`, which only knows the batch02 fit):** no saved one-step exact-set top-1 exists for the combined fit on this eval file (`poe/results/step3_comparable_metrics.json` holds only the four older batch02 fits). The script therefore computes it with the existing one-step code (`poe/evaluate_step3.py`) and requires the k = 1 rollout to equal it exactly (counts, per kind and per level); the JSON records which check was used.
- **Batch04 examples vs the eval file (measured, 3 Dec 2026, `poe/check_batch04_examples_vs_eval.py`, output `poe/results/batch04_examples_vs_eval_check.json`):** the manifest stores the selection recipe, not example ids, so the 45 prompt examples were re-derived with the generator's own code and sampling seed 20,261,203 and verified line by line against the 45 example lines of `poe/prompts/batch04_stage1.txt`. The examples have seeds 503-1,497 (43 distinct seeds, all from the training file); the eval file has seeds 10,000-10,199. No seed is shared and none of the 45 examples equals an eval record (level, seed, observation, action, next observation). So none of the 45 appears in the eval file. Limit: this checks the examples shown to the chat; it says nothing about what the chat saw beyond the prompt.
- **Expected outcome (a prediction with numbers, reasoned, not measured; the reviewer's guess was chaser k = 1 about 0.99 and chaser k = 10 between 0.5 and 0.9, and I replace the k = 10 part with my own):** old `batch02` values for reference: chaser 0.732 at k = 1, 0.459 at k = 2, 0.181 at k = 3, 0.111 at k = 10; patrol 0.964 falling to 0.717; player 1.000 at every k. MLP: chaser 0.996 falling to 0.889; patrol 0.967 falling to 0.718; player 1.000 to 0.994.
  1. Player: 1.000 at every k (the player experts are unchanged and the player rollout does not depend on the chaser).
  2. Patrol: within 0.02 of the old batch02 values at every k, falling from about 0.96 at k = 1 to about 0.72 at k = 10 (patrol experts are batch03's; the patrol MAP rollout does not depend on the chaser).
  3. Chaser: k = 1 between 0.995 and 1.000 (one-step all-tick top-1 on this file was 0.9987); then a slow decline, k = 10 between 0.90 and 0.99, point guess about 0.96, because the one-step error is about 0.1% and only compounds through tracking moves. This is above the old 0.111 and, at k = 10, above the MLP's 0.889. The reviewer's lower range (0.5-0.9) would hold if errors in the predicted chaser cell make later steps much worse than the one-step error suggests; I think that is less likely but I have not measured it.
  4. The k = 1 rollout equals the one-step exact-set result exactly.
- **Smoke test (measured, 3 Dec 2026):** `--limit 200`, scratch output outside `poe/results/`; ran without errors (exit 0), the k = 1 equality check passed on those 200 start points, rollout 0.9 ms per start point (0.2 s for 200; the first 200 records are all of level 0, which has no chaser, so this is probably an underestimate). Estimated full run: rollout about 1 minute at this speed, more likely 2-5 minutes in total with the one-step check on all 52,517 records (estimate, not measured). The accuracy numbers of the smoke run were not read.
- **Status:** the script was written and smoke-tested first; the full run was then made once by the user (`python -m poe.phase1_multistep`); outputs `poe/results/phase1_multistep_combined.json` and `poe/results/phase1_multistep_run_log.txt`. The result is below.

- **Result (measured, 3 Dec 2026; generated by `poe/make_phase1_summary.py` from `poe/results/phase1_multistep_combined.json`; evaluation only on `transitions_game2_eval.pkl`, 52,517 records, k up to 10, MAP-cell rollout, no planner seeds).** Exact-set accuracy of the rollout at each horizon k (start points per k: 52,517 at k=1, 47,123 at k=10):

| model | k=1 | k=2 | k=3 | k=4 | k=5 | k=6 | k=7 | k=8 | k=9 | k=10 |
|---|---|---|---|---|---|---|---|---|---|---|
| player (combined) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| player (old batch02) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| player (MLP base) | 0.9998 | 0.9992 | 0.9987 | 0.9980 | 0.9972 | 0.9965 | 0.9957 | 0.9951 | 0.9945 | 0.9939 |
| patrol (combined) | 0.9644 | 0.9296 | 0.8943 | 0.8586 | 0.8225 | 0.8019 | 0.7811 | 0.7601 | 0.7388 | 0.7170 |
| patrol (old batch02) | 0.9644 | 0.9296 | 0.8943 | 0.8586 | 0.8225 | 0.8019 | 0.7811 | 0.7601 | 0.7388 | 0.7170 |
| patrol (MLP base) | 0.9667 | 0.9344 | 0.9018 | 0.8688 | 0.8355 | 0.8127 | 0.7896 | 0.7663 | 0.7425 | 0.7184 |
| chaser (combined) | 0.9987 | 0.9985 | 0.9983 | 0.9980 | 0.9977 | 0.9974 | 0.9971 | 0.9969 | 0.9966 | 0.9963 |
| chaser (old batch02) | 0.7320 | 0.4595 | 0.1809 | 0.1705 | 0.1598 | 0.1492 | 0.1393 | 0.1293 | 0.1191 | 0.1106 |
| chaser (MLP base) | 0.9957 | 0.9855 | 0.9697 | 0.9540 | 0.9409 | 0.9291 | 0.9183 | 0.9078 | 0.8983 | 0.8892 |

  Old batch02 values come from `poe/results/step3_multistep_metrics.json`; the MLP reference is `results/multistep_game2_tempo.json` (true-count top-k, which PoE does not have).
- **k = 1 check:** exact (n and correct equal); check used: computed k = 1 with the existing one-step code (poe/evaluate_step3.py: build_sample_metadata, score_votes, sample_predictions, exact_set_report) on the same records and the same fit; the k = 1 rollout counts equal it exactly for every kind and scope.
- **Judgement against the dated predictions above (generated):**
  1. Player 1.000 at every k: held (min 1.0000).
  2. Patrol within 0.02 of the old batch02 values at every k: held (largest difference 0.0000); patrol k=1 0.9644, k=10 0.7170.
  3. Chaser k=1 in 0.995-1.000: held (measured 0.9987).
  4. Chaser k=10 in 0.90-0.99 (point guess about 0.96): NOT held: measured 0.9963, above the range. The reviewer's range (0.5-0.9) did not hold either. The decline is slower than predicted: 0.9987 at k=1 to 0.9963 at k=10.
  5. Chaser above the MLP at k=10 and above the old batch02 0.111: held (MLP 0.8892, old batch02 0.1106); chaser above the MLP at every k: yes.
- Caveats (from the result file): MAP cells only: no sampling, so patrol randomness is not measured. the MLP reference uses the true object count (top-k with true k), which PoE does not have. one expert fit, evaluation on one frozen held-out file.
- Not tested: whether the slow chaser decline holds under sampled (stochastic) rollouts; the rollout uses MAP cells only.

### Phase 1 results summary (generated 3 Dec 2026 by `poe/make_phase1_summary.py` from the saved result JSONs; nothing typed by hand; no interpretation beyond the dated predictions above)

#### Step 1: decision-relevant chaser accuracy (one-step top-1, evaluation only)

Sources: `poe/results/phase1_decision_metrics.json` (stay, batch02, batch03, MLPs) and `poe/results/phase1_decision_metrics_combined.json` (combined). Subset definitions are in those files.

`transitions_game2_eval.pkl`:

| subset | n | stay | PoE batch02 | PoE batch03 | PoE combined | MLP base | MLP planner-aug |
|---|---|---|---|---|---|---|---|
| a_all_chaser_transitions | 28683 | 0.931 | 0.732 | 0.991 | 0.999 | 0.996 | 0.996 |
| b_within_distance_3 | 3393 | 0.708 | 0.953 | 0.953 | 0.992 | 0.976 | 0.982 |
| c_tracking_on_move_tick | 1926 | 0.032 | 0.873 | 0.873 | 0.981 | 0.943 | 0.950 |
| d_tracking_move_tick_near_and_moved | 991 | 0.000 | 0.888 | 0.888 | 1.000 | 0.941 | 0.959 |
| e_not_tracking_on_move_tick | 7528 | 0.984 | 0.011 | 0.999 | 1.000 | 0.998 | 0.998 |

`transitions_game2_planner_eval.pkl`:

| subset | n | stay | PoE batch02 | PoE batch03 | PoE combined | MLP base | MLP planner-aug |
|---|---|---|---|---|---|---|---|
| a_all_chaser_transitions | 6636 | 0.745 | 0.818 | 0.891 | 0.998 | 0.968 | 0.995 |
| b_within_distance_3 | 4051 | 0.677 | 0.834 | 0.834 | 1.000 | 0.954 | 0.998 |
| c_tracking_on_move_tick | 1677 | 0.010 | 0.571 | 0.571 | 0.994 | 0.876 | 0.982 |
| d_tracking_move_tick_near_and_moved | 1309 | 0.000 | 0.491 | 0.491 | 1.000 | 0.862 | 0.997 |
| e_not_tracking_on_move_tick | 513 | 0.942 | 0.051 | 0.992 | 1.000 | 0.992 | 0.996 |

#### Step 3: Fresh10A/B strict zero-shot (planner success)

Source: `poe/results/phase1_fresh10_zero_shot.json` (protocol: test, pre-registered (Phase 1 protocol in poe/PLAN.md), run once; strict zero-shot: no tuning, no refit). Seeds 81,000-81,099 per level. Frozen parameters for the combined model, chosen on validation seeds 12,100-12,199 (`poe/results/phase1_batch03_plus_batch04_tuning.json`): {'alpha': 0.05, 'beta': 0.25, 'alpha_c': 0.05}; validation success of that row 93.7%. Registered expectation (PLAN.md): combined PoE 86-92%, not above true dynamics. Q-learning: not applicable (one table per training level).

| agent | success | Fresh10A | Fresh10B | caught | timeout | mean return |
|---|---|---|---|---|---|---|
| poe_batch03_plus_batch04 | 90.0% | 86% | 94% | 7.0% | 3.0% | 9.10 |
| poe_batch02 | 26.5% | 18% | 35% | 50.0% | 23.5% | -3.91 |
| mlp_planner_aug | 6.5% | 12% | 1% | 93.5% | 0.0% | -7.72 |
| true_dynamics | 99.0% | 98% | 100% | 1.0% | 0.0% | 14.25 |
| astar | 91.0% | 83% | 99% | 9.0% | 0.0% | 10.17 |
| q_learning | not applicable | - | - | - | - | - |

| combined PoE vs | episodes won only by combined | only by the other | sign-test p (success) |
|---|---|---|---|
| poe_batch02 | 128 | 1 | 3.8e-37 |
| mlp_planner_aug | 169 | 2 | 9.8e-48 |
| true_dynamics | 1 | 19 | 4e-05 |
| astar | 15 | 17 | 0.86 |

#### Step 4: local vs walkable support on the larger maps

Source: `poe/results/phase1_larger_maps_support_summary.json` (full outputs `poe/results/phase1_larger_maps_local.json`, `poe/results/phase1_larger_maps_walkable.json`). map-adapted parameters, new seeds (not strict zero-shot); seeds 82,000-82,059 per map, 60 episodes per map; frozen parameters {'alpha': 0.05, 'beta': 0.25, 'alpha_c': 0.05}.

| map | PoE local | PoE walkable | true dynamics | A* |
|---|---|---|---|---|
| Big15 | 93.3% | 98.3% | 100.0% | 85.0% |
| Big20 | 91.7% | 93.3% | 91.7% | 100.0% |
| Big20x2 | 91.7% | 83.3% | 90.0% | 100.0% |
| overall | 92.2% | 91.7% | 93.9% | 95.0% |

| object | map | top-1 local | top-1 walkable | NLL local | NLL walkable |
|---|---|---|---|---|---|
| patrol | Big15 | 0.950 | 0.950 | 0.15128 | 0.28349 |
| patrol | Big20 | 0.953 | 0.953 | 0.14357 | 0.32393 |
| patrol | Big20x2 | 0.952 | 0.952 | 0.14725 | 0.33468 |
| chaser | Big15 | 1.000 | 1.000 | 0.00025 | 0.00049 |
| chaser | Big20 | 1.000 | 1.000 | 0.00016 | 0.00051 |
| chaser | Big20x2 | 1.000 | 1.000 | 0.00014 | 0.00027 |

#### 10x10 final test (training levels, not zero-shot)

Source: `poe/results/phase1_final10_test.json` (protocol: test, pre-registered (Phase 1 protocol in poe/PLAN.md), run once; training levels, so NOT zero-shot; no tuning, no refit). Seeds 14,000-14,099 per level. Registered expectation (PLAN.md): combined PoE 88-96%, not above true dynamics by more than about 3 points, above batch02.

| agent | success | Courtyard | Warrens | Gauntlet | caught | timeout | mean return |
|---|---|---|---|---|---|---|---|
| poe_batch03_plus_batch04 | 94.0% | 99% | 96% | 87% | 6.0% | 0.0% | 14.10 |
| poe_batch02 | 84.3% | 89% | 92% | 72% | 12.7% | 3.0% | 13.51 |
| mlp_planner_aug | 87.7% | 98% | 91% | 74% | 12.3% | 0.0% | 12.82 |
| true_dynamics | 92.0% | 99% | 88% | 89% | 8.0% | 0.0% | 12.77 |
| astar | 65.7% | 100% | 33% | 64% | 34.3% | 0.0% | 5.37 |
| q_learning | 97.7% | 100% | 99% | 94% | 2.3% | 0.0% | 15.30 |

| combined PoE vs | episodes won only by combined | only by the other | sign-test p (success) |
|---|---|---|---|
| poe_batch02 | 36 | 7 | 9e-06 |
| mlp_planner_aug | 22 | 3 | 0.00016 |
| true_dynamics | 18 | 12 | 0.36 |
| astar | 94 | 9 | 5.5e-19 |
| q_learning | 6 | 17 | 0.035 |

#### Step 5: beta sweep (analysis range)

Source: `poe/results/phase1_beta_sweep.json` (protocol: ANALYSIS SWEEP on registered seeds (Phase 1 Step 5 in poe/PLAN.md), run once; neither validation nor test; nothing selected or tuned from it). Seeds 15,000-15,099 per level; alpha 0.05 and alpha_c 0.05 identical for both models.

| model | beta | success | Courtyard | Warrens | Gauntlet | caught | timeout | mean return |
|---|---|---|---|---|---|---|---|---|
| poe_batch03_plus_batch04 | 0.0 | 72.3% | 92% | 58% | 67% | 27.7% | 0.0% | 8.65 |
| poe_batch03_plus_batch04 | 0.25 | 91.3% | 97% | 88% | 89% | 7.7% | 1.0% | 13.61 |
| poe_batch03_plus_batch04 | 0.5 | 91.7% | 97% | 89% | 89% | 7.3% | 1.0% | 13.68 |
| poe_batch02 | 0.0 | 45.7% | 92% | 8% | 37% | 54.3% | 0.0% | 3.20 |
| poe_batch02 | 0.25 | 90.0% | 97% | 87% | 86% | 9.3% | 0.7% | 13.31 |
| poe_batch02 | 0.5 | 90.3% | 97% | 88% | 86% | 9.0% | 0.7% | 13.38 |

| beta | episodes won only by combined | only by batch02 | sign-test p (success) |
|---|---|---|---|
| beta=0.0 | 81 | 1 | 3.4e-23 |
| beta=0.25 | 4 | 0 | 0.12 |
| beta=0.5 | 4 | 0 | 0.12 |

#### Step 6: multi-step rollout (combined model; evaluation only)

Source: `poe/results/phase1_multistep_combined.json` (protocol: evaluation only, no planner seeds; `transitions_game2_eval.pkl`, 52,517 records); the full table for k = 1 to 10 with the old batch02 and MLP values is in the Step 6 result block above.

| kind | k=1 | k=2 | k=3 | k=5 | k=10 |
|---|---|---|---|---|---|
| player | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| patrol | 0.9644 | 0.9296 | 0.8943 | 0.8225 | 0.7170 |
| chaser | 0.9987 | 0.9985 | 0.9983 | 0.9977 | 0.9963 |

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
- 3 Dec 2026: Phase 1 Step 0: wrote the pre-registered "Phase 1 protocol" (seed ranges, selection rule, run-once rule, diagnostic labelling) before any Phase 1 run. `python -m poe.test_framework` passes (11 checks). No result yet.
- 3 Dec 2026: amended the Phase 1 protocol after review: primary 10x10 test moved to new seeds 14,000-14,099 (one-step base 14,500); 13,000-13,099 labelled previously seen; removed the "all new" wording; full seed overlap scan of all result JSONs, sidecars and script arguments found no overlap for the other new ranges. Step 1 not started.
- 3 Dec 2026: fixed the old seed rule line in section 2 (now names 14,000, 81,000+ and 82,000+). Phase 1 Step 1 done: `poe/decision_metrics.py` and `poe/results/phase1_decision_metrics.json`. Result: batch03 improves only the not-tracking move-tick case; in tracking situations on planner-visited states PoE chaser top-1 is 0.571 vs MLP 0.876 / 0.982. Step 2 not started; waiting for the user.
- 3 Dec 2026: Phase 1 Step 2a: wrote `poe/make_batch04_prompt.py` and generated `poe/prompts/batch04_stage1.txt` (45 raw examples, 3 groups of 15, no rule text), `poe/prompts/batch04_stage2_template.txt` (hypothesis slot empty) and `poe/prompts/batch04_manifest.json`. Examples come only from `transitions_game2_train.pkl` records with env seed below 12,100 (the random-play part, seeds 0-1,499; 324,219 records seeded 40,001+ or 60,000+ were excluded by this rule). No model contacted. Waiting for the user to inspect the files before the fresh chat is run.
- 3 Dec 2026: Phase 1 Step 2a amended: added the line "Write only chaser_* functions." to the batch04 Stage 2 template and to its generator (Stage 1 file unchanged; all three prompt files regenerate identically). Recorded the batch04 scope (tracking case only; final model = batch03 plus the batch04 tracking expert) and the provenance of batch03's prompt. Fresh chat not yet run.
- 3 Dec 2026: Phase 1 Step 2b-2d: read `poe/experts/batch04.py` (three chaser functions, saved verbatim by the user) and the provenance note; fitted it on the full train file (`poe/results/batch04_train_fit.json`); evaluated with the `decision_metrics` logic (`poe/decision_metrics_batch04.py`, `poe/results/phase1_decision_metrics_batch04.json`). Tracking move-tick chaser top-1: 0.964 (eval file) and 0.993 (planner-eval) for batch04 alone, against 0.873 and 0.571 for batch03. Combined model, tuning and planner tests not started.
- 3 Dec 2026: Phase 1 Step 2: built `poe/experts/batch03_plus_batch04.py` (concatenation, no name collisions), fitted it on the full train file (`poe/results/batch03_plus_batch04_train_fit.json`), evaluated with the decision_metrics logic (`poe/decision_metrics_combined.py`, `poe/results/phase1_decision_metrics_combined.json`). Chaser top-1 on all subsets is at or above both MLPs on both frozen eval files (e.g. all ticks 0.9987 / 0.9985; tracking move tick 0.981 / 0.994). Saved the filled Stage 2 prompt as `poe/prompts/batch04_stage2_filled.txt` and regenerated the blank template. No planner run.
- 3 Dec 2026: Phase 1 Step 3 part 1: wrote `poe/tune_planner_phase1.py` and ran the pre-registered planner selection for batch03 plus batch04 on validation seeds 12,100-12,199 only (`poe/results/phase1_batch03_plus_batch04_tuning.json`). Chosen alpha 0.05, beta 0.25, alpha_c 0.05 (success 0.937; beta 0.5 ties and loses on the beta tie-break). No test seed was run; stopped for review.
- 3 Dec 2026 (02:44 machine clock): Phase 1 Step 3 part 2: wrote the pre-registered expectation for Fresh10A/B (PoE batch03 plus batch04 success 86-92%, not above true dynamics; frozen alpha 0.05, beta 0.25, alpha_c 0.05) into this file, then wrote `poe/evaluate_fresh10.py`. The script has not been run in any form (not even a smoke test); no test seed used. Stopped for the user's review.
- 3 Dec 2026: smoke-tested `poe/evaluate_fresh10.py` on non-registered scratch seeds (71,000+), output outside the project: exit code 0, no errors, all five agents completed; numbers not read. Registered seeds not run.
- 3 Dec 2026: the registered Fresh10 test (`poe/evaluate_fresh10.py`, planner seeds 81,000-81,099 per level) ran once; outputs `poe/results/phase1_fresh10_zero_shot.json` and `poe/results/phase1_fresh10_run_log.txt`.
- 3 Dec 2026 (03:08 machine clock): Phase 1 Step 4 pre-registered in this file (expected outcome, design, label). Walkable-support fit started; script written. Nothing run on seeds 82,000+.
- 3 Dec 2026: Phase 1 Step 4: fitted the walkable-support model (`poe/results/phase1_batch03_plus_batch04_walkable_train_fit.json`, full train file only) and wrote `poe/run_phase1_larger_maps.py`. Added a note on the weight arithmetic behind the pre-registered expectation (prediction itself unchanged). Nothing run on seeds 82,000+; stopped for review.
- 3 Dec 2026: Phase 1 Step 4 registered run made once (`python -m poe.run_phase1_larger_maps --confirm-test-run`); outputs `poe/results/phase1_larger_maps_local.json`, `poe/results/phase1_larger_maps_walkable.json`, `poe/results/phase1_larger_maps_support_summary.json`, `poe/results/phase1_larger_maps_run_log.txt`. Result logged in section 4: local 92.2% vs walkable 91.7% overall; the registered prediction (walkable lower on each map, gap growing with size) is not supported (walkable lower only on Big20x2). Stopped for review.
- 3 Dec 2026: the registered larger-map Step 4 run (local vs walkable support, seeds 82,000-82,059) finished once; outputs `poe/results/phase1_larger_maps_*.json`. Dated note added under the registered prediction (not supported as written). Wrote the pre-registered expectation for the 10x10 final test (section 4) and `poe/evaluate_final10.py` (seeds 14,000-14,099, one-step base 14,500). The script has not been run in any form; stopped for review.
- 3 Dec 2026: the registered 10x10 final test (`poe/evaluate_final10.py`, seeds 14,000-14,099 per level, one-step base 14,500) was run once by the user; outputs `poe/results/phase1_final10_test.json` and `poe/results/phase1_final10_run_log.txt`. Result logged in section 4: PoE batch03_plus_batch04 94.0% (inside the registered 88-96%), batch02 84.3%, MLP planner-aug 87.7%, true dynamics 92.0%, A* 65.7%, Q-learning 97.7%. Prediction supported. Stopped for review.
- 3 Dec 2026: the registered 10x10 final test (seeds 14,000-14,099) ran once; outputs `poe/results/phase1_final10_test.json` and `poe/results/phase1_final10_run_log.txt`.
- 3 Dec 2026: Phase 1 Step 5 (beta sweep): registered the new analysis range 15,000-15,099 per level (overlap scan on all saved JSONs and scripts; see section 4), wrote the expected outcome, and wrote `poe/beta_sweep.py`. The script has not been run in any form; stopped for review.
- 3 Dec 2026: Phase 1 Step 5 (beta sweep) ran: first attempt interrupted by a power loss (no JSON), repeated once with identical settings; result `poe/results/phase1_beta_sweep.json` and logged under the Step 5 section. Beta 0 is clearly worse for both models; at beta 0.25 and 0.5 the combined model is 1.3 points above `batch02`, not significant. Added by the reviewer at the user's request.
- 3 Dec 2026: Step 6 (multi-step rollout) is promoted from optional to planned, because the project brief lists "multi-step prediction error" as a required metric and the saved rollout (`poe/results/step3_multistep_metrics.json`) is for the old `batch02` experts only. It will use the combined model (`batch03_plus_batch04`), not `batch03` alone as the Phase 1 protocol line says. Decision by the user and reviewer; no result yet.
- 3 Dec 2026: Phase 1 Step 6 prepared: wrote `poe/phase1_multistep.py` (imports `poe/multistep_error.py` unchanged; replaces the batch02-only one-step check by a computed k = 1 equality check), wrote the dated expected outcome (section 4) and `poe/check_batch04_examples_vs_eval.py`. Result of the example check (`poe/results/batch04_examples_vs_eval_check.json`): none of the 45 batch04 examples appears in `transitions_game2_eval.pkl`. Smoke test for timing only; the full rollout is not run; stopped for the user to run it.
- 3 Dec 2026: Phase 1 complete. The registered Step 6 rollout (`poe/phase1_multistep.py`) was run once by the user (`poe/results/phase1_multistep_combined.json`, `poe/results/phase1_multistep_run_log.txt`); its result block and a Phase 1 results summary (one table per step, each naming its source file) were generated by `poe/make_phase1_summary.py` from the saved result JSONs and added to section 4 (also saved as `poe/results/phase1_step6_result.md` and `poe/results/phase1_results_summary.md`). Chaser k=10 prediction (0.90-0.99) was not held: measured 0.9963, above the range; the other Step 6 predictions held. No heavy job was run for this entry.
- 3 Dec 2026: Phase 2 viewer stage V1: wrote `poe/viewer_poe.py` (launcher; `learning/watch_agent.py` and `learning/viewer_agents.py` are not edited). It registers the agents `poe_wm` (batch03_plus_batch04; alpha 0.05, beta 0.25, alpha_c 0.05) and `poe_wm_batch02` (old experts; alpha 0.05, beta 0.5, alpha_c 0.1 read from `poe/results/step4_tuning.json`), both with the final-test settings (K = 8, sampling seed 0, reward head `reward_done_v2_game2`). The planner scores sampled guard futures unchanged; the overlay and the predicted-vs-actual rows show the MAP cells of the chosen action (rule of `poe/multistep_error.py`). Headless check against `poe/results/phase1_final10_test.json` (combined model): level 2 seed 14021, level 0 seed 14074, level 2 seed 14016, level 1 seed 14058 all reproduce the recorded outcome and step count (and level 1 seed 14058 for `poe_wm_batch02`). Smoke test: two screenshots in a scratch folder. Run with the `.venv` interpreter (pygame is only installed there). Fresh10 not done. No result file changed.
- 3 Dec 2026: Phase 2 viewer stage V2: `poe/viewer_poe.py` now registers Fresh10A/B with `poe.big_levels.register()` (before the viewer and planner modules load) and accepts `--level 6` (Fresh10A) and `--level 7` (Fresh10B); indices read from `poe/results/phase1_fresh10_zero_shot.json`. Headless replay of the combined model against that file reproduces level 7 seed 81023 (success, 22 steps) and level 6 seed 81045 (caught, 20 steps); the V1 cases still reproduce. On these levels all viewer agents except `q_learning` start and run 12 steps in a headless smoke test (no Q table exists for levels 6 and 7); the viewer HUD shows "LEVEL 8/3" for level 7 (hard-coded in `learning/`, not changed). No file under `learning/` and no result file changed.
- 3 Dec 2026: Phase 2 viewer stage V3: `poe/viewer_poe.py` now has the agent `mlp_planner_aug`, built as `poe/evaluate_fresh10.py` builds the table row (world model `uniform_ce_all_e30_game2_planner_aug`, reward head `reward_done_v2_game2`, detector rule, parameters from `results/planner_params_game_world_model_planner_aug.json`, no guard sampling); the prediction overlay is on. New headless table `python -m poe.viewer_poe --check-table`: poe_wm, poe_wm_batch02, mlp_planner_aug, q_learning (v2), true_dynamics and astar on 7 cases of `poe/results/phase1_final10_test.json` (level 2 seed 14021, level 0 seed 14074, level 2 seed 14016, level 1 seeds 14058, 14001, 14063, level 2 seed 14000), and the five agents without Q-learning on level 7 seed 81023 and level 6 seed 81045 of `poe/results/phase1_fresh10_zero_shot.json`: all 56 replays equal the recorded outcome and step count; nothing was changed to force a match. No file under `learning/` and no result file changed.
