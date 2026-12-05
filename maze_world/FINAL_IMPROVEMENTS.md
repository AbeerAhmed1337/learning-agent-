# FINAL_IMPROVEMENTS.md

Project: AI5001 group project, "Learning to Play by Imagining: Building and Benchmarking World Models for Intelligent Game Agents" (Maze World, PoE-World-style world model).
Written: 3 Dec 2026 (Asia/Karachi), during Phase 1. Presentation: Saturday 5 Dec 2026.

How to read this file:
- Every number comes from a saved result JSON in `poe/results/` (file names are given). Numbers copied from chat or from memory are not used.
- "Measured" means it is in a result file. "Inferred" means it is reasoning that no saved result tests. "Reviewer scratch" means a check made outside the project that is not saved in it.
- This file records decisions and results. It does not replace `poe/PLAN.md`, which holds the dated pre-registrations and the update log.

---

## 1. Where we are (snapshot)

| Phase | What | Status |
|---|---|---|
| 0 | Pre-register the protocol (seeds, selection rule, run-once rule, labels) | done, amended once |
| 1 | Final experiments (Steps 0-6, optional 7, 10x10 final test) | Steps 0-6 and the 10x10 final test done; consolidation summary in `PLAN.md` pending; 7 skipped |
| 2 | Writing: fix claims, report, AI-use disclosure, slides, demo | not started |
| 3 | Rehearsal and Q&A | not started |

Phase 1 is the last phase in which anything new is measured.

---

## 2. The three-phase plan

### Phase 0 - Pre-registration (done)
Written into `poe/PLAN.md` before any Phase 1 run:
- seed ranges for validation, tests, Fresh10 and larger maps;
- planner selection rule: highest success, then smaller `alpha_c`, then smaller `beta` (mean return is not a tie-break);
- run-once rule: a registered test range is run once per pre-registered condition; a bad result is reported, not re-run; anything else on a test range is labelled "diagnostic";
- no expert function is written or edited by the assistant that runs the steps; experts come only from a fresh, context-isolated LLM chat run by the user;
- existing result JSONs are never overwritten; Phase 1 outputs start with `phase1_` or `batch04_`.

### Phase 1 - Final experiments
| Step | Content | Status |
|---|---|---|
| 0 | Write the protocol | done |
| 1 | Decision-relevant chaser accuracy | done |
| 2 | `batch04` tracking-chaser expert from a fresh LLM chat; combine with `batch03` | done |
| 3 | Fresh10A/B strict zero-shot | done |
| 4 | Local vs walkable support on the larger maps | done |
| - | 10x10 final test (seeds 14,000-14,099) | done |
| 5 | Beta sweep: how much the guard-proximity penalty covers for model error | done (section 3.8) |
| 6 | Multi-step rollout for the combined model (promoted from optional: the brief lists multi-step prediction error as a required metric; the saved rollout is for `batch02` only) | done (section 3.9) |
| 7 | (optional, diagnostic) swap planner parameters between models | skipped by decision (the beta sweep covers the 10x10 levels; Fresh10 stays confounded) |
| - | Consolidation: a results summary in `PLAN.md` generated from the JSONs | pending |

### Phase 2 - Writing and slides
1. Fix claims in the report and slides (see section 5).
2. Write the 6-10 page report in the professor's section order.
3. Write the AI-use disclosure (section 6).
4. Build 12-14 slides: the base paper (PoE-World) in depth, then the project.
5. Prepare the demo (a predicted-versus-actual PoE overlay is still missing).

### Phase 3 - Rehearsal
Two full rehearsals of the talk, a question bank on the paper and on every number, and a mock Q&A.

---

## 3. Results so far (Phase 1 and the state before it)

### 3.1 The model being compared
PoE model (from the base paper, Piriyakulkij et al., NeurIPS 2025):
$$p(x\mid o,a)=\frac{1}{Z}\prod_i p_i(x\mid o,a)^{w_i},\qquad Z=\sum_{x'}\prod_i p_i(x')^{w_i}.$$
Experts are LLM-written Python functions. Only the weights $w=\theta^2\ge 0$ are fitted (L-BFGS, L1 penalty 1, prune below 0.01, noise ratio $1/\nu$ with $\nu=0.01$).

Planner (depth 1, 8 sampled guard futures per action; project-designed, not taken from the paper):
$$\text{score}(a)=\frac1K\sum_k\Big[r_k-\alpha\,d_{exit}-\beta\cdot\#\{\text{guards within Manhattan }1\}-\alpha_c\,d_{coin}\Big].$$
`alpha` pulls toward the exit, `beta` penalises being next to a guard, `alpha_c` pulls toward the nearest coin.

### 3.2 Before Phase 1 (previously seen data)
Step 4 of the earlier plan, seeds 10,000-10,099 and 13,000-13,099 (both ranges were seen and used for diagnosis, so they are not clean tests). Source: `step4_eval_10000.json`, `step4_eval_13000.json`.

| Agent | 10,000-10,099 | 13,000-13,099 |
|---|---:|---:|
| PoE (`batch03`) | 85.7% | 83.3% |
| MLP planner-aug | 86.0% | 86.7% |
| True dynamics | 93.0% | 92.7% |
| A* | 67.3% | 65.7% |
| Q-learning | 97.0% | 94.3% |

Original larger-map failure (`step5_generalization.json` and the diagnostics): PoE and true dynamics both reached 16.7% with the 10x10 parameters (`alpha_c` 0.1). Changing `alpha_c` from 0.1 to 0.05 gave 88.9%. An exact chaser oracle at the original parameters gave only 17.8%. So that failure came from the planner parameters, not the model.

### 3.3 Step 1 - chaser accuracy on the situations that decide play
Source: `phase1_decision_metrics.json`, `phase1_decision_metrics_batch04.json`, `phase1_decision_metrics_combined.json`. Chaser top-1; "tracking on a move tick" means the chaser remembers the player and it is the chaser's move tick (`tick % 3 == 2`).

| Subset (planner-visited file, n) | `batch03` | `batch04` alone | Combined | MLP base | MLP planner-aug |
|---|---:|---:|---:|---:|---:|
| All chaser transitions (6,636) | 0.891 | 0.256 | 0.999 | 0.968 | 0.995 |
| Tracking, move tick (1,677) | 0.571 | 0.993 | 0.994 | 0.876 | 0.982 |
| Not tracking, move tick (513) | 0.992 | 0.059 | 1.000 | 0.992 | 0.996 |

Standard eval file (n=28,683 all; 1,926 tracking on a move tick): `batch03` 0.991 and 0.873; combined 0.999 and 0.981; MLP base 0.996 and 0.943.

Findings:
- `batch03` fixed only the not-tracking case (planner-visited all: 0.818 to 0.891). Its tracking accuracy stayed at 0.571.
- `batch04` alone is not a chaser model: its step experts fire on every tick, so its all-ticks top-1 is low.
- Measured earlier in a diagnostic outside the project: when the chaser's target is the player's cell after the action, chaser accuracy on the tracking subset went from 0.466 to 1.000, and planner success at `beta`=0 went from 51.1% to 86.7%. At `beta`=0.5 it went from 88.9% to 89.4%.

### 3.4 Planner parameter selection (validation seeds 12,100-12,199)
Source: `phase1_batch03_plus_batch04_tuning.json`. `alpha` fixed at 0.05; 100 episodes per level.

| beta | alpha_c | success | caught | timeout |
|---:|---:|---:|---:|---:|
| 0 | 0 | 0.820 | 0.180 | 0.000 |
| 0 | 0.05 | 0.747 | 0.253 | 0.000 |
| 0 | 0.10 | 0.587 | 0.413 | 0.000 |
| 0.25 | 0 | 0.813 | 0.103 | 0.083 |
| **0.25** | **0.05** | **0.937** | 0.057 | 0.007 |
| 0.25 | 0.10 | 0.863 | 0.093 | 0.043 |
| 0.5 | 0 | 0.820 | 0.097 | 0.083 |
| 0.5 | 0.05 | 0.937 | 0.053 | 0.010 |
| 0.5 | 0.10 | 0.863 | 0.087 | 0.050 |

Chosen: `alpha` 0.05, `beta` 0.25, `alpha_c` 0.05 (tie with `beta` 0.5 broken by the pre-registered rule). Frozen for every later test.

### 3.5 Fresh10A/B, strict zero-shot (seeds 81,000-81,099, 200 episodes per agent)
Source: `phase1_fresh10_zero_shot.json`. Two unseen 10x10 layouts; nothing tuned or refitted. Prediction written before the run: 86-92%, not above true dynamics.

| Agent | Success | Fresh10A | Fresh10B | Caught |
|---|---:|---:|---:|---:|
| True dynamics | 99.0% | 98% | 100% | 1.0% |
| A* | 91.0% | 83% | 99% | 9.0% |
| **PoE combined** | **90.0%** | 86% | 94% | 7.0% |
| PoE `batch02` | 26.5% | 18% | 35% | 50.0% |
| MLP planner-aug | 6.5% | 12% | 1% | 93.5% |

One-step accuracy on these maps (6,755 records): combined PoE player 1.00, patrol 0.96, chaser 1.00; MLP planner-aug player 0.84, patrol 0.70, chaser 0.90. Paired: combined vs A* 15 vs 17 episodes (p=0.86, tie); combined vs true dynamics 1 vs 19 (p=4e-5, true dynamics better).

### 3.6 Larger maps, local vs walkable support (seeds 82,000-82,059, 60 per map)
Source: `phase1_larger_maps_local.json`, `phase1_larger_maps_walkable.json`, `phase1_larger_maps_support_summary.json`. Parameters frozen (0.05 / 0.25 / 0.05), rule reward. Label: map-adapted parameters, new seeds (not strict zero-shot).

| Map | Local | Walkable | True dynamics | A* |
|---|---:|---:|---:|---:|
| Big15 | 93.3% | 98.3% | 100% | 85% |
| Big20 | 91.7% | 93.3% | 91.7% | 100% |
| Big20x2 | 91.7% | 83.3% | 90.0% | 100% |
| Overall | 92.2% | 91.7% | 93.9% | 95.0% |

Registered prediction (walkable lower on every map, gap growing with size) was **not supported**. The effect shows in the patrol's one-step likelihood instead:

| Patrol NLL (lower is better) | Big15 | Big20 | Big20x2 |
|---|---:|---:|---:|
| Local | 0.151 | 0.144 | 0.147 |
| Walkable | 0.283 | 0.324 | 0.335 |

Top-1 accuracy is the same under both (about 0.95 for the patrol; player and chaser about 1.00).

### 3.7 10x10 final test (training levels, seeds 14,000-14,099, 300 episodes per agent)
Source: `phase1_final10_test.json`. Not zero-shot: the world models were fitted on these levels (other seeds) and the Q tables were trained on them. Prediction written before the run: 88-96% (guess 93%), not above true dynamics by more than about 3 points.

| Agent | Success | Courtyard | Warrens | Gauntlet |
|---|---:|---:|---:|---:|
| Q-learning | 97.7% | 100% | 99% | 94% |
| **PoE combined** | **94.0%** | 99% | 96% | 87% |
| True dynamics | 92.0% | 99% | 88% | 89% |
| MLP planner-aug | 87.7% | 98% | 91% | 74% |
| PoE `batch02` | 84.3% | 89% | 92% | 72% |
| A* | 65.7% | 100% | 33% | 64% |

Paired (episodes only one agent won): combined vs `batch02` 36 vs 7 (p=9e-6); vs MLP 22 vs 3 (p=2e-4); vs true dynamics 18 vs 12 (p=0.36, tie); vs A* 94 vs 9; vs Q-learning 6 vs 17 (p=0.035, Q-learning ahead).

### 3.8 Beta sweep (analysis sweep, seeds 15,000-15,099 per level, 300 episodes per cell)
Source: `phase1_beta_sweep.json`. Not validation and not test; nothing was selected from it. `alpha` 0.05 and `alpha_c` 0.05 for both models, so only the world model differs.

| Model | beta | Success | Courtyard | Warrens | Gauntlet | Mean return |
|---|---:|---:|---:|---:|---:|---:|
| PoE combined (batch03 + batch04) | 0.0 | 72.3% | 92% | 58% | 67% | 8.65 |
| PoE combined (batch03 + batch04) | 0.25 | 91.3% | 97% | 88% | 89% | 13.61 |
| PoE combined (batch03 + batch04) | 0.5 | 91.7% | 97% | 89% | 89% | 13.68 |
| PoE `batch02` | 0.0 | 45.7% | 92% | 8% | 37% | 3.20 |
| PoE `batch02` | 0.25 | 90.0% | 97% | 87% | 86% | 13.31 |
| PoE `batch02` | 0.5 | 90.3% | 97% | 88% | 86% | 13.38 |

- Predictions written before the run: (1) beta 0 clearly lower for both models, held; (2) combined at beta 0.25 and 0.5 in 88-96% and within 3 points, held; (3) combined at or above `batch02` at 0.25 and 0.5, held in direction only (+1.3 and +1.3 points).
- Gap between the models: +26.7 points at beta 0, about +1.3 at beta 0.25 and 0.5. Paired success (only-wins, combined vs `batch02`): beta 0, 81 vs 1; beta 0.25, 4 vs 0 (p=0.125); beta 0.5, 4 vs 0 (p=0.125). Not significant at 0.25 and 0.5.
- Beta against beta 0 (success only-wins): combined, beta 0.25 vs 0: 68 vs 11 (p=3.5e-11); beta 0.5 vs 0: 68 vs 10 (p=9.7e-12); `batch02`, beta 0.25 vs 0: 138 vs 5 (p=8.6e-35); beta 0.5 vs 0: 139 vs 5 (p=4.5e-35).
- Reading: the better chaser model matters a lot when the planner has no guard-proximity margin and little when it has one. That is a direct answer, on these levels, to the brief's question "does a more accurate world model necessarily lead to better decision-making?": not necessarily. It also means the 94.0% vs 84.3% gap in section 3.7 is not a pure model effect (inference; different seed ranges).
- The first attempt was interrupted by a laptop power loss before the JSON was written; the run was repeated once with identical settings and the five cells that had printed matched exactly.
- Courtyard is identical for both models in every cell. The cause was not checked.

---

### 3.9 Multi-step rollout (held-out file `transitions_game2_eval.pkl`, 52,517 records, evaluation only)
Source: `phase1_multistep_combined.json`. Required by the brief ("multi-step prediction error"). Start from a real observation, replay the recorded actions, feed the model's own most likely cells back in, and compare exact cell sets at k = 1..10. No planner and no new seeds. The k = 1 rollout equals a separate one-step computation exactly (counts, per kind and per level).

| Object | k | Combined | Old `batch02` | MLP | n |
|---|---:|---:|---:|---:|---:|
| Chaser | 1 | 0.9987 | 0.7320 | 0.9957 | 28683 |
| Chaser | 2 | 0.9985 | 0.4595 | 0.9855 | 28283 |
| Chaser | 3 | 0.9983 | 0.1809 | 0.9697 | 27883 |
| Chaser | 5 | 0.9977 | 0.1598 | 0.9409 | 27083 |
| Chaser | 10 | 0.9963 | 0.1106 | 0.8892 | 25089 |
| Patrol | 1 | 0.9644 | 0.9644 | 0.9667 | 52517 |
| Patrol | 2 | 0.9296 | 0.9296 | 0.9344 | 51917 |
| Patrol | 3 | 0.8943 | 0.8943 | 0.9018 | 51317 |
| Patrol | 5 | 0.8225 | 0.8225 | 0.8355 | 50117 |
| Patrol | 10 | 0.7170 | 0.7170 | 0.7184 | 47123 |
| Player | 1 | 1.0000 | 1.0000 | 0.9998 | 52517 |
| Player | 2 | 1.0000 | 1.0000 | 0.9992 | 51917 |
| Player | 3 | 1.0000 | 1.0000 | 0.9987 | 51317 |
| Player | 5 | 1.0000 | 1.0000 | 0.9972 | 50117 |
| Player | 10 | 1.0000 | 1.0000 | 0.9939 | 47123 |

- Chaser: the combined model falls only from 0.9987 to 0.9963 over ten steps; the old `batch02` fell from 0.732 to 0.111. The combined model is above the MLP at every k (MLP 0.8892 at k = 10).
- Player: 1.0000 at every k (MLP falls to 0.9939).
- Patrol: identical to the old `batch02` values to four decimals (the patrol experts are the same ones, inference), and 0.001-0.013 below the MLP at every k. Falls from 0.9644 to 0.7170; the v2 patrol is random, so this is the part of the future the model cannot predict.
- Predictions written before the run (`PLAN.md`): player 1.000, held; patrol within 0.02 of old values, held; chaser k = 1 in 0.995-1.000, held; k = 1 equals the one-step result, held; **chaser k = 10 in 0.90-0.99, not held: the measured 0.9963 is above the range, so the decline was predicted too steep.** The reviewer's lower guess (0.5-0.9) was wrong in the same direction.
- Caution on the chaser numbers: the chaser stays put on 93.1% of all chaser transitions in this file (Step 1 "stay" baseline, one step), so a large part of the all-tick accuracy is easy. The hard cases are the tracking move ticks, where "stay" scores 0.032 and the combined model 0.981. A "predict no move" baseline was not run for k > 1, so the k = 10 figure has no matching baseline. The rollout uses most likely cells, so patrol randomness is not sampled. The MLP reference uses the true object count, which PoE does not have.
- Why it matters: the brief's long-horizon question. The planner looks only one tick ahead, so this table shows how far the model could be trusted for deeper planning; it does not change the planner's results.

---

## 4. Design decisions and their impact

| # | Decision | Why | Impact |
|---|---|---|---|
| D1 | Pre-register seeds, selection rule and expected results before every run; run each registered range once; report bad results | Stops after-the-fact tuning and choosing | The larger-map prediction failed and is reported as failed. All Phase 1 predictions are dated before their runs. |
| D2 | Primary 10x10 test moved from seeds 13,000-13,099 to 14,000-14,099 | 13,000-13,099 had been used by the Step 4 evaluation and by MLP tuning runs, so it was not a clean holdout | The 10x10 final test is on seeds nobody had seen. The old numbers stay as a "previously seen" comparison. |
| D3 | Selection rule: success, then smaller `alpha_c`, then smaller `beta`; mean return removed as a tie-break | The old rule used return, which rewards collecting coins | Chose `beta` 0.25 over 0.5 when both gave 0.937. |
| D4 | Local support (own cell plus walkable neighbours, at most 5 cells) is the primary support | No object moved more than one cell per tick in 479,036 training records (0 exceptions); the walkable support dilutes probability as maps grow | Patrol NLL about 2x better and flat with map size. No measurable change in planner success. The assumption "at most one cell per tick" must be disclosed. |
| D5 | Zero-shot protocol: weights, `nu`, `l1`, prune and planner parameters are frozen on unseen maps | Otherwise "zero-shot" would hide tuning | Fresh10 result (90.0%) is a true zero-shot number. Larger-map result is labelled map-adapted, because we already knew `alpha_c` 0.05 works there. |
| D6 | `batch04` prompt: 45 raw transitions from training seeds below 12,100, only tracking-chaser move-tick situations within distance 5, in 3 groups (player moved, player stayed, chaser stayed); no rule text; one line "Write only chaser_* functions." | Test whether a fresh model can find the chaser rule from examples alone | The chat found the rule (chaser heads for the player's cell after the player moves) and cited examples. Side effect: all examples were move ticks, so the experts have no tick check and fire on every tick. |
| D7 | Combined model = `batch03.py` + `batch04.py` concatenated byte for byte, refit on the full train file only, same settings | `batch04` has no idle-tick experts; `batch03` does | Chaser top-1 0.999 on all ticks. The step experts' weights rose from 0.064 and 0.100 (alone) to 1.125 and 0.773. |
| D8 | Writer changed: ChatGPT wrote `batch02`/`batch03`; Claude Opus 5.5 wrote `batch04` | The user has no ChatGPT access | Confound: improvements cannot be credited to the examples alone. |
| D9 | Isolation of the `batch04` chat: memory paused, "Search and reference chats" off; the account's artifact list (titles only, including two maze-project titles) was still visible | Incognito and a new chat still showed account memory; the isolation check could not be fully passed | Recorded in `poe/prompts/batch04_provenance.txt`. Must be stated next to the `batch04` result. The Stage 1 reply cites example numbers for its claims. |
| D10 | Planner parameters are frozen from validation seeds; other agents keep their own existing parameters (MLP .05/.25/.05, true dynamics .05/0/.05, `batch02` .05/.5/.1) | Each was tuned on its own validation data before the tests | Confound: PoE `batch02` uses `alpha_c` 0.1, which we know hurts. The 26.5% vs 90.0% gap on Fresh10 and the 10-point gap on the 10x10 test mix model and parameters. The beta sweep (3.8), at matched parameters, puts the 10x10 model gap at about 1.3 points. |
| D11 | Rule reward on the larger maps; reward head on 10x10 | The reward head has a fixed 10x10 input | Larger-map planning is "non-PoE reward". Disclose. |
| D12 | Smoke test on scratch seeds before each registered run; long runs executed by the user | Protect the one-time registered run from crashes; save tokens | Fresh10 and the 10x10 test ran without errors. |
| D13 | The assistant that runs the steps does not interpret results before review | Avoid smoothing over results outside the prediction | Results were read from the JSONs first. |
| D14 | `batch02` and `batch03` treated as equivalent for planner decisions | Paired larger-map runs `step5_batch02_adapted_seed79000.json` and `step5_batch03_adapted_seed79000.json` both give 88.9% | `batch03` alone was not added to the Fresh10 or 10x10 tests. A scratch check by the reviewer (not saved in the project) found identical action sequences on 180 of 180 larger-map episodes and 100 of 100 10x10 episodes. Mechanism: `batch03`'s new experts fire only when the chaser is far, and the planner only reacts to guards on or next to the player. |
| D15 | For slides: A* is kept in the tables but not discussed separately; the report keeps every agent | A* is strong on the easy Fresh10 and larger maps (it gets 100% on Big20), which says little about the world model | Avoids a distracting side-argument. The report stays complete. |
| D16 | Beta sweep on a new analysis range (15,000-15,099) with identical `alpha` and `alpha_c` for both models; nothing selected from it | Separates model from planner parameters without reusing the validation seeds that chose the frozen values | Showed the chaser-model gap is large at beta 0 (26.7 points) and about 1.3 points at beta 0.25-0.5. Covers most of the optional Step 7 on the 10x10 levels; Fresh10 stays confounded. |
| D17 | Re-ran the sweep once after a power-loss interruption, same seeds and settings | The first attempt wrote no result file, so nothing could be selected from it | Five printed cells matched the repeat exactly. Disclosed in `PLAN.md`. |
| D18 | Step 6 (multi-step rollout) promoted from optional to planned, with the combined model | The brief requires multi-step prediction error; the saved result is for the old `batch02` experts | Keeps the report's multi-step table consistent with the model we present. |

---

## 5. What we can and cannot claim

Can claim (supported by the result files):
- Over a 10-step rollout of its own predictions, the combined model keeps chaser accuracy at 0.9963 (k = 10) against 0.111 for the old `batch02` and 0.889 for the MLP; player stays at 1.0000.
- At matched planner parameters, a guard-proximity penalty raises success a great deal for both PoE models (combined 72.3% to 91.3% from beta 0 to 0.25), and the better chaser model helps most when that penalty is zero (+26.7 points at beta 0).
- The combined PoE model predicts the chaser's next cell with top-1 about 0.999 on frozen evaluation states and 1.000 on Fresh10, the 10x10 final test and the larger maps.
- On unseen 10x10 layouts (zero-shot) the combined PoE reaches 90.0%, close to A* (91.0%, a tie) and below true dynamics (99.0%). The MLP planner-aug reaches 6.5% there.
- On the three training levels the combined PoE (94.0%) is level with true dynamics (92.0%, a tie) and above the MLP planner-aug (87.7%) and `batch02` (84.3%).
- A fresh LLM chat found the "heads for the player's cell after the action" chaser rule from raw examples; the model with that rule reaches chaser top-1 1.000 on the tracking subsets.
- Local support gave about 2x better patrol likelihood than walkable support on larger maps, and the gap did not close as maps grew.

Cannot claim:
- That the chaser fix alone raised success from 26.5% to 90.0% (parameters also differ).
- That the 94.0% vs 84.3% gap against `batch02` on the 10x10 test is a pure model effect (at matched parameters the gap is about 1.3 points and not significant, section 3.8).
- That PoE beats Q-learning (it does not on the training levels), or that PoE beats A* on Fresh10 or the larger maps (tie, or A* ahead).
- That local support improves planner success (not measured to; 91.7% vs 92.2%).
- That the larger maps show harder-environment performance: they are easy (A* wins 100% on Big20).
- That `batch04` was written in full isolation (see D9).
- Anything about p-values as independent evidence: each level has few distinct start configurations (8, 6 and 36 on the training levels; one per Fresh map), so the p-values are optimistic.

---

## 6. Limitations and AI-use disclosure items

- Writer of `batch02`/`batch03`: ChatGPT (model name "GPT 6 Luna" as recorded by the partner; not verifiable here). The chat transcript is not in the project, and whether memory or history was on is not recorded.
- Writer of `batch04`: Claude Opus 5.5, 3 Dec 2026, about 02:00-02:08 (Asia/Karachi); memory paused, chat search off; account artifact titles visible; prompts pasted unedited; no edits after generation. See `poe/prompts/batch04_provenance.txt`.
- `batch03`'s prompt hint "chaser with active memory moves toward last_seen" encoded a tracking rule that Step 1 does not support (tracking top-1 0.571); its not-tracking rule is supported (0.992-0.999).
- One expert fit per model, one PoE sampling seed, no repeated seeds.
- The batch04 examples were selected to show tracking, move-tick situations; the chat saw the rule's situations but no rule text.
- Q-learning has one agent seed on levels 2 and 3, and it was chosen on validation seeds 5,000-5,029.
- The planner is a project-designed depth-1 heuristic, not taken from the PoE-World paper; its three weights were tuned on validation seeds.
- Equal-footing caveat: world models differ in training data (PoE on random-play-heavy data; the MLP planner-aug on planner-visited data).
- The beta sweep's first attempt was interrupted by a power loss and repeated once with identical settings (disclosed in `PLAN.md`).
- Still missing for the requirements: a PoE predicted-versus-actual demo, the report, the slides, and confirmation from the instructor on the base paper.

---

## 7. Open items

1. Consolidation: Claude Code adds the Step 6 result and a Phase 1 summary to `PLAN.md`, generated from the JSONs; reviewer checks it.
2. Step 7 (parameter swap) skipped; say in the report that the Fresh10 gap between `batch02` and the combined model mixes model and parameters.
3. Phase 2: report, disclosure, slides (12-14), demo.
4. Phase 3: rehearsal and a question bank on the paper and on every number in section 3.

## 8. File index (all under `maze_world/poe/`)

| Item | File |
|---|---|
| Protocol, predictions, update log | `PLAN.md` |
| Step 1 results | `results/phase1_decision_metrics.json`, `..._batch04.json`, `..._combined.json` |
| `batch04` prompts and provenance | `prompts/batch04_stage1.txt`, `batch04_stage2_filled.txt`, `batch04_stage2_template.txt`, `batch04_manifest.json`, `batch04_provenance.txt` |
| Experts | `experts/batch02.py`, `batch03.py`, `batch04.py`, `batch03_plus_batch04.py` |
| Fits | `results/batch03_plus_batch04_train_fit.json`, `phase1_batch03_plus_batch04_walkable_train_fit.json`, `batch04_train_fit.json` |
| Validation selection | `tune_planner_phase1.py`, `results/phase1_batch03_plus_batch04_tuning.json` |
| Fresh10 | `evaluate_fresh10.py`, `results/phase1_fresh10_zero_shot.json`, `phase1_fresh10_run_log.txt` |
| Larger maps | `run_phase1_larger_maps.py`, `results/phase1_larger_maps_*.json` |
| 10x10 final test | `evaluate_final10.py`, `results/phase1_final10_test.json`, `phase1_final10_run_log.txt` |
| Multi-step rollout | `phase1_multistep.py`, `results/phase1_multistep_combined.json`, `phase1_multistep_run_log.txt`, `check_batch04_examples_vs_eval.py`, `results/batch04_examples_vs_eval_check.json` |
| Beta sweep | `beta_sweep.py`, `results/phase1_beta_sweep.json`, `phase1_beta_sweep_run_log.txt` |
