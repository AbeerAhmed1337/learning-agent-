# Chaser expert experiment

Status as of 1 December 2026. This note records the dataset checks, implementation, and
experiments completed so far on the game-v2 code.

## Goal

The 1 December progress report identified a mismatch between aggregate chaser accuracy and the
states visited by the world-model planner. It reported 99.6% chaser accuracy on evaluation data,
but 34.9% on 241 near-catch transitions visited by the planner. The proposed experiment was to
replace only the learned chaser prediction with the game's deterministic rule and see whether the
planner improves.

The original diagnosis is documented in [PROGRESS_2026-12-01.md](./PROGRESS_2026-12-01.md).
The experiment below tests that hypothesis; it does not establish that the hybrid planner is
better on a new, independent test set.

## Data and model checks

The local pickle files load and their counts agree with the committed metadata sidecars:

| File | Records | Game settings |
|---|---:|---|
| `transitions_game2_train.pkl` | 479,036 | patrol random-step probability 0.2; coin reward 2.0 |
| `transitions_game2_eval.pkl` | 52,517 | patrol random-step probability 0.2; coin reward 2.0 |

The pickle files are excluded from Git by the `transitions_*.pkl` rule in the repository
[.gitignore](../.gitignore); their `.meta.json` sidecars remain tracked. Counts, settings, and
reported metadata were checked. No source-provided checksums were available to verify the pickle
files byte-for-byte against another copy.

The existing model weights were loaded for evaluation; they were not retrained in this work. The
world-model result metadata records `transitions_game2_train.pkl` as its training file. The
variants used were:

- World model: `uniform_ce_all_e30_game2`
- Reward/termination model: `reward_done_v2_game2`

Running `python -m learning.evaluate_game2 --out-suffix _local_check` on all 52,517 evaluation
transitions reproduced these metrics:

| Metric | Result |
|---|---:|
| Player next-cell accuracy | 100.0% |
| Patrol position accuracy | 96.7% |
| Chaser position accuracy | 99.6% |
| Reward-value accuracy | 99.3% |
| Reward-head caught recall / precision | 82.7% / 51.7% |
| Reward-head exit recall / precision | 100.0% / 99.4% |

The high aggregate chaser score should not be read as high accuracy in difficult near-catch states.

## Implementation

- [learning/chaser_expert.py](./learning/chaser_expert.py) predicts the next chaser position,
  remembered target, and memory count for each action. It follows the environment's detection,
  memory-expiry, tick-schedule, and shortest-path rules without mutating the live environment.
- [learning/planner.py](./learning/planner.py) adds the optional
  `WorldModelSimulator(chaser_expert=True)` mode. In this mode, the expert replaces only the
  predicted chaser cells. The learned predictions for the player and patrols and the reward
  prediction remain in use. Its `detector="rule"` decides caught/exit from positions instead of
  using the learned termination head.
- The planner's `detector="rule"` already decides caught/exit outcomes from positions: caught is
  player overlap with a guard, checked before the player reaching the exit. It does not use the
  learned termination head for those decisions.
- The sampled-patrol mode added in this follow-up uses eight `env.clone()` futures on patrol-move
  ticks and averages their scores. Combining `chaser_expert=True` with sampled patrols supplies
  both guard positions from the known game rules; the world model still predicts the player and
  the reward head still supplies non-terminal reward.
- [learning/run_planner_game.py](./learning/run_planner_game.py) exposes the variant as
  `world_model+rule+chaser_expert`. It uses the same tuned parameters as `world_model+rule`, so
  the comparison isolates the chaser-prediction change rather than also retuning the planner.
- The combined variant `world_model+rule+sampled_patrol+chaser_expert` is opt-in and reuses the
  same parameters, making its comparison with `world_model+rule+sampled_patrol` isolate the
  chaser-rule change.
- [learning/test_chaser_expert.py](./learning/test_chaser_expert.py) checks predictions against
  cloned environment steps for both chaser levels, all actions, and deterministic/stochastic
  patrol settings. [learning/test_planner_game.py](./learning/test_planner_game.py) checks that the
  world-model simulator actually uses the expert chaser positions.

The ordinary `world_model+rule` behavior remains the default; the expert is an explicit option.

## Planner comparison

The baseline and hybrid were evaluated on the same seeds, 10,000-10,099, for 100 episodes per
level. Both used the same saved model weights and planner parameters:

| Planner | Overall success | Level 1 | Level 2 | Level 3 | Caught | Timeout | Mean reward |
|---|---:|---:|---:|---:|---:|---:|---:|
| World model + learned chaser (`world_model+rule`) | 50.0% | 96% | 25% | 29% | 50.0% | 0.0% | 2.64 |
| World model + exact chaser (`world_model+rule+chaser_expert`) | 78.3% | 96% | 60% | 79% | 10.7% | 11.0% | 8.69 |

In the 200 Level 2-3 games, chaser-caused losses fell from 141 to 13. Patrol-caused losses rose
from 5 to 15, and there were 33 timeouts with the expert. Thus the improvement came with a more
cautious policy that sometimes timed out.

The paired comparison across all 300 games recorded 86 successes only for the expert planner and
one success only for the baseline (paired success sign-test `p = 1.14e-24`). A second run reproduced
the same metrics. These are the project's existing evaluation seeds, so treat this as a paired
diagnostic/replication, not independent confirmation on fresh seeds.

Reports:

- [Planner comparison](./results/planner_chaser_expert_local_check.json)
- [Sampled-patrol and combined guard comparison](./results/planner_rule_based_guard_hybrid_game2.json)
- [World-model metrics](./results/uniform_ce_all_e30_game2_guard_channels_local_check.json)
- [Reward-head metrics](./results/patrol_ceiling_and_heads_game2_local_check.json)

## Sampled patrol and rule-based guard follow-up

The position-based caught/exit logic was already in place: with `detector="rule"`, a predicted
player cell overlapping any guard is caught (checked before exit); a player cell equal to the exit
is a success. The termination head is not used for these terminal decisions. Before this follow-up,
however, the chaser position in that check was still learned unless `chaser_expert=True`.

The sampled-patrol experiment added an opt-in `patrol_samples=8` option. On each patrol-move tick,
it samples eight next patrol positions from the game's rules using independent `env.clone()` futures;
on other ticks, patrol positions remain unchanged. Scores are averaged across the futures. The
player and reward predictions remain model-based. This alone changed success from 50.0% to 51.7%
and patrol-caused losses from 9 to 3, while chaser-caused losses remained 141-142. The paired success
difference was not significant (`p = 0.180`). (source:
[`planner_sampled_patrol_game2.json`](./results/planner_sampled_patrol_game2.json))

The combined variant `world_model+rule+sampled_patrol+chaser_expert` uses sampled exact patrol
positions and `predict_chasers()` for exact chaser positions, then applies the same position-rule
caught/exit checks. The player and non-terminal reward are still predicted by the learned models.
It reuses the ordinary world-model planner's weights (`alpha=0.05`, `beta=0.25`, `alpha_c=0.0`);
there was no retuning or retraining.

All four variants were evaluated in one run on the same 100 seeds per level (10,000-10,099):

| Planner | Success overall | Level 1 | Level 2 | Level 3 | Caught | Timeout | Mean return | Mean steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Learned chaser + learned patrol | 50.0% | 96% | 25% | 29% | 50.0% | 0.0% | 2.64 | 26.3 |
| Exact chaser + learned patrol | 78.3% | 96% | 60% | 79% | 10.7% | 11.0% | 8.69 | 61.2 |
| Learned chaser + sampled patrol | 51.7% | 98% | 26% | 31% | 48.3% | 0.0% | 3.00 | 27.6 |
| Exact chaser + sampled patrol | 81.3% | 98% | 63% | 83% | 7.7% | 11.0% | 9.32 | 62.4 |

Across all three levels, the logged death causes for the exact-chaser planner changed from
19 patrol / 13 chaser to 12 patrol / 11 chaser after adding sampled patrols; both versions had
33 timeouts. The earlier chaser-only report counted Level 2-3 patrol losses separately (5 for the
learned-chaser baseline, 15 for the exact-chaser version); the current all-level totals also include
Level 1 patrol losses. In the paired comparison of the combined hybrid against exact-chaser-only,
the combined version won 12 games that the chaser-only version lost, while the reverse happened
in 3 games (`p = 0.035`). Mean return increased by 0.62 (`p = 0.021`). This is a small additional
gain on reused evaluation seeds, not an independent confirmation; the cautious behavior and 11%
timeout rate remain.
(source: [`planner_rule_based_guard_hybrid_game2.json`](./results/planner_rule_based_guard_hybrid_game2.json))

The combined option is an explicit hybrid, not a pure learned world-model planner. It does not
change the training data or implement PoE-World.

## Step 3: training on planner-visited states

The next experiment targeted the observed coverage gap without adding a rule-based chaser to the
planner. The baseline `world_model+rule` planner generated both training and evaluation states. It
used the existing world model and reward head, the existing tuned parameters, and no chaser expert
or sampled patrol futures.

### Data collection

[learning/collect_planner_game2_data.py](./learning/collect_planner_game2_data.py) records the
baseline planner's real action transitions throughout each episode. At states where the chaser is
within Manhattan distance 3, it also clones the environment and records the outcomes of all five
candidate actions. Duplicate counterfactual transitions are capped at three; the actual actions are
retained. This gives the model supervised examples for alternatives it might score at dangerous
states.

The data is kept separate from the supplied files:

| File | Contents |
|---|---|
| `transitions_game2_planner_aug.pkl` | 53,879 augmentation records: 14,379 actual planner transitions and 39,500 near-chaser counterfactuals |
| `transitions_game2_planner_augmented_train.pkl` | Original 479,036 training records plus the augmentation: 532,915 total |
| `transitions_game2_planner_eval.pkl` | 6,636 actual transitions from held-out baseline-planner episodes; no counterfactual branches and never used for training |

Training collection used Levels 2–3, 200 episodes per level on seeds 20,000–20,199. It visited
9,335 near-chaser states; 7,175 duplicate counterfactuals were skipped. The episodes ended in 299
catches, 100 successes, and 1 timeout. The independent planner-visited evaluation used seeds
11,000–11,099, 100 episodes per level. Of its 6,636 decisions, 4,051 (61.0%) were made within
three cells of the chaser. The collector checks that these seeds do not overlap the original train
or evaluation seed ranges. Original training and evaluation files were not modified.

### Model and prediction results

The new model is `uniform_ce_all_e30_game2_planner_aug`, trained on the merged file with the same
architecture and settings as the previous model: `ce_all`, 30 epochs, batch size 256, learning
rate 0.001, and seed 0. The reward head was not retrained.

On the original 52,517-transition evaluation set, overall chaser accuracy was 99.62% versus 99.57%
for the original model; critical-transition accuracy was 98.52% versus 98.26%. Player, patrol, and
patrol-target accuracy remained essentially unchanged.

The more relevant held-out planner-visited results were:

| Chaser-position measure | Original model | Planner-augmented model |
|---|---:|---:|
| All 6,636 planner decisions | 96.81% (6,424/6,636) | 99.52% (6,604/6,636) |
| Decisions with chaser distance <= 3 | 95.38% (3,864/4,051) | 99.78% (4,042/4,051) |
| Near-chaser decisions where the chaser actually moved | 86.25% (1,129/1,309) | 99.69% (1,305/1,309) |
| Decisions with chaser distance > 3 | 99.03% (2,560/2,585) | 99.11% (2,562/2,585) |

Accuracy here uses the same exact-set chaser-position metric as the existing evaluator. The
near/moving subsets are computed from each record's before/after chaser positions. This is direct
evidence that the augmentation addressed the intended direction-of-movement error on states the
baseline planner actually visits.

### Planner outcome on fresh matched seeds

Both models were evaluated with the same unchanged planner parameters on seeds 11,000–11,099,
100 episodes per level:

| Planner model | Overall success | Level 1 | Level 2 | Level 3 | Caught | Timeout | Mean return |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original world model | 50.0% | 99% | 21% | 30% | 50.0% | 0.0% | 2.49 |
| Planner-augmented model | 78.7% | 99% | 59% | 78% | 13.3% | 8.0% | 8.68 |

The paired comparison found 87 games won only by the augmented model versus 1 won only by the
original (`p = 5.75e-25`). Mean return increased by 6.19 (`p = 2.10e-15`). Chaser-caused losses
fell from 142 to 27; the augmented planner had 24 timeouts, mostly on Level 2 (23/100 episodes).
This is a clear success-rate gain on this fresh seed range, with a caution/timeout tradeoff.

One notable side effect: the already-weak `chaser_target` auxiliary channel regressed further.
Its specificity on the original evaluation set fell from 33.27% to 2.70%; on planner-visited data
it fell from 20.98% to 0%. The current depth-one planner scores chaser positions, not this target
channel, but the result matters if the model is later used for multi-step rollouts.

These are still results from one training seed and one held-out seed range. The 100 episodes per
level do not represent 100 distinct map layouts, and the paired sign tests do not measure
training-seed variation. The evidence supports continuing with this augmentation, not claiming
generalization to new levels or a final solution.

Reports and reproducible outputs:

- [Original held-out channel report](./results/uniform_ce_all_e30_game2_planner_aug_eval_original_guard_channels.json)
- [Planner-visited channel report](./results/uniform_ce_all_e30_game2_planner_aug_eval_planner_visits_guard_channels.json)
- [Original-model planner run](./results/planner_game2_planner_aug_baseline_eval.json)
- [Augmented-model planner run](./results/planner_game2_planner_aug_model_eval.json)

## Step 4: retuning planner cautiousness

The planner-augmented model improved success with the old parameters but timed out in 8.7% of the
fresh-seed test games. To check whether that was partly a parameter mismatch, only the augmented
model's planner parameters were tuned; neither the model nor reward head was retrained.

The existing grid was used unchanged: alpha fixed at 0.05, beta in {0, 0.25, 0.5}, and alpha_c
in {0, 0.05, 0.1}. Tuning used new validation seeds 12,000–12,029, 30 episodes per level. The
existing selection rule (highest success, then highest return, then smaller beta and alpha_c)
selected `beta=0.25`, `alpha_c=0.05`. On validation, this combination had 88.9% success, 2.2%
timeouts, and mean return 13.03. The previous parameter set was `beta=0.25`, `alpha_c=0.0`.

All three configurations were then compared on the same untouched seeds 13,000–13,099,
100 episodes per level:

| Model and planner parameters | Overall success | Level 1 | Level 2 | Level 3 | Caught | Timeout | Mean return |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original model, original parameters | 53.0% | 96% | 33% | 30% | 46.7% | 0.3% | 3.03 |
| Augmented model, original parameters | 77.7% | 96% | 59% | 78% | 13.7% | 8.7% | 8.38 |
| Augmented model, retuned parameters | 86.7% | 96% | 85% | 79% | 12.7% | 0.7% | 12.50 |

Compared with the augmented model using its old parameters, retuning gave 51 wins unique to the
retuned planner versus 24 unique to the old-parameter planner (`p = 0.00244`); mean return rose by
4.12 (`p = 7.12e-28`). Compared with the original model and parameters, the retuned planner had
113 unique wins versus 12 (`p = 9.25e-22`) and mean return was 9.47 higher (`p = 5.29e-40`).
Chaser-caused losses fell from 130 to 20. The tuned planner still had two timeouts total.

This supports the idea that the augmented model can be used more effectively after retuning, and
the timeout cost largely disappeared on this test range. It is not evidence of new-map
generalization: all tests used the same three maps, and only one world-model training seed was
tested. Do not select more parameters against the 13,000 test seeds.

Results:

- [Selected validation parameters](./results/planner_params_game_world_model_planner_aug.json)
- [Fresh-seed original-model baseline](./results/planner_game2_tuning_fresh_baseline.json)
- [Fresh-seed augmented model with old parameters](./results/planner_game2_tuning_fresh_aug_original_params.json)
- [Fresh-seed augmented model with retuned parameters](./results/planner_game2_tuning_fresh_aug_tuned_params.json)

## Tests and reproduction

From the `maze_world` directory:

```powershell
python -m pytest learning/test_chaser_expert.py test_enviroment.py learning/test_planner_game.py -q
python -m learning.evaluate_game2 --out-suffix _rerun2
python -m learning.run_planner_game --only world_model+rule world_model+rule+chaser_expert --out results/planner_chaser_expert_rerun2.json
python -m learning.run_planner_game --only world_model+rule world_model+rule+chaser_expert world_model+rule+sampled_patrol world_model+rule+sampled_patrol+chaser_expert --patrol-samples 8 --out results/planner_rule_based_guard_hybrid_game2.json
python -m learning.collect_planner_game2_data
python -m learning.world_model --variant uniform_ce_all_e30_game2_planner_aug --data transitions_game2_planner_augmented_train.pkl --epochs 30 --lr 0.001 --batch-size 256 --hidden-size 256 --loss ce_all --seed 0
python -m learning.evaluate_world_model --variant uniform_ce_all_e30_game2_planner_aug --eval-data transitions_game2_eval.pkl --guard-channels --compare-variant uniform_ce_all_e30_game2 --out uniform_ce_all_e30_game2_planner_aug_eval_original_guard_channels.json
python -m learning.evaluate_world_model --variant uniform_ce_all_e30_game2_planner_aug --eval-data transitions_game2_planner_eval.pkl --guard-channels --compare-variant uniform_ce_all_e30_game2 --out uniform_ce_all_e30_game2_planner_aug_eval_planner_visits_guard_channels.json
python -m learning.run_planner_game --only world_model+rule --episodes 100 --eval-start 11000 --world uniform_ce_all_e30_game2 --out results/planner_game2_planner_aug_baseline_eval.json
python -m learning.run_planner_game --only world_model+rule --episodes 100 --eval-start 11000 --world uniform_ce_all_e30_game2_planner_aug --out results/planner_game2_planner_aug_model_eval.json
python -m learning.tune_planner_game --only world_model --world uniform_ce_all_e30_game2_planner_aug --reward reward_done_v2_game2 --episodes 30 --validation-start 12000 --out results/planner_params_game_world_model_planner_aug.json
python -m learning.run_planner_game --only world_model+rule --episodes 100 --eval-start 13000 --world uniform_ce_all_e30_game2 --params results/planner_params_game.json --out results/planner_game2_tuning_fresh_baseline.json
python -m learning.run_planner_game --only world_model+rule --episodes 100 --eval-start 13000 --world uniform_ce_all_e30_game2_planner_aug --params results/planner_params_game.json --out results/planner_game2_tuning_fresh_aug_original_params.json
python -m learning.run_planner_game --only world_model+rule --episodes 100 --eval-start 13000 --world uniform_ce_all_e30_game2_planner_aug --params results/planner_params_game_world_model_planner_aug.json results/planner_params_game.json --out results/planner_game2_tuning_fresh_aug_tuned_params.json
python -m pytest learning -q
```

The original focused chaser-expert test command passed **33 tests**. After adding the sampled-patrol
and combined-hybrid tests, `python -m pytest learning -q` passed **30 tests**. The planner-data and
sparse-evaluation focused tests also pass. The collector and trainer refuse to overwrite existing
data files and model weights; choose new output names and a new model variant for another run.

To retrain, use new variant names because the existing saved weights are protected from
overwriting. Retraining was not necessary for the results above.

## Worktree state

The transition pickle files and model weights are local and ignored by Git. The expert, planner
integration, planner-data collector, evaluation updates, tests, `.gitignore` adjustment, reports,
and result JSON files have not been committed.
