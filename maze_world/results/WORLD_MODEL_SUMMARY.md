# World Model: What We Did and What We Found

Written for a student who did not follow the code line by line.
Status as of 2026-11-18. All numbers come from files in `maze_world/results/`.

**Short version.** We trained a small neural network to predict the next game state from the current state and an action. The first version learned nothing useful: it just copied the player's position. Switching the loss function fixed the player. A second loss (`ce_all`) fixed the patrol guards. The chaser guard is still worse than "assume nothing changes", and the model has not learned the chaser's target cell. The critical-event weighting experiment (the TEMPO idea) has **not** been run yet.

---

## 1. Pipeline overview

1. **Collect data.** A random player plays many episodes. Every step is logged as one record: observation, action, next observation, reward, and a `critical` flag.
   File: `env_utils.py`, function `collect_transitions`.
   Saved with `save_transitions` to `transitions_uniform.pkl` (training, seeds 0–1499) and `transitions_eval.pkl` (held-out, seeds 10000–10299).
2. **Encode the state.** The raw observation (player position, coin list, guard states, tick counter) becomes 9 grids of 10×10 plus a 15-number tick vector.
   File: `env_utils.py`, function `encode_observation`, then `flatten_state` makes it one long vector.
3. **Build the dataset.** For each record, X = encoded state + action. Y = the encoded *next* state, keeping only the 7 channels that can change.
   File: `learning/world_model.py`, function `build_dataset`.
4. **The model.** A small network maps X (920 numbers) to Y (700 numbers).
   File: `learning/world_model.py`, class `WorldModel`.
5. **Train.** Adam optimizer, 10 epochs, batch size 256, learning rate 0.001.
   File: `learning/world_model.py`, functions `sample_losses` (the loss) and `train`. Run with `python -m learning.world_model --variant NAME --loss TYPE`.
6. **Evaluate.** Compare predictions with the true next state on held-out games, and compare against a "nothing changes" baseline.
   File: `learning/evaluate_world_model.py`, functions `load_eval_records`, `player_channel_accuracy`, `stay_put_baseline`, `guard_channel_report`, `chaser_target_diagnostics`.
7. **Save results.** One JSON per run, weights named per run.
   File: `learning/results_io.py`.

Dataset facts: 150,445 training transitions (Level 0: 77,883; Level 1: 35,700; Level 2: 36,862). 11.8% are critical. The eval set has 30,230 transitions, of which 3,587 (11.9%) are critical.

**"Critical"** (defined by `env_utils.is_critical`): after the step, a guard is within 2 cells of the player, or a chaser just detected the player, or the player was caught.

---

## 2. One concrete example

### Layout of the input X (920 numbers) — exact, from the code

| Positions in X | What it is |
|---|---|
| 0–899 | 9 grids × 100 cells. Cell number = row × 10 + column. Grid order: wall, exit, coin, player, patrol, patrol_dir, patrol_target, chaser, chaser_target |
| 900–914 | Tick phase: 15 numbers, exactly one is 1 (guards move on a repeating schedule) |
| 915–919 | The action: 5 numbers, exactly one is 1 |

### Layout of the target Y (700 numbers) — exact, from the code

Only the 7 channels that can change. Walls and the exit never move, so they are left out.

| Positions in Y | Channel | Meaning |
|---|---|---|
| 0–99 | coin | 1 where a coin remains |
| 100–199 | player | 1 on the player's next cell |
| 200–299 | patrol | number of patrol guards on the cell |
| 300–399 | patrol_dir | +1 / −1 walking direction of the patrol on that cell |
| 400–499 | patrol_target | 1 on the waypoint each patrol walks to next |
| 500–599 | chaser | number of chasers on the cell |
| 600–699 | chaser_target | memory_left / 12 on the cell where the chaser last saw the player (0 everywhere if it remembers nothing) |

### A real transition from `transitions_uniform.pkl`

> **NOT YET FILLED IN.** A real record has to be read from `transitions_uniform.pkl`, and that needs code to be run. A script that prints one is ready at
> `C:\Users\HP\AppData\Local\Temp\claude\1c89ac6549f7aea7\9864a24b-601f-47a1-8c16-23f9ca9666bf\scratchpad\show_example.py`.
> It picks the first critical Level 1 transition where the player actually moved.
> Run it from `maze_world/` with `$env:PYTHONPATH="."` set, then paste the output here.
> I did not invent an example, so this section stays empty until real output exists.

---

## 3. Model and loss

### Architecture

A plain "multi-layer perceptron" (a stack of fully connected layers):

```
920 inputs -> 256 -> ReLU -> 256 -> ReLU -> 700 outputs
```

ReLU means "replace negative numbers with zero". It lets the network learn curved relationships. The output is raw scores (called *logits*), not probabilities. There are no convolutions: the model does not know that neighbouring cells are neighbours, so it must learn each cell separately.

### The three loss types

A loss is a number saying how wrong the prediction is. Training pushes it down.

| Loss | Player channel | coin, patrol, patrol_target, chaser | patrol_dir, chaser_target |
|---|---|---|---|
| `mse` | MSE | MSE | MSE |
| `ce` | 100-way cross-entropy | MSE | MSE |
| `ce_all` | 100-way cross-entropy | BCE per cell | MSE |

- **MSE** (mean squared error): average of (prediction − truth)². In `mse` and `ce` it is averaged over all cells.
- **Cross-entropy, 100-way:** treats "which of the 100 cells will the player be in?" as a multiple-choice question with exactly one right answer. The model must put its highest score on the right cell.
- **BCE** (binary cross-entropy, applied per cell): treats every cell as a separate yes/no question ("is a patrol here?"). It is used because a channel can have more than one active cell (Level 2 has two patrols).
- **MSE for patrol_dir and chaser_target:** these hold values like −1/+1 or fractions such as 5/12, not yes/no, so BCE does not fit.

**Why `mse` failed.** Almost every cell in Y is 0 (99 of 100 cells). Averaging over all of them makes "predict zeros, copy the current position" a cheap, low-loss answer, and the model never needed to learn what the action does.

**A design choice you should know about.** In `ce_all`, BCE and MSE are *summed* over cells instead of averaged. Averaging would again dilute the few active cells. This makes `ce_all` losses larger numbers than `ce` losses, so their values cannot be compared directly.

### The `weights` argument

`train()` accepts an optional list with one number per training record. Each record's loss is multiplied by its number before averaging. A record with weight 3 counts three times as much as one with weight 1. It is meant for the critical-event experiment (for example weight 3 for critical records). **It is currently unused:** `--critical-weight` defaults to 1.0, so no weights are passed and every record counts equally.

---

## 4. History of what we tried

Evaluation sets: row 1 was measured on the **training** set. Rows 2–4 use the **held-out** eval set (seeds 10000+). "Baseline" = predict that the channel does not change. All numbers are "exact match" per transition (see section 5).

| # | Model | Player (model / baseline) | Patrol | Patrol target | Chaser | Chaser target cell |
|---|---|---|---|---|---|---|
| 1 | `mse` (flat MSE) | 47.3% overall. L0 42.0 / 41.8, L1 52.8 / 52.8, L2 53.3 / 53.3 | not measured | not measured | not measured | not measured |
| 2 | `ce` (player CE, rest MSE-mean) | **100.0% / 46.0%** (0 errors of 30,230) | **42.4% / 80.5%** (17,427 errors) | 92.2% / 92.5% | 86.4% / 94.9% (1,898 errors) | 44.0% / 50.0% |
| 3 | `ce_all` | 96.3% / 46.0% (1,132 errors) | **96.9% / 80.5%** (924 errors) | **99.2% / 92.5%** (235 errors) | 92.9% / 94.9% (993 errors; baseline has 711) | 44.8% / 50.0% |

### Row 1 in words (`mse`)

Per-level model accuracy equalled the stay-put baseline almost exactly (42.0 vs 41.8, 52.8 vs 52.8, 53.3 vs 53.3). The model had learned to copy the player's position and ignore the action. The training loss (0.0012) looked healthy, which hid this. Level 0 looked "worst" only because the random player is blocked least often there, so copying scores lowest.

A model trained on Level 0 alone scored 49.6%, so mixing levels was **not** the cause.

### Row 2 in words (`ce`)

Cross-entropy on the player channel fixed the player completely. But the other channels were still MSE-mean, and the patrol channel became far *worse* than doing nothing (42% vs 80%). The model only learned the player.

### Row 3 in words (`ce_all`)

Patrol and patrol_target now beat the baseline clearly. The chaser is still below the baseline. The player got *worse* than row 2 (96.3% instead of 100%).

### Detail for `ce_all` (held-out, per level, all transitions)

| Channel | Level 0 | Level 1 | Level 2 |
|---|---|---|---|
| player (model / baseline) | 95.3 / 41.2 | 97.5 / 50.8 | 97.2 / 52.0 |
| patrol | 99.9 / 80.3 | 99.2 / 80.7 | **88.3** / 80.7 |
| patrol_target | 99.96 / 92.3 | 99.9 / 95.7 | 97.0 / 90.1 |
| chaser | n/a | 92.9 / 94.6 | 92.9 / 95.2 |
| chaser_target_cell | n/a | 46.6 / 49.5 | 43.0 / 50.5 |

### Critical vs non-critical gap, before (`ce`) and after (`ce_all`)

Gap = non-critical accuracy minus critical accuracy, in percentage points. The baseline column shows how much of the gap is just "critical moments involve more movement".

| Channel | `ce`: critical / non-crit / gap | `ce_all`: critical / non-crit / gap | Baseline: critical / non-crit / gap |
|---|---|---|---|
| player | 100.0 / 100.0 / 0.0 | 86.0 / 97.6 / **11.6** | 38.6 / 47.0 / 8.4 |
| patrol | 26.9 / 44.4 / 17.5 | 94.1 / 97.3 / **3.2** | 80.1 / 80.5 / 0.4 |
| patrol_target | 90.4 / 92.5 / 2.1 | 98.3 / 99.4 / **1.1** | 91.0 / 92.7 / 1.7 |
| chaser | 56.5 / 92.7 / 36.2 | 76.5 / 96.3 / **19.8** | 82.2 / 97.6 / 15.4 |
| chaser_target_cell | 45.6 / 41.9 / −3.7 | 45.2 / 44.4 / −0.8 | 49.2 / 51.0 / 1.8 |

Error counts for `ce_all`, critical / non-critical: player 501 of 3,587 / 631 of 26,643; patrol 212 / 712; patrol_target 62 / 173; chaser 568 of 2,422 / 425 of 11,577 (baseline errors: 431 / 280).

**Does the critical gap still exist?** Yes, on the player and the chaser, and it is larger than the baseline's own gap for every channel (player 11.6 vs 8.4, patrol 3.2 vs 0.4, chaser 19.8 vs 15.4). The patrol and patrol_target gaps are small. The largest single weak spot is the **player on Level 0 critical transitions: 73.0% (851 of 1,165 correct, 314 errors)**, compared with 93.4% on Level 1 and 91.2% on Level 2.

---

## 5. Evaluation: what every metric means

All metrics are measured on the held-out eval set: 300 random-policy episodes (100 per level), seeds 10000–10299, 30,230 transitions. Training used seeds 0–1499, so these games were never seen.

- **Model %.** Out of all transitions in the group, the percentage where the model's prediction exactly matches the true next state for that channel. "Exactly" means any single wrong cell counts the whole transition as wrong.
- **No-change baseline %.** The same score, but using the *current* state as the prediction of the next state ("nothing moves"). It shows how much a model gains over doing nothing. A model below its baseline has learned nothing useful for that channel.
- **Player.** The model's highest-scoring cell must equal the true next player cell.
- **Patrol, patrol_target, chaser.** Exact **set** match. Let *k* be the number of cells that are occupied in the true next state. The predicted set is the model's *k* highest-scoring cells. It counts as right only if it equals the true set. This gives the model the true *k* for free, so it is slightly generous.
- **chaser_target_presence.** Is there a chaser target at all? The model says "yes" if its biggest output cell is above 0.042 (half the smallest real value, 1/12). It is right if that matches whether a target really exists.
- **chaser_target_cell.** Only samples where a target truly exists. Right if the model's highest-scoring cell is the true target cell.
- **Critical / non-critical split.** The same metrics computed separately on records flagged `critical` and on the rest. Always check `n`, because the critical group is small (3,587 of 30,230, and only 2,422 of the 13,999 chaser samples on Levels 1–2).
- **Chaser metrics** cover Levels 1 and 2 only (Level 0 has no chaser).

Why exact match is harsh: an almost-right prediction scores the same as a totally wrong one.

---

## 6. Files and variants

**`maze_world/results/`**

| File | What it is |
|---|---|
| `uniform_mse.json` | Hand backfilled from console output: flat MSE run, evaluated on the *training* set. No weights exist for it (they were overwritten). Overall stay-put baseline not recorded. |
| `uniform_ce.json` | Hand backfilled for the `ce` run: held-out player accuracy rounded to 100.0%, per-epoch losses. Its `weights_file` field says `world_model_uniform_ce.pth`, **but the file on disk is still named `world_model_uniform.pth`** (not renamed yet). |
| `uniform_ce_guard_channels.json` | Fresh evaluation of the `ce` model on all channels with the fixed metrics, held-out set. Model file: `world_model_uniform.pth`. |
| `uniform_ce_all.json` | Training record of the `ce_all` run: hyperparameters, dataset, 10 epoch losses (18.95 → 1.43). |
| `uniform_ce_all_guard_channels.json` | Evaluation of the `ce_all` model on all channels, held-out set. Model file: `world_model_uniform_ce_all.pth`. |
| `WORLD_MODEL_SUMMARY.md` | This file. |

**Weights in `maze_world/`**

| File | Run |
|---|---|
| `world_model_uniform.pth` | the `ce` run (player cross-entropy, other channels MSE). Despite the name it is not the original MSE model. |
| `world_model_uniform_ce_all.pth` | the `ce_all` run |

**Data in `maze_world/`:** `transitions_uniform.pkl` (training), `transitions_eval.pkl` (held-out).

There is no saved model for the original flat-MSE run.

---

## 7. Open problems and uncertainty

### (a) Verified: directly shown by results files

1. **`ce_all` is still far from converged.** Training loss went 18.95, 7.99, 5.29, 4.20, 3.53, 2.91, 2.39, 2.00, 1.67, 1.43, and was still dropping by about 15% per epoch at epoch 10. All `ce_all` numbers describe an under-trained model.
2. **Capacity is not what limits the player.** The same architecture and data reached 100% (0 errors in 30,230) on the player under `ce`. So the drop to 96.3% under `ce_all` is not a limit of the network.
3. **The model beats the baseline on patrol (96.9 vs 80.5) and patrol_target (99.2 vs 92.5)** but **not on the chaser (92.9 vs 94.9; 993 errors vs 711)**, and the gap is worst on critical transitions (76.5 vs 82.2).
4. **The patrol on Level 2 is the weakest patrol result:** 88.3% (855 errors of 7,334), 7.6 points above its baseline. It is the only level with two patrols.
5. **`chaser_target_presence` is a broken measurement, not just a weak model.** The model's correct count is exactly 2,140 in both models, which is exactly the number of samples that have a target. So the model said "target present" on every single sample, and scored only on the 15.3% of samples that really have one. The 0.042 threshold sits below the noise level of the chaser_target output. The two models producing identical presence counts shows the number says nothing about either model. Treat this metric as unusable until it is redesigned.
6. **chaser_target_cell is below the baseline in every row** (44.8% vs 50.0% overall). On the 2,140 samples that have a target, the model does worse than "the target stays where it was". So the model has not learned the chaser's target cell, in either model.
7. **The `weights` option has never been used in a training run.** No critical-weighting result exists yet.

### (b) Only reasoned about, not verified by running code

1. **Why player accuracy fell from 100% to 96% under `ce_all`.** Best guess: the summed loss starts around 19 and the player term is only one part of it. The other channels compete for the same 10 epochs, and the loss was still falling. This would be consistent with finding 1, but I have not tested it. Training longer or re-balancing the loss terms would test it.
2. **Why the player on Level 0 critical transitions is so poor (73.0%).** I do not know. Level 0 has only a patrol guard, and the other levels are much better (93.4%, 91.2%). I have not checked what happens to the player's position in Level 0 critical transitions, for example when the player is caught.
3. **Why the chaser is below the baseline.** The chaser probably moves only on some ticks, so "nothing changes" is right most of the time, and the model has to learn from the tick phase when it moves. I have not checked this against `CHASER_MOVE_EVERY` or looked at the errors.
4. **Why the model's chaser_target output is noisy.** The most likely explanation is that the MSE-trained output has small non-zero values on empty cells, which is consistent with finding 5. The detailed diagnostic numbers that `chaser_target_diagnostics` prints are not saved to any file, so I have not seen them.
5. **Whether the critical gap reflects model weakness or just harder transitions.** The baseline also scores lower on critical transitions, so some of the gap is simply more things changing. The model's gap is larger than the baseline's on every channel, which suggests a real model weakness, but the amount cannot be separated cleanly.
6. **Whether any results transfer to a real policy.** All data comes from a random player. A trained agent visits different states, so these accuracies may not hold.

### What I would do next

1. Train `ce_all` for more epochs (the loss was still falling) and check whether player, chaser, and the critical gap improve.
2. Replace `chaser_target_presence` with a metric that cannot be gamed by always answering "present".
3. Run the critical-weighting experiment (for example `--critical-weight 3`) only after the baseline model is trustworthy, and compare on the same eval set.
4. Rename `world_model_uniform.pth` to `world_model_uniform_ce.pth` so file names match the JSON.
5. Fill in section 2 with a real transition.
