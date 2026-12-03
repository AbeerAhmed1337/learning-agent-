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
