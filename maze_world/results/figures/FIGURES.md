# Figures

Drawn only from saved JSON files by `learning/make_figures.py` (`python -m learning.make_figures`, run from `maze_world/`). 200 dpi PNGs. The partner's Q-learning figures stay in `learning/results/`.

- `agents_success_by_level.png`: Success rate per level for random, A*, Q-learning, the true-dynamics planner and the uniform and weighted world-model planners (detector rule); Q-learning comes from the second file, the rest from the first. Source: `planner_depth1.json`, `planner_depth1_qlearning_all_levels.json`.
- `world_model_planner_deaths.png`: How the uniform world-model planner's 100 games per level ended (per-episode records): won, lost to a patrol, lost to a chaser. Source: `planner_depth1.json`.
- `one_step_accuracy.png`: One-step accuracy of the uniform world model for player, patrol, patrol target and chaser, all vs critical transitions. Source: `uniform_ce_all_e30_guard_channels.json`.
- `multistep_accuracy.png`: Accuracy against steps ahead (k = 1..10) for player, patrol and chaser, uniform and weighted world models. Source: `multistep_error.json`.
- `caught_detectors.png`: Recall of 'caught' and number of false alarms for the v1 head, the v2 head, the collision rule and v2 OR rule. Source: `reward_done_v2_comparison.json`.
- `weighting_comparison.png`: Uniform vs critical-weighted world model: one-step accuracy on critical transitions and planner success per level. Source: `uniform_ce_all_e30_guard_channels.json`, `critical3_ce_all_e30_guard_channels.json`, `planner_depth1.json`.
- `tempo_value_comparison.png`: Uniform vs TEMPO-inspired value-difference model: one-step accuracy on critical transitions and planner success per level. Source: `uniform_ce_all_e30_guard_channels.json`, `tempo_vdiff_ce_all_e30_guard_channels.json`, `planner_depth1.json`, `planner_depth1_tempo_vdiff.json`.
- `tempo_beta_comparison.png`: TEMPO planner success at beta 0 vs beta 0.25 by level, plus all planners at beta 0.25. Source: `planner_beta_tempo_vdiff_search.json`, `planner_depth1_tempo_beta.json`.
- `multistep_error_chaser_mix.png`: Player, patrol and chaser accuracy for k=1..10 for the uniform and chaser-mixed models. Source: `multistep_error_chaser_mix.json`.
- `generalization.png`: Held-out vs full world model for both folds (The Gauntlet and The Courtyard left out): player and patrol accuracy and planner success. Source: `generalization_holdout2.json`, `generalization_holdout0.json`.

Colours are fixed per agent: random grey, A* orange, Q-learning green, true-dynamics planner dark blue, uniform world model sky blue, critical-weighted world model vermilion, beta-zero TEMPO planner grey, TEMPO value-difference model muted purple, held-out world model reddish purple.
