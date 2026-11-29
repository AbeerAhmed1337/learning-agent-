# Q-learning v2 figures

Drawn only from saved JSON files; nothing recomputed. Game: v2: patrol random p = 0.2, coin reward 2.0. Colours: v2-trained Q green, v1-trained Q reddish purple, A* orange, random grey.

## q_v2_learning_curves.png
- Shows: Validation success (30 validation seeds) against training episodes, one panel per level; the 90% line and where it is sustained.
- Source fields: v2 level JSON: histories[].eval_episode, eval_success, eval_env_steps; summary.json: levels[n].per_agent_seed[].steps_to_90pct_success (cross-check of the marker).
- Caveat: Level 1 has 3 agent seeds (mean and min-max); Levels 2 and 3 have 1 seed each. The v2 episode budget is 3x the v1 budget (9,000 / 90,000 / 240,000 episodes).

## q_v2_sample_efficiency.png
- Shows: Environment steps to a stable 90% validation success per level, v1 (partner) against v2.
- Source fields: v1: learning/results/q_learning_level{n}.json summary.steps_to_90pct_success; v2: summary.json levels[n].per_agent_seed[].steps_to_90pct_success.
- Caveat: Steps are environment steps (all training episodes added up), not episodes. v2 has 3 seeds on Level 1 but 1 seed on Levels 2 and 3, so no spread is shown there. The v2 episode budget is 3x the v1 budget, and the two games differ, so this is not a like-for-like speed comparison. Validation seeds are the same; v1 used 50 test seeds, v2 100 (not used here).

## q_v2_agents_comparison.png
- Shows: Success, caught and timeout rate per level for the v2-trained Q agent, the v1-trained Q agent, A* and the random agent, all on the v2 game.
- Source fields: summary.json levels[n].mean_over_agent_seeds.{success,caught,timeout}_rate; levels[n].extra_rows.{v1_trained_q_on_v2,astar,random}.*_rate; per_agent_seed[].test.episodes and extra_rows.*.episodes for the episode count.
- Caveat: 100 test episodes per agent and level, so one episode is 1 percentage point. Level 1 v2-trained Q is a mean over 3 agent seeds, Levels 2 and 3 are 1 seed. The v1-trained row is the partner's saved best agent per level. The v2 episode budget was 3x the v1 budget.

## q_v2_v1_vs_v2_game.png
- Shows: Test success of the v1-trained Q agent on the v1 game, the same kind of agent on the v2 game, and the v2-trained agent on the v2 game.
- Source fields: v1: learning/results/q_learning_level{n}.json histories[].test.success_rate (mean over the 3 seeds) and test.episodes; v2: summary.json levels[n].extra_rows.v1_trained_q_on_v2.success_rate and mean_over_agent_seeds.success_rate.
- Caveat: The v1 bar is the mean over the partner's 3 training seeds (50 test episodes each; all three seeds scored 100% on every level); the v2 bars use 100 test episodes (seeds 10,000-10,099, which include the v1 test seeds 10,000-10,049). The v1 JSON does not say which seed is the saved best agent, so the middle bar (the saved best agent on v2) is compared with the mean of all 3 seeds. Level 1 v2-trained is a mean over 3 seeds, Levels 2 and 3 one seed.

## q_v2_behaviour.png
- Shows: Mean return, mean coins collected and mean steps per level for the v2-trained agent on v2, and (coins, steps) of the v1-trained agents on v1.
- Source fields: v2: summary.json levels[n].mean_over_agent_seeds.{mean_reward,mean_coins,mean_steps}; v1: learning/results/q_learning_level{n}.json histories[].test.{mean_coins,mean_steps} (mean over 3 seeds).
- Caveat: A coin is worth 2.0 on v2 and 1.0 on v1, so returns are not comparable and the v1 return is left out. Steps and coins are counted over all test episodes (successes and failures) and failed episodes end early. v1 used 50 test episodes per seed, v2 100. Level 1 v2 is a mean over 3 seeds, Levels 2 and 3 one seed.

## q_v2_table_size.png
- Shows: Left: Q-table size per level, v1 against v2. Right: share of test decisions taken in states that are not in the Q-table, for the v2-trained agent and for the v1-trained agent, both on the v2 game.
- Source fields: v1: learning/results/q_learning_level{n}.json summary.q_table_sizes; v2: summary.json levels[n].per_agent_seed[].q_table_size and per_agent_seed[].test.{unseen_state_decisions,decisions}; levels[n].extra_rows.v1_trained_q_on_v2.{unseen_state_decisions,decisions}.
- Caveat: The v1 JSON does not contain unseen-state counts, so there is no v1-on-v1 value (not estimated). The v2 tables come from a 3x larger episode budget and a stochastic game, so a larger table is expected. 1 seed on Levels 2 and 3. A missing state makes the agent play UP.
