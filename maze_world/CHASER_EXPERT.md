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
  predicted chaser cells. The learned predictions for the player and patrols, and the learned
  reward/termination heads, remain in use.
- [learning/run_planner_game.py](./learning/run_planner_game.py) exposes the variant as
  `world_model+rule+chaser_expert`. It uses the same tuned parameters as `world_model+rule`, so
  the comparison isolates the chaser-prediction change rather than also retuning the planner.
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
- [World-model metrics](./results/uniform_ce_all_e30_game2_guard_channels_local_check.json)
- [Reward-head metrics](./results/patrol_ceiling_and_heads_game2_local_check.json)

## Tests and reproduction

From the `maze_world` directory:

```powershell
python -m pytest learning/test_chaser_expert.py test_enviroment.py learning/test_planner_game.py -q
python -m learning.evaluate_game2 --out-suffix _rerun2
python -m learning.run_planner_game --only world_model+rule world_model+rule+chaser_expert --out results/planner_chaser_expert_rerun2.json
```

The focused test command passed **33 tests**. Evaluation scripts refuse to overwrite existing
result files; use a new suffix or output path for each rerun.

To retrain, use new variant names because the existing saved weights are protected from
overwriting. Retraining was not necessary for the results above.

## Worktree state

The dataset pickle files are local and ignored by Git. The expert, planner integration, tests,
`.gitignore` adjustment, and report outputs have not been committed.
