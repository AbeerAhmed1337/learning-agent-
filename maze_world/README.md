# Learning to Play by Imagining: Maze World

Maze World is a Python research project that studies how agents learn and plan in a dynamic maze environment.

The project implements:

- A playable Pygame environment
- Tabular Q-learning
- A* and random baselines
- A true-dynamics model-based planner
- A neural-network world model
- A learned reward and termination model
- A **Product of Experts (PoE)** modular world model inspired by **PoE-World** (Piriyakulkij et al., NeurIPS 2025)
- Depth-one planners that select actions by imagining future states

The main research question is whether a learned world model can improve decision-making by predicting future states, rewards, and guard movements.

## Table of Contents

1. [Project Summary](#project-summary)
2. [Features](#features)
3. [Research Implementations](#research-implementations)
4. [Repository Layout](#repository-layout)
5. [Requirements](#requirements)
6. [Installation](#installation)
7. [Run the Game](#run-the-game)
8. [Game Versions](#game-versions)
9. [Running the Tests](#running-the-tests)
10. [Training and Evaluating Agents](#training-and-evaluating-agents)
11. [Running the PoE-World Implementation](#running-the-poe-world-implementation)
12. [Data and Model Files](#data-and-model-files)
13. [Evaluation Protocol](#evaluation-protocol)
14. [Key Experimental Results](#key-experimental-results)
15. [Limitations](#limitations)
16. [Troubleshooting](#troubleshooting)
17. [Reproducibility Notes](#reproducibility-notes)

---

## Project Summary

The environment is a turn-based 2D maze. The player collects coins and reaches an exit while avoiding patrol guards and chasers.

The project compares several approaches:

| Agent | How it acts |
|---|---|
| Random | Chooses random actions |
| A* | Plans toward the exit without modeling guard motion |
| Q-learning | Learns a policy through interaction |
| True-dynamics planner | Uses the real environment to clone and score future states |
| MLP world-model planner | Predicts future states and rewards with trained neural networks |
| PoE world-model planner | Combines learned expert functions into one predictive model |

The PoE implementation represents player, patrol, and chaser movement with small Python expert functions. The experts are generated offline and combined using fitted weights. They are not called through an external LLM during gameplay.

---

## Features

- Three built-in 10x10 levels
- Additional 15x15 and 20x20 levels for generalization experiments
- Patrol guards with fixed routes
- Chaser guards with detection range and memory
- Stochastic patrol movement in game version v2
- Gymnasium-style `reset()` and `step()` interfaces
- Reproducible seeds
- Pygame interface and ASCII debugging support
- Environment cloning for imagined rollouts
- Tabular Q-learning training and evaluation
- MLP world-model and reward-model training
- Product of Experts fitting and evaluation
- Multi-step prediction-rollout measurement
- Agent comparison and paired episode comparisons
- Training curves and presentation figures

---

## Research Implementations

### 1. Maze Environment

The authoritative environment is implemented in `environment.py`.

An observation is a tuple containing:

```python
(
    player_position,
    remaining_coins,
    enemy_states,
    tick_phase,
)
```

There are five actions:

| Code | Action |
|---:|---|
| 0 | Move up |
| 1 | Move down |
| 2 | Move left |
| 3 | Move right |
| 4 | Wait |

The environment can be used directly:

```python
from environment import MazeEnv

env = MazeEnv(level_index=0, seed=42)
observation, info = env.reset()
observation, reward, terminated, truncated, info = env.step(3)
```

### 2. Q-learning

The Q-learning implementation uses a tabular state abstraction rather than the complete raw observation. It tracks the player's position, remaining coins, nearby guards, and relevant tick phase.

The v2 implementation uses:

- Coin reward: `2.0`
- Patrol random-step probability: `0.2`
- Training seeds below `5,000`
- Validation seeds `5,000-5,029`
- Final test seeds `10,000-10,099`

### 3. Neural World Models

The MLP world model uses a 920-element state-and-action input:

- 9 state channels encoded as 10x10 grids
- Auxiliary tick and state information
- A five-value action one-hot vector

It predicts future dynamic channels for:

- Remaining coins
- Player position
- Patrol positions
- Patrol direction
- Patrol target
- Chaser position
- Chaser target and memory

A separate reward/termination network predicts:

- Continue
- Reached exit
- Caught
- Discrete reward values present in the dataset

Timeout prediction is excluded because the observation does not contain the absolute step count required to identify it reliably.

### 4. Product of Experts

The PoE-World implementation follows:

\[
p(x \mid o,a)=\frac{1}{Z}\prod_i p_i(x \mid o,a)^{w_i}
\]

Here:

- `x` is the object's next position
- `o` is the current scene
- `a` is the action
- `p_i` is an expert prediction
- `w_i` is a fitted, non-negative expert weight

The implementation:

- Loads expert functions with a fixed Python API
- Evaluates them over transition data
- Fits weights with L-BFGS and an L1 penalty
- Prunes weights below `0.01`
- Supports local or all-walkable-cell prediction support
- Uses MAP decoding for player and sampled guard futures in the PoE planner

The PoE planner does not call `env.clone()` for guard predictions. It uses expert-produced distributions and samples guard futures.

---

## Repository Layout

```text
maze_world/
├── game.py                     Pygame game and human controls
├── environment.py              Authoritative game dynamics
├── game_config.py              Levels, rewards, actions, constants
├── env_utils.py                Observation encoding and transition helpers
├── evaluate.py                 Shared agent evaluation harness
├── version_args.py             v1/v2 command-line configuration
├── learning/
│   ├── q_learning.py           Tabular Q-learning implementation
│   ├── run_q_learning_v2.py    Q-learning v2 experiment runner
│   ├── astar_agent.py          A* and random agents
│   ├── world_model.py          MLP world model
│   ├── reward_model.py         Reward and termination model
│   ├── planner.py              Depth-one world-model planner
│   ├── true_planner.py         True-dynamics planning utilities
│   ├── collect_game2_data.py   Transition dataset collector
│   ├── evaluate_world_model.py World-model evaluation
│   └── run_planner_game.py     Agent comparison experiment
├── poe/
│   ├── framework.py            PoE fitting and evaluation framework
│   ├── objects.py              Scene and object abstraction
│   ├── simulator.py            PoE world-model simulator
│   ├── experts/                LLM-generated expert candidates
│   ├── run_fit.py              Fit expert weights
│   ├── tune_planner_phase1.py  Tune PoE planner parameters
│   ├── evaluate_fresh10.py     Unseen 10x10 generalization test
│   ├── evaluate_final10.py     Final 10x10 test
│   ├── evaluate_generalization.py
│   │                            Larger-map experiment
│   └── results/                JSON reports and figures
├── tests/                      Environment and component tests
├── results/                    MLP, planner, and Q-learning outputs
└── results_v2/                 v2 Q-learning outputs
```

Some large `.pkl`, `.pth`, and result files are generated locally and may not be stored in Git.

---

## Requirements

- Windows or another Python-capable operating system
- Python 3.10 or newer
- Pygame
- NumPy
- Matplotlib
- PyTorch

The repository virtual environment can be created with:

```text
pygame>=2.5.0
numpy>=1.24.0
matplotlib>=3.7.0
torch==2.15.0
```

Use a Python version compatible with the selected PyTorch build if the exact PyTorch version cannot be installed.

---

## Installation

Run setup commands from the repository root.

### 1. Create a virtual environment

```powershell
python -m venv .venv
```

### 2. Activate it

PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Command Prompt:

```bat
.venv\Scripts\activate.bat
```

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r maze_world\requirements.txt
```

If PowerShell blocks activation scripts:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

---

## Run the Game

Move into the project folder:

```powershell
cd maze_world
```

Run the default v1 game:

```powershell
python game.py
```

Run a specific v2 level:

```powershell
python game.py --version v2 --level "The Warrens"
```

Run a larger level:

```powershell
python game.py --version v2 --level "Fresh20x2x2"
python game.py --version v2 --level "Challenge20x3x3"
```

Use `python game.py --help` to list available levels and options.

### Controls

| Key | Action |
|---|---|
| Arrow keys or WASD | Move |
| Space | Wait |
| R | Restart |
| N | New seed |
| P | Pause |
| 1, 2, 3 | Select a built-in level |
| Escape | Quit |

---

## Game Versions

### v1

- Patrol movement is deterministic after reset
- Coin reward: `1.0`
- Patrol random-step probability: `0.0`

### v2

- Coin reward: `2.0`
- Patrol random-step probability: `0.2`
- The observation format remains unchanged
- Used for the main learned-agent comparisons

---

## Running the Tests

Run the unittest suite:

```powershell
cd maze_world
python -m unittest discover -s tests -v
```

Run pytest if installed:

```powershell
python -m pytest
```

Run PoE framework tests:

```powershell
python -m poe.test_framework
python -m poe.test_simulator
python -m poe.test_multistep_error
python -m poe.test_step5
```

Important tests cover movement, walls, coins, rewards, termination, environment cloning, world-model datasets, planners, PoE support, and weight fitting.

---

## Training and Evaluating Agents

Run all commands in this section from `maze_world/` with the virtual environment activated.

### Q-learning

```powershell
python -m learning.run_q_learning_v2
```

For a smoke test:

```powershell
python -m learning.run_q_learning_v2 `
  --levels 1 2 3 `
  --episodes-scale 0.002 `
  --agent-seeds 2 `
  --test-seeds 10 `
  --out-dir ..\scratch_q_results
```

Outputs include Q-table `.pkl` files, learning curves, and JSON summaries.

### Collect Transition Data

```powershell
python -m learning.collect_game2_data --train-only
```

This collects random play, targeted guard situations, and Q-agent trajectories.

### Train the MLP World Model

```powershell
python -m learning.world_model `
  --variant uniform_ce_all_e30_game2 `
  --data transitions_game2_train.pkl `
  --loss ce_all `
  --epochs 30 `
  --seed 0
```

Use `python -m learning.world_model --help` for the full argument list.

### Train the Reward Model

```powershell
python -m learning.reward_model `
  --variant reward_done_v2_game2 `
  --data transitions_game2_train.pkl `
  --class-weights `
  --reward-classes data `
  --epochs 30 `
  --seed 0
```

### Evaluate the World Model

```powershell
python -m learning.evaluate_world_model
python -m learning.evaluate_game2
```

### Tune and Run Planners

```powershell
python -m learning.tune_planner_game
python -m learning.run_planner_game
```

The comparison can include random, A*, Q-learning, true-dynamics, MLP world-model, chaser-expert, and sampled-patrol agents.

---

## Running the PoE-World Implementation

### Generate LLM Prompt Batches

```powershell
python -m poe.make_prompt_batches
```

This creates local prompt files. It does not contact or send data to an external model.

Review candidate expert code before executing it. The framework loads Python functions, so generated candidates should be treated as untrusted code.

### Fit Expert Weights

```powershell
python -m poe.run_fit `
  --data transitions_game2_train.pkl `
  --eval-data transitions_game2_eval.pkl `
  --experts poe/experts/batch03_plus_batch04.py `
  --max-records 20000 `
  --support local `
  --nu 0.01 `
  --l1 1.0 `
  --prune 0.01 `
  --out poe/results/batch03_plus_batch04_train_fit.json
```

The script refuses to fit on a file whose name contains `eval`.

### Tune the PoE Planner

```powershell
python -m poe.tune_planner_phase1 `
  --experts poe/experts/batch03_plus_batch04.py `
  --fit-report poe/results/batch03_plus_batch04_train_fit.json `
  --out poe/results/phase1_batch03_plus_batch04_tuning.json
```

### Run PoE Evaluation

Unseen 10x10 layouts:

```powershell
python -m poe.evaluate_fresh10 `
  --confirm-test-run `
  --out poe/results/phase1_fresh10_zero_shot.json
```

Final 10x10 test:

```powershell
python -m poe.evaluate_final10 `
  --confirm-test-run `
  --out poe/results/phase1_final10_test.json
```

Larger-map evaluation:

```powershell
python -m poe.evaluate_generalization
```

Multi-step PoE rollout:

```powershell
python -m poe.phase1_multistep `
  --out poe/results/phase1_multistep_combined.json
```

Generate presentation figures:

```powershell
python -m poe.make_presentation_figures
```

Figures are written to `poe/results/` as PNG and SVG files.

---

## Data and Model Files

Common generated artifacts include:

```text
transitions_game2_train.pkl
transitions_game2_eval.pkl
world_model_uniform_ce_all_e30_game2.pth
reward_done_v2_game2.pth
```

Dataset provenance includes:

- Number of transitions
- Seed range
- Level distribution
- Collection sources
- Environment settings
- Game version

Do not add large `.pkl`, `.pth`, or `.zip` files to Git unless they are intentionally distributed.

---

## Evaluation Protocol

The project separates:

- Training seeds
- Validation seeds
- Test seeds
- Unseen-layout seeds
- Scratch/smoke-test seeds

The final test scripts contain guards that prevent accidental tuning or reuse of test seeds.

| Purpose | Seed range |
|---|---|
| Q-learning training | Below `5,000` |
| Q-learning validation | `5,000-5,029` |
| Main MLP/PoE validation | `12,000-12,199` |
| Previously used test ranges | `10,000-10,099`, `13,000-13,099` |
| 10x10 final test | `14,000-14,099` |
| Fresh10 unseen layouts | `81,000-81,099` |
| Larger-map experiments | `82,000+` |

Results from previously seen ranges should be described as diagnostic or previously seen rather than strict held-out results.

---

## Key Experimental Results

Selected findings are stored in `poe/results/` and `results/`.

- The final combined PoE agent reached **94.0% success** on the pre-registered 10x10 test
- The combined model reached nearly **100% chaser exact-set accuracy** on evaluated chaser transitions
- The earlier weak PoE chaser pool reached only **73.2%** on standard one-step evaluation
- MLP and PoE planners could be close in success while relying on different representations
- Q-learning remained a strong tabular baseline on the training levels
- Large-map tests showed that one-step expert predictions can transfer, but planner performance remains sensitive to reward shaping and guard penalties
- A more accurate world model did not always produce a strictly better policy

Report exact conditions and source JSON files when stating a number.

---

## Limitations

- The MLP world model uses a fixed 10x10 input layout and cannot directly support arbitrary larger grids
- PoE expert support assumes objects move at most one cell per tick
- Local support does not guarantee all-walkable-cell coverage
- Patrol randomness makes long-horizon stochastic predictions difficult
- Multi-step PoE rollouts may use MAP cells rather than stochastic sampling
- MLP exact-set metrics use the true occupied-cell count, while PoE uses independent object predictions
- One expert fit and limited PoE sampling seeds do not establish repeated-fit statistical robustness
- Some larger-map reward and planner choices are adapted and are not strict zero-shot claims
- LLM-written experts are offline artifacts and are not generated during runtime
- External LLM model attribution and isolation should be disclosed in reports

---

## Troubleshooting

### Pygame window does not open

- Confirm Pygame is installed
- Run `python -m pip show pygame`
- Check that the command is launched from `maze_world/`

### Import errors

- Confirm the virtual environment is activated
- Run from `maze_world/`
- Reinstall dependencies:

```powershell
python -m pip install -r maze_world\requirements.txt
```

### Missing transition or model files

Generate required artifacts locally:

```powershell
cd maze_world
python -m learning.collect_game2_data --train-only
python -m learning.world_model --help
python -m learning.reward_model --help
```

Some scripts refuse to overwrite existing output files. Choose a new `--out` path or intentionally rerun with overwrite support when provided.

### CUDA or PyTorch errors

The project can run on CPU. GPU support is optional and requires a compatible PyTorch build.

---

## Reproducibility Notes

- Use seeds for every environment and experiment
- Keep the transition metadata sidecar
- Save full command arguments with result JSON files
- Do not tune parameters on final-test seeds
- Report the support type and expert fit used for PoE
- Report the PoE sampling seed and guard-sample count
- Distinguish training-level results from strict zero-shot results
- Distinguish measured results from post-hoc diagnoses
- Do not overwrite pre-registered result JSON files

---

## Technology Stack

- Python
- Pygame
- NumPy
- Matplotlib
- PyTorch
- Tabular reinforcement learning
- Model-based planning
- Product of Experts
- L-BFGS optimization
- A* search
- LLM-assisted expert synthesis

---

## Project Attribution

This project implements and benchmarks concepts from:

**PoE-World: Learning to Play by Imagining**  
Piriyakulkij et al., NeurIPS 2025

The project also includes original environment design, dataset collection, evaluation protocols, MLP baselines, planner tuning, and PoE diagnostics.

## License

Add your preferred license before distributing or publishing the project.
