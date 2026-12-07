# Learning to Play by Imagining: Maze World

This repository contains an applied reinforcement-learning and world-model research project based on a Pygame maze environment. It implements and compares:

- Tabular Q-learning
- A* and random baselines
- True-dynamics model-based planning
- A neural-network MLP world model
- A learned reward and termination model
- A modular **Product of Experts (PoE)** world model inspired by **PoE-World** (Piriyakulkij et al., NeurIPS 2025)

The project explores whether an agent can learn a model of the environment and use it to imagine future states before choosing an action.

## Quick Start

### 1. Create and activate the environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r maze_world\requirements.txt
```

### 2. Play the game

```powershell
cd maze_world
python game.py
```

Playable options include:

```powershell
python game.py --version v1
python game.py --version v2 --level "The Warrens"
python game.py --version v2 --level "Fresh20x2x2"
```

Controls:

| Key | Action |
|---|---|
| Arrow keys or WASD | Move |
| Space | Wait |
| R | Restart |
| N | New seed |
| P | Pause |
| 1, 2, 3 | Select a level |
| Escape | Quit |

### 3. Run tests

```powershell
cd maze_world
python -m unittest discover -s tests -v
python -m poe.test_framework
```

## Environment

Maze World is a fixed-timestep 2D environment with:

- Player movement
- Remaining coins
- An exit
- Patrol guards following fixed routes
- Chaser guards that detect, track, and remember the player
- Wall and invalid-move penalties
- Terminal caught and exit outcomes
- Timeout truncation
- Reproducible seeds

There are five actions: up, down, left, right, and wait.

Example API:

```python
from environment import MazeEnv

env = MazeEnv(level_index=0, seed=42)
observation, info = env.reset()
observation, reward, terminated, truncated, info = env.step(3)
```

## Game Versions

| Version | Coin reward | Patrol random-step probability |
|---|---:|---:|
| v1 | 1.0 | 0.0 |
| v2 | 2.0 | 0.2 |

V2 adds stochastic patrol movement and a stronger coin objective.

## Main Components

### Maze and agent code

The main project is under `maze_world/`.

- `game.py`: Pygame interface
- `environment.py`: authoritative environment
- `game_config.py`: levels and constants
- `learning/q_learning.py`: tabular Q-learning
- `learning/world_model.py`: MLP world model
- `learning/reward_model.py`: reward and termination model
- `learning/planner.py`: depth-one model-based planner
- `learning/run_planner_game.py`: agent benchmark
- `poe/`: Product of Experts framework, experts, simulator, and experiments

### MLP world model

The neural world model receives encoded state and action information and predicts the next player, coin, patrol, chaser, and target channels.

It is accompanied by a learned reward and termination model.

### PoE world model

The PoE system combines independently defined experts for player, patrol, and chaser movement. Each expert proposes possible next cells, and fitted expert weights produce one combined distribution.

The framework:

- Fits expert weights from transition data
- Uses L-BFGS with an L1 penalty
- Supports local and all-walkable-cell prediction support
- Uses 8 sampled guard futures in the depth-one planner
- Does not require an external LLM at runtime

## Training and Evaluation

Run the following from `maze_world/`:

### Q-learning

```powershell
python -m learning.run_q_learning_v2
```

### Collect transition data

```powershell
python -m learning.collect_game2_data --train-only
```

### Train an MLP world model

```powershell
python -m learning.world_model `
  --variant uniform_ce_all_e30_game2 `
  --data transitions_game2_train.pkl `
  --loss ce_all `
  --epochs 30 `
  --seed 0
```

### Train a reward model

```powershell
python -m learning.reward_model `
  --variant reward_done_v2_game2 `
  --data transitions_game2_train.pkl `
  --class-weights `
  --reward-classes data `
  --epochs 30 `
  --seed 0
```

### Compare agents

```powershell
python -m learning.tune_planner_game
python -m learning.run_planner_game
```

## PoE Experiments

Fit expert weights:

```powershell
python -m poe.run_fit `
  --data transitions_game2_train.pkl `
  --eval-data transitions_game2_eval.pkl `
  --experts poe/experts/batch03_plus_batch04.py `
  --support local `
  --out poe/results/batch03_plus_batch04_train_fit.json
```

Tune the PoE planner:

```powershell
python -m poe.tune_planner_phase1 `
  --experts poe/experts/batch03_plus_batch04.py `
  --fit-report poe/results/batch03_plus_batch04_train_fit.json `
  --out poe/results/phase1_batch03_plus_batch04_tuning.json
```

Run pre-registered tests:

```powershell
python -m poe.evaluate_fresh10 --confirm-test-run --out poe/results/phase1_fresh10_zero_shot.json
python -m poe.evaluate_final10 --confirm-test-run --out poe/results/phase1_final10_test.json
```

Generate presentation figures:

```powershell
python -m poe.make_presentation_figures
```

## Selected Results

- The final combined PoE agent reached **94.0% success** on the pre-registered 10x10 test
- Combined PoE chaser prediction reached nearly **100% exact-set accuracy** on evaluated chaser transitions
- The earlier weak PoE chaser pool reached **73.2%** in standard one-step evaluation
- Q-learning remained a strong tabular baseline on the training levels
- The experiments showed that world-model accuracy does not always produce strictly better decisions
- Large-map generalization depended strongly on planning parameters and reward shaping

Exact JSON reports and source conditions are stored under `maze_world/poe/results/` and `maze_world/results/`.

## Requirements

- Python 3.10 or newer
- Pygame
- NumPy
- Matplotlib
- PyTorch

Dependencies are listed in `maze_world/requirements.txt`.

## Full Documentation

See [maze_world/README.md](maze_world/README.md) for:

- Complete setup instructions
- Detailed architecture
- Every training and evaluation command
- PoE implementation details
- Evaluation seed protocol
- Result files and reproducibility notes
- Troubleshooting
- Limitations and experimental caveats
