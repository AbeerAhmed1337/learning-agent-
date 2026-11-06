# Maze World

A clean, turn-based 2D maze environment built with Python and Pygame.
It is designed as the foundation for later A*, Q-Learning, and learned
world-model experiments.

## Features

- Three 10x10 maze levels
- Player movement, walls, coins, and exit
- Cyclic patrol guards
- Chaser guards with detection radius and last-seen memory
- Turn-based enemy updates
- Seedable resets for reproducible experiments
- Gymnasium-style `reset()` and `step()` API (without requiring Gymnasium)
- ASCII renderer for debugging
- Basic unit tests

## Setup

Python 3.10+ recommended.

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run the game

```bash
python game.py
```

## Controls

- Arrow keys or WASD: move
- R: restart current level
- 1, 2, 3: select level
- ESC: quit

## Environment API

```python
from environment import MazeEnv

env = MazeEnv(level_index=0, max_steps=300, seed=42)

observation, info = env.reset(seed=42)

observation, reward, terminated, truncated, info = env.step(3)
```

Actions:
- `0`: up
- `1`: down
- `2`: left
- `3`: right

`terminated` means success or caught by a guard.
`truncated` means the step limit was reached.

Coins are optional bonus objectives. The exit can be reached without collecting
all coins. This is deliberate for the first prototype; the rule can be changed
later if the research design requires locked exits.

## Run tests

```bash
python -m unittest discover -s tests -v
```

## Architecture

- `game_config.py`: constants, rewards, level layouts
- `environment.py`: authoritative game rules and state transitions
- `game.py`: Pygame display and keyboard input
- `tests/`: basic environment checks

Keep agent code separate from `environment.py`. Later, A*, Q-Learning, and
world-model code should call this environment rather than duplicating game rules.
