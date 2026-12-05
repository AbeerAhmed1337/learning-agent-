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
- Reproducible gameplay with a configurable default random seed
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

Play the 20x20 Gauntlet-style level yourself, with the v2 patrol behavior:

```powershell
python game.py --level Fresh20x2x2 --version v2
```

For the harder stress-test level with 3 patrols and 3 chasers:

```powershell
python game.py --level Challenge20x3x3 --version v2
```

The window scales the level to fit your screen. Use **WASD** or the arrow keys to move,
**Space** to wait, **P** to pause, **R** to restart, **N** for a new seed, and **Esc** to quit.

The game starts with the seed in `game_config.py` (`RANDOM_SEED`, default
`42`). Restarting with **R** reuses that seed; **N** chooses a new seed, which
is shown in the game HUD so the run can be reproduced by setting
`RANDOM_SEED` to that value.

## Controls

- Arrow keys or WASD: move
- R: restart current level
- 1, 2, 3: select level
- ESC: quit

## Environment API

```python
from environment import MazeEnv

env = MazeEnv(level_index=0, max_steps=300)  # uses RANDOM_SEED by default

observation, info = env.reset()  # initial environment uses the same seed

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
