"""Adapters between MazeEnv observations and PoE-World's structured state."""

from dataclasses import dataclass
from numbers import Integral
from typing import Literal, TypeAlias

from game_config import DEFAULT_MAX_STEPS, LEVELS, TICK_PERIOD

Cell: TypeAlias = tuple[int, int]
EnemyKind: TypeAlias = Literal["patrol", "chaser"]
EnemyObservation: TypeAlias = tuple[EnemyKind, Cell, int, int, Cell | None, int]
Observation: TypeAlias = tuple[
    Cell, tuple[Cell, ...], tuple[EnemyObservation, ...], int
]


@dataclass(frozen=True)
class EnemyState:
    kind: EnemyKind
    position: Cell
    path_index: int
    direction: int
    last_seen: Cell | None
    memory_left: int

    def to_observation(self) -> EnemyObservation:
        return (
            self.kind,
            self.position,
            self.path_index,
            self.direction,
            self.last_seen,
            self.memory_left,
        )


@dataclass(frozen=True)
class WorldState:
    level_index: int
    player: Cell
    coins_remaining: tuple[Cell, ...]
    enemies: tuple[EnemyState, ...]
    tick_phase: int
    steps: int
    max_steps: int

    @property
    def layout(self) -> tuple[str, ...]:
        return tuple(LEVELS[self.level_index]["layout"])

    @property
    def steps_remaining(self) -> int:
        return max(0, self.max_steps - self.steps)


def _integer(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _cell(value, name: str) -> Cell:
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError(f"{name} must contain a row and column")
    return _integer(value[0], f"{name} row"), _integer(value[1], f"{name} column")


def observation_to_state(
    observation: Observation,
    level_index: int,
    steps: int,
    max_steps: int = DEFAULT_MAX_STEPS,
) -> WorldState:
    """Convert a MazeEnv observation without changing its public tuple contract.

    Absolute ``steps`` is required because the observation only contains the
    repeating tick phase; timeout depends on the absolute episode step.
    """
    level_index = _integer(level_index, "level_index")
    if not 0 <= level_index < len(LEVELS):
        raise ValueError(f"level_index must be between 0 and {len(LEVELS) - 1}")

    steps = _integer(steps, "steps")
    max_steps = _integer(max_steps, "max_steps")
    if steps < 0:
        raise ValueError("steps must be non-negative")
    if max_steps <= 0:
        raise ValueError("max_steps must be positive")
    if steps > max_steps:
        raise ValueError("steps cannot exceed max_steps")

    if not isinstance(observation, (tuple, list)) or len(observation) != 4:
        raise ValueError("observation must contain player, coins, enemies, and tick phase")
    player, coins, raw_enemies, tick_phase = observation
    player_cell = _cell(player, "player")
    coin_cells = tuple(_cell(coin, "coin") for coin in coins)
    if not isinstance(raw_enemies, (tuple, list)):
        raise ValueError("enemy states must be a sequence")

    enemies = []
    for index, raw_enemy in enumerate(raw_enemies):
        if not isinstance(raw_enemy, (tuple, list)) or len(raw_enemy) != 6:
            raise ValueError(f"enemy state {index} must contain six fields")
        kind, position, path_index, direction, last_seen, memory_left = raw_enemy
        if kind not in ("patrol", "chaser"):
            raise ValueError(f"enemy state {index} has unknown type {kind!r}")
        enemies.append(EnemyState(
            kind=kind,
            position=_cell(position, f"enemy state {index} position"),
            path_index=_integer(path_index, f"enemy state {index} path_index"),
            direction=_integer(direction, f"enemy state {index} direction"),
            last_seen=(
                None if last_seen is None
                else _cell(last_seen, f"enemy state {index} last_seen")
            ),
            memory_left=_integer(memory_left, f"enemy state {index} memory_left"),
        ))

    tick_phase = _integer(tick_phase, "tick_phase")
    if not 0 <= tick_phase < TICK_PERIOD:
        raise ValueError(f"tick_phase must be between 0 and {TICK_PERIOD - 1}")
    if tick_phase != steps % TICK_PERIOD:
        raise ValueError("tick_phase must equal steps modulo TICK_PERIOD")

    return WorldState(
        level_index=level_index,
        player=player_cell,
        coins_remaining=coin_cells,
        enemies=tuple(enemies),
        tick_phase=tick_phase,
        steps=steps,
        max_steps=max_steps,
    )


def state_to_observation(state: WorldState) -> Observation:
    """Convert structured state back to the existing MazeEnv observation shape."""
    return (
        state.player,
        state.coins_remaining,
        tuple(enemy.to_observation() for enemy in state.enemies),
        state.tick_phase,
    )
