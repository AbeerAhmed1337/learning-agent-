"""Transition-derived programmatic experts for Maze Game V2.

Each expert reads only a structured current state and action, then assigns
values to the attributes it models. Patrol outcomes retain the environment's
exact random-branch masses; smoothing and Product-of-Experts inference belong
to later phases.
"""

from collections import defaultdict, deque
from dataclasses import dataclass
from itertools import product
from math import isclose

from game_config import (
    ACTIONS,
    CHASER_DETECTION_RANGE,
    CHASER_MEMORY_TICKS,
    CHASER_MOVE_EVERY,
    LEVELS,
    MOVE_DELTAS,
    PATROL_MOVE_EVERY,
    TICK_PERIOD,
    V2,
)
from learning.poe_world.adapter import Cell, WorldState

PATROL_RANDOM_P = V2["patrol_random_p"]


@dataclass(frozen=True)
class BranchOutcome:
    value: object
    mass: float


@dataclass(frozen=True)
class ExpertPrediction:
    expert_name: str
    assignments: dict[str, object]
    alternatives: dict[str, tuple[BranchOutcome, ...]]

    def __post_init__(self):
        overlapping = self.assignments.keys() & self.alternatives.keys()
        if overlapping:
            raise ValueError(f"attributes have both assignments and alternatives: {overlapping}")
        for attribute, outcomes in self.alternatives.items():
            if not outcomes:
                raise ValueError(f"{attribute} must have at least one outcome")
            if any(outcome.mass < 0 for outcome in outcomes):
                raise ValueError(f"{attribute} outcome masses must be non-negative")
            if not isclose(sum(outcome.mass for outcome in outcomes), 1.0):
                raise ValueError(f"{attribute} outcome masses must sum to 1")


@dataclass(frozen=True)
class TransitionContext:
    """Facts available before a step, derived without advancing MazeEnv."""

    state: WorldState
    action: int
    player_after: Cell
    wall_bump: bool
    collision_before_enemies: bool
    exit_before_enemies: bool
    enemy_updates_run: bool
    steps_after: int

    @classmethod
    def from_state_action(cls, state: WorldState, action: int):
        if action not in ACTIONS:
            raise ValueError(f"action must be between 0 and {len(ACTIONS) - 1}")
        if state.steps >= state.max_steps:
            raise ValueError("cannot predict a transition after max_steps")

        row, col = state.player
        dr, dc = ACTIONS[action]
        candidate = (row + dr, col + dc)
        layout = state.layout
        wall_bump = (
            candidate[0] < 0
            or candidate[0] >= len(layout)
            or candidate[1] < 0
            or candidate[1] >= len(layout[candidate[0]])
            or layout[candidate[0]][candidate[1]] == "#"
        )
        player_after = state.player if wall_bump else candidate
        collision_before = any(enemy.position == player_after for enemy in state.enemies)
        exit_cell = tuple(LEVELS[state.level_index]["exit"])
        exit_before = player_after == exit_cell and not collision_before

        return cls(
            state=state,
            action=action,
            player_after=player_after,
            wall_bump=wall_bump,
            collision_before_enemies=collision_before,
            exit_before_enemies=exit_before,
            enemy_updates_run=not collision_before and not exit_before,
            steps_after=state.steps + 1,
        )


def _enemy_attribute(index, field):
    return f"enemy[{index}].{field}"


def _walkable_neighbors(layout, cell):
    for dr, dc in MOVE_DELTAS:
        candidate = (cell[0] + dr, cell[1] + dc)
        if (
            0 <= candidate[0] < len(layout)
            and 0 <= candidate[1] < len(layout[candidate[0]])
            and layout[candidate[0]][candidate[1]] != "#"
        ):
            yield candidate


def _shortest_path(layout, start, goal):
    """Match MazeEnv's BFS tie-breaking using only the static level layout."""
    if start == goal:
        return [start]
    queue = deque([start])
    parents = {start: None}
    while queue:
        current = queue.popleft()
        for neighbor in _walkable_neighbors(layout, current):
            if neighbor in parents:
                continue
            parents[neighbor] = current
            if neighbor == goal:
                route = [goal]
                node = goal
                while parents[node] is not None:
                    node = parents[node]
                    route.append(node)
                return list(reversed(route))
            queue.append(neighbor)
    return []


def _merge_outcomes(outcomes):
    masses = defaultdict(float)
    for outcome in outcomes:
        masses[outcome.value] += outcome.mass
    return tuple(BranchOutcome(value, mass) for value, mass in masses.items())


def _add_support(assignments, alternatives, attribute, outcomes):
    outcomes = _merge_outcomes(outcomes)
    if len(outcomes) == 1:
        assignments[attribute] = outcomes[0].value
    else:
        alternatives[attribute] = outcomes


def _patrol_motion_outcomes(context, index):
    state = context.state
    enemy = state.enemies[index]
    if enemy.kind != "patrol":
        raise ValueError(f"enemy {index} is not a patrol")

    unchanged = (enemy.position, enemy.path_index)
    definition = LEVELS[state.level_index]["enemies"][index]
    path = tuple(tuple(cell) for cell in definition["path"])
    if (
        not context.enemy_updates_run
        or context.steps_after % PATROL_MOVE_EVERY != 0
        or len(path) < 2
    ):
        return (BranchOutcome(unchanged, 1.0),)

    target_index = (enemy.path_index + enemy.direction) % len(path)
    route = _shortest_path(state.layout, enemy.position, path[target_index])
    route_position = route[1] if len(route) > 1 else enemy.position
    route_index = target_index if route_position == path[target_index] else enemy.path_index
    outcomes = []
    neighbors = tuple(_walkable_neighbors(state.layout, enemy.position))
    if not neighbors:
        return (BranchOutcome((route_position, route_index), 1.0),)

    outcomes.append(BranchOutcome(
        (route_position, route_index), 1.0 - PATROL_RANDOM_P))
    random_mass = PATROL_RANDOM_P / len(neighbors)
    for position in neighbors:
        path_index = target_index if position == path[target_index] else enemy.path_index
        outcomes.append(BranchOutcome((position, path_index), random_mass))
    return _merge_outcomes(outcomes)


def _chaser_perception(context, index):
    enemy = context.state.enemies[index]
    if enemy.kind != "chaser":
        raise ValueError(f"enemy {index} is not a chaser")
    if not context.enemy_updates_run:
        return enemy.last_seen, enemy.memory_left
    if _manhattan(enemy.position, context.player_after) <= CHASER_DETECTION_RANGE:
        return context.player_after, CHASER_MEMORY_TICKS
    if enemy.memory_left > 0:
        memory_left = enemy.memory_left - 1
        return (None if memory_left == 0 else enemy.last_seen), memory_left
    return None, 0


def _chaser_next_position(context, index):
    enemy = context.state.enemies[index]
    if enemy.kind != "chaser":
        raise ValueError(f"enemy {index} is not a chaser")
    last_seen, _ = _chaser_perception(context, index)
    if (
        not context.enemy_updates_run
        or context.steps_after % CHASER_MOVE_EVERY != 0
        or last_seen is None
    ):
        return enemy.position
    route = _shortest_path(context.state.layout, enemy.position, last_seen)
    return route[1] if len(route) > 1 else enemy.position


def _enemy_position_support(context, index):
    enemy = context.state.enemies[index]
    if enemy.kind == "patrol":
        joint = _patrol_motion_outcomes(context, index)
        return _merge_outcomes(
            BranchOutcome(outcome.value[0], outcome.mass) for outcome in joint
        )
    if enemy.kind == "chaser":
        return (BranchOutcome(_chaser_next_position(context, index), 1.0),)
    raise ValueError(f"unknown enemy kind: {enemy.kind!r}")


def _collision_support(context):
    if context.collision_before_enemies:
        return (BranchOutcome(True, 1.0),)
    if context.exit_before_enemies:
        return (BranchOutcome(False, 1.0),)

    enemy_supports = [
        _enemy_position_support(context, index)
        for index in range(len(context.state.enemies))
    ]
    joint = []
    for combination in product(*enemy_supports):
        mass = 1.0
        for outcome in combination:
            mass *= outcome.mass
        caught = any(outcome.value == context.player_after for outcome in combination)
        joint.append(BranchOutcome(caught, mass))
    if not joint:
        return (BranchOutcome(False, 1.0),)
    return _merge_outcomes(joint)


class PlayerMovementExpert:
    name = "player_movement"

    def predict(self, context):
        return ExpertPrediction(
            self.name,
            {"player.position": context.player_after},
            {},
        )


class WallCollisionExpert:
    name = "wall_collision"

    def predict(self, context):
        return ExpertPrediction(
            self.name,
            {"event.wall_bump": context.wall_bump},
            {},
        )


class CoinExpert:
    name = "coin"

    def predict(self, context):
        coins = set(context.state.coins_remaining)
        collected = context.player_after in coins
        if collected:
            coins.remove(context.player_after)
        return ExpertPrediction(
            self.name,
            {
                "coins.remaining": tuple(sorted(coins)),
                "event.coin_collected": collected,
            },
            {},
        )


class PatrolMovementExpert:
    name = "patrol_movement"

    def predict(self, context):
        assignments = {}
        alternatives = {}
        for index, enemy in enumerate(context.state.enemies):
            if enemy.kind != "patrol":
                continue
            outcomes = _patrol_motion_outcomes(context, index)
            _add_support(
                assignments, alternatives, _enemy_attribute(index, "position"),
                (BranchOutcome(outcome.value[0], outcome.mass) for outcome in outcomes),
            )
            _add_support(
                assignments, alternatives, _enemy_attribute(index, "path_index"),
                (BranchOutcome(outcome.value[1], outcome.mass) for outcome in outcomes),
            )
            assignments[_enemy_attribute(index, "direction")] = enemy.direction
        return ExpertPrediction(self.name, assignments, alternatives)


class ChaserPerceptionExpert:
    name = "chaser_perception"

    def predict(self, context):
        assignments = {}
        for index, enemy in enumerate(context.state.enemies):
            if enemy.kind != "chaser":
                continue
            last_seen, memory_left = _chaser_perception(context, index)
            assignments[_enemy_attribute(index, "last_seen")] = last_seen
            assignments[_enemy_attribute(index, "memory_left")] = memory_left
        return ExpertPrediction(self.name, assignments, {})


class ChaserMovementExpert:
    name = "chaser_movement"

    def predict(self, context):
        assignments = {}
        for index, enemy in enumerate(context.state.enemies):
            if enemy.kind != "chaser":
                continue
            assignments[_enemy_attribute(index, "position")] = (
                _chaser_next_position(context, index)
            )
            assignments[_enemy_attribute(index, "path_index")] = enemy.path_index
            assignments[_enemy_attribute(index, "direction")] = enemy.direction
        return ExpertPrediction(self.name, assignments, {})


class EnemyCollisionExpert:
    name = "enemy_collision"

    def predict(self, context):
        assignments = {}
        alternatives = {}
        _add_support(
            assignments, alternatives, "event.player_caught", _collision_support(context))
        return ExpertPrediction(self.name, assignments, alternatives)


class ExitExpert:
    name = "exit"

    def predict(self, context):
        return ExpertPrediction(
            self.name,
            {"event.exit_reached": context.exit_before_enemies},
            {},
        )


class TickPhaseExpert:
    name = "tick_phase"

    def predict(self, context):
        return ExpertPrediction(
            self.name,
            {"tick_phase": context.steps_after % TICK_PERIOD},
            {},
        )


class EpisodeTerminationExpert:
    name = "episode_termination"

    def predict(self, context):
        assignments = {}
        alternatives = {}
        outcomes = []
        for caught in _collision_support(context):
            if caught.value:
                values = (True, False, "caught")
            elif context.exit_before_enemies:
                values = (True, False, "success")
            elif context.steps_after >= context.state.max_steps:
                values = (False, True, "timeout")
            else:
                values = (False, False, "playing")
            outcomes.append(BranchOutcome(values, caught.mass))

        joint = _merge_outcomes(outcomes)
        keys = ("terminated", "truncated", "outcome")
        for key_index, key in enumerate(keys):
            _add_support(
                assignments,
                alternatives,
                key,
                (BranchOutcome(outcome.value[key_index], outcome.mass) for outcome in joint),
            )
        return ExpertPrediction(self.name, assignments, alternatives)


def _manhattan(first, second):
    return abs(first[0] - second[0]) + abs(first[1] - second[1])


def build_experts():
    """Return all Phase 4 experts in the documented decomposition order."""
    return (
        PlayerMovementExpert(),
        WallCollisionExpert(),
        CoinExpert(),
        PatrolMovementExpert(),
        ChaserPerceptionExpert(),
        ChaserMovementExpert(),
        EnemyCollisionExpert(),
        ExitExpert(),
        TickPhaseExpert(),
        EpisodeTerminationExpert(),
    )
