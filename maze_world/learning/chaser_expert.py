"""Exact one-step prediction for Maze World's rule-based chaser."""

from dataclasses import dataclass

from environment import manhattan
from game_config import (
    ACTIONS,
    CHASER_DETECTION_RANGE,
    CHASER_MEMORY_TICKS,
    CHASER_MOVE_EVERY,
    WAIT,
)


@dataclass(frozen=True)
class ChaserState:
    pos: tuple
    last_seen: tuple | None
    memory_left: int


def predict_chasers(env, action):
    """Predict chaser states after one action, without advancing or mutating env."""
    if env.terminated or env.truncated:
        raise RuntimeError("Episode is finished. Call reset() before predicting.")
    if action not in ACTIONS:
        raise ValueError("action must be 0 (up), 1 (down), 2 (left), 3 (right) or 4 (wait)")

    next_player = env.player
    if action != WAIT:
        dr, dc = ACTIONS[action]
        candidate = (next_player[0] + dr, next_player[1] + dc)
        if not env._is_wall(candidate):
            next_player = candidate

    chasers = [enemy for enemy in env.enemies if enemy["type"] == "chaser"]
    current_states = tuple(
        ChaserState(enemy["pos"], enemy["last_seen"], enemy["memory_left"])
        for enemy in chasers
    )
    if not chasers:
        return current_states

    caught_before_enemy_move = any(
        enemy["pos"] == next_player for enemy in env.enemies
    )
    reached_exit = next_player == tuple(env.level["exit"])
    if caught_before_enemy_move or reached_exit:
        return current_states

    next_step = env.steps + 1
    predicted = []
    for enemy in chasers:
        pos = enemy["pos"]
        last_seen = enemy["last_seen"]
        memory_left = enemy["memory_left"]

        if manhattan(pos, next_player) <= CHASER_DETECTION_RANGE:
            last_seen = next_player
            memory_left = CHASER_MEMORY_TICKS
        elif memory_left > 0:
            memory_left -= 1
            if memory_left == 0:
                last_seen = None
        else:
            last_seen = None

        if next_step % CHASER_MOVE_EVERY == 0 and last_seen is not None:
            path = env._shortest_path(pos, last_seen)
            if len(path) > 1:
                pos = path[1]

        predicted.append(ChaserState(pos, last_seen, memory_left))

    return tuple(predicted)