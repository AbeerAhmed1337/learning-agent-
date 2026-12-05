"""Value-difference sample weights for a TEMPO-inspired world-model run."""

from itertools import permutations

import numpy as np
import torch

from env_utils import NUM_CHANNELS
from game_config import CHASER_MEMORY_TICKS, LEVELS, TICK_PERIOD

GRID_CELLS = 100
STATE_SIZE = NUM_CHANNELS * GRID_CELLS + TICK_PERIOD
OUTPUT_CHANNELS = {
    "coin": 0,
    "player": 1,
    "patrol": 2,
    "patrol_dir": 3,
    "patrol_target": 4,
    "chaser": 5,
    "chaser_target": 6,
}


def _channel(prediction, name):
    channel = OUTPUT_CHANNELS[name]
    return prediction[channel * GRID_CELLS:(channel + 1) * GRID_CELLS]


def _cells(values, count):
    return np.argsort(-values, kind="stable")[:count]


def _observation_from_prediction(prediction, level, phase, patrol_order):
    level_enemies = LEVELS[level]["enemies"]
    patrol_count = sum(enemy["type"] == "patrol" for enemy in level_enemies)
    chaser_count = sum(enemy["type"] == "chaser" for enemy in level_enemies)

    player_cell = int(_channel(prediction, "player").argmax())
    coins = tuple(
        divmod(cell, 10)
        for cell, value in enumerate(_channel(prediction, "coin"))
        if value > 0
    )
    patrol_cells = _cells(_channel(prediction, "patrol"), patrol_count)
    patrol_directions = _channel(prediction, "patrol_dir")
    chaser_cells = _cells(_channel(prediction, "chaser"), chaser_count)

    target_values = _channel(prediction, "chaser_target")
    has_target = bool(target_values.max() > 0.5 / CHASER_MEMORY_TICKS)
    target_cell = int(target_values.argmax()) if has_target else None
    enemy_states = []
    patrol_index = 0
    chaser_index = 0
    for enemy in level_enemies:
        if enemy["type"] == "patrol":
            cell_index = int(patrol_cells[patrol_order[patrol_index]])
            direction = -1 if patrol_directions[cell_index] < 0 else 1
            enemy_states.append(
                ("patrol", divmod(cell_index, 10), 0, direction, None, 0)
            )
            patrol_index += 1
        else:
            cell_index = int(chaser_cells[chaser_index])
            last_seen = divmod(target_cell, 10) if target_cell is not None else None
            memory = CHASER_MEMORY_TICKS if has_target else 0
            enemy_states.append(
                ("chaser", divmod(cell_index, 10), 0, 1, last_seen, memory)
            )
            chaser_index += 1

    return divmod(player_cell, 10), coins, tuple(enemy_states), phase


def _q_value(agent, observation):
    values = agent.q.get(agent.key(observation))
    return (0.0, True) if values is None else (float(np.max(values)), False)


def _predicted_state_value(agent, prediction, level, phase):
    patrol_count = sum(enemy["type"] == "patrol" for enemy in LEVELS[level]["enemies"])
    assignments = permutations(range(patrol_count)) if patrol_count else [()]
    values = []
    misses = 0
    for assignment in assignments:
        observation = _observation_from_prediction(
            prediction, level, phase, assignment
        )
        value, missing = _q_value(agent, observation)
        values.append(value)
        misses += int(missing)
    return float(np.mean(values)), misses, len(values)


def map_value_differences(differences, minimum=0.75, maximum=1.25,
                          percentile=0.95):
    """Map absolute value differences to bounded weights using a robust scale."""
    differences = np.asarray(differences, dtype=np.float64)
    if differences.ndim != 1 or not np.isfinite(differences).all():
        raise ValueError("value differences must be a finite one-dimensional array")
    if np.any(differences < 0):
        raise ValueError("value differences must be non-negative")
    if minimum <= 0 or maximum < minimum:
        raise ValueError("weights must satisfy 0 < minimum <= maximum")
    if not 0 < percentile <= 1:
        raise ValueError("percentile must be in (0, 1]")

    positive = differences[differences > 0]
    scale = float(np.quantile(positive, percentile)) if len(positive) else 0.0
    if scale == 0:
        return np.ones(len(differences), dtype=np.float32), scale
    normalized = np.clip(differences / scale, 0.0, 1.0)
    weights = minimum + (maximum - minimum) * normalized
    return weights.astype(np.float32), scale


def build_tempo_value_weights(records, X, reference_model, q_agents,
                              batch_size=1024, minimum=0.75, maximum=1.25,
                              reference_model_variant="uniform_ce_all_e30"):
    """Weight transitions by the Q-value change between actual and imagined next states.

    The reference model is used only to compute training-set weights. Q values come
    from the existing per-level tabular agents; unseen Q-table states have value zero.
    """
    if len(records) != len(X):
        raise ValueError("records and X must contain the same number of transitions")
    if not records:
        raise ValueError("cannot compute value weights for an empty dataset")
    levels = {record["level"] for record in records}
    missing_agents = levels - set(q_agents)
    if missing_agents:
        raise ValueError(f"missing Q-learning agents for levels: {sorted(missing_agents)}")
    if X.shape[1] < STATE_SIZE:
        raise ValueError(f"expected input width at least {STATE_SIZE}, got {X.shape[1]}")

    device = next(reference_model.parameters()).device
    reference_model.eval()
    differences = np.empty(len(records), dtype=np.float32)
    true_misses = 0
    predicted_misses = 0
    predicted_assignments = 0
    phase_start = NUM_CHANNELS * GRID_CELLS

    with torch.no_grad():
        for start in range(0, len(records), batch_size):
            end = min(start + batch_size, len(records))
            prediction = reference_model(X[start:end].to(device)).cpu().numpy()
            input_rows = X[start:end].cpu().numpy()
            for offset, (record, pred_row, input_row) in enumerate(
                zip(records[start:end], prediction, input_rows)
            ):
                level = record["level"]
                agent = q_agents[level]
                true_value, missing = _q_value(agent, record["next_obs"])
                true_misses += int(missing)

                current_phase = int(np.argmax(input_row[phase_start:STATE_SIZE]))
                next_phase = (current_phase + 1) % TICK_PERIOD
                imagined_value, misses, assignments = _predicted_state_value(
                    agent, pred_row, level, next_phase
                )
                predicted_misses += misses
                predicted_assignments += assignments
                differences[start + offset] = abs(true_value - imagined_value)

    weights, scale = map_value_differences(differences, minimum, maximum)
    positive = differences[differences > 0]
    return torch.tensor(weights, dtype=torch.float32), {
        "method": "absolute Q-value difference between true and reference-model next states",
        "reference_model": reference_model_variant,
        "q_value": "max action value from the saved per-level Q-learning table; unseen state = 0",
        "minimum_weight": minimum,
        "maximum_weight": maximum,
        "scaling_percentile": 0.95,
        "scaling_value_difference": scale,
        "mean_value_difference": float(differences.mean()),
        "positive_value_difference_fraction": float(np.mean(differences > 0)),
        "positive_difference_95th_percentile": (
            float(np.quantile(positive, 0.95)) if len(positive) else 0.0
        ),
        "mean_sample_weight": float(weights.mean()),
        "min_sample_weight": float(weights.min()),
        "max_sample_weight": float(weights.max()),
        "true_state_q_table_misses": true_misses,
        "predicted_state_q_table_misses": predicted_misses,
        "predicted_state_assignments": predicted_assignments,
        "transitions": len(records),
    }
