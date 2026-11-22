"""Rollout: turn a world-model prediction into a valid next INPUT state.

The world model maps  x = [state (915) | action one-hot (5)]  to 700 numbers = the 7
dynamic channels of the NEXT state (coin, player, patrol, patrol_dir, patrol_target,
chaser, chaser_target; 100 cells each). To run the model on its own predictions, those
700 numbers must be turned back into a 915-number state with the structure the model was
trained on (one-hot player, +-1 directions, ...). This module does that decoding.

Raw output scales (loss_type "ce_all", which both world models use)
    coin, player, patrol, patrol_target, chaser : raw LOGITS
    patrol_dir, chaser_target                   : raw regression values (MSE)

Decoding choices (every one is deliberate; known level facts are allowed because the
planner knows the level config, the same as for the guard counts k)

  walls, exit   Copied from the previous input. They never change, so they are taken
                from the level, not from the model.
  tick phase    One-hot of (phase + 1) mod TICK_PERIOD, i.e. the previous one-hot rolled by
                one cell. The phase is deterministic (steps % 15), the model is not asked.
  player        argmax cell of the player logits -> exactly one 1.0. The true player
                position is always exactly one cell, so a hard decision is the valid form.
  coin          sigmoid(logit) > 0.5 -> 1.0, else 0.0. The channel holds logits, so the
                requested threshold 0.5 is applied to the probability (logit > 0). No
                "coins never reappear" rule is imposed on top, so coin errors stay visible.
  patrol        Top-k cells of the patrol logits, k = number of patrols in the level
                (known from the level config). Each chosen cell gets 1.0. If two patrols
                really share a cell the true channel holds 2.0 there; top-k always picks
                k DISTINCT cells, so that rare case cannot be reproduced.
  patrol_dir    For each chosen patrol cell: +1 or -1 by the sign of the predicted
                patrol_dir value at that cell (value < 0 -> -1, otherwise +1, so an exact
                0 maps to +1). The true channel holds +-1 on patrol cells and 0 elsewhere;
                every other cell is set to 0, which removes the small regression noise
                that would otherwise accumulate over steps.
  patrol_target Top-k cells of the patrol_target logits, k = number of patrols, each 1.0.
                (Pure top-k, no restriction to waypoints, so model errors stay visible;
                two patrols with the same target cell cannot be reproduced.)
  chaser        Top-k cells of the chaser logits, k = number of chasers (0 or 1).
  chaser_target This channel is unreliable (the model's own evaluation shows it is the
                weakest output), and it is a REGRESSION: empty cells carry small noise and
                the real value is memory_left / 12 on a single cell. Feeding raw noise back
                would let errors compound and would be an invalid input. Choice: if the
                largest predicted value exceeds 0.5 / 12 (the same presence threshold the
                model evaluation uses), put ONE cell at the argmax with the value rounded
                to the nearest multiple of 1/12 and clipped to [1/12, 1] (the only values a
                real state can take); otherwise the channel is all zeros ("no target").
                Levels without a chaser keep this channel at zero.

Not decoded, not needed: nothing else is in the state.

The functions work on whole batches (numpy) and are reusable by a depth-2 planner.
"""

import numpy as np
import torch

from game_config import CHASER_MEMORY_TICKS, TICK_PERIOD
from learning.planner import guard_counts
from learning.world_model import ACTION_SIZE, GRID_CELLS, STATE_SIZE

# Input channel layout (env_utils.CHANNELS): 0 wall, 1 exit, 2 coin, 3 player, 4 patrol,
# 5 patrol_dir, 6 patrol_target, 7 chaser, 8 chaser_target. Output channel = input - 2.
IN_COIN, IN_PLAYER, IN_PATROL, IN_PATROL_DIR, IN_PATROL_TARGET, IN_CHASER, IN_CHASER_TARGET = (
    2, 3, 4, 5, 6, 7, 8)
OUT_COIN, OUT_PLAYER, OUT_PATROL, OUT_PATROL_DIR, OUT_PATROL_TARGET, OUT_CHASER, OUT_CHASER_TARGET = (
    0, 1, 2, 3, 4, 5, 6)
AUX_START = STATE_SIZE - TICK_PERIOD                       # 900
TARGET_PRESENT = 0.5 / CHASER_MEMORY_TICKS


def _out(pred, channel):
    return pred[:, channel * GRID_CELLS:(channel + 1) * GRID_CELLS]


def _top_k(values, k):
    """Indices of the k largest entries per row, shape (rows, k)."""
    return np.argpartition(-values, k - 1, axis=1)[:, :k]


def decode_next_state(pred, prev_state, levels):
    """pred: (N, 700) raw model output. prev_state: (N, 915) the input state the model was
    given. levels: (N,) level index per row. Returns the (N, 915) next input state."""
    pred = np.asarray(pred, dtype=np.float32)
    prev_state = np.asarray(prev_state, dtype=np.float32)
    levels = np.asarray(levels)
    n = len(pred)
    rows_all = np.arange(n)

    out = prev_state.copy()                                    # walls and exit stay as they are
    out[:, IN_COIN * GRID_CELLS:AUX_START] = 0.0               # rebuild every dynamic channel
    out[:, AUX_START:] = np.roll(prev_state[:, AUX_START:], 1, axis=1)   # phase + 1

    coin_prob = 1.0 / (1.0 + np.exp(-_out(pred, OUT_COIN)))
    out[:, IN_COIN * GRID_CELLS:(IN_COIN + 1) * GRID_CELLS] = (coin_prob > 0.5)

    player_cell = _out(pred, OUT_PLAYER).argmax(axis=1)
    out[rows_all, IN_PLAYER * GRID_CELLS + player_cell] = 1.0

    for level in np.unique(levels):
        sel = np.nonzero(levels == level)[0]
        k_patrol, k_chaser = guard_counts(int(level))
        if k_patrol:
            cells = _top_k(_out(pred, OUT_PATROL)[sel], k_patrol)
            direction_pred = _out(pred, OUT_PATROL_DIR)[sel]
            for j in range(k_patrol):
                cell = cells[:, j]
                out[sel, IN_PATROL * GRID_CELLS + cell] += 1.0
                sign = np.where(direction_pred[np.arange(len(sel)), cell] < 0, -1.0, 1.0)
                out[sel, IN_PATROL_DIR * GRID_CELLS + cell] += sign
            targets = _top_k(_out(pred, OUT_PATROL_TARGET)[sel], k_patrol)
            for j in range(k_patrol):
                out[sel, IN_PATROL_TARGET * GRID_CELLS + targets[:, j]] = 1.0
        if k_chaser:
            cells = _top_k(_out(pred, OUT_CHASER)[sel], k_chaser)
            for j in range(k_chaser):
                out[sel, IN_CHASER * GRID_CELLS + cells[:, j]] += 1.0
            target_values = _out(pred, OUT_CHASER_TARGET)[sel]
            target_cell = target_values.argmax(axis=1)
            peak = target_values[np.arange(len(sel)), target_cell]
            present = peak > TARGET_PRESENT
            memory = np.clip(np.rint(peak * CHASER_MEMORY_TICKS), 1, CHASER_MEMORY_TICKS)
            out[sel[present], IN_CHASER_TARGET * GRID_CELLS + target_cell[present]] = (
                memory[present] / CHASER_MEMORY_TICKS)
    return out


def rollout_predictions(model, start_states, action_columns, levels, steps):
    """Run `model` on its own decoded predictions.

    start_states   : (N, 915) real states to start from
    action_columns : (N, steps) int actions to apply at step 1..steps
    Yields (step j = 1..steps, raw prediction (N, 700) as a torch tensor). The prediction
    at step j is the model's output given the DECODED output of step j-1 (the real start
    state for j = 1)."""
    state = np.asarray(start_states, dtype=np.float32)
    model.eval()
    for j in range(steps):
        one_hot = np.eye(ACTION_SIZE, dtype=np.float32)[action_columns[:, j]]
        x = torch.tensor(np.concatenate([state, one_hot], axis=1), dtype=torch.float32)
        with torch.no_grad():
            pred = model(x)
        yield j + 1, pred
        state = decode_next_state(pred.numpy(), state, levels)
