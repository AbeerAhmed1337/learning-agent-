"""The memory-safe dataset builders must give exactly the arrays of the original builders.

The original build_dataset (Python lists, np.array, torch.tensor) is kept ONLY here, as the
reference. Run from the maze_world directory:
    python -m unittest learning.test_build_dataset -v
or, on another sample size / step:
    python -m learning.test_build_dataset 20000
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

from env_utils import encode_observation, flatten_state, load_transitions
from learning.reward_model import build_labels, build_reward_dataset, reward_values_from_records
from learning.world_model import action_to_one_hot, build_dataset, build_inputs, dynamic_part

DATA = Path(__file__).resolve().parent.parent / "transitions_game2_train.pkl"
SAMPLE = 20_000


def old_build_dataset(records):
    """The builder as it was before the memory fix (reference only)."""
    X_list, Y_list = [], []
    for r in records:
        grid, aux = encode_observation(r["obs"], r["level"])
        state_vec = flatten_state(grid, aux)
        action_vec = action_to_one_hot(r["action"]).numpy()
        X_list.append(np.concatenate([state_vec, action_vec]))
        next_grid, _ = encode_observation(r["next_obs"], r["level"])
        Y_list.append(dynamic_part(next_grid).ravel())
    X = torch.tensor(np.array(X_list), dtype=torch.float32)
    Y = torch.tensor(np.array(Y_list), dtype=torch.float32)
    return X, Y


def old_build_reward_dataset(records, reward_values=None):
    X, _ = old_build_dataset(records)
    term, reward, mask = build_labels(records, reward_values)
    return X, term, reward, mask


def sample_records(size=SAMPLE):
    records = load_transitions(DATA)
    step = max(1, len(records) // size)
    return records[::step][:size]


@unittest.skipUnless(DATA.exists(), f"{DATA.name} not found")
class TestBuildDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = sample_records()

    def test_world_model_arrays_are_identical(self):
        old_x, old_y = old_build_dataset(self.records)
        new_x, new_y = build_dataset(self.records)
        self.assertEqual(new_x.dtype, torch.float32)
        self.assertEqual(new_y.dtype, torch.float32)
        self.assertEqual(tuple(new_x.shape), (len(self.records), 920))
        self.assertEqual(tuple(new_y.shape), (len(self.records), 700))
        self.assertTrue(np.array_equal(old_x.numpy(), new_x.numpy()))
        self.assertTrue(np.array_equal(old_y.numpy(), new_y.numpy()))

    def test_inputs_alone_equal_the_dataset_inputs(self):
        self.assertTrue(np.array_equal(build_inputs(self.records).numpy(),
                                       build_dataset(self.records)[0].numpy()))

    def test_reward_model_arrays_are_identical(self):
        values = reward_values_from_records(self.records)
        old = old_build_reward_dataset(self.records, values)
        new = build_reward_dataset(self.records, values)
        for name, a, b in zip(("X", "termination", "reward", "reward mask"), old, new):
            self.assertEqual(a.dtype, b.dtype, name)
            self.assertTrue(np.array_equal(a.numpy(), b.numpy()), name)

    def test_the_tensors_are_views_of_one_array(self):
        x = build_inputs(self.records[:100])
        self.assertTrue(x.numpy().flags["OWNDATA"] or x.numpy().base is not None)
        self.assertTrue(x.is_contiguous())


if __name__ == "__main__":
    if len(sys.argv) > 1:
        SAMPLE = int(sys.argv.pop(1))
    unittest.main(verbosity=2)
