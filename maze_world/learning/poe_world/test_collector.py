import json
from pathlib import Path
import pickle
import tempfile
import unittest

from learning.poe_world.collector import (
    collect_dataset,
    collect_episode,
    save_dataset,
    summarize_records,
)


class TrajectoryCollectorTests(unittest.TestCase):
    def test_collection_is_reproducible_and_records_context(self):
        first = collect_episode(
            level_index=1,
            episode_id=7,
            seed=8123,
            policy="random",
            max_steps=12,
            policy_seed=9912,
        )
        second = collect_episode(
            level_index=1,
            episode_id=7,
            seed=8123,
            policy="random",
            max_steps=12,
            policy_seed=9912,
        )

        self.assertEqual(first, second)
        self.assertTrue(first)
        for index, record in enumerate(first):
            self.assertEqual(record["env_version"], "v2")
            self.assertEqual(record["level"], 1)
            self.assertEqual(record["seed"], 8123)
            self.assertEqual(record["policy"], "random")
            self.assertEqual(record["steps_before"], index)
            self.assertEqual(record["steps_after"], index + 1)
            self.assertEqual(record["obs"][3], index % 15)

    def test_targeted_policies_collect_wall_collision_and_timeout(self):
        wall_records = collect_episode(
            level_index=0, episode_id=0, seed=90, policy="wall_bump", max_steps=5)
        timeout_records = collect_episode(
            level_index=0, episode_id=1, seed=91, policy="wait", max_steps=5)

        self.assertIn("wall_collision", summarize_records(wall_records)["event_tags"])
        self.assertEqual(timeout_records[-1]["outcome"], "timeout")
        self.assertIn("timeout", timeout_records[-1]["event_tags"])

    def test_dataset_covers_requested_levels_policies_and_metadata(self):
        records, metadata = collect_dataset(
            levels=(0, 1, 2),
            episodes_per_policy=1,
            policies=("random", "wait"),
            base_seed=700,
            max_steps=4,
        )

        self.assertEqual(metadata["environment_version"], "v2")
        self.assertEqual(set(metadata["levels"]), {"0", "1", "2"})
        self.assertEqual(set(metadata["coverage"]["transitions_by_level"]), {"0", "1", "2"})
        self.assertEqual(set(metadata["coverage"]["transitions_by_policy"]), {"random", "wait"})
        self.assertEqual(len(records), metadata["coverage"]["transition_count"])

    def test_saves_pickle_and_metadata_without_overwriting(self):
        records = collect_episode(
            level_index=0, episode_id=0, seed=101, policy="wait", max_steps=2)
        metadata = {"coverage": summarize_records(records), "environment_version": "v2"}
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "sample.pkl"
            data_path, metadata_path = save_dataset(records, metadata, output)

            with data_path.open("rb") as stream:
                self.assertEqual(pickle.load(stream), records)
            with metadata_path.open(encoding="utf-8") as stream:
                self.assertEqual(json.load(stream), metadata)
            with self.assertRaises(FileExistsError):
                save_dataset(records, metadata, output)


if __name__ == "__main__":
    unittest.main()
