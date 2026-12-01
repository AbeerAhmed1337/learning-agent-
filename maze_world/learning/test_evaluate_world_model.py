import unittest
from contextlib import redirect_stdout
from io import StringIO

from env_utils import collect_transitions
from game_config import env_kwargs
from learning.evaluate_world_model import (
    REPORT_CHANNELS, build_final_report, chaser_distance_accuracy_report, print_key_facts)
from learning.world_model import WorldModel, build_dataset


def split_metrics(n):
    return {
        "n": n,
        "a_correct": n,
        "b_correct": n,
        "baseline_correct": n,
        "only_a_correct": 0,
        "only_b_correct": 0,
        "a_only_vs_baseline": 0,
        "baseline_only_vs_a": 0,
        "b_only_vs_baseline": 0,
        "baseline_only_vs_b": 0,
    }


class TestSparseEvaluationReports(unittest.TestCase):
    def test_build_final_report_skips_empty_level_and_channel_splits(self):
        paired = {}
        for channel in REPORT_CHANNELS:
            paired[channel] = {
                "overall": {
                    "critical": split_metrics(2),
                    "non_critical": split_metrics(2),
                },
                "level_3": {
                    "critical": split_metrics(0),
                    "non_critical": split_metrics(0),
                },
            }

        lines, details = build_final_report(paired, "model A", "model B")

        report = "\n".join(lines)
        self.assertIn("n=2", report)
        self.assertNotIn("n=0", report)
        self.assertEqual(details["weighted_vs_uniform"]["critical"]["player"]["overall"]["n"], 2)

    def test_key_facts_printer_skips_levels_without_applicable_transitions(self):
        facts = {
            "player_overall": {"accuracy": 1.0, "errors": 0, "n": 2},
            "player_by_level_critical": {
                "level_1": {"accuracy": None, "errors": 0, "n": 0},
                "level_2": {"accuracy": 1.0, "errors": 0, "n": 2},
            },
            "chaser_vs_baseline": {},
        }
        output = StringIO()
        with redirect_stdout(output):
            print_key_facts(facts, "sparse")

        self.assertNotIn("L1", output.getvalue())
        self.assertIn("L2", output.getvalue())

    def test_chaser_distance_report_handles_one_level_and_empty_scopes(self):
        records = collect_transitions(
            [1], 1, policy=lambda _: 4, base_seed=3, max_steps=1,
            env_kwargs=env_kwargs("v2"))
        X, Y = build_dataset(records)
        report = chaser_distance_accuracy_report(
            WorldModel(hidden_size=16), X, Y, records, near_distance=100)

        self.assertEqual(report["scopes"]["all_chaser_transitions"]["n"], 1)
        self.assertEqual(report["scopes"]["near_chaser"]["n"], 1)
        self.assertEqual(report["scopes"]["far_chaser"]["n"], 0)
        self.assertIsNone(report["scopes"]["far_chaser"]["accuracy"])


if __name__ == "__main__":
    unittest.main()
