"""Audit Phase 4 expert predictions against collected V2 transitions."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import pickle

from game_config import DEFAULT_MAX_STEPS
from learning.poe_world.adapter import observation_to_state
from learning.poe_world.experts import TransitionContext, build_experts

PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA = PACKAGE_DIR / "data" / "poe_v2_trajectories.pkl"
DEFAULT_REPORT = PACKAGE_DIR / "results" / "phase4_expert_audit.json"
ENEMY_FIELDS = {
    "position": 1,
    "path_index": 2,
    "direction": 3,
    "last_seen": 4,
    "memory_left": 5,
}
EVENT_FIELDS = {
    "wall_bump": "wall_bump",
    "coin_collected": "coin_collected",
    "player_caught": "player_caught",
    "exit_reached": "exit_reached",
}


def observed_attribute(record, attribute):
    observation = record["next_obs"]
    if attribute == "player.position":
        return observation[0]
    if attribute == "coins.remaining":
        return observation[1]
    if attribute == "tick_phase":
        return observation[3]
    if attribute.startswith("enemy["):
        enemy_index_text, field = attribute[6:].split("].", 1)
        if field not in ENEMY_FIELDS:
            raise ValueError(f"unknown enemy attribute: {attribute}")
        return observation[2][int(enemy_index_text)][ENEMY_FIELDS[field]]
    if attribute.startswith("event."):
        event_name = EVENT_FIELDS.get(attribute[6:])
        if event_name is None:
            raise ValueError(f"unknown event attribute: {attribute}")
        return event_name in record["events"]
    if attribute in ("terminated", "truncated", "outcome"):
        return record[attribute]
    raise ValueError(f"unknown prediction attribute: {attribute}")


def audit_records(records, max_steps=DEFAULT_MAX_STEPS):
    """Measure exact matches and weighted-support coverage per expert attribute."""
    metrics = defaultdict(lambda: {
        "predictions": 0,
        "matches": 0,
        "weighted_predictions": 0,
        "weighted_support_matches": 0,
        "observed_mass_sum": 0.0,
        "attributes": defaultdict(lambda: {
            "predictions": 0,
            "matches": 0,
            "weighted_predictions": 0,
            "weighted_support_matches": 0,
            "observed_mass_sum": 0.0,
        }),
    })
    experts = build_experts()

    for record in records:
        state = observation_to_state(
            record["obs"],
            level_index=record["level"],
            steps=record["steps_before"],
            max_steps=max_steps,
        )
        context = TransitionContext.from_state_action(state, record["action"])
        for expert in experts:
            prediction = expert.predict(context)
            expert_metric = metrics[expert.name]
            for attribute, predicted_value in prediction.assignments.items():
                matches = predicted_value == observed_attribute(record, attribute)
                for target in (expert_metric, expert_metric["attributes"][attribute]):
                    target["predictions"] += 1
                    target["matches"] += int(matches)
            for attribute, outcomes in prediction.alternatives.items():
                actual = observed_attribute(record, attribute)
                observed_mass = sum(
                    outcome.mass for outcome in outcomes if outcome.value == actual
                )
                for target in (expert_metric, expert_metric["attributes"][attribute]):
                    target["predictions"] += 1
                    target["weighted_predictions"] += 1
                    target["matches"] += int(observed_mass > 0.0)
                    target["weighted_support_matches"] += int(observed_mass > 0.0)
                    target["observed_mass_sum"] += observed_mass

    report = {
        "report_version": 1,
        "scope": (
            "Development-dataset audit only; these transitions are not an untouched "
            "held-out evaluation set."
        ),
        "transition_count": len(records),
        "experts": {},
    }
    for expert_name, metric in sorted(metrics.items()):
        attributes = {}
        for attribute, values in sorted(metric["attributes"].items()):
            count = values["predictions"]
            weighted_count = values["weighted_predictions"]
            attributes[attribute] = {
                "predictions": count,
                "matches": values["matches"],
                "accuracy_or_support_coverage": values["matches"] / count if count else None,
                "weighted_predictions": weighted_count,
                "mean_observed_branch_mass": (
                    values["observed_mass_sum"] / weighted_count if weighted_count else None
                ),
            }
        count = metric["predictions"]
        report["experts"][expert_name] = {
            "predictions": count,
            "matches": metric["matches"],
            "accuracy_or_support_coverage": metric["matches"] / count if count else None,
            "weighted_predictions": metric["weighted_predictions"],
            "mean_observed_branch_mass": (
                metric["observed_mass_sum"] / metric["weighted_predictions"]
                if metric["weighted_predictions"] else None
            ),
            "attributes": attributes,
        }
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    args = parser.parse_args(argv)

    with args.data.open("rb") as stream:
        records = pickle.load(stream)
    report = audit_records(records, max_steps=args.max_steps)
    report["dataset"] = str(args.data)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps({
        name: {
            "accuracy_or_support_coverage": values["accuracy_or_support_coverage"],
            "predictions": values["predictions"],
            "mean_observed_branch_mass": values["mean_observed_branch_mass"],
        }
        for name, values in report["experts"].items()
    }, indent=2, sort_keys=True))
    print(f"Saved audit to {args.output}")


if __name__ == "__main__":
    main()
