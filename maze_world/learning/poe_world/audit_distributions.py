"""Validate Phase 5 categorical distributions on a deterministic dataset sample."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import pickle

from game_config import DEFAULT_MAX_STEPS
from learning.poe_world.adapter import observation_to_state
from learning.poe_world.distributions import (
    PREDICTION_LOG_NOISE,
    build_attribute_domains,
    prediction_to_distributions,
)
from learning.poe_world.experts import TransitionContext, build_experts

PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA = PACKAGE_DIR / "data" / "poe_v2_trajectories.pkl"
DEFAULT_REPORT = PACKAGE_DIR / "results" / "phase5_distribution_validation.json"


def audit_records(records, sample_size=128, max_steps=DEFAULT_MAX_STEPS):
    """Check normalized outputs and report explicit, uniform, and stochastic features."""
    if sample_size <= 0:
        raise ValueError("sample_size must be positive")
    if not records:
        raise ValueError("records must not be empty")

    stride = max(1, len(records) // sample_size)
    sample = records[::stride][:sample_size]
    metrics = defaultdict(lambda: {
        "predicted_attributes": 0,
        "uniform_attributes": 0,
        "stochastic_attributes": 0,
        "distribution_count": 0,
        "normalization_failures": 0,
        "minimum_probability": 1.0,
        "maximum_probability": 0.0,
    })

    for record in sample:
        state = observation_to_state(
            record["obs"],
            level_index=record["level"],
            steps=record["steps_before"],
            max_steps=max_steps,
        )
        context = TransitionContext.from_state_action(state, record["action"])
        domains = build_attribute_domains(context)

        for expert in build_experts():
            prediction = expert.predict(context)
            distributions = prediction_to_distributions(prediction, domains)
            predicted = prediction.assignments.keys() | prediction.alternatives.keys()
            metric = metrics[expert.name]
            metric["predicted_attributes"] += len(predicted)
            metric["uniform_attributes"] += len(domains.keys() - predicted)
            metric["stochastic_attributes"] += len(prediction.alternatives)
            metric["distribution_count"] += len(distributions)
            for distribution in distributions.values():
                probabilities = distribution.probabilities
                if abs(sum(probabilities) - 1.0) > 1e-12:
                    metric["normalization_failures"] += 1
                metric["minimum_probability"] = min(
                    metric["minimum_probability"], min(probabilities))
                metric["maximum_probability"] = max(
                    metric["maximum_probability"], max(probabilities))

    return {
        "report_version": 1,
        "scope": (
            "Deterministic sample validation only; this checks categorical "
            "normalization and support, not held-out predictive performance."
        ),
        "transition_count": len(sample),
        "dataset_transition_count": len(records),
        "sampling": "records[::max(1, len(records) // sample_size)][:sample_size]",
        "smoothing_log_score": PREDICTION_LOG_NOISE,
        "expert_metrics": {
            expert: dict(values) for expert, values in sorted(metrics.items())
        },
        "normalization_failure_count": sum(
            values["normalization_failures"] for values in metrics.values()
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--sample-size", type=int, default=128)
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    args = parser.parse_args(argv)

    with args.data.open("rb") as stream:
        records = pickle.load(stream)
    report = audit_records(
        records,
        sample_size=args.sample_size,
        max_steps=args.max_steps,
    )
    report["dataset"] = str(args.data)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(report["expert_metrics"], indent=2, sort_keys=True))
    print(f"Saved distribution validation to {args.output}")


if __name__ == "__main__":
    main()
