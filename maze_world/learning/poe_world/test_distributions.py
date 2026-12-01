from dataclasses import replace
from math import exp
import unittest

from environment import MazeEnv
from game_config import WAIT, env_kwargs
from learning.poe_world.adapter import EnemyState, observation_to_state
from learning.poe_world.distributions import (
    PREDICTION_LOG_NOISE,
    build_attribute_domains,
    prediction_to_distributions,
)
from learning.poe_world.experts import (
    BranchOutcome,
    ExpertPrediction,
    PatrolMovementExpert,
    TransitionContext,
)


def make_context(level_index=2, steps=4, enemies=None):
    env = MazeEnv(level_index, seed=17, **env_kwargs("v2"))
    observation, _ = env.reset(seed=17)
    state = observation_to_state(observation, level_index, steps=0)
    state = replace(
        state,
        enemies=state.enemies if enemies is None else tuple(enemies),
        tick_phase=steps % 15,
        steps=steps,
    )
    return TransitionContext.from_state_action(state, WAIT)


class ExpertDistributionTests(unittest.TestCase):
    def test_assignment_gets_reference_log_noise_and_normalizes(self):
        prediction = ExpertPrediction("assigned", {"position": "center"}, {})

        distribution = prediction_to_distributions(
            prediction, {"position": ("left", "center", "right")})["position"]
        probabilities = distribution.as_mapping()
        expected_noise = exp(PREDICTION_LOG_NOISE)

        self.assertAlmostEqual(probabilities["left"], expected_noise / (1 + 2 * expected_noise))
        self.assertGreater(probabilities["center"], 0.99)
        self.assertAlmostEqual(sum(probabilities.values()), 1.0)

    def test_unassigned_attributes_are_uniform(self):
        prediction = ExpertPrediction("sparse", {"known": 1}, {})

        distributions = prediction_to_distributions(
            prediction,
            {"known": (0, 1), "unknown": ("a", "b", "c")},
        )

        self.assertEqual(
            distributions["unknown"].probabilities,
            (1 / 3, 1 / 3, 1 / 3),
        )

    def test_weighted_alternatives_keep_relative_mass_after_smoothing(self):
        prediction = ExpertPrediction(
            "stochastic",
            {},
            {"position": (
                BranchOutcome("route", 0.85),
                BranchOutcome("random", 0.15),
            )},
        )

        distribution = prediction_to_distributions(
            prediction, {"position": ("route", "random", "other")})["position"]
        probabilities = distribution.as_mapping()

        self.assertAlmostEqual(probabilities["route"] / probabilities["random"], 0.85 / 0.15)
        self.assertGreater(probabilities["other"], 0.0)
        self.assertAlmostEqual(sum(probabilities.values()), 1.0)

    def test_patrol_alternatives_keep_v2_route_to_random_mass_ratio(self):
        context = make_context(
            enemies=(EnemyState("patrol", (3, 2), 0, 1, None, 0),),
        )
        prediction = PatrolMovementExpert().predict(context)
        domains = build_attribute_domains(context)

        distribution = prediction_to_distributions(
            prediction, domains)["enemy[0].position"]
        probabilities = distribution.as_mapping()
        route_outcome = max(
            prediction.alternatives["enemy[0].position"],
            key=lambda outcome: outcome.mass,
        )
        random_outcome = next(
            outcome
            for outcome in prediction.alternatives["enemy[0].position"]
            if outcome.value != route_outcome.value
        )

        self.assertAlmostEqual(
            probabilities[route_outcome.value] / probabilities[random_outcome.value],
            route_outcome.mass / random_outcome.mass,
        )
        self.assertTrue(all(
            abs(sum(dist.probabilities) - 1.0) < 1e-12
            for dist in prediction_to_distributions(prediction, domains).values()
        ))

    def test_domains_cover_every_attribute_from_all_experts(self):
        from learning.poe_world.experts import build_experts

        context = make_context()
        domains = build_attribute_domains(context)
        predicted_attributes = set()
        for expert in build_experts():
            prediction = expert.predict(context)
            predicted_attributes.update(prediction.assignments)
            predicted_attributes.update(prediction.alternatives)

        self.assertEqual(predicted_attributes - domains.keys(), set())
        self.assertTrue(all(domains.values()))

    def test_rejects_unknown_attributes_and_values_outside_the_domain(self):
        with self.assertRaisesRegex(ValueError, "no domain provided"):
            prediction_to_distributions(
                ExpertPrediction("unknown", {"new.feature": 1}, {}),
                {"known.feature": (1,)},
            )

        with self.assertRaisesRegex(ValueError, "outside its domain"):
            prediction_to_distributions(
                ExpertPrediction("invalid", {"position": "nowhere"}, {}),
                {"position": ("here",)},
            )

    def test_rejects_invalid_domains_and_smoothing_values(self):
        prediction = ExpertPrediction("valid", {"value": 1}, {})
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            prediction_to_distributions(prediction, {"value": ()})
        with self.assertRaisesRegex(ValueError, "duplicate"):
            prediction_to_distributions(prediction, {"value": (1, 1)})
        with self.assertRaisesRegex(ValueError, "log_noise"):
            prediction_to_distributions(prediction, {"value": (1,)}, log_noise=0.1)


if __name__ == "__main__":
    unittest.main()
