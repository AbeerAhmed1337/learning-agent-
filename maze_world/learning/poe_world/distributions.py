"""Convert sparse expert predictions into factorized categorical distributions."""

from dataclasses import dataclass
from math import exp, fsum, isclose, isfinite, log
from typing import Mapping, Sequence

from game_config import CHASER_MEMORY_TICKS, LEVELS, TICK_PERIOD
from learning.poe_world.experts import ExpertPrediction, TransitionContext

PREDICTION_LOG_NOISE = -10.0
OUTCOMES = ("playing", "success", "caught", "timeout")
EVENT_ATTRIBUTES = (
    "event.wall_bump",
    "event.coin_collected",
    "event.player_caught",
    "event.exit_reached",
)


@dataclass(frozen=True)
class CategoricalDistribution:
    """A normalized categorical distribution over one attribute's domain."""

    values: tuple[object, ...]
    probabilities: tuple[float, ...]

    def __post_init__(self):
        if not self.values or len(self.values) != len(self.probabilities):
            raise ValueError("values and probabilities must have the same non-zero length")
        try:
            if len(set(self.values)) != len(self.values):
                raise ValueError("distribution values must be unique")
        except TypeError as error:
            raise ValueError("distribution values must be hashable") from error
        if any(not isfinite(probability) or probability < 0 for probability in self.probabilities):
            raise ValueError("probabilities must be finite and non-negative")
        if not isclose(fsum(self.probabilities), 1.0, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError("probabilities must sum to 1")

    def as_mapping(self) -> dict[object, float]:
        """Return probabilities keyed by their categorical values."""
        return dict(zip(self.values, self.probabilities))


def build_attribute_domains(context: TransitionContext) -> dict[str, tuple[object, ...]]:
    """Build the V2 output domains for all expert-predicted attributes."""
    state = context.state
    walkable = tuple(
        (row, column)
        for row, line in enumerate(state.layout)
        for column, cell in enumerate(line)
        if cell != "#"
    )
    initial_coins = tuple(sorted(LEVELS[state.level_index]["coins"]))
    coin_subsets = tuple(
        tuple(coin for index, coin in enumerate(initial_coins) if mask & (1 << index))
        for mask in range(1 << len(initial_coins))
    )
    domains: dict[str, tuple[object, ...]] = {
        "player.position": walkable,
        "coins.remaining": coin_subsets,
        "tick_phase": tuple(range(TICK_PERIOD)),
        "terminated": (False, True),
        "truncated": (False, True),
        "outcome": OUTCOMES,
    }
    domains.update({attribute: (False, True) for attribute in EVENT_ATTRIBUTES})

    enemy_definitions = LEVELS[state.level_index]["enemies"]
    for index, enemy in enumerate(state.enemies):
        prefix = f"enemy[{index}]"
        domains[f"{prefix}.position"] = walkable
        if enemy.kind == "patrol":
            path_length = len(enemy_definitions[index]["path"])
            domains[f"{prefix}.path_index"] = tuple(range(path_length))
            domains[f"{prefix}.direction"] = (-1, 1)
        elif enemy.kind == "chaser":
            domains[f"{prefix}.path_index"] = (0,)
            domains[f"{prefix}.direction"] = (1,)
            domains[f"{prefix}.last_seen"] = (None, *walkable)
            domains[f"{prefix}.memory_left"] = tuple(
                range(CHASER_MEMORY_TICKS + 1)
            )
        else:
            raise ValueError(f"unknown enemy kind: {enemy.kind!r}")

    return domains


def _validated_domain(attribute: str, domain: Sequence[object]) -> tuple[object, ...]:
    if isinstance(domain, (str, bytes)):
        raise ValueError(f"domain for {attribute!r} must be a sequence of values")
    values = tuple(domain)
    if not values:
        raise ValueError(f"domain for {attribute!r} must not be empty")
    try:
        if len(set(values)) != len(values):
            raise ValueError(f"domain for {attribute!r} contains duplicate values")
    except TypeError as error:
        raise ValueError(f"domain for {attribute!r} must contain hashable values") from error
    return values


def _normalize_log_scores(log_scores: Sequence[float]) -> tuple[float, ...]:
    peak = max(log_scores)
    weights = tuple(exp(score - peak) for score in log_scores)
    total = fsum(weights)
    return tuple(weight / total for weight in weights)


def prediction_to_distributions(
    prediction: ExpertPrediction,
    attribute_domains: Mapping[str, Sequence[object]],
    log_noise: float = PREDICTION_LOG_NOISE,
) -> dict[str, CategoricalDistribution]:
    """Expand one expert's sparse output into normalized per-attribute distributions.

    Assigned values use a zero log-score and alternatives receive ``log_noise``.
    Explicit branch probabilities retain their relative log-scores, floored at
    ``log_noise`` as in the reference implementation. Attributes omitted by the
    expert are uniform. Each attribute remains independent; no joint distribution
    or Product-of-Experts operation is performed here.
    """
    if not isfinite(log_noise) or log_noise > 0:
        raise ValueError("log_noise must be finite and non-positive")

    domains = {
        attribute: _validated_domain(attribute, domain)
        for attribute, domain in attribute_domains.items()
    }
    predicted_attributes = prediction.assignments.keys() | prediction.alternatives.keys()
    unknown_attributes = predicted_attributes - domains.keys()
    if unknown_attributes:
        raise ValueError(f"no domain provided for predicted attributes: {sorted(unknown_attributes)}")

    distributions = {}
    for attribute, values in domains.items():
        value_indices = {value: index for index, value in enumerate(values)}
        if attribute in prediction.assignments:
            predicted_value = prediction.assignments[attribute]
            if predicted_value not in value_indices:
                raise ValueError(
                    f"assigned value for {attribute!r} is outside its domain: "
                    f"{predicted_value!r}"
                )
            scores = [log_noise] * len(values)
            scores[value_indices[predicted_value]] = 0.0
        elif attribute in prediction.alternatives:
            masses: dict[object, float] = {}
            for outcome in prediction.alternatives[attribute]:
                if outcome.value not in value_indices:
                    raise ValueError(
                        f"alternative value for {attribute!r} is outside its domain: "
                        f"{outcome.value!r}"
                    )
                masses[outcome.value] = masses.get(outcome.value, 0.0) + outcome.mass
            scores = [log_noise] * len(values)
            for value, mass in masses.items():
                score = float("-inf") if mass == 0 else log(mass)
                scores[value_indices[value]] = max(score, log_noise)
        else:
            scores = [0.0] * len(values)

        distributions[attribute] = CategoricalDistribution(
            values=values,
            probabilities=_normalize_log_scores(scores),
        )

    return distributions
