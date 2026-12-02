"""PoE simulator for the existing depth-one planner interface."""

import json
import math

import numpy as np
import torch

from env_utils import encode_state, flatten_state
from game_config import NUM_ACTIONS, REWARDS, TICK_PERIOD
from learning.planner import (
    CAUGHT,
    CONTINUE,
    EXIT,
    Step,
    check_reward_classes,
)
from learning.reward_model import load_reward_model
from poe.framework import MAX_LIST_CELLS, _to_cells, load_experts
from poe.objects import KINDS, WAIT, level_map, make_scene

DEFAULT_EXPERTS = "poe/experts/batch02.py"
DEFAULT_FIT_REPORT = "poe/results/step3_base_local_eval.json"
DEFAULT_REWARD = "reward_done_v2_game2"
DEFAULT_GUARD_SAMPLES = 8


def _observation_from_env(env):
    enemy_states = tuple(
        (
            enemy["type"],
            tuple(enemy["pos"]),
            int(enemy["path_index"]),
            int(enemy["direction"]),
            None if enemy["last_seen"] is None else tuple(enemy["last_seen"]),
            int(enemy["memory_left"]),
        )
        for enemy in env.enemies
    )
    return (
        tuple(env.player),
        tuple(sorted(tuple(coin) for coin in env.coins_remaining)),
        enemy_states,
        int(env.steps % TICK_PERIOD),
    )


def _load_expert_weights(expert_file, fit_report):
    experts = load_experts(expert_file)
    with open(fit_report, "r", encoding="utf-8") as f:
        report = json.load(f)
    hyperparameters = report["hyperparameters"]
    support = hyperparameters["support"]
    if support not in ("local", "walkable"):
        raise ValueError(f"unsupported PoE support in {fit_report}: {support}")
    nu = float(hyperparameters["nu"])
    if not 0.0 < nu < 1.0:
        raise ValueError(f"invalid PoE nu in {fit_report}: {nu}")

    by_kind = {}
    for kind in KINDS:
        kind_experts = [expert for expert in experts if expert.kind == kind]
        rows = report["kinds"][kind]["experts"]
        report_names = [row["expert"].rsplit(".", 1)[-1] for row in rows]
        expert_names = [expert.name.rsplit(".", 1)[-1] for expert in kind_experts]
        if report_names != expert_names:
            raise ValueError(f"{kind}: expert order does not match {fit_report}")
        if not kind_experts:
            raise ValueError(f"{kind}: no experts found in {expert_file}")
        by_kind[kind] = (
            kind_experts,
            np.asarray([float(row["weight"]) for row in rows], dtype=np.float64),
        )
    return by_kind, support, nu


def _predict_distribution(scene, me, experts, weights, action, support, nu):
    lm = scene.level
    candidates = ({me.pos, *lm.neighbors(me.pos)}
                  if support == "local" else set(lm.cells))
    candidates = sorted(candidates, key=lm.index.__getitem__)
    candidate_set = set(candidates)
    scores = {cell: 0.0 for cell in candidates}

    for expert, weight in zip(experts, weights):
        if weight == 0:
            continue
        output = _to_cells(expert.fn(scene, me, action))
        if output is None:
            continue
        cells = sorted({cell for cell in output if cell in lm.index})
        if not cells or len(cells) > MAX_LIST_CELLS:
            continue
        cells = [cell for cell in cells if cell in candidate_set]
        if not cells:
            continue
        contribution = float(weight) * max(
            math.log((1.0 / nu) / len(cells)), 0.0)
        for cell in cells:
            scores[cell] += contribution

    logits = np.asarray([scores[cell] for cell in candidates], dtype=np.float64)
    probabilities = np.exp(logits - logits.max())
    probabilities /= probabilities.sum()
    return list(zip(candidates, probabilities.tolist()))


def _map_cell(distribution, lm):
    return min(distribution, key=lambda item: (-item[1], lm.index[item[0]]))[0]


class PoEWorldSimulator:
    """Predict five action outcomes with fitted PoE distributions and a reward head.

    The player uses its MAP cell. Each patrol and chaser is sampled independently
    from its PoE distribution; the planner averages the scores of K joint samples.
    No environment clones are used for predicted guard positions.

    Set rule_based_reward=True for large maps; this bypasses the fixed-size learned
    reward head and uses the game's step, wall-bump, and coin reward rules (non-PoE).
    """

    name = "poe"

    def __init__(
        self,
        expert_file=DEFAULT_EXPERTS,
        fit_report=DEFAULT_FIT_REPORT,
        reward_variant=DEFAULT_REWARD,
        reward_hidden=128,
        guard_samples=DEFAULT_GUARD_SAMPLES,
        coin_reward=None,
        seed=0,
        rule_based_reward=False,
    ):
        if guard_samples < 1:
            raise ValueError("guard_samples must be at least 1")
        if seed < 0:
            raise ValueError("seed must be non-negative")
        self.models, self.support, self.nu = _load_expert_weights(
            expert_file, fit_report)
        self.guard_samples = int(guard_samples)
        self.seed = int(seed)

        self.rule_based_reward = bool(rule_based_reward)
        if self.rule_based_reward:
            self.reward_model = None
            self.reward_values = ()
            self.non_terminal_idx = []
            self.reward_variant = "rule_step_wall_coin_non_poe"
            self._classes_checked = True
        else:
            self.reward_model = load_reward_model(reward_variant, reward_hidden)
            self.reward_values = self.reward_model.reward_values
            self.non_terminal_idx = [
                i for i, value in enumerate(self.reward_values) if abs(value) < 5
            ]
            if not self.non_terminal_idx:
                raise ValueError(f"{reward_variant}: reward head has no non-terminal classes")
            self.reward_variant = reward_variant
            self._classes_checked = coin_reward is not None
            if coin_reward is not None:
                check_reward_classes(self.reward_values, coin_reward, reward_variant)

        self.name = f"poe+{self.support}+{self.reward_variant}+K{self.guard_samples}"
        self.rng = np.random.default_rng(self.seed)

    def _reseed_for_episode(self, env):
        if env.steps == 0:
            self.rng = np.random.default_rng(
                [self.seed, int(env.initial_seed), int(env.level_index)])

    def _action_rewards(self, env):
        if self.reward_model is None:
            raise RuntimeError("learned reward head is unavailable in rule-reward mode")
        state = flatten_state(*encode_state(env))
        inputs = np.concatenate(
            (
                np.tile(state, (NUM_ACTIONS, 1)),
                np.eye(NUM_ACTIONS, dtype=np.float32),
            ),
            axis=1,
        )
        with torch.no_grad():
            _, reward_logits = self.reward_model(torch.tensor(inputs, dtype=torch.float32))
        predicted_indices = reward_logits.argmax(dim=1).numpy()
        non_terminal_logits = reward_logits[:, self.non_terminal_idx]
        non_terminal_indices = non_terminal_logits.argmax(dim=1).numpy()
        rewards = []
        for action in range(NUM_ACTIONS):
            rewards.append((
                float(self.reward_values[predicted_indices[action]]),
                float(self.reward_values[self.non_terminal_idx[
                    non_terminal_indices[action]]]),
            ))
        return rewards

    def expand(self, env):
        if not self._classes_checked:
            check_reward_classes(self.reward_values, env.coin_reward, self.reward_variant)
            self._classes_checked = True
        self._reseed_for_episode(env)

        lm = level_map(env.level_index)
        scene = make_scene(_observation_from_env(env), lm)
        action_distributions = []
        for action in range(NUM_ACTIONS):
            action_distributions.append({
                kind: [
                    _predict_distribution(
                        scene, me, self.models[kind][0], self.models[kind][1],
                        action, self.support, self.nu)
                    for me in scene.instances(kind)
                ]
                for kind in KINDS
            })

        rewards = None if self.rule_based_reward else self._action_rewards(env)
        steps = []
        for action, distributions in enumerate(action_distributions):
            player_distribution = distributions["player"][0]
            player = _map_cell(player_distribution, lm)
            remaining_coins = frozenset(
                coin for coin in env.coins_remaining if tuple(coin) != player
            )
            samples = []
            for _ in range(self.guard_samples):
                patrols = [
                    distribution[self.rng.choice(
                        len(distribution), p=[item[1] for item in distribution])][0]
                    for distribution in distributions["patrol"]
                ]
                chasers = [
                    distribution[self.rng.choice(
                        len(distribution), p=[item[1] for item in distribution])][0]
                    for distribution in distributions["chaser"]
                ]
                guards = patrols + chasers
                if player in guards:
                    outcome = CAUGHT
                elif player == tuple(env.level["exit"]):
                    outcome = EXIT
                else:
                    outcome = CONTINUE
                if rewards is None:
                    non_terminal_reward = REWARDS["step"]
                    wall_bump = (
                        action != WAIT
                        and scene.step_cell(scene.player.pos, action) == scene.player.pos
                    )
                    if wall_bump:
                        non_terminal_reward += REWARDS["invalid_move"]
                    if player in env.coins_remaining:
                        non_terminal_reward += env.coin_reward
                    reward = non_terminal_reward
                    if outcome == CAUGHT:
                        reward += REWARDS["caught"]
                    elif outcome == EXIT:
                        reward += REWARDS["exit"]
                else:
                    terminal_reward, non_terminal_reward = rewards[action]
                    reward = non_terminal_reward if outcome == CONTINUE else terminal_reward
                samples.append(Step(
                    reward, outcome, player, guards,
                    extra={"non_terminal_reward": non_terminal_reward},
                    coins=remaining_coins,
                ))
            step = samples[0]
            step.extra["samples"] = samples
            step.extra["player_probability"] = dict(player_distribution)[player]
            steps.append(step)
        return steps
