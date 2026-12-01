import unittest
from dataclasses import replace

from environment import MazeEnv
from game_config import WAIT, env_kwargs
from learning.poe_world.adapter import EnemyState, observation_to_state
from learning.poe_world.experts import (
    ChaserMovementExpert,
    ChaserPerceptionExpert,
    CoinExpert,
    EnemyCollisionExpert,
    EpisodeTerminationExpert,
    ExitExpert,
    PatrolMovementExpert,
    PlayerMovementExpert,
    TickPhaseExpert,
    TransitionContext,
    WallCollisionExpert,
    build_experts,
)


def make_state(level_index=0, steps=0, max_steps=300, player=None, coins=None, enemies=None):
    env = MazeEnv(level_index, seed=17, max_steps=max_steps, **env_kwargs("v2"))
    observation, _ = env.reset(seed=17)
    state = observation_to_state(observation, level_index, steps=0, max_steps=max_steps)
    return replace(
        state,
        player=state.player if player is None else player,
        coins_remaining=state.coins_remaining if coins is None else tuple(coins),
        enemies=state.enemies if enemies is None else tuple(enemies),
        tick_phase=steps % 15,
        steps=steps,
    )


class ProgrammaticExpertTests(unittest.TestCase):
    def test_builds_all_ten_independent_experts(self):
        experts = build_experts()

        self.assertEqual(len(experts), 10)
        self.assertEqual(len({expert.name for expert in experts}), 10)

    def test_player_movement_and_wall_collision_have_separate_attributes(self):
        state = make_state(player=(1, 1))
        context = TransitionContext.from_state_action(state, action=0)

        movement = PlayerMovementExpert().predict(context)
        wall = WallCollisionExpert().predict(context)

        self.assertEqual(movement.assignments, {"player.position": (1, 1)})
        self.assertEqual(wall.assignments, {"event.wall_bump": True})

    def test_coin_expert_removes_coin_at_post_action_player_position(self):
        state = make_state(player=(1, 3), coins=((1, 4), (3, 7)))
        context = TransitionContext.from_state_action(state, action=3)

        prediction = CoinExpert().predict(context)

        self.assertEqual(prediction.assignments["coins.remaining"], ((3, 7),))
        self.assertTrue(prediction.assignments["event.coin_collected"])

    def test_patrol_expert_represents_v2_branch_mass_and_combines_duplicate_cell(self):
        state = make_state(
            steps=4,
            player=(1, 1),
            enemies=(EnemyState("patrol", (5, 4), 0, 1, None, 0),),
        )
        context = TransitionContext.from_state_action(state, WAIT)

        prediction = PatrolMovementExpert().predict(context)
        route_mass = {
            outcome.value: outcome.mass
            for outcome in prediction.alternatives["enemy[0].position"]
        }

        self.assertAlmostEqual(route_mass[(5, 5)], 0.85)
        self.assertEqual(len(route_mass), 4)
        self.assertAlmostEqual(sum(route_mass.values()), 1.0)
        self.assertEqual(prediction.assignments["enemy[0].path_index"], 0)
        self.assertEqual(prediction.assignments["enemy[0].direction"], 1)

    def test_chaser_detection_memory_and_scheduled_movement(self):
        state = make_state(
            level_index=1,
            steps=2,
            player=(1, 1),
            enemies=(
                EnemyState("patrol", (5, 4), 0, 1, None, 0),
                EnemyState("chaser", (3, 1), 0, 1, None, 0),
            ),
        )
        context = TransitionContext.from_state_action(state, WAIT)

        perception = ChaserPerceptionExpert().predict(context)
        movement = ChaserMovementExpert().predict(context)

        self.assertEqual(perception.assignments["enemy[1].last_seen"], (1, 1))
        self.assertEqual(perception.assignments["enemy[1].memory_left"], 12)
        self.assertEqual(movement.assignments["enemy[1].position"], (2, 1))

    def test_chaser_memory_expires_after_countdown_reaches_zero(self):
        state = make_state(
            level_index=1,
            steps=4,
            player=(1, 1),
            enemies=(
                EnemyState("patrol", (5, 4), 0, 1, None, 0),
                EnemyState("chaser", (7, 7), 0, 1, (2, 2), 1),
            ),
        )
        prediction = ChaserPerceptionExpert().predict(
            TransitionContext.from_state_action(state, WAIT))

        self.assertIsNone(prediction.assignments["enemy[1].last_seen"])
        self.assertEqual(prediction.assignments["enemy[1].memory_left"], 0)

    def test_collision_exit_timeout_and_tick_phase_experts(self):
        collision_state = make_state(
            player=(1, 1),
            enemies=(EnemyState("patrol", (1, 2), 0, 1, None, 0),),
        )
        collision_context = TransitionContext.from_state_action(collision_state, 3)
        collision = EnemyCollisionExpert().predict(collision_context)
        self.assertTrue(collision.assignments["event.player_caught"])

        exit_state = make_state(player=(8, 7))
        exit_context = TransitionContext.from_state_action(exit_state, 3)
        self.assertTrue(ExitExpert().predict(exit_context).assignments["event.exit_reached"])
        termination = EpisodeTerminationExpert().predict(exit_context)
        self.assertEqual(termination.assignments["outcome"], "success")

        timeout_state = make_state(steps=0, max_steps=1, player=(1, 1))
        timeout_context = TransitionContext.from_state_action(timeout_state, WAIT)
        timeout = EpisodeTerminationExpert().predict(timeout_context)
        self.assertEqual(timeout.assignments["truncated"], True)
        self.assertEqual(timeout.assignments["outcome"], "timeout")
        self.assertEqual(TickPhaseExpert().predict(timeout_context).assignments["tick_phase"], 1)


if __name__ == "__main__":
    unittest.main()
