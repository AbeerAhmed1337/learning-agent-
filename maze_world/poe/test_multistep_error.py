from poe.multistep_error import advance_observation
from poe.objects import level_map


def _level():
    return {
        "name": "test",
        "layout": [
            "#########",
            "#.......#",
            "#.......#",
            "#.......#",
            "#.......#",
            "#.......#",
            "#.......#",
            "#.......#",
            "#########",
        ],
        "exit": (7, 7),
        "enemies": [
            {"type": "patrol", "path": [(3, 2), (3, 3), (3, 4)]},
            {"type": "chaser", "path": []},
        ],
    }


def test_advance_observation_updates_coin_tick_and_patrol_waypoint():
    lm = level_map(_level())
    obs = (
        (1, 1),
        ((1, 2), (3, 1)),
        (
            ("patrol", (3, 2), 0, 1, None, 0),
            ("chaser", (7, 7), 0, 1, (7, 6), 2),
        ),
        14,
    )

    next_obs = advance_observation(
        obs, {"player": [(1, 2)], "patrol": [(3, 3)], "chaser": [(7, 6)]}, lm
    )

    assert next_obs[0] == (1, 2)
    assert next_obs[1] == ((3, 1),)
    assert next_obs[2][0] == ("patrol", (3, 3), 1, 1, None, 0)
    assert next_obs[2][1] == ("chaser", (7, 6), 0, 1, (7, 6), 1)
    assert next_obs[3] == 0


def test_advance_observation_refreshes_chaser_memory_on_detection():
    lm = level_map(_level())
    obs = (
        (1, 1),
        (),
        (("chaser", (2, 1), 0, 1, None, 0),),
        0,
    )

    next_obs = advance_observation(
        obs, {"player": [(1, 2)], "patrol": [], "chaser": [(2, 2)]}, lm
    )

    assert next_obs[2][0] == ("chaser", (2, 2), 0, 1, (1, 2), 12)


def test_patrol_waypoint_index_only_advances_on_movement_tick():
    lm = level_map(_level())
    obs = (
        (1, 1),
        (),
        (("patrol", (3, 2), 0, 1, None, 0),),
        13,
    )

    next_obs = advance_observation(
        obs, {"player": [(1, 1)], "patrol": [(3, 3)], "chaser": []}, lm
    )

    assert next_obs[2][0] == ("patrol", (3, 3), 0, 1, None, 0)
