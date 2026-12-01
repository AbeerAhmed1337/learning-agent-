"""Checks for the PoE framework code. Run from maze_world/:  python -m poe.test_framework

Uses the first part of transitions_game2_eval.pkl ONLY to test code behaviour (no fitting claims).
"""

import random

import numpy as np

from poe import trivial_experts
from poe.big_levels import make_levels, register, validate_level
from poe.framework import (collect_experts, compute_samples, evaluate, fit_weights,
                           load_records)
from poe.objects import level_map, make_scene

DATA = "transitions_game2_eval.pkl"


def test_scene_matches_encoding():
    from env_utils import CH_PATROL_TARGET, encode_observation
    records, _ = load_records(DATA, max_records=600, seed=1)
    for rec in records:
        scene = make_scene(rec["obs"], rec["level"])
        grid, _ = encode_observation(rec["obs"], rec["level"])
        cells = {tuple(int(v) for v in rc) for rc in np.argwhere(grid[CH_PATROL_TARGET] > 0)}
        assert {p.target for p in scene.patrols} == cells, rec["obs"]
        assert scene.player.pos == tuple(rec["obs"][0])
        assert scene.tick == rec["obs"][3]
    print("ok  scene objects match the encoded patrol targets")


def test_helpers_match_environment():
    from environment import MazeEnv
    rng = random.Random(0)
    for level in range(3):
        env = MazeEnv(level, seed=0)
        env.reset(seed=0)
        lm = level_map(level)
        for _ in range(150):
            a, b = rng.choice(lm.cells), rng.choice(lm.cells)
            assert lm.bfs_path(a, b) == env._shortest_path(a, b), (level, a, b)
            assert lm.neighbors(a) == list(env._neighbors(a)), (level, a)
    print("ok  bfs_path and neighbors agree with the environment (test-only comparison)")


def test_abstaining_expert_has_no_effect():
    records, _ = load_records(DATA, max_records=1500, seed=2)
    ex = {e.name.split(".")[-1]: e for e in collect_experts(trivial_experts)}
    base = [ex["patrol_stays_put"]]
    plus = [ex["patrol_stays_put"], ex["patrol_always_abstains"]]
    s1 = compute_samples(records, base)["patrol"]
    s2 = compute_samples(records, plus)["patrol"]
    w1, i1 = fit_weights(s1)
    w2, i2 = fit_weights(s2)
    assert abs(i1["nll_sum"] - i2["nll_sum"]) < 1e-6 * max(1.0, abs(i1["nll_sum"])), (i1, i2)
    assert w2[1] == 0.0
    print("ok  an always-abstaining expert changes nothing")


def test_crash_is_counted_not_fatal():
    records, _ = load_records(DATA, max_records=300, seed=3)
    ex = {e.name.split(".")[-1]: e for e in collect_experts(trivial_experts)}
    s = compute_samples(records, [ex["patrol_stays_put"], ex["patrol_crashes"]])["patrol"]
    assert s.errors[1] == s.n and s.errors[0] == 0
    print("ok  an expert that raises is counted and skipped")


def test_good_expert_beats_bad_expert():
    records, _ = load_records(DATA, max_records=4000, seed=4)
    experts = collect_experts(trivial_experts)
    samples = compute_samples(records, experts)
    s = samples["player"]
    w, _ = fit_weights(s)
    names = [n.split(".")[-1] for n in s.expert_names]
    good, bad = w[names.index("player_moves_as_commanded")], w[names.index("player_never_moves")]
    m = evaluate(s, w)
    assert good > bad, (good, bad)
    assert m["top1"] > 0.99, m
    assert m["nll"] < m["uniform_nll"]
    p = samples["patrol"]
    wp, _ = fit_weights(p)
    mp = evaluate(p, wp)
    assert mp["nll"] < mp["uniform_nll"] and mp["top1"] > 0.6, mp
    print(f"ok  player: w_good={good:.2f} w_bad={bad:.2f} top1={m['top1']:.3f}; "
          f"patrol_stays top1={mp['top1']:.3f}")


def test_ties_are_shared():
    """With no opinions at all, top1 is about 1/K (not 0 and not 1)."""
    records, _ = load_records(DATA, max_records=500, seed=5)
    ex = {e.name.split(".")[-1]: e for e in collect_experts(trivial_experts)}
    s = compute_samples(records, [ex["patrol_always_abstains"]])["patrol"]
    m = evaluate(s, np.zeros(1))
    assert abs(m["nll"] - m["uniform_nll"]) < 1e-9
    assert 0.0 < m["top1"] < 0.1, m
    print(f"ok  no-opinion model: top1={m['top1']:.4f} (about 1/K)")


def test_big_levels_are_valid_and_playable():
    from game_config import env_kwargs
    from environment import MazeEnv
    for level in make_levels():
        validate_level(level)
    bad = dict(make_levels()[0])
    bad["layout"] = list(bad["layout"])
    bad["layout"][3] = bad["layout"][3] + "."
    try:
        validate_level(bad)
    except ValueError:
        pass
    else:
        raise AssertionError("ragged layout was not rejected")
    indices = register()
    assert register() == indices            # idempotent
    rng = random.Random(0)
    for name, idx in indices.items():
        lm = level_map(idx)
        for seed in range(3):
            env = MazeEnv(idx, seed=seed, **env_kwargs("v2"))
            env.reset(seed=seed)
            for _ in range(300):
                _, _, term, trunc, _ = env.step(rng.randrange(5))
                for enemy in env.enemies:
                    assert not lm.is_wall(enemy["pos"]), (name, enemy)
                if term or trunc:
                    break
    print("ok  big levels validate, ragged layouts are rejected, random play runs:", indices)


def main():
    test_scene_matches_encoding()
    test_helpers_match_environment()
    test_abstaining_expert_has_no_effect()
    test_crash_is_counted_not_fatal()
    test_good_expert_beats_bad_expert()
    test_ties_are_shared()
    test_big_levels_are_valid_and_playable()
    print("all PoE framework checks passed")


if __name__ == "__main__":
    main()
