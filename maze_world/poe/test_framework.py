"""Checks for the PoE framework code. Run from maze_world/:  python -m poe.test_framework

No project data file is read. The tests generate their own small set of random-play transitions
with env seeds from 70,000 upward, a range no training, validation, planner or test set uses
(those use 0-1,499, 5,000-5,029, 10,000-10,299, 11,000+, 12,000+, 13,000+, 20,000+, 40,000+,
60,000+). Nothing here makes a claim about model performance.
"""

import os
import random
import sys
import tempfile

import numpy as np

from poe import framework, trivial_experts
from poe.big_levels import make_levels, register, validate_level
from poe.framework import collect_experts, compute_samples, evaluate, fit_weights
from poe.objects import level_map, make_scene

TEST_SEED_BASE = 70000
_RECORDS = []


def fresh_records(n, seed):
    """n records from freshly generated random-play games (cached), subset reproducibly."""
    if not _RECORDS:
        from env_utils import collect_transitions
        from game_config import env_kwargs
        _RECORDS.extend(collect_transitions([0, 1, 2], 40, base_seed=TEST_SEED_BASE,
                                            env_kwargs=env_kwargs("v2")))
    return random.Random(seed).sample(_RECORDS, min(n, len(_RECORDS)))


def test_scene_matches_encoding():
    from env_utils import CH_PATROL_TARGET, encode_observation
    for rec in fresh_records(600, 1):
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


def _experts():
    return {e.name.split(".")[-1]: e for e in collect_experts(trivial_experts)}


def test_abstaining_expert_has_no_effect():
    records = fresh_records(1500, 2)
    ex = _experts()
    s1 = compute_samples(records, [ex["patrol_stays_put"]])["patrol"]
    s2 = compute_samples(records, [ex["patrol_stays_put"], ex["patrol_always_abstains"]])["patrol"]
    w1, i1 = fit_weights(s1)
    w2, i2 = fit_weights(s2)
    assert abs(i1["nll_sum"] - i2["nll_sum"]) < 1e-6 * max(1.0, abs(i1["nll_sum"])), (i1, i2)
    assert w2[1] == 0.0
    print("ok  an always-abstaining expert changes nothing")


def test_crash_is_counted_not_fatal():
    ex = _experts()
    s = compute_samples(fresh_records(300, 3),
                        [ex["patrol_stays_put"], ex["patrol_crashes"]])["patrol"]
    assert s.errors[1] == s.n and s.errors[0] == 0
    print("ok  an expert that raises is counted and skipped")


def test_good_expert_beats_bad_expert():
    samples = compute_samples(fresh_records(4000, 4), collect_experts(trivial_experts))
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
    s = compute_samples(fresh_records(500, 5), [_experts()["patrol_always_abstains"]])["patrol"]
    m = evaluate(s, np.zeros(1))
    assert abs(m["nll"] - m["uniform_nll"]) < 1e-9
    assert 0.0 < m["top1"] < 0.1, m
    print(f"ok  no-opinion model: top1={m['top1']:.4f} (about 1/K)")


def test_long_expert_outputs_are_safe():
    ex = _experts()
    records = fresh_records(800, 6)
    # 1. a list longer than MAX_LIST_CELLS is invalid and ignored
    s = compute_samples(records, [ex["patrol_lists_every_cell"]])["patrol"]
    assert s.invalid[0] == s.n and s.fired[0] == 0 and len(s.vote_sample) == 0
    # 2. a short list with a large noise floor (R = 2 < m = 5) must not LOWER its cells' scores
    s = compute_samples(records, [ex["patrol_lists_self_and_neighbors"]])["patrol"]
    assert s.fired[0] > 0 and s.vote_m.max() <= framework.MAX_LIST_CELLS
    for nu in (0.5, 0.9):
        m = evaluate(s, np.array([3.0]), nu)
        assert m["nll"] <= m["uniform_nll"] + 1e-9, (nu, m)   # clamped: no worse than uniform
    print("ok  over-long expert outputs are rejected; negative scores are clamped to 0")


def test_run_fit_rejects_same_file():
    from poe import run_fit
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "some_train_file.pkl")
        open(path, "wb").close()
        argv = ["run_fit", "--data", path, "--eval-data", path,
                "--experts", "poe.trivial_experts", "--out", os.path.join(tmp, "out.json")]
        old = sys.argv
        sys.argv = argv
        try:
            run_fit.main()
        except SystemExit as exc:
            assert "same file" in str(exc), exc
        else:
            raise AssertionError("same file for --data and --eval-data was accepted")
        finally:
            sys.argv = old
        argv = ["run_fit", "--data", os.path.join(tmp, "x_eval.pkl"),
                "--experts", "poe.trivial_experts", "--out", os.path.join(tmp, "out.json")]
        sys.argv = argv
        try:
            run_fit.main()
        except SystemExit as exc:
            assert "eval" in str(exc), exc
        else:
            raise AssertionError("an eval-named training file was accepted")
        finally:
            sys.argv = old
    print("ok  run_fit rejects the same file as train and eval, and eval-named training files")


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
    test_long_expert_outputs_are_safe()
    test_run_fit_rejects_same_file()
    test_big_levels_are_valid_and_playable()
    print("all PoE framework checks passed")


if __name__ == "__main__":
    main()
