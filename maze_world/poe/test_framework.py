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
    """With no opinions at all, every sample scores exactly 1/K (ties are shared)."""
    for support in ("local", "walkable"):
        s = compute_samples(fresh_records(500, 5), [_experts()["patrol_always_abstains"]],
                            support=support)["patrol"]
        m = evaluate(s, np.zeros(1))
        assert abs(m["nll"] - m["uniform_nll"]) < 1e-9
        assert abs(m["top1"] - float(np.mean(1.0 / s.k_cells))) < 1e-9, (support, m)
    print(f"ok  no-opinion model scores exactly 1/K per sample (both supports); "
          f"last top1={m['top1']:.4f}")


def test_support_sizes_and_skipping():
    records = fresh_records(1200, 7)
    ex = [_experts()["patrol_stays_put"], _experts()["player_moves_as_commanded"],
          _experts()["chaser_stays_put"]]
    local = compute_samples(records, ex, support="local")
    walk = compute_samples(records, ex, support="walkable")
    for kind, s in local.items():
        assert s.skipped_outside == 0, (kind, s.skipped_outside)
        assert 2 <= s.k_cells.min() and s.k_cells.max() <= 5, (kind, s.k_cells.min(), s.k_cells.max())
        assert s.n == walk[kind].n
        assert walk[kind].k_cells.min() >= 40          # all walkable cells of a 10x10 level
    # a transition whose true next cell is outside the local support is skipped and counted
    rec = next(r for r in records if r["level"] == 0)
    lm = level_map(0)
    pos = tuple(rec["obs"][2][0][1])
    far = next(c for c in lm.cells if abs(c[0] - pos[0]) + abs(c[1] - pos[1]) > 1)
    bad = dict(rec)
    enemies = [list(e) for e in rec["next_obs"][2]]
    enemies[0][1] = far
    bad["next_obs"] = (rec["next_obs"][0], rec["next_obs"][1],
                       tuple(tuple(e) for e in enemies), rec["next_obs"][3])
    one = compute_samples([bad], [_experts()["patrol_stays_put"]], support="local")["patrol"]
    assert one.n == 0 and one.skipped_outside == 1, (one.n, one.skipped_outside)
    one = compute_samples([bad], [_experts()["patrol_stays_put"]], support="walkable")["patrol"]
    assert one.n == 1 and one.skipped_outside == 0
    print("ok  local support: size 2..5 and no object outside it; an outside transition is skipped "
          "and counted")


def test_peak_probability_formula():
    """P = (R/m)^w / (m (R/m)^w + K - m) for one expert listing m cells (walkable support)."""
    K, m, w, nu = 10, 3, 2.0, 0.01
    R = 1.0 / nu
    s = framework.Samples(
        kind="patrol", expert_names=["x"], n=1, k_cells=np.array([K]), truth=np.array([0]),
        level=np.array([0]), vote_sample=np.zeros(m, dtype=np.int64),
        vote_cell=np.arange(m, dtype=np.int64), vote_expert=np.zeros(m, dtype=np.int64),
        vote_m=np.full(m, float(m)), fired=np.array([1]), correct=np.array([1]),
        invalid=np.array([0]), errors=np.array([0]), support="walkable", cell_space=K)
    got = evaluate(s, np.array([w]), nu)["mean_prob_true"]
    want = (R / m) ** w / (m * (R / m) ** w + K - m)
    assert abs(got - want) < 1e-12, (got, want)
    print(f"ok  peak probability formula matches the code (P={got:.4f})")


def test_long_expert_outputs_are_safe():
    ex = _experts()
    records = fresh_records(800, 6)
    # 1. a list longer than MAX_LIST_CELLS is invalid and ignored (both supports)
    for support in ("local", "walkable"):
        s = compute_samples(records, [ex["patrol_lists_every_cell"]], support=support)["patrol"]
        assert s.invalid[0] == s.n and s.fired[0] == 0 and len(s.vote_sample) == 0
    # 2. a short list with a large noise floor (R = 2 < m = 5) must not LOWER its cells' scores
    s = compute_samples(records, [ex["patrol_lists_self_and_neighbors"]],
                        support="walkable")["patrol"]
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
    from game_config import LEVELS
    training_layouts = [tuple(LEVELS[i]["layout"]) for i in range(3)]
    for name in ("Fresh10A", "Fresh10B"):
        layout = LEVELS[indices[name]]["layout"]
        assert len(layout) == 10 and all(len(r) == 10 for r in layout), name
        assert tuple(layout) not in training_layouts, name
    fresh20 = LEVELS[indices["Fresh20x2x2"]]
    assert len(fresh20["layout"]) == 20
    assert all(len(row) == 20 for row in fresh20["layout"])
    assert sum(enemy["type"] == "patrol" for enemy in fresh20["enemies"]) == 2
    assert sum(enemy["type"] == "chaser" for enemy in fresh20["enemies"]) == 2
    assert tuple(fresh20["layout"]) not in training_layouts
    assert sum(row.count("#") for row in fresh20["layout"]) >= 140
    scaled_gauntlet = [
        "".join(cell * 2 for cell in row)
        for row in LEVELS[2]["layout"]
        for _ in range(2)
    ]
    assert fresh20["layout"] == scaled_gauntlet
    challenge20 = LEVELS[indices["Challenge20x3x3"]]
    assert challenge20["layout"] == scaled_gauntlet
    assert sum(enemy["type"] == "patrol" for enemy in challenge20["enemies"]) == 3
    assert sum(enemy["type"] == "chaser" for enemy in challenge20["enemies"]) == 3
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
    test_support_sizes_and_skipping()
    test_peak_probability_formula()
    test_long_expert_outputs_are_safe()
    test_run_fit_rejects_same_file()
    test_big_levels_are_valid_and_playable()
    print("all PoE framework checks passed")


if __name__ == "__main__":
    main()
