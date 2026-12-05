"""Tests for the v1/v2 game versions (see V2 and env_kwargs in game_config.py).

Run from maze_world:
    python test_game_v2.py            (plain runner; pytest also works if installed)

The game version is chosen ONLY through explicit MazeEnv keyword arguments: v1 = no
arguments, v2 = **env_kwargs("v2"). Environment variables have no effect on the game; the
subprocess tests inherit the parent's environment unchanged on purpose, to show that.
"""

import hashlib
import pickle
import random
import subprocess
import sys
from pathlib import Path

from environment import MazeEnv
from game_config import PATROL_MOVE_EVERY, REWARDS, WAIT, env_kwargs

HERE = Path(__file__).resolve().parent
GOLDEN = HERE / "golden_v1_trajectories.pkl"
SEEDS = range(30)
LEVELS = (0, 1, 2)
V2_KW = env_kwargs("v2")                         # {"coin_reward": 2.0, "patrol_random_p": 0.2}
P = V2_KW["patrol_random_p"]
SELF = str(Path(__file__).resolve())


def run(level, seed, actions, **kwargs):
    env = MazeEnv(level, seed=seed, **kwargs)
    obs, _ = env.reset(seed=seed)
    log = [obs]
    for a in actions:
        obs, r, te, tr, _ = env.step(a)
        log.append((obs, r, te, tr))
        if te or tr:
            break
    return log


def random_actions(level, seed, n=300):
    rng = random.Random(7_000 + 100 * level + seed)
    return [rng.randrange(5) for _ in range(n)]


def child(*args):
    """Run this file in a fresh Python process; returns the CompletedProcess."""
    return subprocess.run([sys.executable, SELF, *args], cwd=HERE,
                          capture_output=True, text=True)


def report(proc):
    return f"exit code {proc.returncode}\n--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"


# (a) v1 regression ------------------------------------------------------------------

def golden_check():
    """v1 (MazeEnv with its default arguments) must reproduce the recorded golden data."""
    from record_golden_v1 import trajectory
    assert REWARDS["coin"] == 1.0, "REWARDS['coin'] must stay 1.0 (v1)"
    probe = MazeEnv(0)
    assert (probe.patrol_random_p, probe.coin_reward) == (0.0, 1.0), \
        "MazeEnv defaults must be the v1 game"
    golden = pickle.loads(GOLDEN.read_bytes())
    bad = [key for key, expected in golden.items() if trajectory(MazeEnv, *key) != expected]
    assert not bad, f"v1 trajectories differ from the golden data for (level, seed) in {bad}"
    return len(golden), sum(len(v["actions"]) for v in golden.values())


def test_a_v1_matches_golden_trajectories():
    proc = child("--golden-check")
    assert proc.returncode == 0, "golden v1 check failed in the child process:\n" + report(proc)
    print("   ", proc.stdout.strip())


# (b) v2 reproducibility ---------------------------------------------------------------

def test_b_v2_same_seed_same_actions_identical():
    for level in LEVELS:
        for seed in SEEDS:
            actions = random_actions(level, seed)
            first = run(level, seed, actions, **V2_KW)
            second = run(level, seed, actions, **V2_KW)
            assert first == second, (
                f"v2 episode differs between two runs with the same seed and actions "
                f"(level {level + 1}, seed {seed})")


def v2_digest():
    """Digest of 15 v2 episodes, built with explicit kwargs (no environment variables)."""
    h = hashlib.sha256()
    for level in LEVELS:
        for seed in range(5):
            h.update(repr(run(level, seed, random_actions(level, seed), **V2_KW)).encode())
    return h.hexdigest()


def test_b2_v2_reproducible_across_processes():
    """Two child processes with different PYTHONHASHSEED values, each building its
    environment with explicit kwargs, must produce the parent's digest."""
    import os
    outputs = []
    for hash_seed in ("1", "2"):
        proc = subprocess.run([sys.executable, SELF, "--v2-digest"], cwd=HERE,
                              env=dict(os.environ, PYTHONHASHSEED=hash_seed),
                              capture_output=True, text=True)
        outputs.append((hash_seed, proc))
    parent = v2_digest()
    detail = "\n".join(f"child PYTHONHASHSEED={h}: {report(p)}" for h, p in outputs) + \
        f"\nparent digest: {parent}"
    for hash_seed, proc in outputs:
        assert proc.returncode == 0, f"child (PYTHONHASHSEED={hash_seed}) crashed:\n{detail}"
    d1, d2 = (p.stdout.strip() for _, p in outputs)
    assert d1 == d2, "v2 episodes differ between two processes with different hash seeds " \
                     f"(string seeding must not depend on PYTHONHASHSEED):\n{detail}"
    assert d1 == parent, "the child process produced a different v2 episode than the parent " \
                         f"for the same explicit kwargs {V2_KW}:\n{detail}"


# (c) v2 starting states equal v1 starting states -----------------------------------------

def test_c_v2_start_states_equal_v1():
    for level in LEVELS:
        for seed in SEEDS:
            v1, _ = MazeEnv(level, seed=seed).reset(seed=seed)
            v2, _ = MazeEnv(level, seed=seed, **V2_KW).reset(seed=seed)
            assert v1 == v2, f"v1 and v2 start states differ (level {level + 1}, seed {seed})"


# (d) v2 randomness is real ---------------------------------------------------------------

def measure_deviation(p, n_seeds=400):
    """For every patrol move, compare the v2 result with what the v1 rule would have done
    from the same state. A deviating move can coincide with the route step by chance
    (1 in k, k = number of walkable neighbours), so
        p_hat = (moves that differ from the route) / sum(1 - 1/k)
    estimates p. Returns (moves, differing moves, raw share, p_hat)."""
    moves = differing = 0
    expected_den = 0.0
    for seed in range(n_seeds):
        env = MazeEnv(0, seed=seed, patrol_random_p=p)         # level 1: one patrol, no chaser
        env.reset(seed=seed)
        while not (env.terminated or env.truncated):
            patrol_tick = (env.steps + 1) % PATROL_MOVE_EVERY == 0
            if patrol_tick:
                ref = env.clone()                              # what v1 would do from here
                ref.patrol_random_p, ref.step_rng = 0.0, None
                ref.step(WAIT)
                k = len(list(env._neighbors(env.enemies[0]["pos"])))
            env.step(WAIT)
            if patrol_tick and not env.terminated:
                moves += 1
                differing += env.enemies[0]["pos"] != ref.enemies[0]["pos"]
                expected_den += 1 - 1 / k
    return moves, differing, differing / moves, differing / expected_den


def test_d_v2_patrol_randomness_matches_p():
    tolerance = 0.015            # ~3.5 standard deviations of the estimate at this sample size
    moves, differing, raw, p_hat = measure_deviation(P)
    print(f"    {moves} patrol moves, {differing} off-route; raw share {raw:.4f}, "
          f"estimated p {p_hat:.4f} (target {P} +/- {tolerance})")
    assert moves > 5_000, f"too few patrol moves measured: {moves}"
    assert abs(p_hat - P) < tolerance, f"estimated p {p_hat:.4f} is not within {tolerance} of {P}"
    _, differing0, _, _ = measure_deviation(0.0, n_seeds=40)
    assert differing0 == 0, f"patrol_random_p=0 must follow the v1 rule exactly ({differing0} deviations)"


# (e) v2 clone independence ----------------------------------------------------------------

def future_patrols(env, ticks=100):
    trace = []
    for _ in range(ticks):
        if env.terminated or env.truncated:
            break
        env.step(WAIT)
        trace.append(tuple(e["pos"] for e in env.enemies))
    return trace


def parent_at_tick(seed=3, tick=10, level=0):
    env = MazeEnv(level, seed=seed, **V2_KW)
    env.reset(seed=seed)
    for _ in range(tick):
        env.step(WAIT)
    return env


def test_e_clone_independence():
    parent = parent_at_tick()
    futures = [tuple(future_patrols(parent.clone())) for _ in range(8)]
    assert len(set(futures)) >= 7, "clones of the same state should (almost always) differ"
    a, b = parent_at_tick(), parent_at_tick()
    state_before = a.step_rng.getstate()
    for _ in range(8):
        a.clone()
    assert a.step_rng.getstate() == state_before, "cloning must not consume the parent's stream"
    assert future_patrols(a) == future_patrols(b), "cloning changed the parent's own future"
    real = future_patrols(parent_at_tick())
    assert sum(tuple(f) == tuple(real) for f in futures) <= 1, \
        "clones replay the parent's real future"
    c, d = parent_at_tick(), parent_at_tick()
    for index in range(4):
        assert future_patrols(c.clone()) == future_patrols(d.clone()), \
            f"clone index {index} is not reproducible"
    v1 = MazeEnv(0, seed=3)
    assert v1.clone().step_rng is None and v1.step_rng is None, "v1 must not create a step_rng"


# (f) --self-check of learning.multistep_error --------------------------------------------

def test_f_multistep_self_check():
    proc = subprocess.run([sys.executable, "-m", "learning.multistep_error", "--self-check"],
                          cwd=HERE, capture_output=True, text=True)
    text = proc.stdout + proc.stderr
    assert proc.returncode == 0, "multistep_error --self-check failed:\n" + report(proc)
    line = [ln for ln in text.splitlines() if "self-check" in ln][-1].strip()
    print("   ", line)
    assert ", 0 differ" in line, "decoder self-check reports differing transitions:\n" + text


# (g) coin reward and clone copy the explicit parameters ------------------------------------

def test_g_coin_reward_and_clone_copy():
    walk = [3, 3, 3]                                  # level 1: (1,1) -> (1,4) picks up a coin
    r1 = sum(t[1] for t in run(0, 5, walk)[1:])
    r2 = sum(t[1] for t in run(0, 5, walk, **V2_KW)[1:])
    assert abs((r2 - r1) - 1.0) < 1e-9, f"v2 should pay 1.0 more for one coin (v1 {r1}, v2 {r2})"
    custom = MazeEnv(0, seed=5, coin_reward=3.0, patrol_random_p=0.5)
    twin = custom.clone()
    assert (twin.coin_reward, twin.patrol_random_p) == (3.0, 0.5), "clone must copy the parameters"
    assert REWARDS["coin"] == 1.0, "REWARDS must not be modified by creating v2 environments"


if __name__ == "__main__":
    if "--golden-check" in sys.argv:
        episodes, steps = golden_check()
        print(f"golden check OK: {episodes} episodes, {steps} steps identical")
    elif "--v2-digest" in sys.argv:
        print(v2_digest())
    else:
        failed = 0
        for name, fn in sorted(globals().items()):
            if name.startswith("test_") and callable(fn):
                try:
                    fn()
                    print(f"PASS {name}")
                except Exception as exc:                       # noqa: BLE001
                    failed += 1
                    print(f"FAIL {name}: {exc}")
        print("v2 kwargs:", V2_KW)
        sys.exit(1 if failed else 0)
