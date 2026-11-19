"""Read-only inspection of the transition data for the reward/termination model.

Prints (and writes nothing):
  * distinct reward values with counts, and which game events produce each value
  * terminated / truncated frequencies and outcome types, overall and per level
  * whether the timeout (truncation) is predictable from the model input X

Run from the maze_world directory:
    python -m learning.inspect_reward_data
    python -m learning.inspect_reward_data --data transitions_eval.pkl
"""

import argparse
from collections import Counter, defaultdict

from env_utils import load_transitions
from game_config import DEFAULT_MAX_STEPS, REWARDS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="transitions_uniform.pkl")
    args = parser.parse_args()

    records = load_transitions(args.data)
    n = len(records)
    print(f"{args.data}: {n} transitions, {len({(r['level'], r['episode']) for r in records})} episodes")
    print("REWARDS in game_config.py:", REWARDS)

    # --- reward values ---------------------------------------------------
    print("\n== distinct reward values (rounded to 4 decimals) ==")
    by_reward = Counter(round(r["reward"], 4) for r in records)
    for value, count in sorted(by_reward.items()):
        print(f"  {value:+8.4f}  {count:8d}  ({count / n * 100:7.3f}%)")
    print(f"  -> {len(by_reward)} distinct values")

    print("\n== reward value -> event combinations that produce it ==")
    combos = defaultdict(Counter)
    for r in records:
        events = tuple(sorted(e for e in r["events"] if e not in ("wait", "chaser_detected")))
        combos[round(r["reward"], 4)][events] += 1
    for value in sorted(combos):
        print(f"  reward {value:+.4f}")
        for events, count in combos[value].most_common():
            print(f"      {count:8d}  {list(events) if events else '[plain step / wait / move]'}")

    # Does the reward equal the sum implied by the events? (sanity check)
    def implied(events):
        total = REWARDS["step"]
        if "wall_bump" in events:
            total += REWARDS["invalid_move"]
        if "coin_collected" in events:
            total += REWARDS["coin"]
        if "exit_reached" in events:
            total += REWARDS["exit"]
        if "player_caught" in events:
            total += REWARDS["caught"]
        if "timeout" in events:
            total += REWARDS["timeout"]
        return total

    mismatches = sum(abs(implied(r["events"]) - r["reward"]) > 1e-6 for r in records)
    print(f"\nrecords whose reward differs from the sum implied by their events: {mismatches}")

    # --- terminated / truncated ------------------------------------------
    print("\n== terminated / truncated / outcome ==")
    term = sum(r["terminated"] for r in records)
    trunc = sum(r["truncated"] for r in records)
    print(f"  terminated: {term} ({term / n * 100:.3f}%)   truncated: {trunc} ({trunc / n * 100:.3f}%)")
    print(f"  both at once: {sum(r['terminated'] and r['truncated'] for r in records)}")
    for level in sorted({r['level'] for r in records}):
        rows = [r for r in records if r["level"] == level]
        finals = Counter(r["outcome"] for r in rows if r["terminated"] or r["truncated"])
        ln = len(rows)
        print(f"  level {level}: {ln} transitions, final outcomes {dict(finals)}; "
              f"exit {finals.get('success', 0) / ln * 100:.3f}% / "
              f"caught {finals.get('caught', 0) / ln * 100:.3f}% / "
              f"timeout {finals.get('timeout', 0) / ln * 100:.3f}% of transitions")
    crit = Counter((r["critical"], r["outcome"] if (r["terminated"] or r["truncated"]) else "continue")
                   for r in records)
    print("  (critical, label) counts:", dict(sorted(crit.items(), key=lambda kv: str(kv[0]))))

    # --- is truncation predictable from X? -------------------------------
    print("\n== is the timeout predictable from the model input? ==")
    print(f"  max_steps = {DEFAULT_MAX_STEPS}; the observation holds only steps % TICK_PERIOD "
          "(tick phase), no step counter.")
    ts = [r["t"] for r in records if r["truncated"]]
    print(f"  t of truncated records: min {min(ts) if ts else None}, max {max(ts) if ts else None}")
    # Identical X (same obs + action) appearing with different truncated flags would prove
    # the flag is not a function of X.
    seen = defaultdict(set)
    for r in records:
        seen[(r["level"], r["obs"], r["action"])].add(bool(r["truncated"]))
    conflicting = sum(len(v) > 1 for v in seen.values())
    print(f"  distinct (level, obs, action) keys: {len(seen)}; "
          f"keys seen with BOTH truncated=True and False: {conflicting}")
    # Same idea for the reward: same X, different reward.
    seen_r = defaultdict(set)
    for r in records:
        seen_r[(r["level"], r["obs"], r["action"])].add(round(r["reward"], 4))
    print(f"  keys with more than one reward value: {sum(len(v) > 1 for v in seen_r.values())}")
    only_timeout = sum(
        1 for k, v in seen_r.items() if len(v) > 1
    )
    print("  (a key can repeat only if the same state+action occurs more than once)")
    # Terminated flag: is it a function of X?
    seen_t = defaultdict(set)
    for r in records:
        seen_t[(r["level"], r["obs"], r["action"])].add(
            "exit" if r["outcome"] == "success" else "caught" if r["outcome"] == "caught"
            else "continue")   # timeout folded into continue, as in the planned target
    print(f"  keys with conflicting termination label (timeout counted as continue): "
          f"{sum(len(v) > 1 for v in seen_t.values())}")
    del only_timeout


if __name__ == "__main__":
    main()
