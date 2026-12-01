"""poe/check_local_support.py - read-only measurement: does every object move at most one cell?

For every transition and every object (player, each patrol, each chaser) this checks whether the
TRUE next cell is inside the "local support": the object's current cell plus its walkable
4-neighbours. If the count outside is 0, restricting each PoE prediction to the local support
(at most 5 cells) loses no probability mass, and the distribution no longer depends on map size.

Nothing is fitted and no project file is changed. Example (from maze_world/):
    python -m poe.check_local_support --data transitions_game2_train.pkl \
        transitions_game2_planner_augmented_train.pkl --out poe/results/local_support_check.json
"""

import argparse
import gc
import json
import os
from collections import Counter

from poe.framework import load_records
from poe.objects import KINDS, level_map, make_scene, next_cells


def check_file(path, max_records, seed):
    records, prov = load_records(path, max_records, seed)
    stats = {k: {"objects": 0, "outside_local_support": 0, "displacement": Counter(),
                 "by_level": Counter(), "outside_by_level": Counter(), "examples": []}
             for k in KINDS}
    for rec in records:
        lm = level_map(rec["level"])
        scene = make_scene(rec["obs"], lm)
        truths = next_cells(rec["next_obs"], lm)
        for kind in KINDS:
            for j, me in enumerate(scene.instances(kind)):
                true_cell = truths[kind][j]
                local = {me.pos, *lm.neighbors(me.pos)}
                s = stats[kind]
                s["objects"] += 1
                s["by_level"][rec["level"]] += 1
                s["displacement"][abs(true_cell[0] - me.pos[0]) + abs(true_cell[1] - me.pos[1])] += 1
                if true_cell not in local:
                    s["outside_local_support"] += 1
                    s["outside_by_level"][rec["level"]] += 1
                    if len(s["examples"]) < 5:
                        s["examples"].append({"level": rec["level"], "episode": rec["episode"],
                                              "t": rec["t"], "from": list(me.pos),
                                              "to": list(true_cell), "action": rec["action"]})
    out = {"data": prov, "kinds": {}}
    for kind, s in stats.items():
        out["kinds"][kind] = {
            "objects": s["objects"],
            "outside_local_support": s["outside_local_support"],
            "share_outside": (s["outside_local_support"] / s["objects"]) if s["objects"] else None,
            "manhattan_displacement_counts": {str(k): v for k, v in sorted(s["displacement"].items())},
            "objects_by_level": {str(k): v for k, v in sorted(s["by_level"].items())},
            "outside_by_level": {str(k): v for k, v in sorted(s["outside_by_level"].items())},
            "examples": s["examples"]}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--max-records", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if os.path.exists(args.out):
        raise SystemExit(f"{args.out} already exists; choose a new name")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    result = {}
    for path in args.data:
        res = check_file(path, args.max_records, args.seed)
        result[os.path.basename(path)] = res
        print(os.path.basename(path), f"({res['data']['records_used']} records)")
        for kind, k in res["kinds"].items():
            print(f"  {kind:7s} objects={k['objects']:8d} outside local support="
                  f"{k['outside_local_support']}  displacement={k['manhattan_displacement_counts']}")
        gc.collect()
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
