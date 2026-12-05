"""Create transition-only prompts for an external LLM to propose PoE experts.

Run from maze_world/:
    python -m poe.make_prompt_batches

The script reads only transitions_game2_train.pkl and writes prompts locally. It does not
contact or send data to any model.
"""

import argparse
import json
import os
import random
from pathlib import Path

from poe.objects import ACTION_NAMES, level_map, make_scene


API_CONTEXT = """Expert API:
- Write functions named player_*, patrol_* or chaser_* with signature
  f(scene, me, action).
- Return a cell (row, col), a list of possible cells, or None to abstain.
- Actions: UP=0, DOWN=1, LEFT=2, RIGHT=3, WAIT=4.
- Available scene values: player.pos; patrols with pos, direction, route, route_index, target;
  chasers with pos, last_seen and memory_left; coins, exit, rows, cols, tick and tick_period.
- Helpers: scene.is_wall(cell), scene.neighbors(cell), scene.step_cell(cell, action),
  scene.bfs_path(a, b), scene.distance(a, b), scene.manhattan(a, b).
- Cell predictions must be based only on the supplied scene, object and action. Do not assume
  hidden state or hard-code coordinates.
"""


STAGE2_TEMPLATE = """Use the causal hypotheses below and the transition examples to write small,
independent Python expert functions.

CAUSAL HYPOTHESES:
{causal_hypotheses}

TRANSITION EXAMPLES:
{examples}

{api_context}

Requirements:
- Output Python source only; no imports, file access, environment access or other side effects.
- Give each function a unique name with the correct player_, patrol_ or chaser_ prefix.
- Use only the API and fields listed above. Do not hard-code map coordinates or infer unseen
  variables.
- Return one cell, a list of plausible cells, or None when the examples do not support a rule.
- Keep each expert short and focused on one rule. Do not combine unrelated cases.
- Add no claims that are not supported by the examples.
"""


def _positions(obs, kind):
    return [tuple(state[1]) for state in obs[2] if state[0] == kind]


def _player_wall_bump(rec):
    return "wall_bump" in rec.get("events", [])


def _player_moves(rec):
    return tuple(rec["obs"][0]) != tuple(rec["next_obs"][0])


def _chaser_detected(rec):
    return "chaser_detected" in rec.get("events", [])


def _chaser_forgotten(rec):
    return rec.get("chaser_situation") == "target_forgotten"


def _chaser_idle(rec):
    before = _positions(rec["obs"], "chaser")
    after = _positions(rec["next_obs"], "chaser")
    return bool(before) and before == after


def _chaser_toward_memory(rec):
    before = make_scene(rec["obs"], rec["level"])
    after = make_scene(rec["next_obs"], rec["level"])
    lm = level_map(rec["level"])
    for old, new in zip(before.chasers, after.chasers):
        if old.pos == new.pos or old.last_seen is None:
            continue
        old_distance = lm.distance(old.pos, old.last_seen)
        new_distance = lm.distance(new.pos, old.last_seen)
        if old_distance is not None and new_distance is not None and new_distance < old_distance:
            return True
    return False


def _patrol_idle(rec):
    before = _positions(rec["obs"], "patrol")
    after = _positions(rec["next_obs"], "patrol")
    return bool(before) and before == after


def _patrol_route_progress(rec):
    before = make_scene(rec["obs"], rec["level"])
    after = make_scene(rec["next_obs"], rec["level"])
    lm = level_map(rec["level"])
    for old, new in zip(before.patrols, after.patrols):
        if old.pos == new.pos:
            continue
        old_distance = lm.distance(old.pos, old.target)
        new_distance = lm.distance(new.pos, old.target)
        if old_distance is not None and new_distance is not None and new_distance < old_distance:
            return True
    return False


def _patrol_nonprogress_move(rec):
    before = make_scene(rec["obs"], rec["level"])
    after = make_scene(rec["next_obs"], rec["level"])
    lm = level_map(rec["level"])
    for old, new in zip(before.patrols, after.patrols):
        if old.pos == new.pos:
            continue
        old_distance = lm.distance(old.pos, old.target)
        new_distance = lm.distance(new.pos, old.target)
        if old_distance is not None and new_distance is not None and new_distance >= old_distance:
            return True
    return False


BATCHES = (
    ("player_wall_bumps", "Player actions that did not move the player into a new cell.",
     _player_wall_bump),
    ("player_moves", "Player actions that changed the player's cell.",
     _player_moves),
    ("chaser_detection", "Transitions marked by an observed chaser-detection event.",
     _chaser_detected),
    ("chaser_forgetting", "Transitions at which the chaser memory label is target_forgotten.",
     _chaser_forgotten),
    ("chaser_idle", "Transitions where a chaser exists but its position did not change.",
     _chaser_idle),
    ("chaser_toward_memory", "Chaser moves that reduce shortest-path distance to its prior last_seen cell.",
     _chaser_toward_memory),
    ("patrol_idle", "Transitions where a patrol exists but its position did not change.",
     _patrol_idle),
    ("patrol_route_progress", "Patrol moves that reduce shortest-path distance to the current waypoint.",
     _patrol_route_progress),
    ("patrol_nonprogress_candidates",
     "Patrol moves that do not reduce shortest-path distance to the current waypoint; this is only "
     "a selection heuristic, not a confirmed cause.",
     _patrol_nonprogress_move),
)


def _scene_text(obs, level):
    scene = make_scene(obs, level)
    return {
        "player": {"pos": scene.player.pos},
        "patrols": [
            {"pos": p.pos, "direction": p.direction, "route": p.route,
             "route_index": p.route_index, "target": p.target}
            for p in scene.patrols
        ],
        "chasers": [
            {"pos": c.pos, "last_seen": c.last_seen, "memory_left": c.memory_left}
            for c in scene.chasers
        ],
        "coins": sorted(scene.coins),
        "exit": scene.exit,
        "rows": scene.rows,
        "cols": scene.cols,
        "tick": scene.tick,
        "tick_period": scene.tick_period,
    }


def _format_example(rec):
    return {
        "before": _scene_text(rec["obs"], rec["level"]),
        "action": {"id": rec["action"], "name": ACTION_NAMES[rec["action"]]},
        "after": _scene_text(rec["next_obs"], rec["level"]),
    }


def _prompt_text(title, description, examples):
    rendered = "\n".join(
        f"Example {i + 1}:\n{json.dumps(example, ensure_ascii=True, separators=(',', ':'))}"
        for i, example in enumerate(examples)
    )
    return (
        "You are given logged transitions from a grid game. Infer concise causal hypotheses "
        "for the object positions from these examples only. Do not write code in this stage.\n\n"
        f"Focus: {title}\nSelection note: {description}\n\n"
        "State what is strongly supported, what is uncertain, and cite the example numbers that "
        "support each hypothesis. Do not assume timing rules or constants unless the transitions "
        "support them.\n\n"
        f"{API_CONTEXT}\nTRANSITIONS:\n{rendered}\n"
    )


def _load_training_records(path):
    import pickle

    if os.path.basename(path).lower() != "transitions_game2_train.pkl":
        raise ValueError("Step 2 prompts must use transitions_game2_train.pkl only")
    with open(path, "rb") as f:
        records = pickle.load(f)
    if not isinstance(records, list):
        raise ValueError("training pickle must contain a list of transition records")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="transitions_game2_train.pkl")
    parser.add_argument("--out-dir", default="poe/prompts")
    parser.add_argument("--examples-per-batch", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261202)
    args = parser.parse_args()
    if args.examples_per_batch < 1:
        parser.error("--examples-per-batch must be positive")

    records = _load_training_records(args.data)
    output = Path(args.out_dir)
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"{output} is not empty; choose a new output directory")
    output.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    manifest = {
        "data_file": os.path.basename(args.data),
        "records_in_file": len(records),
        "examples_per_batch": args.examples_per_batch,
        "sampling_seed": args.seed,
        "batches": {},
    }
    for name, description, predicate in BATCHES:
        pool = [rec for rec in records if predicate(rec)]
        if not pool:
            raise RuntimeError(f"no training examples matched batch {name}")
        chosen = rng.sample(pool, min(args.examples_per_batch, len(pool)))
        examples = [_format_example(rec) for rec in chosen]
        text = _prompt_text(name, description, examples)
        (output / f"{name}.txt").write_text(text, encoding="utf-8")
        manifest["batches"][name] = {
            "candidate_transitions": len(pool),
            "examples_written": len(examples),
        }

    (output / "stage2_template.txt").write_text(
        STAGE2_TEMPLATE.format(
            causal_hypotheses="{paste the reviewed Stage 1 hypotheses here}",
            examples="{paste the relevant Stage 1 transition examples here}",
            api_context=API_CONTEXT,
        ),
        encoding="utf-8",
    )
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"Created {len(BATCHES)} Stage 1 prompt batches from "
          f"{len(records)} training transitions in {output}")
    for name, counts in manifest["batches"].items():
        print(f"  {name}: {counts['examples_written']} examples "
              f"from {counts['candidate_transitions']} candidates")
    print("No data was sent to an external model.")


if __name__ == "__main__":
    main()
