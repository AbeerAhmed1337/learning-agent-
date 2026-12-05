"""Prepare the prompt files for the batch04 chaser experts; no model is contacted.

Run from maze_world/:   python -m poe.make_batch04_prompt

Rules for the examples (all enforced below):
  - Only transitions_game2_train.pkl is read (the loader refuses any other file name).
  - Only records whose env seed is below MAX_EXAMPLE_SEED (12,100) are eligible.
  - Each example is shown as raw data only: the scene before, the action, and the scene after.
  - The prompt text is the neutral task wording of the earlier Stage 1 prompts plus the expert
    API (poe.make_prompt_batches.API_CONTEXT). It contains no statement about any rule.

The selection criteria below decide WHICH transitions are shown. They are written to the
manifest, not into the prompt files.
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from poe.make_prompt_batches import (
    API_CONTEXT,
    STAGE2_TEMPLATE,
    _format_example,
    _load_training_records,
)
from poe.objects import make_scene

MAX_EXAMPLE_SEED = 12100
CHASER_PERIOD = 3
CHASER_MOVE_PHASE = 2
MAX_DISTANCE = 5

GROUPS = (
    ("group_1", "player changed cell and the chaser changed cell"),
    ("group_2", "player kept its cell (stayed or bumped a wall) and the chaser changed cell"),
    ("group_3", "the chaser kept its cell"),
)

STAGE2_EXTRA_LINE = "Write only chaser_* functions.\n"

STAGE1_INTRO = (
    "You are given logged transitions from a grid game. Infer short causal hypotheses, in "
    "words, for the object positions from these examples only. Do not write code in this "
    "stage.\n\n"
    "State what is strongly supported, what is uncertain, and cite the example numbers that "
    "support each hypothesis. Do not assume timing rules or constants unless the transitions "
    "support them.\n\n"
)


def _pools(records):
    pools = {name: [] for name, _ in GROUPS}
    excluded_by_seed = 0
    for record in records:
        if int(record["seed"]) >= MAX_EXAMPLE_SEED:
            excluded_by_seed += 1
            continue
        before = make_scene(record["obs"], record["level"])
        if len(before.chasers) != 1 or before.tick % CHASER_PERIOD != CHASER_MOVE_PHASE:
            continue
        chaser = before.chasers[0]
        if chaser.memory_left <= 0:
            continue
        if before.manhattan(chaser.pos, before.player.pos) > MAX_DISTANCE:
            continue
        after_chaser = [s for s in record["next_obs"][2] if s[0] == "chaser"][0]
        chaser_moved = tuple(after_chaser[1]) != chaser.pos
        player_moved = tuple(record["next_obs"][0]) != tuple(record["obs"][0])
        if not chaser_moved:
            pools["group_3"].append(record)
        elif player_moved:
            pools["group_1"].append(record)
        else:
            pools["group_2"].append(record)
    return pools, excluded_by_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="transitions_game2_train.pkl")
    parser.add_argument("--examples-per-group", type=int, default=15)
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--stage1-out", default="poe/prompts/batch04_stage1.txt")
    parser.add_argument("--stage2-out", default="poe/prompts/batch04_stage2_template.txt")
    parser.add_argument("--manifest", default="poe/prompts/batch04_manifest.json")
    args = parser.parse_args()
    if args.examples_per_group < 1:
        parser.error("--examples-per-group must be positive")
    outputs = [Path(args.stage1_out), Path(args.stage2_out), Path(args.manifest)]
    if any(p.exists() for p in outputs):
        raise SystemExit("an output file already exists; choose new output paths")

    records = _load_training_records(args.data)
    seed_counts = Counter(int(r["seed"]) // 10000 * 10000 for r in records)
    pools, excluded_by_seed = _pools(records)
    rng = random.Random(args.seed)
    selected = {}
    for name, _ in GROUPS:
        if len(pools[name]) < args.examples_per_group:
            raise RuntimeError(f"{name}: requested {args.examples_per_group} examples "
                               f"but only {len(pools[name])} are available")
        selected[name] = rng.sample(pools[name], args.examples_per_group)

    blocks = []
    number = 0
    for group_index, (name, _) in enumerate(GROUPS, start=1):
        blocks.append(f"GROUP {group_index}")
        for record in selected[name]:
            number += 1
            example = json.dumps(_format_example(record), ensure_ascii=True,
                                 separators=(",", ":"))
            blocks.append(f"Example {number}:\n{example}")
    stage1 = f"{STAGE1_INTRO}{API_CONTEXT}\nTRANSITIONS:\n" + "\n".join(blocks) + "\n"
    stage2 = STAGE2_TEMPLATE.format(
        causal_hypotheses="{paste the reviewed Stage 1 hypotheses here}",
        examples="{paste the relevant Stage 1 transition examples here}",
        api_context=API_CONTEXT,
    ) + STAGE2_EXTRA_LINE

    outputs[0].parent.mkdir(parents=True, exist_ok=True)
    outputs[0].write_text(stage1, encoding="utf-8")
    outputs[1].write_text(stage2, encoding="utf-8")
    outputs[2].write_text(json.dumps({
        "data_file": Path(args.data).name,
        "training_records": len(records),
        "records_by_seed_decade": {str(k): v for k, v in sorted(seed_counts.items())},
        "max_example_seed_exclusive": MAX_EXAMPLE_SEED,
        "records_excluded_by_seed_rule": excluded_by_seed,
        "sampling_seed": args.seed,
        "examples_per_group": args.examples_per_group,
        "group_definitions_not_in_prompt": {name: text for name, text in GROUPS},
        "selection_criteria_not_in_prompt": {
            "one chaser in the scene": True,
            "tick % 3": CHASER_MOVE_PHASE,
            "memory_left": "> 0",
            "manhattan_chaser_to_player_before_state_at_most": MAX_DISTANCE,
        },
        "candidate_transitions_by_group": {n: len(p) for n, p in pools.items()},
        "examples_written_by_group": {n: len(e) for n, e in selected.items()},
        "model_contacted": False,
        "prompt_text_sources": ("task wording as in the earlier Stage 1 prompts (plus 'short', "
                                "'in words'); API text from poe.make_prompt_batches.API_CONTEXT; "
                                "Stage 2 wording from STAGE2_TEMPLATE; no hypothesis text"),
    }, indent=2), encoding="utf-8")
    print(f"Wrote {number} training examples to {outputs[0]}")
    print(f"Wrote the Stage 2 template (hypotheses left empty) to {outputs[1]}")
    print("No data was sent to an external model.")


if __name__ == "__main__":
    main()
