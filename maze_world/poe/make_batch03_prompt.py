"""Prepare balanced chaser examples from training transitions; no model is contacted."""

import argparse
import json
import random
from pathlib import Path

from poe.make_prompt_batches import (
    API_CONTEXT,
    STAGE2_TEMPLATE,
    _format_example,
    _load_training_records,
)
from poe.objects import make_scene


def _pools(records):
    pools = {
        "new_detection_on_chaser_move_tick": [],
        "no_memory_and_outside_detection_range": [],
        "active_memory_on_chaser_move_tick": [],
        "player_hits_current_guard_before_enemy_move": [],
    }
    for record in records:
        before = make_scene(record["obs"], record["level"])
        if before.tick % 3 != 2 or not before.chasers:
            continue
        detected = "chaser_detected" in record.get("events", [])
        target = before.step_cell(before.player.pos, record["action"])
        for chaser in before.chasers:
            if detected and chaser.memory_left <= 0:
                pools["new_detection_on_chaser_move_tick"].append(record)
            elif chaser.memory_left > 0:
                pools["active_memory_on_chaser_move_tick"].append(record)
            elif target in {obj.pos for obj in before.patrols + before.chasers}:
                pools["player_hits_current_guard_before_enemy_move"].append(record)
            elif before.manhattan(chaser.pos, target) > 5:
                pools["no_memory_and_outside_detection_range"].append(record)
    return pools


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="transitions_game2_train.pkl")
    parser.add_argument("--examples-per-situation", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument(
        "--out",
        default="poe/prompts/batch03_chaser_contexts.txt",
    )
    args = parser.parse_args()
    if args.examples_per_situation < 1:
        parser.error("--examples-per-situation must be positive")

    records = _load_training_records(args.data)
    pools = _pools(records)
    rng = random.Random(args.seed)
    selected = {}
    for name, pool in pools.items():
        if len(pool) < args.examples_per_situation:
            raise RuntimeError(
                f"{name}: requested {args.examples_per_situation} examples "
                f"but only {len(pool)} are available"
            )
        selected[name] = rng.sample(pool, args.examples_per_situation)

    hypotheses = (
        "Training-only working hypotheses to check against the examples: the chaser stays "
        "on inactive ticks; on a move tick, a chaser with active memory moves toward last_seen; "
        "without active memory it either detects the player's post-action cell at Manhattan "
        "distance 5 and moves toward it, or stays farther away. If the player steps onto a "
        "guard before enemies move, the chaser stays. These are measured candidate rules, not "
        "claims about unseen cases."
    )
    rendered = []
    for category, examples in selected.items():
        rendered.append(f"SITUATION: {category}")
        rendered.extend(
            f"Example {index}:\n{json.dumps(_format_example(record), ensure_ascii=True)}"
            for index, record in enumerate(examples, start=1)
        )
    prompt = STAGE2_TEMPLATE.format(
        causal_hypotheses=hypotheses,
        examples="\n\n".join(rendered),
        api_context=API_CONTEXT,
    )
    output = Path(args.out)
    manifest_path = output.with_suffix(".json")
    if output.exists() or manifest_path.exists():
        raise SystemExit("output or manifest already exists; choose a new --out path")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(prompt, encoding="utf-8")
    manifest_path.write_text(
        json.dumps(
            {
                "data_file": Path(args.data).name,
                "training_records": len(records),
                "seed": args.seed,
                "examples_per_situation": args.examples_per_situation,
                "candidate_transitions_by_situation": {
                    name: len(pool) for name, pool in pools.items()
                },
                "examples_written_by_situation": {
                    name: len(examples) for name, examples in selected.items()
                },
                "model_contacted": False,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrote {sum(map(len, selected.values()))} balanced training examples to {output}")
    print("No data was sent to an external model.")


if __name__ == "__main__":
    main()
