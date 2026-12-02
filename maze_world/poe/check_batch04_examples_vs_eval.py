"""poe/check_batch04_examples_vs_eval.py - do the 45 batch04 prompt examples appear in the eval file?

EVALUATION-DATA READ ONLY (identity check, nothing is fitted or selected). The batch04 manifest
stores the selection recipe, not the example ids, so the 45 examples are re-derived with the
generator's own functions and the same random seed (poe.make_batch04_prompt._pools and
random.Random(manifest sampling_seed)). The re-derivation is verified against the example lines in
poe/prompts/batch04_stage1.txt (the text shown to the chat); if they differ, the script stops.

Then it checks, against transitions_game2_eval.pkl:
  1. seeds: no example seed occurs as a seed of any eval record;
  2. identity: no example (level, seed, obs, action, next_obs) equals any eval record.

Run from maze_world/:   python -m poe.check_batch04_examples_vs_eval
Output (new file, never overwritten): poe/results/batch04_examples_vs_eval_check.json
"""

import argparse
import json
import random
from pathlib import Path

from poe.framework import load_records
from poe.make_batch04_prompt import GROUPS, _pools
from poe.make_prompt_batches import _format_example, _load_training_records

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "poe/prompts/batch04_manifest.json"
STAGE1 = "poe/prompts/batch04_stage1.txt"
EVAL_FILE = "transitions_game2_eval.pkl"


def identity(record):
    return json.dumps([record["level"], int(record["seed"]), record["obs"], record["action"],
                       record["next_obs"]], default=str, sort_keys=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="poe/results/batch04_examples_vs_eval_check.json")
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} already exists; choose a new name")

    with open(MANIFEST, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    train = _load_training_records(manifest["data_file"])
    pools, _ = _pools(train)
    rng = random.Random(manifest["sampling_seed"])
    examples = []
    for name, _ in GROUPS:
        examples += rng.sample(pools[name], manifest["examples_per_group"])
    if len(examples) != 45:
        raise SystemExit(f"expected 45 examples, derived {len(examples)}")

    # verify the re-derivation against the text that was shown to the chat
    stage1 = Path(STAGE1).read_text(encoding="utf-8")
    shown = [line for line in stage1.splitlines() if line.startswith("{")]
    derived = [json.dumps(_format_example(r), ensure_ascii=True, separators=(",", ":"))
               for r in examples]
    if shown != derived:
        raise SystemExit("re-derived examples differ from the example lines in "
                         f"{STAGE1}; stopping (nothing written)")

    eval_records, prov = load_records(EVAL_FILE)
    example_seeds = sorted({int(r["seed"]) for r in examples})
    eval_seeds = {int(r["seed"]) for r in eval_records}
    shared_seeds = [s for s in example_seeds if s in eval_seeds]
    eval_ids = {identity(r) for r in eval_records}
    identical = [i + 1 for i, r in enumerate(examples) if identity(r) in eval_ids]

    report = {
        "check": "batch04 prompt examples vs the frozen eval file (identity check only)",
        "examples": len(examples),
        "rederivation_matches_stage1_text": True,
        "manifest": MANIFEST,
        "stage1_text": STAGE1,
        "train_file": manifest["data_file"],
        "eval_file": EVAL_FILE,
        "eval_records": prov["records_in_file"],
        "example_seed_min_max": [example_seeds[0], example_seeds[-1]],
        "example_distinct_seeds": len(example_seeds),
        "eval_seed_min_max": [min(eval_seeds), max(eval_seeds)],
        "seeds_shared_with_eval": shared_seeds,
        "examples_identical_to_an_eval_record": identical,
        "result": ("none of the 45 examples appears in the eval file"
                   if not shared_seeds and not identical else "OVERLAP FOUND"),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
