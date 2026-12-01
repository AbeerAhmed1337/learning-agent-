"""poe/check_size_effect.py - does the map size change a fitted PoE model's confidence?

A measurement with the HAND-TYPED test experts of poe/trivial_experts.py. It says nothing about
the LLM-written experts; it only shows whether the choice of support (local or walkable) makes
fitted weights behave differently on maps of other sizes.

Protocol (zero-shot: weights are fitted once on the training levels and never changed):
  fit    : fresh random-play transitions on the three training levels (env seeds 72,000+)
  eval   : (a) other fresh transitions on the training levels (seeds 73,000+)
           (b) fresh transitions on each larger / unseen level (seeds 74,000+)
No project data file is read. Run from maze_world/:
    python -m poe.check_size_effect --out poe/results/size_effect_trivial.json
"""

import argparse
import json
import os

import numpy as np

from env_utils import collect_transitions
from game_config import env_kwargs
from poe import trivial_experts
from poe.big_levels import register
from poe.framework import collect_experts, compute_samples, evaluate, fit_weights

EXPERT_NAMES = ["player_moves_as_commanded", "player_never_moves", "patrol_stays_put",
                "patrol_lists_self_and_neighbors", "chaser_stays_put"]
FIT_SEED, SEEN_SEED, UNSEEN_SEED = 72000, 73000, 74000


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--episodes", type=int, default=60, help="episodes per level")
    args = parser.parse_args()
    if os.path.exists(args.out):
        raise SystemExit(f"{args.out} already exists; choose a new name")

    indices = register()
    kwargs = env_kwargs("v2")
    experts = [e for e in collect_experts(trivial_experts)
               if e.name.split(".")[-1] in EXPERT_NAMES]
    fit_records = collect_transitions([0, 1, 2], args.episodes, base_seed=FIT_SEED, env_kwargs=kwargs)
    eval_sets = {"training levels, other seeds": collect_transitions(
        [0, 1, 2], args.episodes, base_seed=SEEN_SEED, env_kwargs=kwargs)}
    for name, idx in indices.items():
        eval_sets[name] = collect_transitions([idx], args.episodes, base_seed=UNSEEN_SEED,
                                              env_kwargs=kwargs)

    result = {"experts": [e.name for e in experts], "episodes_per_level": args.episodes,
              "seeds": {"fit": FIT_SEED, "seen": SEEN_SEED, "unseen": UNSEEN_SEED},
              "fit_records": len(fit_records), "supports": {}}
    for support in ("local", "walkable"):
        fitted = compute_samples(fit_records, experts, support=support)
        weights = {}
        block = {"weights": {}, "eval": {}}
        for kind, s in fitted.items():
            w, _ = fit_weights(s)
            weights[kind] = w
            block["weights"][kind] = {n: float(v) for n, v in zip(s.expert_names, w)}
        for name, records in eval_sets.items():
            samples = compute_samples(records, experts, support=support)
            block["eval"][name] = {}
            for kind, s in samples.items():
                m = evaluate(s, weights[kind])
                m["mean_support_size"] = float(np.mean(s.k_cells)) if s.n else None
                m["skipped_outside_support"] = s.skipped_outside
                block["eval"][name][kind] = m
        result["supports"][support] = block

    print(f"{'support':9s} {'map':32s} {'kind':7s} {'n':>6s} {'K':>6s} {'P(true)':>8s} "
          f"{'NLL':>7s} {'uniform':>8s} {'gain':>6s}")
    for support, block in result["supports"].items():
        for name, kinds in block["eval"].items():
            for kind, m in kinds.items():
                print(f"{support:9s} {name:32s} {kind:7s} {m['n']:6d} {m['mean_support_size']:6.1f} "
                      f"{m['mean_prob_true']:8.3f} {m['nll']:7.3f} {m['uniform_nll']:8.3f} "
                      f"{m['uniform_nll'] - m['nll']:6.3f}")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
