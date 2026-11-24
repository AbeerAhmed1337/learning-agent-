"""Experiment 6: train the world model and the reward/termination model WITHOUT one level.

Both models use exactly the settings of their full-data counterparts, only the training
records change (levels other than the held-out one):
    world model   : uniform_ce_all_e30 -> loss ce_all, 30 epochs, lr 1e-3, batch 256,
                    hidden 256, torch seed 0 (set twice, as in learning/world_model.py),
                    uniform weights.
    reward model  : reward_done_v2     -> 30 epochs, lr 1e-3, batch 256, hidden 128, torch
                    seed 0, inverse-frequency class weights w_c = min(20, n_max / n_c).
                    The weights are RECOMPUTED on the reduced training data (counts differ
                    from the full-data run), and are saved in the JSON.

Wall-clock seconds of the training loops (and of the whole run) are saved in each JSON.

Run from the maze_world directory:
    python -m learning.train_holdout
Option --holdout-level L (default 2) picks the held-out level. Variant names use the level
index: uniform_ce_all_e30_holdout<L> and reward_done_v2_holdout<L>, so level 2 gives
world_model_uniform_ce_all_e30_holdout2.pth and reward_done_v2_holdout2.pth plus their
results/<variant>.json. For example:
    python -m learning.train_holdout --holdout-level 0
Refuses to run if any of the four files exists.
"""

import argparse
import time

import torch

from env_utils import load_transitions
from learning.results_io import results_path, seed_range, update_result, weights_path
from learning.reward_model import (
    REWARD_VALUES, TERM_NAMES, RewardDoneModel, WEIGHT_CAP, build_reward_dataset,
    inverse_frequency_weights, train as train_reward, weights_file)
from learning.reward_model import INPUT_SIZE
from learning.world_model import WorldModel, build_dataset, train as train_world


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout-level", type=int, default=2)
    parser.add_argument("--world-variant", default=None,
                        help="default: uniform_ce_all_e30_holdout<holdout level>")
    parser.add_argument("--reward-variant", default=None,
                        help="default: reward_done_v2_holdout<holdout level>")
    parser.add_argument("--data", default="transitions_uniform.pkl")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.holdout_level not in (0, 1, 2):
        parser.error("--holdout-level must be 0, 1 or 2")
    args.world_variant = args.world_variant or f"uniform_ce_all_e30_holdout{args.holdout_level}"
    args.reward_variant = args.reward_variant or f"reward_done_v2_holdout{args.holdout_level}"

    targets = [weights_path(args.world_variant), results_path(args.world_variant),
               weights_file(args.reward_variant), results_path(args.reward_variant)]
    existing = [p.name for p in targets if p.exists()]
    if existing:
        raise SystemExit(f"already exist: {existing}; choose new variant names "
                         "(existing files are never overwritten)")

    run_start = time.perf_counter()
    all_records = load_transitions(args.data)
    records = [r for r in all_records if r["level"] != args.holdout_level]
    train_levels = sorted({r["level"] for r in records})
    print(f"Training records: {len(records)} of {len(all_records)} "
          f"(levels {train_levels}; level {args.holdout_level} held out; "
          f"{sum(r['level'] == args.holdout_level for r in all_records)} records removed)")
    assert all(r["level"] != args.holdout_level for r in records)
    dataset_info = {
        "file": args.data, "train_levels": train_levels, "holdout_level": args.holdout_level,
        "train_transitions": len(records), "full_file_transitions": len(all_records),
        "train_seed_range": seed_range(records),
        "critical_fraction": sum(bool(r["critical"]) for r in records) / len(records),
    }

    # ---------------- world model ----------------
    X, Y = build_dataset(records)
    torch.manual_seed(args.seed)
    world = WorldModel(hidden_size=256)
    torch.manual_seed(args.seed)
    t0 = time.perf_counter()
    world, losses = train_world(world, X, Y, epochs=args.epochs, batch_size=256, lr=1e-3,
                                weights=None, loss_type="ce_all")
    world_seconds = time.perf_counter() - t0
    torch.save(world.state_dict(), weights_path(args.world_variant))
    update_result(
        args.world_variant,
        hyperparameters={"epochs": args.epochs, "learning_rate": 1e-3, "batch_size": 256,
                         "hidden_size": 256, "loss_type": "ce_all", "torch_seed": args.seed,
                         "critical_weight": 1.0, "sample_weights": "uniform",
                         "same_settings_as": "uniform_ce_all_e30"},
        dataset=dataset_info,
        training={"final_train_loss": losses[-1], "epoch_losses": losses,
                  "weights_file": weights_path(args.world_variant).name,
                  "training_wall_clock_seconds": world_seconds},
    )
    print(f"Saved {weights_path(args.world_variant).name} ({world_seconds:.0f}s of training)")

    # ---------------- reward / termination model ----------------
    X, term_y, reward_y, reward_mask = build_reward_dataset(records)
    term_w, term_counts = inverse_frequency_weights(term_y, len(TERM_NAMES))
    reward_w, reward_counts = inverse_frequency_weights(
        reward_y, len(REWARD_VALUES), mask=reward_mask)
    weight_info = {
        "rule": f"w_c = min({WEIGHT_CAP:g}, n_max / n_c), counted on the REDUCED training data; "
                "reward counts exclude timeout rows",
        "termination": {n: {"count": int(c), "weight": float(w)}
                        for n, c, w in zip(TERM_NAMES, term_counts, term_w)},
        "reward": {f"{v:+.2f}": {"count": int(c), "weight": float(w)}
                   for v, c, w in zip(REWARD_VALUES, reward_counts, reward_w)},
    }
    print("Class weights (termination):", weight_info["termination"])
    print("Class weights (reward):", weight_info["reward"])
    torch.manual_seed(args.seed)
    reward_model = RewardDoneModel(hidden_size=128)
    torch.manual_seed(args.seed)
    t0 = time.perf_counter()
    reward_model, reward_losses = train_reward(
        reward_model, X, term_y, reward_y, reward_mask, epochs=args.epochs, batch_size=256,
        lr=1e-3, term_weights=term_w, reward_weights=reward_w)
    reward_seconds = time.perf_counter() - t0
    torch.save(reward_model.state_dict(), weights_file(args.reward_variant))
    update_result(
        args.reward_variant,
        hyperparameters={
            "architecture": f"{INPUT_SIZE} -> 128 -> 128 -> [termination head 3, "
                            f"reward head {len(REWARD_VALUES)}]",
            "epochs": args.epochs, "learning_rate": 1e-3, "batch_size": 256, "hidden_size": 128,
            "torch_seed": args.seed, "sample_weights": weight_info,
            "reward_values": list(REWARD_VALUES), "termination_classes": list(TERM_NAMES),
            "same_settings_as": "reward_done_v2"},
        dataset={**dataset_info, "reward_rows_used": int(reward_mask.sum()),
                 "timeout_rows_excluded_from_reward": int((~reward_mask).sum())},
        training={"final_train_loss": reward_losses[-1], "epoch_losses": reward_losses,
                  "weights_file": weights_file(args.reward_variant).name,
                  "training_wall_clock_seconds": reward_seconds},
    )
    total = time.perf_counter() - run_start
    update_result(args.world_variant, training_total_script_seconds=total)
    update_result(args.reward_variant, training_total_script_seconds=total)
    print(f"Saved {weights_file(args.reward_variant).name} ({reward_seconds:.0f}s of training); "
          f"whole script {total:.0f}s")


if __name__ == "__main__":
    main()
