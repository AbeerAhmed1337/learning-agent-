"""Train small MLP sample-size baselines and evaluate them on the held-out game2 set."""

import argparse
import json
import random
from pathlib import Path

import torch

from env_utils import load_transitions
from learning.evaluate_world_model import guard_channel_report
from learning.world_model import WorldModel, build_dataset, train as train_world_model


TRAIN_DATA = "transitions_game2_train.pkl"
EVAL_DATA = "transitions_game2_eval.pkl"
OUT_DIR = Path("poe/results")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=(100, 1000, 10000))
    parser.add_argument("--subset-seed", type=int, default=420)
    parser.add_argument("--torch-seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()

    records = load_transitions(TRAIN_DATA)
    eval_records = load_transitions(EVAL_DATA)
    eval_x, eval_y = build_dataset(eval_records)
    if len(set(args.sizes)) != len(args.sizes):
        raise ValueError("sample sizes must be unique")
    if any(size < 1 or size >= len(records) for size in args.sizes):
        raise ValueError(f"sample sizes must be between 1 and {len(records) - 1}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for size in args.sizes:
        variant = f"step3_mlp_sample_{size}"
        weights_path = OUT_DIR / f"{variant}.pth"
        report_path = OUT_DIR / f"{variant}.json"
        if weights_path.exists() or report_path.exists():
            raise SystemExit(f"{variant} output already exists; refusing to overwrite")

        indices = sorted(random.Random(args.subset_seed).sample(range(len(records)), size))
        subset = [records[i] for i in indices]
        train_x, train_y = build_dataset(subset)

        torch.manual_seed(args.torch_seed)
        model = WorldModel(hidden_size=256)
        torch.manual_seed(args.torch_seed)
        model, losses = train_world_model(
            model, train_x, train_y, epochs=args.epochs, batch_size=256,
            lr=1e-3, loss_type="ce_all")
        torch.save(model.state_dict(), weights_path)

        metrics = guard_channel_report(model, eval_x, eval_y, eval_records)
        report = {
            "variant": variant,
            "training": {
                "data_file": TRAIN_DATA,
                "records_used": size,
                "records_in_file": len(records),
                "subset_seed": args.subset_seed,
                "torch_seed": args.torch_seed,
                "epochs": args.epochs,
                "batch_size": 256,
                "loss_type": "ce_all",
                "epoch_losses": losses,
                "weights_file": str(weights_path),
            },
            "evaluation": {
                "file": EVAL_DATA,
                "records": len(eval_records),
                "results": metrics,
            },
            "results": metrics,
        }
        with report_path.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"saved {weights_path}")
        print(f"saved {report_path}")
        for kind in ("player", "patrol", "chaser"):
            row = metrics[kind]["overall"]["all"]
            print(f"  {kind}: exact-set accuracy={row['model_accuracy']:.4f} n={row['n']}")


if __name__ == "__main__":
    main()
