import argparse
import numpy as np
import torch
import torch.nn as nn

from env_utils import NUM_CHANNELS, encode_observation, load_transitions
from learning.results_io import seed_range, update_result, weights_path
from learning.world_model import (
    ACTION_SIZE,
    AUX_SIZE,
    DYNAMIC_CHANNELS,
    GRID_CELLS,
    OUTPUT_SIZE,
    STATIC_CHANNELS,
    action_to_one_hot,
    dynamic_part,
    sample_losses,
    train,
)

GRID_H = 10
GRID_W = 10
IN_CHANNELS = NUM_CHANNELS + AUX_SIZE + ACTION_SIZE  # 9 + 15 + 5 = 29


class CNNWorldModel(nn.Module):
    def __init__(self, channels=64):
        super().__init__()
        self.channels = channels
        self.stem = nn.Sequential(
            nn.Conv2d(IN_CHANNELS, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.head = nn.Conv2d(channels, DYNAMIC_CHANNELS, kernel_size=1)

    def forward(self, x):
        # x: (B, 29, 10, 10) -> out: (B, 700) matching world_model_2 target layout
        feat = self.stem(x)
        out = self.head(feat)  # (B, 7, 10, 10)
        return out.flatten(start_dim=1)


def build_cnn_dataset(records):
    X_list = []
    Y_list = []
    cond_planes = AUX_SIZE + ACTION_SIZE

    for r in records:
        grid, aux = encode_observation(r["obs"], r["level"])  # (9, 10, 10), (15,)
        action_vec = action_to_one_hot(r["action"]).numpy()     # (5,)
        cond_vec = np.concatenate([np.asarray(aux, dtype=np.float32), action_vec])

        cond_grid = np.broadcast_to(
            cond_vec[:, None, None], (cond_planes, GRID_H, GRID_W)
        ).astype(np.float32)

        x = np.concatenate([np.asarray(grid, dtype=np.float32), cond_grid], axis=0)
        next_grid, _ = encode_observation(r["next_obs"], r["level"])
        y = dynamic_part(next_grid).ravel()

        X_list.append(x)
        Y_list.append(y)

    X = torch.tensor(np.array(X_list), dtype=torch.float32)
    Y = torch.tensor(np.array(Y_list), dtype=torch.float32)
    return X, Y


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default="uniform_ce_cnn")
    parser.add_argument("--data", default="transitions_uniform.pkl")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--loss", choices=["ce", "ce_all", "mse"], default="ce_all")
    parser.add_argument("--critical-weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    out_path = weights_path(args.variant)
    if out_path.exists():
        raise SystemExit(f"{out_path.name} already exists; choose a new --variant")

    records = load_transitions(args.data)
    X, Y = build_cnn_dataset(records)

    weights = None
    n_critical = sum(bool(r["critical"]) for r in records)
    if args.critical_weight != 1.0:
        weights = torch.tensor(
            [args.critical_weight if r["critical"] else 1.0 for r in records],
            dtype=torch.float32,
        )

    torch.manual_seed(args.seed)
    model = CNNWorldModel(channels=args.channels)
    torch.manual_seed(args.seed)
    model, losses = train(
        model,
        X,
        Y,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weights=weights,
        loss_type=args.loss,
    )

    torch.save(model.state_dict(), out_path)
    update_result(
        args.variant,
        hyperparameters={
            "model_type": "cnn",
            "epochs": args.epochs,
            "learning_rate": args.lr,
            "batch_size": args.batch_size,
            "channels": args.channels,
            "loss_type": args.loss,
            "torch_seed": args.seed,
            "critical_weight": args.critical_weight,
            "sample_weights": (
                "uniform"
                if weights is None
                else f"critical x{args.critical_weight}, others x1.0"
            ),
        },
        dataset={
            "file": args.data,
            "train_transitions": len(records),
            "train_seed_range": seed_range(records),
            "critical_fraction": sum(bool(r["critical"]) for r in records) / len(records),
            "critical_records": n_critical,
            "mean_sample_weight": 1.0 if weights is None else weights.mean().item(),
        },
        training={
            "final_train_loss": losses[-1],
            "epoch_losses": losses,
            "weights_file": out_path.name,
        },
    )