
from env_utils import load_transitions, encode_observation, flatten_state
import torch
import torch.nn as nn
import numpy as np
from env_utils import NUM_CHANNELS
import torch.optim as optim
import argparse
import time
from pathlib import Path
from learning.results_io import read_data_meta, seed_range, update_result, weights_path


STATIC_CHANNELS = 2           # wall, exit
DYNAMIC_CHANNELS = NUM_CHANNELS - STATIC_CHANNELS   # 7
GRID_CELLS = 10 * 10
AUX_SIZE = 15                  # TICK_PERIOD, written as a fixed constant for now

STATE_SIZE = NUM_CHANNELS * GRID_CELLS + AUX_SIZE     # 915
ACTION_SIZE = 5
INPUT_SIZE = STATE_SIZE + ACTION_SIZE                 # 920
OUTPUT_SIZE = DYNAMIC_CHANNELS * GRID_CELLS            # 700


class WorldModel(nn.Module):
    def __init__(self, hidden_size=256):
        super().__init__()
        self.hidden_size = hidden_size
        self.net = nn.Sequential(
            nn.Linear(INPUT_SIZE, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, OUTPUT_SIZE),
        )

    def forward(self, x):
        return self.net(x)


def action_to_one_hot(action, num_actions=ACTION_SIZE):
    t = torch.zeros(num_actions)
    t[action] = 1.0
    return t


def dynamic_part(grid):
    # Drop the static wall/exit channels; keep only the channels that change.
    return grid[STATIC_CHANNELS:]   # shape: (7, 10, 10)


def build_inputs(records):
    """The model inputs X, shape (N, INPUT_SIZE), float32: encoded state + tick phase + action
    one-hot. Memory-safe: X is allocated once and filled row by row (the encoders return float32;
    a row is cast on assignment), and the returned tensor shares that memory (no copy)."""
    X = np.empty((len(records), INPUT_SIZE), dtype=np.float32)
    for i, r in enumerate(records):
        grid, aux = encode_observation(r["obs"], r["level"])
        X[i, :STATE_SIZE] = flatten_state(grid, aux)
        X[i, STATE_SIZE:] = 0.0
        X[i, STATE_SIZE + int(r["action"])] = 1.0
    return torch.from_numpy(X)


def build_dataset(records):
    """(X, Y): inputs as in build_inputs and targets Y, shape (N, OUTPUT_SIZE), float32 (the
    dynamic channels of the next state). Both arrays are preallocated and filled row by row, so
    the peak memory is the size of X and Y plus one row; the tensors are views, not copies."""
    X = build_inputs(records)
    Y = np.empty((len(records), OUTPUT_SIZE), dtype=np.float32)
    for i, r in enumerate(records):
        next_grid, _ = encode_observation(r["next_obs"], r["level"])
        Y[i] = dynamic_part(next_grid).ravel()
    return X, torch.from_numpy(Y)

PLAYER_CHANNEL = 1   # index of the player grid among the 7 dynamic channels
PLAYER_SLICE = slice(PLAYER_CHANNEL * GRID_CELLS, (PLAYER_CHANNEL + 1) * GRID_CELLS)


# Dynamic channel indices: coin=0, player=1, patrol=2, patrol_dir=3,
# patrol_target=4, chaser=5, chaser_target=6.
BCE_CHANNELS = (0, 2, 4, 5)   # binary occupancy grids (multi-label: several cells may be 1)
MSE_CHANNELS = (3, 6)         # patrol_dir (+1/-1) and chaser_target (fractional memory)


def _channel_mask(channels):
    mask = torch.zeros(OUTPUT_SIZE, dtype=torch.bool)
    for c in channels:
        mask[c * GRID_CELLS:(c + 1) * GRID_CELLS] = True
    return mask


BCE_MASK = _channel_mask(BCE_CHANNELS)
MSE_MASK = _channel_mask(MSE_CHANNELS)


def sample_losses(pred, target, loss_type="ce"):
    """Per-sample loss, shape (B,).

    loss_type="ce":     100-way cross-entropy on the player channel plus MSE
                        (mean over cells) on all other dynamic channels.
    loss_type="ce_all": player: 100-way cross-entropy.
                        coin, patrol, patrol_target, chaser: BCE-with-logits per
                        cell (multi-label, since e.g. Level 2 has two patrols).
                        patrol_dir, chaser_target: MSE.
                        BCE and MSE are SUMMED over a sample's cells (not
                        averaged), so each channel contributes on a scale
                        comparable to the player cross-entropy instead of being
                        diluted by the ~99% empty cells.
    loss_type="mse":    flat MSE over all 700 outputs (the original baseline).

    The model outputs raw logits for the BCE and cross-entropy channels. Argmax /
    top-k evaluation on logits gives the same ranking as on probabilities.

    The player's next position is exactly one cell, so it is a classification
    problem; flat MSE on a one-hot grid is dominated by the zero cells and
    lets the model get away with copying the current position."""
    if loss_type == "mse":
        return ((pred - target) ** 2).mean(dim=1)
    if loss_type not in ("ce", "ce_all"):
        raise ValueError(f"unknown loss_type: {loss_type}")

    if loss_type == "ce_all":
        player_logits = pred[:, PLAYER_SLICE]
        player_target = target[:, PLAYER_SLICE].argmax(dim=1)
        ce = nn.functional.cross_entropy(player_logits, player_target, reduction="none")
        # Guard counts can be 2 when two guards share a cell; clamp to occupancy 0/1.
        bce = nn.functional.binary_cross_entropy_with_logits(
            pred[:, BCE_MASK], target[:, BCE_MASK].clamp(0.0, 1.0), reduction="none"
        ).sum(dim=1)
        mse = ((pred[:, MSE_MASK] - target[:, MSE_MASK]) ** 2).sum(dim=1)
        return ce + bce + mse

    player_logits = pred[:, PLAYER_SLICE]
    player_target = target[:, PLAYER_SLICE].argmax(dim=1)
    ce = nn.functional.cross_entropy(player_logits, player_target, reduction="none")

    keep = torch.ones(pred.shape[1], dtype=torch.bool)
    keep[PLAYER_SLICE] = False
    mse = ((pred[:, keep] - target[:, keep]) ** 2).mean(dim=1)
    return ce + mse


def train(model, X, Y, epochs=20, batch_size=256, lr=1e-3, weights=None,
          loss_type="ce"):
    """Returns (model, epoch_losses)."""
    optimizer = optim.Adam(model.parameters(), lr=lr)

    n = X.shape[0]
    epoch_losses = []
    for epoch in range(epochs):
        permutation = torch.randperm(n)
        epoch_loss = 0.0

        for i in range(0, n, batch_size):
            idx = permutation[i:i + batch_size]
            batch_x, batch_y = X[idx], Y[idx]

            optimizer.zero_grad()
            pred = model(batch_x)
            per_sample_loss = sample_losses(pred, batch_y, loss_type)

            if weights is not None:
                batch_w = weights[idx]
                loss = (per_sample_loss * batch_w).mean()
            else:
                loss = per_sample_loss.mean()

            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(idx)

        epoch_losses.append(epoch_loss / n)
        print(f"Epoch {epoch+1}/{epochs}  loss={epoch_loss/n:.5f}")

    return model, epoch_losses


if __name__ == "__main__":


    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default="uniform_ce",
                        help="run name; used for the weights and results file names")
    parser.add_argument("--data", default="transitions_uniform.pkl")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--loss", choices=["ce", "ce_all", "mse"], default="ce")
    parser.add_argument("--critical-weight", type=float, default=1.0,
                        help="loss weight for critical transitions (1.0 = uniform)")
    parser.add_argument("--tempo-value-weighting", action="store_true",
                        help="weight samples by the Q-value difference between true and "
                             "reference-model next states (weights 0.75 to 1.25)")
    parser.add_argument("--tempo-reference-variant", default="uniform_ce_all_e30",
                        help="saved world-model variant used to compute TEMPO-inspired weights")
    parser.add_argument("--tempo-q-agent-version", choices=["legacy", "v2"], default="legacy",
                        help="Q-agent files to use for TEMPO-inspired weights")
    parser.add_argument("--seed", type=int, default=0,
                        help="torch seed set before building the model and before training")
    args = parser.parse_args()

    if args.tempo_value_weighting and args.critical_weight != 1.0:
        parser.error("--tempo-value-weighting cannot be combined with --critical-weight")

    out_path = weights_path(args.variant)
    if out_path.exists():
        raise SystemExit(f"{out_path.name} already exists; choose a new --variant")

    records = load_transitions(args.data)
    X, Y = build_dataset(records)
    print("X:", X.shape, "Y:", Y.shape)

    weights = None
    n_critical = sum(bool(r["critical"]) for r in records)
    print(f"Critical training records: {n_critical} of {len(records)} "
          f"({n_critical / len(records) * 100:.2f}%)")
    value_weighting_info = None
    if args.tempo_value_weighting:
        from learning.q_learning import QAgent
        from learning.tempo_value_weighting import build_tempo_value_weights

        reference_variant = args.tempo_reference_variant
        reference_path = weights_path(reference_variant)
        if not reference_path.exists():
            raise FileNotFoundError(f"reference world-model weights not found: {reference_path}")
        reference_model = WorldModel(hidden_size=args.hidden_size)
        reference_model.load_state_dict(torch.load(reference_path, map_location="cpu"))
        q_agents = {}
        q_version_prefix = "v2_" if args.tempo_q_agent_version == "v2" else ""
        q_directory_name = "results_v2" if args.tempo_q_agent_version == "v2" else "results"
        q_directories = (Path(__file__).resolve().parent / q_directory_name,
                         Path(__file__).resolve().parent.parent / q_directory_name)
        for level in sorted({record["level"] for record in records}):
            name = f"q_learning_{q_version_prefix}level{level + 1}_best_agent.pkl"
            q_path = next((folder / name for folder in q_directories
                           if (folder / name).exists()), None)
            if q_path is None:
                raise FileNotFoundError(f"Q-learning agent not found: {name}")
            agent = QAgent.load(str(q_path))
            if agent.level_index != level:
                raise ValueError(f"{q_path} contains a level-{agent.level_index + 1} agent, "
                                 f"expected level {level + 1}")
            q_agents[level] = agent
        weights, value_weighting_info = build_tempo_value_weights(
            records, X, reference_model, q_agents,
            reference_model_variant=reference_variant,
        )
        print("TEMPO-inspired value-difference weights:",
              f"mean={weights.mean().item():.4f}",
              f"range=[{weights.min().item():.4f}, {weights.max().item():.4f}]",
              f"reference={reference_variant}")
    elif args.critical_weight != 1.0:
        # `weights` is built by iterating `records` in the same order that
        # build_dataset(records) used for X and Y, so weights[i] belongs to X[i], Y[i].
        weights = torch.tensor(
            [args.critical_weight if r["critical"] else 1.0 for r in records],
            dtype=torch.float32,
        )
        assert len(weights) == X.shape[0] == Y.shape[0], "weights are not aligned with X/Y"
        print(f"Sample weights: {args.critical_weight} for critical, 1.0 otherwise; "
              f"mean weight {weights.mean().item():.4f}. train() applies them as "
              "mean(per_sample_loss * weight) over each batch, i.e. a weighted sum "
              "divided by the batch size, NOT divided by the sum of the weights.")

    # Seed twice: once so the initial weights are reproducible, and again so the
    # batch shuffling during training does not depend on how much randomness the
    # model construction consumed. A later weighted run can reuse the same seed.
    torch.manual_seed(args.seed)
    model = WorldModel(hidden_size=args.hidden_size)
    torch.manual_seed(args.seed)
    training_started = time.perf_counter()
    model, losses = train(model, X, Y, epochs=args.epochs, batch_size=args.batch_size,
                          lr=args.lr, weights=weights, loss_type=args.loss)
    training_seconds = time.perf_counter() - training_started

    torch.save(model.state_dict(), out_path)
    print(f"Saved {out_path.name}")

    if args.tempo_value_weighting:
        sample_weights_description = "value-difference weights in [0.75, 1.25]"
    elif weights is None:
        sample_weights_description = "uniform"
    else:
        sample_weights_description = f"critical x{args.critical_weight}, others x1.0"

    update_result(
        args.variant,
        hyperparameters={
            "model_type": f"WorldModel MLP (920 -> {args.hidden_size} -> "
                          f"{args.hidden_size} -> 700)",
            "epochs": args.epochs,
            "learning_rate": args.lr,
            "batch_size": args.batch_size,
            "hidden_size": args.hidden_size,
            "loss_type": args.loss,
            "torch_seed": args.seed,
            "critical_weight": args.critical_weight,
            "tempo_value_weighting": bool(args.tempo_value_weighting),
            "tempo_reference_variant": (
                args.tempo_reference_variant if args.tempo_value_weighting else None
            ),
            "tempo_q_agent_version": (
                args.tempo_q_agent_version if args.tempo_value_weighting else None
            ),
            "tempo_value_weighting_details": value_weighting_info,
            "weight_application": (
                "loss = mean over the batch of (per_sample_loss * weight); "
                "not normalised by the sum of the weights"
            ),
            "sample_weights": sample_weights_description,
        },
        dataset={
            "file": args.data,
            "data_meta": read_data_meta(args.data),     # game parameters etc., if a sidecar exists
            "train_transitions": len(records),
            "train_seed_range": seed_range(records),
            "critical_fraction": sum(r["critical"] for r in records) / len(records),
            "critical_records": n_critical,
            "mean_sample_weight": 1.0 if weights is None else weights.mean().item(),
        },
        training={
            "final_train_loss": losses[-1],
            "epoch_losses": losses,
            "weights_file": out_path.name,
            "training_seconds": training_seconds,
        },
    )
    print(f"Saved results/{args.variant}.json")