"""Reward / termination model for planning on imagined states.

Input  : the same 920-number X the world model uses (encoded state + tick phase
         + action one-hot). It is built with world_model.build_dataset, so the
         two models can never disagree about the input encoding, and the model
         can later be applied to imagined states from world-model rollouts.
Heads  : a) termination, 3-way classification: continue / reached_exit / caught
         b) reward, classification over the discrete set of reward values.

Why the reward is a classification and not a regression
    The environment reward is a sum of a few constants (see REWARDS in
    game_config.py). In the data this gives only a handful of distinct values
    (see learning/inspect_reward_data.py), each tied to a specific event
    combination. Regression with MSE would blur the rare large values (+9.98,
    -10.02) toward the common -0.02 and could output values that never occur;
    a classifier outputs one of the real values and gives per-value
    probabilities.

Timeout (truncation) is NOT predicted
    The 300-tick timeout fires at t = 299, but the state only contains
    tick_phase = steps % 15, not the step counter, so the timeout is not a
    function of X (verified in the training data: the same state+action occurs
    both with and without truncation). Handling:
      * termination head: a timeout transition has terminated=False, so its
        label is "continue" (correct and deterministic); it stays in the data.
      * reward head: the -5.0 timeout penalty is unpredictable from X, so the
        reward loss and reward metrics EXCLUDE truncated transitions
        (reward_mask = False). They are counted and reported separately.

Training (from the maze_world directory):
    python -m learning.reward_model --variant reward_done_v1
"""

import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from env_utils import load_transitions
from learning.results_io import MAZE_ROOT, results_path, seed_range, update_result
from learning.world_model import INPUT_SIZE, build_dataset

TERM_CONTINUE, TERM_EXIT, TERM_CAUGHT = 0, 1, 2
TERM_NAMES = ("continue", "reached_exit", "caught")

# Every non-timeout reward the environment can produce (step -0.02, wall bump
# -0.05, coin +1, exit +10, caught -10 and their possible combinations).
# Combinations that cannot occur are absent: a wall bump keeps the player on a
# cell whose coin is already collected, and the exit cell holds no coin.
# Checked against the data: build_reward_labels raises if a record falls outside.
REWARD_VALUES = (-10.07, -10.02, -9.02, -0.07, -0.02, 0.98, 9.98)
REWARD_TENSOR = torch.tensor(REWARD_VALUES, dtype=torch.float32)

DEFAULT_HIDDEN = 128


def weights_file(variant):
    return MAZE_ROOT / f"{variant}.pth"


class RewardDoneModel(nn.Module):
    def __init__(self, hidden_size=DEFAULT_HIDDEN):
        super().__init__()
        self.hidden_size = hidden_size
        self.trunk = nn.Sequential(
            nn.Linear(INPUT_SIZE, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )
        self.term_head = nn.Linear(hidden_size, len(TERM_NAMES))
        self.reward_head = nn.Linear(hidden_size, len(REWARD_VALUES))

    def forward(self, x):
        """Returns (termination logits (B, 3), reward logits (B, len(REWARD_VALUES)))."""
        h = self.trunk(x)
        return self.term_head(h), self.reward_head(h)

    @torch.no_grad()
    def predict(self, x):
        """Convenience for planners: (termination class, reward value) per row."""
        term_logits, reward_logits = self(x)
        return term_logits.argmax(dim=1), REWARD_TENSOR[reward_logits.argmax(dim=1)]


def reward_class_index(reward):
    value = round(float(reward), 2)
    for i, v in enumerate(REWARD_VALUES):
        if abs(v - value) < 1e-6:
            return i
    raise ValueError(f"reward {reward!r} is not in REWARD_VALUES {REWARD_VALUES}")


def build_labels(records):
    """Returns (term_labels (N,) long, reward_labels (N,) long, reward_mask (N,) bool).

    reward_mask is False for truncated (timeout) transitions; their reward
    label is set to 0 and must be ignored through the mask."""
    term = np.zeros(len(records), dtype=np.int64)
    reward = np.zeros(len(records), dtype=np.int64)
    mask = np.ones(len(records), dtype=bool)
    for i, r in enumerate(records):
        if r["outcome"] == "success":
            term[i] = TERM_EXIT
        elif r["outcome"] == "caught":
            term[i] = TERM_CAUGHT
        # "timeout" and "playing" -> continue
        if r["truncated"]:
            mask[i] = False
        else:
            reward[i] = reward_class_index(r["reward"])
    return torch.tensor(term), torch.tensor(reward), torch.tensor(mask)


def build_reward_dataset(records):
    """X is identical to the world model's X."""
    X, _ = build_dataset(records)
    term, reward, mask = build_labels(records)
    return X, term, reward, mask


WEIGHT_CAP = 20.0


def inverse_frequency_weights(labels, num_classes, mask=None, cap=WEIGHT_CAP):
    """w_c = min(cap, n_max / n_c): the most common class gets 1.0, a class that is
    k times rarer gets k, never more than `cap`. Classes with no examples get 1.0.
    `mask` restricts the counting to the rows that the head is trained on."""
    rows = labels if mask is None else labels[mask]
    counts = torch.bincount(rows, minlength=num_classes).float()
    n_max = counts.max()
    weights = torch.ones(num_classes)
    for c in range(num_classes):
        if counts[c] > 0:
            weights[c] = min(cap, (n_max / counts[c]).item())
    return weights, counts


def sample_losses(term_logits, reward_logits, term_y, reward_y, reward_mask,
                  term_weights=None, reward_weights=None):
    """Per-sample loss (B,): termination CE + reward CE (0 for timeout rows).
    Optional per-class weights scale each sample's CE by the weight of its true class."""
    term_ce = nn.functional.cross_entropy(term_logits, term_y, weight=term_weights,
                                          reduction="none")
    reward_ce = nn.functional.cross_entropy(reward_logits, reward_y, weight=reward_weights,
                                            reduction="none")
    return term_ce + reward_ce * reward_mask.float()


def train(model, X, term_y, reward_y, reward_mask, epochs=30, batch_size=256, lr=1e-3,
          term_weights=None, reward_weights=None):
    """Uniform sample weights unless class weights are given. Returns (model, epoch_losses)."""
    optimizer = optim.Adam(model.parameters(), lr=lr)
    n = X.shape[0]
    epoch_losses = []
    for epoch in range(epochs):
        model.train()
        permutation = torch.randperm(n)
        epoch_loss = 0.0
        for i in range(0, n, batch_size):
            idx = permutation[i:i + batch_size]
            optimizer.zero_grad()
            term_logits, reward_logits = model(X[idx])
            loss = sample_losses(term_logits, reward_logits, term_y[idx],
                                 reward_y[idx], reward_mask[idx],
                                 term_weights, reward_weights).mean()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(idx)
        epoch_losses.append(epoch_loss / n)
        print(f"Epoch {epoch + 1}/{epochs}  loss={epoch_loss / n:.5f}")
    return model, epoch_losses


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default="reward_done_v1")
    parser.add_argument("--data", default="transitions_uniform.pkl")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden-size", type=int, default=DEFAULT_HIDDEN)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--class-weights", action="store_true",
                        help="inverse-frequency class weights on both heads, capped at "
                             f"{WEIGHT_CAP:g} (default: off = uniform, as reward_done_v1)")
    args = parser.parse_args()

    out_path = weights_file(args.variant)
    json_path = results_path(args.variant)
    if out_path.exists() or json_path.exists():
        raise SystemExit(f"{out_path.name} or results/{json_path.name} already exists; "
                         "choose a new --variant (existing files are never overwritten)")

    records = load_transitions(args.data)
    X, term_y, reward_y, reward_mask = build_reward_dataset(records)
    print("X:", tuple(X.shape), "records:", len(records))
    term_counts = torch.bincount(term_y, minlength=3).tolist()
    print("termination label counts:", dict(zip(TERM_NAMES, term_counts)))
    print(f"reward rows used: {int(reward_mask.sum())} "
          f"(excluded timeout rows: {int((~reward_mask).sum())})")

    term_w = reward_w = None
    weight_info = "uniform"
    if args.class_weights:
        term_w, term_counts_t = inverse_frequency_weights(term_y, len(TERM_NAMES))
        reward_w, reward_counts_t = inverse_frequency_weights(
            reward_y, len(REWARD_VALUES), mask=reward_mask)
        weight_info = {
            "rule": f"w_c = min({WEIGHT_CAP:g}, n_max / n_c), counted on the training data; "
                    "reward counts exclude timeout rows",
            "termination": {n: {"count": int(c), "weight": float(w)}
                            for n, c, w in zip(TERM_NAMES, term_counts_t, term_w)},
            "reward": {f"{v:+.2f}": {"count": int(c), "weight": float(w)}
                       for v, c, w in zip(REWARD_VALUES, reward_counts_t, reward_w)},
        }
        print("Class weights (termination):", weight_info["termination"])
        print("Class weights (reward):", weight_info["reward"])

    # Seed twice (as the world-model trainer does): once for the initial weights,
    # once so batch shuffling does not depend on model construction.
    torch.manual_seed(args.seed)
    model = RewardDoneModel(hidden_size=args.hidden_size)
    torch.manual_seed(args.seed)
    model, losses = train(model, X, term_y, reward_y, reward_mask,
                          epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                          term_weights=term_w, reward_weights=reward_w)

    torch.save(model.state_dict(), out_path)
    print(f"Saved {out_path.name}")

    update_result(
        args.variant,
        hyperparameters={
            "architecture": f"{INPUT_SIZE} -> {args.hidden_size} -> {args.hidden_size} "
                            f"-> [termination head 3, reward head {len(REWARD_VALUES)}]",
            "epochs": args.epochs,
            "learning_rate": args.lr,
            "batch_size": args.batch_size,
            "hidden_size": args.hidden_size,
            "torch_seed": args.seed,
            "sample_weights": weight_info,
            "loss": "cross-entropy(termination) + cross-entropy(reward), mean over batch; "
                    "reward term is 0 for truncated (timeout) rows",
            "reward_values": list(REWARD_VALUES),
            "termination_classes": list(TERM_NAMES),
        },
        dataset={
            "file": args.data,
            "train_transitions": len(records),
            "train_seed_range": seed_range(records),
            "termination_label_counts": dict(zip(TERM_NAMES, term_counts)),
            "reward_rows_used": int(reward_mask.sum()),
            "timeout_rows_excluded_from_reward": int((~reward_mask).sum()),
        },
        training={
            "final_train_loss": losses[-1],
            "epoch_losses": losses,
            "weights_file": out_path.name,
        },
    )
    print(f"Saved results/{args.variant}.json")
