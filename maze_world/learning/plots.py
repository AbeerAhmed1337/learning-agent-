"""plots.py - matplotlib helpers shared by ALL experiments.

    plot_learning_curves   Q-learning / any trained agent (mean +/- std over training seeds)
    plot_comparison        bar charts comparing agents per level (A*, Q, planners, models)
    plot_series            generic line plot (world-model loss, error vs horizon, ...)
    save_json              keep the raw numbers next to every figure as evidence

Figures are written to files (no window), so they work on any machine and can
be pasted straight into the report.
"""

import json
import os

import matplotlib

matplotlib.use("Agg")                      # headless backend: save files, no GUI
import matplotlib.pyplot as plt            # noqa: E402
import numpy as np                         # noqa: E402


def _prepare(path):
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)


def _band(ax, x, runs, label, color=None):
    """Mean line with a +/- 1 std band. runs: 2-D array (seeds x points)."""
    runs = np.asarray(runs, dtype=float)
    mean, std = runs.mean(axis=0), runs.std(axis=0)
    line, = ax.plot(x, mean, label=label, color=color)
    ax.fill_between(x, mean - std, mean + std, alpha=0.2, color=line.get_color())


def _moving_average(values, window):
    values = np.asarray(values, dtype=float)
    if len(values) < window:
        return values
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid")


def plot_learning_curves(histories, path, title, reference=None,
                         reference_label="A*", smooth=50):
    """Learning curves for an agent trained with several seeds.

    histories: list of dicts from q_learning.train() (one per training seed).
    reference: optional success rate (0..1) drawn as a dashed line (e.g. A*).
    """
    _prepare(path)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))

    x = histories[0]["eval_episode"]
    _band(axes[0], x, [h["eval_success"] for h in histories], "Q-learning (greedy)")
    if reference is not None:
        axes[0].axhline(reference, linestyle="--", color="gray", label=reference_label)
    axes[0].set_title("Success rate (greedy, validation seeds)")
    axes[0].set_xlabel("training episodes")
    axes[0].set_ylabel("success rate")
    axes[0].set_ylim(-0.02, 1.02)
    axes[0].legend(loc="lower right")

    _band(axes[1], x, [h["eval_reward"] for h in histories], "Q-learning (greedy)")
    axes[1].set_title("Mean reward (greedy, validation seeds)")
    axes[1].set_xlabel("training episodes")
    axes[1].set_ylabel("reward")

    smoothed = [_moving_average(h["episode_reward"], smooth) for h in histories]
    xs = np.arange(len(smoothed[0])) + smooth
    _band(axes[2], xs, smoothed, "training episodes (with exploration)")
    axes[2].set_title(f"Training reward (moving avg, window {smooth})")
    axes[2].set_xlabel("training episodes")
    axes[2].set_ylabel("reward")

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_comparison(named_results, path, title="Agent comparison"):
    """Grouped bars per level for several agents.

    named_results: {agent_name: evaluate(...) result}  (from evaluate.py)
    Left panel: success rate. Right panel: mean reward with std error bars.
    """
    _prepare(path)
    names = list(named_results)
    levels = list(next(iter(named_results.values()))["by_level"])
    width = 0.8 / len(names)
    positions = np.arange(len(levels))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for i, name in enumerate(names):
        by_level = named_results[name]["by_level"]
        succ = [by_level[l]["success_rate"] for l in levels]
        mean = [by_level[l]["mean_reward"] for l in levels]
        std = [by_level[l]["std_reward"] for l in levels]
        offset = positions + (i - (len(names) - 1) / 2) * width
        axes[0].bar(offset, succ, width, label=name)
        axes[1].bar(offset, mean, width, yerr=std, capsize=3, label=name)

    for ax, label in zip(axes, ["success rate", "mean reward"]):
        ax.set_xticks(positions)
        ax.set_xticklabels([f"Level {l + 1}" for l in levels])
        ax.set_ylabel(label)
        ax.legend()
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Task completion rate")
    axes[1].set_title("Average cumulative reward")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_series(series, path, title, xlabel, ylabel, yscale=None):
    """Generic line plot.

    series: {name: (x, y)} or {name: (x, y, err)} where err draws a band.
    Use for world-model training loss, prediction error vs horizon, etc.
    """
    _prepare(path)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, values in series.items():
        x, y = np.asarray(values[0]), np.asarray(values[1], dtype=float)
        line, = ax.plot(x, y, marker="o", markersize=3, label=name)
        if len(values) > 2:
            err = np.asarray(values[2], dtype=float)
            ax.fill_between(x, y - err, y + err, alpha=0.2, color=line.get_color())
    if yscale:
        ax.set_yscale(yscale)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_json(data, path):
    """Store raw numbers (evidence that the figures are real and reproducible)."""
    _prepare(path)

    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(f"not serializable: {type(o)}")

    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=default)