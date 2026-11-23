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


def _band(ax, x, runs, label, color=None, clip=None, show_seeds=False):
    """Mean line with a +/- 1 std band. runs: 2-D array (seeds x points).

    clip=(lo, hi) keeps the band inside a valid range (e.g. success rate 0..1).
    show_seeds draws every individual seed as a thin faint line.
    """
    runs = np.asarray(runs, dtype=float)
    mean, std = runs.mean(axis=0), runs.std(axis=0)
    line, = ax.plot(x, mean, label=label, color=color, linewidth=2)
    low, high = mean - std, mean + std
    if clip is not None:
        low, high = np.clip(low, *clip), np.clip(high, *clip)
    ax.fill_between(x, low, high, alpha=0.2, color=line.get_color())
    if show_seeds:
        for run in runs:
            ax.plot(x, run, color=line.get_color(), alpha=0.35, linewidth=0.8)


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
    _band(axes[0], x, [h["eval_success"] for h in histories], "Q-learning (mean of seeds)",
          clip=(0.0, 1.0), show_seeds=True)
    if reference is not None:
        axes[0].axhline(reference, linestyle="--", color="gray", label=reference_label)
    axes[0].set_title("Success rate (greedy, validation seeds)")
    axes[0].set_xlabel("training episodes")
    axes[0].set_ylabel("success rate")
    axes[0].set_ylim(-0.02, 1.02)
    axes[0].legend(loc="lower right")

    _band(axes[1], x, [h["eval_reward"] for h in histories], "Q-learning (mean of seeds)",
          show_seeds=True)
    axes[1].set_title("Mean reward (greedy, validation seeds)")
    axes[1].set_xlabel("training episodes")
    axes[1].set_ylabel("reward")

    smoothed = [_moving_average(h["episode_reward"], smooth) for h in histories]
    xs = np.arange(len(smoothed[0])) + smooth
    _band(axes[2], xs, smoothed, "training episodes (with exploration)")
    axes[2].set_title(f"Training reward incl. exploration (moving avg, {smooth} eps)")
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
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Task completion rate")
    axes[1].set_title("Average cumulative reward (whiskers: +/-1 std over episodes)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(names), frameon=False)
    fig.suptitle(title)
    fig.tight_layout(rect=[0, 0.07, 1, 0.95])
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


def plot_outcomes(named_results, path, title="Episode outcomes"):
    """Stacked bars: how episodes END (success / caught / timeout), per level.

    Shows WHY an agent fails (killed vs stalling), which the success rate hides.
    named_results: {agent_name: evaluate(...) result}
    """
    _prepare(path)
    names = list(named_results)
    levels = list(next(iter(named_results.values()))["by_level"])
    colors = {"success": "#2ca02c", "caught": "#d62728", "timeout": "#ff7f0e"}

    fig, axes = plt.subplots(1, len(levels), figsize=(4.2 * len(levels), 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, level in zip(axes, levels):
        bottom = np.zeros(len(names))
        for outcome in ("success", "caught", "timeout"):
            values = np.array([named_results[n]["by_level"][level][f"{outcome}_rate"]
                               for n in names])
            ax.bar(names, values, bottom=bottom, color=colors[outcome], label=outcome)
            bottom += values
        ax.set_title(f"Level {level + 1}")
        ax.set_ylim(0, 1)
        ax.tick_params(axis="x", rotation=20)
    axes[0].set_ylabel("share of episodes")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.suptitle(title)
    fig.tight_layout(rect=[0, 0.08, 1, 0.93])
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_sample_efficiency(histories_by_level, path, title="Sample efficiency", threshold=0.9):
    """Greedy success vs REAL environment steps, one curve per level (log x-axis).

    histories_by_level: {level_index: [history, ...]} (several training seeds).
    This is the figure to compare against the world-model agent later: the
    question is how many real interactions are needed to reach a given success.
    """
    _prepare(path)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for level, histories in histories_by_level.items():
        lo = min(h["eval_env_steps"][0] for h in histories)
        hi = max(h["eval_env_steps"][-1] for h in histories)
        grid = np.geomspace(lo, hi, 200)
        curves = np.array([
            np.interp(grid, h["eval_env_steps"], h["eval_success"], left=0.0)
            for h in histories
        ])
        mean, std = curves.mean(axis=0), curves.std(axis=0)
        line, = ax.plot(grid, mean, label=f"Level {level + 1}", linewidth=2)
        ax.fill_between(grid, np.clip(mean - std, 0, 1), np.clip(mean + std, 0, 1),
                        alpha=0.15, color=line.get_color())
    ax.axhline(threshold, linestyle=":", color="gray")
    ax.set_xscale("log")
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("real environment steps (log scale)")
    ax.set_ylabel("greedy success rate (validation seeds)")
    ax.set_title(title)
    ax.legend(loc="upper left")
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