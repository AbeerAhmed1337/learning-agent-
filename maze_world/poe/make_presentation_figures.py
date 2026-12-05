"""Generate presentation-ready diagrams from the saved PoE experiment results."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

RESULTS = Path(__file__).parent / "results"
COLORS = {
    "navy": "#16324F",
    "blue": "#2878B5",
    "teal": "#2A9D8F",
    "orange": "#E58B2A",
    "red": "#D9534F",
    "purple": "#7561A8",
    "grey": "#5D6770",
    "light": "#F2F5F8",
    "dark": "#17212B",
}


def _read(name):
    with (RESULTS / name).open("r", encoding="utf-8") as f:
        return json.load(f)


def _save(fig, stem):
    RESULTS.mkdir(parents=True, exist_ok=True)
    fig.savefig(RESULTS / f"{stem}.png", dpi=200, bbox_inches="tight")
    fig.savefig(RESULTS / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def _box(ax, xy, width, height, title, body, color):
    x, y = xy
    patch = FancyBboxPatch(
        (x, y), width, height,
        boxstyle="round,pad=0.03,rounding_size=0.12",
        facecolor="white", edgecolor=color, linewidth=2,
    )
    ax.add_patch(patch)
    ax.text(x + width / 2, y + height * 0.68, title, ha="center", va="center",
            fontsize=10, fontweight="bold", color=color, wrap=True)
    ax.text(x + width / 2, y + height * 0.34, body, ha="center", va="center",
            fontsize=8.5, color=COLORS["dark"], wrap=True)


def _arrow(ax, start, end, color=None, rad=0.0):
    arrow = FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=14,
        linewidth=1.7, color=color or COLORS["grey"],
        connectionstyle=f"arc3,rad={rad}",
    )
    ax.add_patch(arrow)


def make_architecture():
    fig, ax = plt.subplots(figsize=(16, 8))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 8)
    ax.axis("off")
    ax.set_title("PoE World Model: from expert rules to a planner action",
                 fontsize=17, fontweight="bold", color=COLORS["navy"], pad=16)

    ax.add_patch(FancyBboxPatch(
        (0.25, 5.25), 15.5, 1.95, boxstyle="round,pad=0.04,rounding_size=0.12",
        facecolor=COLORS["light"], edgecolor="#D2DAE2", linewidth=1,
    ))
    ax.text(0.55, 6.92, "OFFLINE: FIT MODELS (the LLM is not called during gameplay)",
            fontsize=10, fontweight="bold", color=COLORS["grey"], va="center")

    top = [
        (0.55, 5.55, 2.45, "Training transitions", "479,036 base records", COLORS["navy"]),
        (3.45, 5.55, 2.25, "LLM (offline)", "writes candidate rules", COLORS["purple"]),
        (6.15, 5.55, 2.35, "Expert functions", "player / patrol / chaser", COLORS["teal"]),
        (9.0, 5.55, 2.55, "Fit PoE weights", "local support, nu = 0.01", COLORS["blue"]),
        (12.1, 5.55, 2.95, "Reward head", "reward_done_v2_game2", COLORS["orange"]),
    ]
    for x, y, width, title, body, color in top:
        _box(ax, (x, y), width, 1.05, title, body, color)
    _arrow(ax, (5.72, 6.07), (6.08, 6.07))
    _arrow(ax, (8.55, 6.07), (8.93, 6.07))
    _arrow(ax, (3.02, 5.80), (8.98, 5.80), rad=0.20)
    _arrow(ax, (2.95, 5.55), (12.10, 5.55), rad=-0.16, color=COLORS["orange"])

    ax.text(0.55, 4.65, "RUNTIME: SCORE CANDIDATE ACTIONS", fontsize=10,
            fontweight="bold", color=COLORS["grey"], va="center")
    runtime = [
        (0.35, 2.7, 1.9, "Current state", "player, guards, coins", COLORS["navy"]),
        (2.55, 2.7, 1.75, "Try actions", "5 choices", COLORS["grey"]),
        (4.6, 2.7, 2.1, "PoE predictions", "per-object distributions", COLORS["blue"]),
        (7.0, 2.7, 2.15, "Resolve futures", "player MAP; guards sampled", COLORS["teal"]),
        (9.45, 2.7, 2.1, "Outcome + reward", "position rule + reward head", COLORS["orange"]),
        (11.85, 2.7, 1.85, "Score actions", "mean over K = 8", COLORS["purple"]),
        (14.0, 2.7, 1.65, "Choose", "best action", COLORS["navy"]),
    ]
    for x, y, width, title, body, color in runtime:
        _box(ax, (x, y), width, 1.25, title, body, color)
    for left, right in ((2.25, 2.55), (4.3, 4.6), (6.7, 7.0),
                        (9.15, 9.45), (11.55, 11.85), (13.7, 14.0)):
        _arrow(ax, (left, 3.32), (right, 3.32))

    _arrow(ax, (10.25, 5.5), (5.65, 4.02), color=COLORS["blue"], rad=-0.06)
    _arrow(ax, (13.55, 5.5), (10.5, 4.02), color=COLORS["orange"], rad=0.05)
    ax.text(0.55, 1.6,
            "PoE guard positions come only from the learned distributions (no env.clone() rule hybrid).",
            fontsize=10, color=COLORS["dark"], va="center")
    ax.text(0.55, 1.1,
            "Evaluation: held-out one-step / multi-step prediction, then planner success on unseen episode seeds.",
            fontsize=10, color=COLORS["dark"], va="center")
    fig.tight_layout()
    _save(fig, "step4_architecture")


def make_evaluation_map():
    fig, ax = plt.subplots(figsize=(15, 6.6))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 6.6)
    ax.axis("off")
    ax.set_title("Evaluation plan: prediction quality is not the same as task success",
                 fontsize=16, fontweight="bold", color=COLORS["navy"], pad=14)

    cards = [
        (0.35, "1  One-step prediction", "Held-out transitions\n52,517 records\n\nExact-set accuracy\nPoE NLL + patrol calibration",
         COLORS["blue"]),
        (4.05, "2  Sample efficiency", "100 / 1k / 10k / full\nnested training subsets\n\nExact-set accuracy\n(one subset sequence)",
         COLORS["teal"]),
        (7.75, "3  Multi-step rollout", "k = 1 to 10\nfeed predictions forward\n\nExact-set accuracy by horizon\n(recorded actions)",
         COLORS["purple"]),
        (11.45, "4  Planner performance", "Tune: 12,000-12,029\nTest: 10,000-10,099 + 13,000-13,099\n\nSuccess / caught / timeout\npaired agent comparisons",
         COLORS["orange"]),
    ]
    for x, title, body, color in cards:
        _box(ax, (x, 2.3), 3.2, 2.75, title, body, color)
    for x in (3.58, 7.28, 10.98):
        _arrow(ax, (x, 3.68), (x + 0.4, 3.68))

    ax.add_patch(Rectangle((0.55, 0.75), 13.9, 0.86,
                           facecolor="#FFF4E5", edgecolor=COLORS["orange"], linewidth=1.3))
    ax.text(7.5, 1.18,
            "Interpretation: one-step prediction can look strong while planner success still differs; "
            "report both.",
            ha="center", va="center", fontsize=10, color=COLORS["dark"])
    ax.text(0.55, 0.35,
            "Caveats: MLP set decoding uses the true object count; PoE uses per-object MAP. "
            "Planner results are one fitted model and one sampling seed.",
            fontsize=8.5, color=COLORS["grey"])
    fig.tight_layout()
    _save(fig, "poe_evaluation_map")


def make_multistep_plot():
    report = _read("step3_multistep_metrics.json")
    horizons = range(1, report["max_k"] + 1)
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8), sharex=True, sharey=True)
    for ax, kind in zip(axes, ("player", "patrol", "chaser")):
        poe = [report["results"][kind]["overall"][str(k)]["accuracy"] for k in horizons]
        mlp = [report["mlp_reference"][kind][str(k)]["accuracy"] for k in horizons]
        ax.plot(list(horizons), poe, marker="o", linewidth=2.2,
                color=COLORS["blue"], label="PoE (per-object MAP)")
        ax.plot(list(horizons), mlp, marker="s", linewidth=2.0,
                color=COLORS["orange"], label="MLP (true-k top-k)")
        ax.set_title(kind.capitalize(), fontweight="bold", color=COLORS["navy"])
        ax.set_xlabel("Steps ahead (k)")
        ax.set_xticks(list(horizons))
        ax.set_ylim(0, 1.03)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Exact-set accuracy")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("Autoregressive multi-step accuracy on held-out episodes",
                 fontsize=15, fontweight="bold", color=COLORS["navy"])
    fig.text(0.5, 0.01,
             "One fitted PoE model; recorded actions; MLP receives the true occupied-cell count for top-k decoding.",
             ha="center", fontsize=8.5, color=COLORS["grey"])
    fig.tight_layout(rect=(0, 0.05, 1, 0.92))
    _save(fig, "step3_multistep_accuracy")


def make_success_plot():
    reports = [
        ("10k", _read("step4_eval_10000.json")),
        ("13k", _read("step4_eval_13000.json")),
    ]
    agents = ("poe", "mlp_planner_aug", "true_dynamics", "astar", "q_learning")
    labels = ("PoE", "MLP planner-aug", "True dynamics", "A*", "Q-learning")
    colors = (COLORS["blue"], COLORS["orange"], COLORS["teal"],
              COLORS["grey"], COLORS["purple"])
    x = np.arange(len(agents))
    width = 0.34
    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    for offset, (seed_label, report) in enumerate(reports):
        values = [report["results"][agent]["overall"]["success_rate"] * 100
                  for agent in agents]
        bars = ax.bar(
            x + (offset - 0.5) * width, values, width,
            label=f"Test seeds {seed_label}", color=colors, alpha=0.72 if offset else 1.0,
            edgecolor="white", linewidth=0.6,
        )
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 1.0,
                    f"{value:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, labels, rotation=10, ha="right")
    ax.set_ylabel("Episode success (%)")
    ax.set_ylim(0, 108)
    ax.set_title("Planner success on held-out episode seeds (100 episodes per level)",
                 fontsize=14, fontweight="bold", color=COLORS["navy"])
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    _save(fig, "step4_success_comparison")


def make_tuning_heatmap():
    report = _read("step4_tuning.json")
    betas = report["grid"]["beta"]
    alpha_cs = report["grid"]["alpha_c"]
    successes = np.zeros((len(alpha_cs), len(betas)))
    returns = np.zeros_like(successes)
    for row in report["rows"]:
        i = alpha_cs.index(row["alpha_c"])
        j = betas.index(row["beta"])
        successes[i, j] = row["overall"]["success_rate"] * 100
        returns[i, j] = row["overall"]["mean_reward"]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8))
    for ax, data, title, cmap, fmt in (
        (axes[0], successes, "Validation success (%)", "Blues", ".1f"),
        (axes[1], returns, "Mean return", "YlGn", ".2f"),
    ):
        image = ax.imshow(data, cmap=cmap, aspect="auto")
        ax.set_xticks(range(len(betas)), [f"{value:g}" for value in betas])
        ax.set_yticks(range(len(alpha_cs)), [f"{value:g}" for value in alpha_cs])
        ax.set_xlabel("beta")
        ax.set_ylabel("alpha_c")
        ax.set_title(title, fontweight="bold", color=COLORS["navy"])
        fig.colorbar(image, ax=ax, shrink=0.8)
        for i in range(len(alpha_cs)):
            for j in range(len(betas)):
                ax.text(j, i, format(data[i, j], fmt), ha="center", va="center",
                        color=COLORS["dark"], fontsize=9, fontweight="bold")
    chosen = report["chosen"]
    selected_x = betas.index(chosen["beta"])
    selected_y = alpha_cs.index(chosen["alpha_c"])
    for ax in axes:
        ax.add_patch(Rectangle((selected_x - 0.48, selected_y - 0.48), 0.96, 0.96,
                               fill=False, edgecolor=COLORS["red"], linewidth=2.4))
    fig.suptitle(
        f"PoE planner tuning on validation seeds 12,000-12,029 "
        f"(alpha={chosen['alpha']:g}, beta={chosen['beta']:g}, "
        f"alpha_c={chosen['alpha_c']:g})",
        fontsize=13, fontweight="bold", color=COLORS["navy"])
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    _save(fig, "step4_tuning_heatmap")


def main():
    make_architecture()
    make_evaluation_map()
    make_multistep_plot()
    make_success_plot()
    make_tuning_heatmap()
    print("Saved five presentation figures (PNG + SVG) under poe/results/.")


if __name__ == "__main__":
    main()
