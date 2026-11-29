"""Report figures, drawn ONLY from the saved JSON files (nothing is recomputed or retrained).

Run from the maze_world directory:
    ..\\.venv\\Scripts\\python.exe -m learning.make_figures
PNGs go to results/figures/ (200 dpi, 16:9-like size, fonts of at least 14 pt). The script
refuses to overwrite an existing PNG unless --force is given. results/figures/FIGURES.md
lists each figure with its source JSON.

Colours (one per agent, the same in every figure):
    random grey, A* orange, Q-learning green, true-dynamics planner dark blue,
    uniform world-model planner / model sky blue, critical-weighted world model vermilion,
    TEMPO value-difference model muted purple, beta-zero TEMPO planner grey, and held-out
    (generalization) world model reddish purple.
No-change-baseline lines or legends are deliberately not drawn.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

COLORS = {
    "random": "#999999",
    "TEMPO beta = 0": "#999999",
    "A*": "#E69F00",
    "Q-learning": "#009E73",
    "True dynamics": "#0072B2",
    "Uniform world model": "#56B4E9",
    "Weighted world model": "#D55E00",
    "TEMPO value-difference model": "#7A68A6",
    "Held-out world model": "#CC79A7",
}
OUTCOME_COLORS = {"won": "#4DAF4A", "lost to a patrol": "#FF7F00", "lost to a chaser": "#E41A1C",
                  "lost to both": "#984EA3"}
DETECTOR_COLORS = {"v1 head": "#6A3D9A", "v2 head": "#8C564B", "Collision rule": "#BCBD22",
                   "v2 OR rule": "#E377C2"}
LEVEL_NAMES = ["Level 1\nThe Courtyard", "Level 2\nThe Warrens", "Level 3\nThe Gauntlet"]
SINGLE = (12.8, 7.2)
WIDE = (16, 9)

plt.rcParams.update({
    "font.size": 14, "axes.titlesize": 18, "axes.labelsize": 16, "xtick.labelsize": 14,
    "ytick.labelsize": 14, "legend.fontsize": 14, "figure.titlesize": 20,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.alpha": 0.3, "axes.axisbelow": True,
})

SOURCES = {}          # figure file -> list of source JSON names (written to FIGURES.md)


def load(name, folder=RESULTS):
    return json.loads((folder / name).read_text())


def label_bars(ax, bars, fmt="{:.0f}", size=14, inside=False):
    for b in bars:
        h = b.get_height()
        if h is None or np.isnan(h):
            continue
        ax.annotate(fmt.format(h), (b.get_x() + b.get_width() / 2, h),
                    xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                    fontsize=size)


def grouped_bars(ax, groups, series, colors, fmt="{:.0f}", width=0.8, label_size=14):
    """groups: x labels; series: {name: [values per group]}. Returns the bar containers."""
    n = len(series)
    w = width / n
    x = np.arange(len(groups))
    containers = {}
    for i, (name, values) in enumerate(series.items()):
        bars = ax.bar(x + (i - (n - 1) / 2) * w, values, w * 0.92, color=colors[name], label=name)
        label_bars(ax, bars, fmt, label_size)
        containers[name] = bars
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    return containers


def save(fig, name, sources, force):
    path = FIGURES / name
    if path.exists() and not force:
        raise SystemExit(f"{path} already exists; use --force to overwrite")
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    SOURCES[name] = sources
    print(f"saved {path}")


# ------------------------------------------------------------------------------------------
def fig_agents_success(force):
    p = load("planner_depth1.json")
    q = load("planner_depth1_qlearning_all_levels.json")
    r = p["results"]

    def success(res):
        return [res["by_level"][str(l)]["success_rate"] * 100 for l in range(3)]

    series = {
        "random": success(r["random"]),
        "A*": success(r["astar"]),
        "Q-learning": [q["q_learning"]["by_level"][str(l)]["success_rate"] * 100 for l in range(3)],
        "True dynamics": success(r["true_dynamics"]),
        "Uniform world model": success(r["uniform_wm+rule"]),
        "Weighted world model": success(r["weighted_wm+rule"]),
    }
    fig, ax = plt.subplots(figsize=SINGLE)
    grouped_bars(ax, LEVEL_NAMES, series, COLORS, width=0.84)
    ax.set_ylim(0, 112)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("Success rate (% of 100 games)")
    ax.set_title("Success rate per level, depth-1 planners and reference agents")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=False)
    save(fig, "agents_success_by_level.png",
         ["planner_depth1.json", "planner_depth1_qlearning_all_levels.json"], force)


def fig_deaths(force):
    p = load("planner_depth1.json")
    episodes = p["results"]["uniform_wm+rule"]["episodes"]
    categories = {k: [] for k in OUTCOME_COLORS}
    for level in range(3):
        eps = [e for e in episodes if e["level"] == level]
        categories["won"].append(sum(e["outcome"] == "success" for e in eps))
        caught = [e for e in eps if e["outcome"] == "caught"]
        categories["lost to a patrol"].append(sum(e["killed_by"] == "patrol" for e in caught))
        categories["lost to a chaser"].append(sum(e["killed_by"] == "chaser" for e in caught))
        categories["lost to both"].append(sum(e["killed_by"] not in ("patrol", "chaser") for e in caught))
        assert sum(len(v) and v[-1] for v in categories.values()) + sum(
            e["outcome"] == "timeout" for e in eps) == len(eps)
    if not any(categories["lost to both"]):
        del categories["lost to both"]

    fig, ax = plt.subplots(figsize=SINGLE)
    bottom = np.zeros(3)
    x = np.arange(3)
    for name, values in categories.items():
        values = np.array(values, dtype=float)
        bars = ax.bar(x, values, 0.55, bottom=bottom, color=OUTCOME_COLORS[name], label=name)
        for b, v, btm in zip(bars, values, bottom):
            if v >= 4:
                ax.text(b.get_x() + b.get_width() / 2, btm + v / 2, f"{v:.0f}", ha="center",
                        va="center", fontsize=15, color="white", fontweight="bold")
        bottom += values
    ax.set_xticks(x)
    ax.set_xticklabels(LEVEL_NAMES)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Games (out of 100 per level)")
    ax.set_title("Uniform world-model planner (rule): how the 100 games per level ended")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=False)
    save(fig, "world_model_planner_deaths.png",
         ["planner_depth1.json"], force)


def fig_one_step(force):
    d = load("uniform_ce_all_e30_guard_channels.json")["results"]
    channels = [("player", "Player"), ("patrol", "Patrol"), ("patrol_target", "Patrol target"),
                ("chaser", "Chaser")]
    acc = {"all": [], "critical": []}
    for key, _ in channels:
        for split in acc:
            acc[split].append(d[key]["overall"][split]["model_accuracy"] * 100)
    fig, ax = plt.subplots(figsize=SINGLE)
    x = np.arange(len(channels))
    w = 0.36
    base = COLORS["Uniform world model"]
    b1 = ax.bar(x - w / 2, acc["all"], w * 0.94, color=base, label="all transitions")
    b2 = ax.bar(x + w / 2, acc["critical"], w * 0.94, color=base, hatch="//", edgecolor="white",
                label="critical transitions")
    label_bars(ax, b1, "{:.1f}")
    label_bars(ax, b2, "{:.1f}")
    ax.set_xticks(x)
    ax.set_xticklabels([c[1] for c in channels])
    ax.set_ylim(70, 103)
    ax.set_ylabel("Exact-match accuracy (%); axis starts at 70")
    ax.set_title("Uniform world model, one-step prediction on held-out episodes")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False)
    save(fig, "one_step_accuracy.png", ["uniform_ce_all_e30_guard_channels.json"], force)


def fig_multistep(force):
    m = load("multistep_error.json")["results"]
    models = {"Uniform world model": "uniform_ce_all_e30", "Weighted world model": "critical3_ce_all_e30"}
    fig, axes = plt.subplots(1, 3, figsize=WIDE)
    ks = list(range(1, 11))
    for ax, (ch, title) in zip(axes, (("player", "Player"), ("patrol", "Patrol"), ("chaser", "Chaser"))):
        for label, key in models.items():
            vals = [m[key][ch]["overall"][str(k)]["model_accuracy"] * 100 for k in ks]
            ax.plot(ks, vals, marker="o", linewidth=2.5, markersize=7, color=COLORS[label], label=label)
        ax.set_title(title)
        ax.set_xlabel("Steps ahead k")
        ax.set_xticks([1, 2, 4, 6, 8, 10])
        if ch == "player":
            ax.set_ylabel("Exact-match accuracy (%)")
    axes[0].legend(loc="lower left")
    fig.suptitle("Multi-step prediction on held-out episodes (each panel has its own y-axis range)")
    fig.tight_layout()
    save(fig, "multistep_accuracy.png", ["multistep_error.json"], force)


def fig_detectors(force):
    c = load("reward_done_v2_comparison.json")["results"]["overall"]
    names = {"v1 head": "v1", "v2 head": "v2", "Collision rule": "rule", "v2 OR rule": "v2_or_rule"}
    recall = [c[k]["recall"] * 100 for k in names.values()]
    alarms = [c[k]["false_alarms_on_continue"] for k in names.values()]
    fig, axes = plt.subplots(1, 2, figsize=WIDE)
    for ax, values, ylabel, title, fmt, ylim in (
            (axes[0], recall, "Caught transitions found (%)", "Recall of 'caught'", "{:.1f}", (0, 108)),
            (axes[1], alarms, "False 'caught' alarms (count)", "False alarms on continuing steps",
             "{:.0f}", (0, max(alarms) * 1.15))):
        bars = ax.bar(range(4), values, 0.62, color=[DETECTOR_COLORS[n] for n in names])
        label_bars(ax, bars, fmt)
        ax.set_xticks(range(4))
        ax.set_xticklabels([n.replace(" ", "\n", 1) for n in names])
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
    fig.suptitle("Detecting 'caught': 272 caught transitions among 30,230 held-out transitions")
    fig.tight_layout()
    save(fig, "caught_detectors.png", ["reward_done_v2_comparison.json"], force)


def fig_weighting(force):
    g = {"Uniform world model": load("uniform_ce_all_e30_guard_channels.json")["results"],
         "Weighted world model": load("critical3_ce_all_e30_guard_channels.json")["results"]}
    p = load("planner_depth1.json")["results"]
    planner = {"Uniform world model": p["uniform_wm+rule"], "Weighted world model": p["weighted_wm+rule"]}
    channels = [("player", "Player"), ("patrol", "Patrol"), ("patrol_target", "Patrol\ntarget"),
                ("chaser", "Chaser")]
    fig, axes = plt.subplots(1, 2, figsize=WIDE, gridspec_kw={"width_ratios": [1.25, 1]})
    series = {name: [g[name][k]["overall"]["critical"]["model_accuracy"] * 100 for k, _ in channels]
              for name in g}
    grouped_bars(axes[0], [c[1] for c in channels], series, COLORS, fmt="{:.1f}", width=0.8,
                 label_size=14)
    axes[0].set_ylim(75, 104)
    axes[0].set_ylabel("Exact-match accuracy (%); axis starts at 75")
    axes[0].set_title("One-step accuracy, critical transitions")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False)

    series = {name: [planner[name]["by_level"][str(l)]["success_rate"] * 100 for l in range(3)]
              for name in planner}
    grouped_bars(axes[1], ["Level 1", "Level 2", "Level 3"], series, COLORS, fmt="{:.0f}", width=0.8)
    axes[1].set_ylim(0, 112)
    axes[1].set_ylabel("Success rate (% of 100 games)")
    axes[1].set_title("Planner success per level (rule)")
    fig.suptitle("Uniform vs critical-weighted world model")
    fig.tight_layout()
    save(fig, "weighting_comparison.png",
         ["uniform_ce_all_e30_guard_channels.json", "critical3_ce_all_e30_guard_channels.json",
          "planner_depth1.json"], force)


def fig_tempo_value_comparison(force):
    uniform = load("uniform_ce_all_e30_guard_channels.json")["results"]
    tempo = load("tempo_vdiff_ce_all_e30_guard_channels.json")["results"]
    planner = load("planner_depth1_tempo_vdiff.json")["results"]
    reference_planner = load("planner_depth1.json")["results"]["uniform_wm+rule"]
    channels = [("player", "Player"), ("patrol", "Patrol"),
                ("patrol_target", "Patrol\ntarget"), ("chaser", "Chaser")]

    fig, axes = plt.subplots(1, 2, figsize=WIDE, gridspec_kw={"width_ratios": [1.25, 1]})
    series = {
        "Uniform world model": [
            uniform[name]["overall"]["critical"]["model_accuracy"] * 100
            for name, _ in channels
        ],
        "TEMPO value-difference model": [
            tempo[name]["overall"]["critical"]["model_accuracy"] * 100
            for name, _ in channels
        ],
    }
    grouped_bars(axes[0], [label for _, label in channels], series, COLORS,
                 fmt="{:.1f}", width=0.8, label_size=14)
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("Exact-match accuracy (%)")
    axes[0].set_title("One-step accuracy on critical transitions")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.16),
                   ncol=1, frameon=False)

    planner_series = {
        "Uniform world model": [
            reference_planner["by_level"][str(level)]["success_rate"] * 100
            for level in range(3)
        ],
        "TEMPO value-difference model": [
            planner["tempo_wm+rule"]["by_level"][str(level)]["success_rate"] * 100
            for level in range(3)
        ],
    }
    grouped_bars(axes[1], ["Level 1", "Level 2", "Level 3"],
                 planner_series, COLORS, fmt="{:.0f}", width=0.8)
    axes[1].set_ylim(0, 112)
    axes[1].set_ylabel("Success rate (% of 100 games)")
    axes[1].set_title("Planner success (rule detector)")
    fig.suptitle("Uniform vs TEMPO-inspired value-difference weighting")
    fig.tight_layout()
    save(fig, "tempo_value_comparison.png",
         ["uniform_ce_all_e30_guard_channels.json",
          "tempo_vdiff_ce_all_e30_guard_channels.json",
          "planner_depth1.json", "planner_depth1_tempo_vdiff.json"], force)


def fig_tempo_beta_comparison(force):
    report = load("planner_depth1_tempo_beta.json")
    results = report["results"]
    beta_zero = results["tempo_wm+rule_beta0"]
    tempo = results["tempo_wm+rule"]
    colors = {"beta = 0": COLORS["TEMPO beta = 0"],
              "beta = 0.25": COLORS["TEMPO value-difference model"]}

    fig, axes = plt.subplots(1, 2, figsize=WIDE, gridspec_kw={"width_ratios": [1.1, 1]})
    series = {
        "beta = 0": [beta_zero["by_level"][str(level)]["success_rate"] * 100
                     for level in range(3)],
        "beta = 0.25": [tempo["by_level"][str(level)]["success_rate"] * 100
                        for level in range(3)],
    }
    grouped_bars(axes[0], ["Level 1", "Level 2", "Level 3"], series, colors,
                 fmt="{:.0f}", width=0.8)
    axes[0].set_ylim(0, 112)
    axes[0].set_ylabel("Success rate (% of 100 games)")
    axes[0].set_title("TEMPO planner, beta comparison")
    axes[0].legend(frameon=False)

    comparison = {
        "True dynamics": results["true_dynamics"],
        "Uniform world model": results["uniform_wm+rule"],
        "Weighted world model": results["weighted_wm+rule"],
        "TEMPO value-difference model": tempo,
    }
    values = {name: [result["overall"]["success_rate"] * 100]
              for name, result in comparison.items()}
    grouped_bars(axes[1], ["Held-out seeds\n10,000-10,099"], values, COLORS,
                 fmt="{:.1f}", width=0.85)
    axes[1].set_ylim(0, 112)
    axes[1].set_ylabel("Success rate (% of 300 games)")
    axes[1].set_title("All planners at beta = 0.25")
    axes[1].legend(frameon=False, loc="upper right")
    axes[1].text(
        0.5, -0.18,
        "Beta = 0.25 also caused 37 true-dynamics timeouts.",
        transform=axes[1].transAxes, ha="center", va="top", fontsize=12,
    )
    fig.suptitle("Validation-selected guard penalty: held-out planner results")
    fig.tight_layout()
    save(fig, "tempo_beta_comparison.png",
         ["planner_beta_tempo_vdiff_search.json", "planner_depth1_tempo_beta.json"], force)


def append_tempo_figure_index(figure="tempo_value_comparison.png"):
    path = FIGURES / "FIGURES.md"
    if not path.exists():
        raise FileNotFoundError(f"figure index not found: {path}")
    text = path.read_text()
    entries = {
        "tempo_value_comparison.png": (
            "Uniform vs TEMPO-inspired value-difference model: one-step accuracy on critical "
            "transitions and planner success per level.",
            ["uniform_ce_all_e30_guard_channels.json", "tempo_vdiff_ce_all_e30_guard_channels.json",
             "planner_depth1.json", "planner_depth1_tempo_vdiff.json"],
        ),
        "tempo_beta_comparison.png": (
            "TEMPO planner success at beta 0 vs beta 0.25 by level, plus all planners at beta 0.25.",
            ["planner_beta_tempo_vdiff_search.json", "planner_depth1_tempo_beta.json"],
        ),
    }
    if figure not in entries:
        raise ValueError(f"unknown TEMPO figure {figure!r}")
    description, sources = entries[figure]
    entry = (f"- `{figure}`: {description} Source: " +
             ", ".join(f"`{source}`" for source in sources) + ".")
    if entry not in text:
        path.write_text(text.rstrip() + "\n" + entry + "\n")


def fig_generalization(force):
    folds = [("Held out: The Gauntlet (Level 3)\nsame wall layout as Level 2",
              load("generalization_holdout2.json"), 2),
             ("Held out: The Courtyard (Level 1)\ndifferent wall layout",
              load("generalization_holdout0.json"), 0)]
    colors = {"Full model": COLORS["Uniform world model"], "Held-out model": COLORS["Held-out world model"]}
    fig, axes = plt.subplots(1, 2, figsize=WIDE, sharey=True)
    for ax, (title, g, level) in zip(axes, folds):
        c = g["one_step"]["compact"]
        pl = g["planner"]["results"]
        metrics = ["Player\naccuracy", "Patrol\naccuracy", "Planner\nsuccess"]
        series = {
            "Full model": [c["player"]["all"]["full"]["accuracy"] * 100,
                           c["patrol"]["all"]["full"]["accuracy"] * 100,
                           pl["full_wm+rule"]["by_level"][str(level)]["success_rate"] * 100],
            "Held-out model": [c["player"]["all"]["holdout"]["accuracy"] * 100,
                               c["patrol"]["all"]["holdout"]["accuracy"] * 100,
                               pl["holdout_wm+rule"]["by_level"][str(level)]["success_rate"] * 100]}
        grouped_bars(ax, metrics, series, colors, fmt="{:.0f}", width=0.7)
        ax.set_ylim(0, 112)
        ax.set_yticks(range(0, 101, 20))
        ax.set_title(title, fontsize=16)
    axes[0].set_ylabel("Percent")
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.0, -0.14), ncol=2, frameon=False)
    fig.suptitle("Generalization to a level left out of training (one-step accuracy and planner success)")
    fig.tight_layout()
    save(fig, "generalization.png",
         ["generalization_holdout2.json", "generalization_holdout0.json"], force)


def write_index():
    lines = {
        "agents_success_by_level.png": "Success rate per level for random, A*, Q-learning, the "
                                        "true-dynamics planner and the uniform and weighted "
                                        "world-model planners (detector rule); Q-learning comes "
                                        "from the second file, the rest from the first.",
        "world_model_planner_deaths.png": "How the uniform world-model planner's 100 games per level "
                                           "ended (per-episode records): won, lost to a patrol, lost to a chaser.",
        "one_step_accuracy.png": "One-step accuracy of the uniform world model for player, patrol, "
                                  "patrol target and chaser, all vs critical transitions.",
        "multistep_accuracy.png": "Accuracy against steps ahead (k = 1..10) for player, patrol and "
                                   "chaser, uniform and weighted world models.",
        "caught_detectors.png": "Recall of 'caught' and number of false alarms for the v1 head, the "
                                 "v2 head, the collision rule and v2 OR rule.",
        "weighting_comparison.png": "Uniform vs critical-weighted world model: one-step accuracy on "
                                     "critical transitions and planner success per level.",
        "tempo_value_comparison.png": "Uniform vs TEMPO-inspired value-difference model: one-step "
                                      "accuracy on critical transitions and planner success per level.",
        "tempo_beta_comparison.png": "TEMPO planner success at beta 0 vs beta 0.25 by level, plus "
                                     "all planners at beta 0.25.",
        "generalization.png": "Held-out vs full world model for both folds (The Gauntlet and The "
                               "Courtyard left out): player and patrol accuracy and planner success.",
    }
    text = ["# Figures", "",
            "Drawn only from saved JSON files by `learning/make_figures.py` "
            "(`python -m learning.make_figures`, run from `maze_world/`). 200 dpi PNGs. "
            "The partner's Q-learning figures stay in `learning/results/`.", ""]
    for name, what in lines.items():
        if name in SOURCES:
            text.append(f"- `{name}`: {what} Source: " + ", ".join(f"`{s}`" for s in SOURCES[name]) + ".")
        elif name == "tempo_value_comparison.png" and (FIGURES / name).exists():
            sources = ["uniform_ce_all_e30_guard_channels.json",
                       "tempo_vdiff_ce_all_e30_guard_channels.json",
                       "planner_depth1.json", "planner_depth1_tempo_vdiff.json"]
            text.append(f"- `{name}`: {what} Source: " + ", ".join(f"`{s}`" for s in sources) + ".")
        elif name == "tempo_beta_comparison.png" and (FIGURES / name).exists():
            sources = ["planner_beta_tempo_vdiff_search.json", "planner_depth1_tempo_beta.json"]
            text.append(f"- `{name}`: {what} Source: " + ", ".join(f"`{s}`" for s in sources) + ".")
    text += ["", "Colours are fixed per agent: random grey, A* orange, Q-learning green, "
                 "true-dynamics planner dark blue, uniform world model sky blue, critical-weighted "
                 "world model vermilion, beta-zero TEMPO planner grey, "
                 "TEMPO value-difference model muted purple, "
                 "held-out world model reddish purple.", ""]
    (FIGURES / "FIGURES.md").write_text("\n".join(text))
    print(f"saved {FIGURES / 'FIGURES.md'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="overwrite existing PNGs")
    parser.add_argument("--tempo-only", action="store_true",
                        help="write only the new value-difference comparison figure")
    parser.add_argument("--beta-only", action="store_true",
                        help="write only the new beta-tuning comparison figure")
    args = parser.parse_args()
    if args.tempo_only:
        fig_tempo_value_comparison(args.force)
        append_tempo_figure_index()
        return
    if args.beta_only:
        fig_tempo_beta_comparison(args.force)
        append_tempo_figure_index("tempo_beta_comparison.png")
        return
    for fn in (fig_agents_success, fig_deaths, fig_one_step, fig_multistep, fig_detectors,
               fig_weighting, fig_generalization):
        fn(args.force)
    write_index()


if __name__ == "__main__":
    main()
