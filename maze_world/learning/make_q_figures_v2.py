"""Figures for the v2 Q-learning agents, drawn ONLY from saved JSON files (nothing is
recomputed or retrained, no model file is read).

Sources
    results_v2/q_learning_v2_summary.json         per-level summary + reference rows (A*, random,
                                                  v1-trained Q agent evaluated on v2)
    results_v2/q_learning_v2_level{1,2,3}.json    v2 training histories (validation curves)
    learning/results/q_learning_level{1,2,3}.json the partner's v1 training histories

Run from the maze_world directory:
    ..\\.venv\\Scripts\\python.exe -m learning.make_q_figures_v2
PNGs go to results_v2/figures/ (200 dpi, 16:9, fonts of at least 14 pt) together with
FIGURES_Q_V2.md. Existing files are never overwritten unless --force is given.

Colours (one per agent, the same in every figure):
    Q-learning trained on v2 green, Q-learning trained on v1 reddish purple, A* orange,
    random grey. Hatching marks "played on the v2 game" where a figure mixes both games.
"""

import argparse
import json
import textwrap
from pathlib import Path

import matplotlib
import matplotlib.ticker  # noqa: F401

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
V2_DIR = ROOT / "results_v2"
V1_DIR = Path(__file__).resolve().parent / "results"
DEFAULT_OUT = V2_DIR / "figures"

Q_V2, Q_V1, ASTAR, RANDOM = ("Q-learning (trained on v2)", "Q-learning (trained on v1)", "A*",
                             "random")
COLORS = {Q_V2: "#009E73", Q_V1: "#CC79A7", ASTAR: "#E69F00", RANDOM: "#999999"}
LEVEL_NAMES = ["Level 1\nThe Courtyard", "Level 2\nThe Warrens", "Level 3\nThe Gauntlet"]
FIGSIZE = (16, 9)

plt.rcParams.update({
    "font.size": 14, "axes.titlesize": 16, "axes.labelsize": 16, "xtick.labelsize": 14,
    "ytick.labelsize": 14, "legend.fontsize": 14, "figure.titlesize": 20,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.alpha": 0.3, "axes.axisbelow": True, "hatch.linewidth": 1.5,
})

DOC = {}                     # figure file -> dict(shows, fields, caveat), written to the .md


# ------------------------------------------------------------------------------------------
# Loading
# ------------------------------------------------------------------------------------------

def load_all():
    summary = json.loads((V2_DIR / "q_learning_v2_summary.json").read_text())
    v2 = {n: json.loads((V2_DIR / f"q_learning_v2_level{n}.json").read_text()) for n in (1, 2, 3)}
    v1 = {n: json.loads((V1_DIR / f"q_learning_level{n}.json").read_text()) for n in (1, 2, 3)}
    return summary, v2, v1


def game_title(summary):
    return (f"v2: patrol random p = {summary['patrol_random_p']}, "
            f"coin reward {float(summary['coin_reward']):.1f}")


def human(n):
    """12,345 -> '12.3k'; 2,421,124 -> '2.42M'."""
    if n >= 1e6:
        return f"{n / 1e6:.2f}M"
    if n >= 1e3:
        return f"{n / 1e3:.0f}k"
    return f"{n:.0f}"


def level_rows(summary):
    return [summary["levels"][str(n)] for n in (1, 2, 3)]


def finish(fig, title, summary, name, footer, doc):
    fig.suptitle(f"{title}\n({game_title(summary)})", y=0.985)
    fig.text(0.5, 0.012, textwrap.fill(footer, 140), ha="center", va="bottom", fontsize=14)
    fig.tight_layout(rect=(0, 0.1, 1, 0.93))
    DOC[name] = doc
    return fig


def grouped(ax, series, hatches=None, fmt="{:.0f}", ylim=None, label_size=14, stagger=False):
    """series: {name: [value per level]}; colour from COLORS (or entry colour); optional hatches."""
    n = len(series)
    width = 0.8 / n
    x = np.arange(3)
    for i, (name, (values, color)) in enumerate(series.items()):
        bars = ax.bar(x + (i - (n - 1) / 2) * width, values, width * 0.92, color=color,
                      hatch=(hatches or {}).get(name), edgecolor="white" if hatches else None)
        for b in bars:
            lift = 3 + (17 if stagger and i % 2 else 0)        # alternate heights: no overlap
            ax.annotate(fmt.format(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                        xytext=(0, lift), textcoords="offset points", ha="center", va="bottom",
                        fontsize=label_size)
    ax.set_xticks(x)
    ax.set_xticklabels(LEVEL_NAMES)
    if ylim:
        ax.set_ylim(*ylim)


# ------------------------------------------------------------------------------------------
# Figures
# ------------------------------------------------------------------------------------------

def sustained_index(success, threshold=0.9):
    """Index of the first evaluation after which every later evaluation is >= threshold
    (the same rule as q_learning.steps_to_threshold); None if it never stabilises."""
    for i in range(len(success)):
        if all(s >= threshold for s in success[i:]):
            return i
    return None


def fig_learning_curves(summary, v2):
    fig, axes = plt.subplots(1, 3, figsize=FIGSIZE, sharey=True)
    for ax, n, row in zip(axes, (1, 2, 3), level_rows(summary)):
        hist = v2[n]["histories"]
        episodes = np.array(hist[0]["eval_episode"])
        curves = np.array([h["eval_success"] for h in hist]) * 100
        if len(hist) > 1:
            ax.fill_between(episodes, curves.min(0), curves.max(0), color=COLORS[Q_V2], alpha=0.25,
                            label="min-max range")
        ax.plot(episodes, curves.mean(0), color=COLORS[Q_V2], lw=2.5,
                label="mean" if len(hist) > 1 else "validation success")
        ax.axhline(90, color="black", ls="--", lw=1.2)
        reached = []
        for h, per in zip(hist, row["per_agent_seed"]):
            i = sustained_index(h["eval_success"])
            if i is None:
                continue
            assert h["eval_env_steps"][i] == per["steps_to_90pct_success"], \
                "90% point does not match the summary JSON"
            reached.append(h["eval_episode"][i])
            ax.plot(h["eval_episode"][i], 90, marker="v", color="black", ms=12, zorder=5)
        if reached:
            if min(reached) == max(reached):
                text = (f"90% sustained from episode {reached[0]:,}" if len(reached) == 1 else
                        f"90% sustained from episode {reached[0]:,}\n(all {len(reached)} seeds)")
            else:
                text = (f"90% sustained from episode {min(reached):,} to {max(reached):,}\n"
                        f"(one marker per seed)")
        else:
            text = "90% never sustained"
        ax.annotate(text, (0.97, 0.05), xycoords="axes fraction", ha="right", va="bottom",
                    fontsize=14, bbox=dict(boxstyle="round", fc="white", ec="0.7"))
        seeds = f"{len(hist)} seeds: mean and min-max" if len(hist) > 1 else "1 seed"
        ax.set_title(f"{LEVEL_NAMES[n - 1].replace(chr(10), ': ')}\n{seeds}")
        ax.set_xlabel("training episodes")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: human(v)))
        ax.set_ylim(-3, 103)
        ax.legend(loc="center right", frameon=False)
    axes[0].set_ylabel("validation success (%)")
    return finish(fig, "Q-learning on the v2 game: validation success during training", summary,
                  "q_v2_learning_curves.png",
                  "Greedy policy on 30 validation seeds (5,000-5,029); marker = start of the "
                  "stretch where success stays at or above 90%.",
                  {"shows": "Validation success (30 validation seeds) against training episodes, "
                            "one panel per level; the 90% line and where it is sustained.",
                   "fields": "v2 level JSON: histories[].eval_episode, eval_success, eval_env_steps; "
                             "summary.json: levels[n].per_agent_seed[].steps_to_90pct_success "
                             "(cross-check of the marker).",
                   "caveat": "Level 1 has 3 agent seeds (mean and min-max); Levels 2 and 3 have 1 "
                             "seed each. The v2 episode budget is 3x the v1 budget (9,000 / 90,000 "
                             "/ 240,000 episodes)."})


def fig_sample_efficiency(summary, v1):
    fig, ax = plt.subplots(figsize=FIGSIZE)
    x = np.arange(3)
    w = 0.36
    notes = []
    bar_sets = []
    for offset, label, data, color in (
            (-w / 2, "v1 game (partner's seeds)", {n: v1[n]["summary"]["steps_to_90pct_success"]
                                                   for n in (1, 2, 3)}, COLORS[Q_V1]),
            (w / 2, "v2 game (our seeds)",
             {n: [r["steps_to_90pct_success"] for r in summary["levels"][str(n)]["per_agent_seed"]]
              for n in (1, 2, 3)}, COLORS[Q_V2])):
        means = []
        for i, n in enumerate((1, 2, 3)):
            vals = [v for v in data[n] if v is not None]
            if len(vals) < len(data[n]):
                notes.append(f"{label} level {n}: {len(data[n]) - len(vals)} seed(s) never reached 90%")
            means.append(np.mean(vals))
            ax.scatter(np.full(len(vals), i + offset) + np.linspace(-0.05, 0.05, len(vals)), vals,
                       color="black", zorder=5, s=55)
        bars = ax.bar(x + offset, means, w * 0.9, color=color, label=label, alpha=0.9)
        bar_sets.append(bars)
    ax.set_yscale("log")
    ax.set_ylim(bottom=ax.get_ylim()[0] / 5, top=ax.get_ylim()[1] * 2.5)   # room for bar labels
    for bars in bar_sets:          # mean value written at the foot of each bar (clear of the dots)
        for b in bars:
            ax.annotate(human(b.get_height()), (b.get_x() + b.get_width() / 2, ax.get_ylim()[0]),
                        xytext=(0, 8), textcoords="offset points", ha="center", va="bottom",
                        fontsize=14, fontweight="bold", color="white")
    ax.set_xticks(x)
    ax.set_xticklabels(LEVEL_NAMES)
    ax.set_ylabel("environment steps until success stays >= 90% (log scale)")
    ax.legend(loc="upper left", frameon=False)
    return finish(fig, "Training steps to 90% validation success: v1 against v2", summary,
                  "q_v2_sample_efficiency.png",
                  "Bars = mean over seeds, dots = individual seeds (3 per level on v1; 3 on Level 1, "
                  "1 on Levels 2 and 3 on v2). v2 trained 3x as many episodes.",
                  {"shows": "Environment steps to a stable 90% validation success per level, v1 "
                            "(partner) against v2.",
                   "fields": "v1: learning/results/q_learning_level{n}.json summary."
                             "steps_to_90pct_success; v2: summary.json levels[n].per_agent_seed[]."
                             "steps_to_90pct_success.",
                   "caveat": "Steps are environment steps (all training episodes added up), not "
                             "episodes. v2 has 3 seeds on Level 1 but 1 seed on Levels 2 and 3, so "
                             "no spread is shown there. The v2 episode budget is 3x the v1 budget, "
                             "and the two games differ, so this is not a like-for-like speed "
                             "comparison. Validation seeds are the same; v1 used 50 test seeds, v2 "
                             "100 (not used here)." + ("; " + "; ".join(notes) if notes else "")})


def fig_agents_comparison(summary):
    rows = level_rows(summary)
    n_test = {r["extra_rows"]["astar"]["episodes"] for r in rows} | \
        {s["test"]["episodes"] for r in rows for s in r["per_agent_seed"]}
    assert len(n_test) == 1, f"different numbers of test episodes: {n_test}"
    n_test = n_test.pop()
    fig, axes = plt.subplots(1, 3, figsize=FIGSIZE)
    for ax, key, title in zip(axes, ("success_rate", "caught_rate", "timeout_rate"),
                              ("success", "caught", "timeout")):
        series = {
            Q_V2: ([100 * r["mean_over_agent_seeds"][key] for r in rows], COLORS[Q_V2]),
            Q_V1: ([100 * r["extra_rows"]["v1_trained_q_on_v2"][key] for r in rows], COLORS[Q_V1]),
            ASTAR: ([100 * r["extra_rows"]["astar"][key] for r in rows], COLORS[ASTAR]),
            RANDOM: ([100 * r["extra_rows"]["random"][key] for r in rows], COLORS[RANDOM]),
        }
        grouped(ax, series, ylim=(0, 125), label_size=14, stagger=True)
        ax.set_title(title)
        ax.set_xticklabels([f"L{i}" for i in (1, 2, 3)])
    axes[0].set_ylabel("share of test episodes (%)")
    handles = [Patch(color=COLORS[k], label=k) for k in (Q_V2, Q_V1, ASTAR, RANDOM)]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.085))
    finish(fig, "Agents on the v2 game", summary, "q_v2_agents_comparison.png",
           f"{n_test} test episodes per agent and level (seeds 10,000-10,099), greedy Q policies. "
           "Q (trained on v2): mean over its agent seeds.",
           {"shows": "Success, caught and timeout rate per level for the v2-trained Q agent, the "
                     "v1-trained Q agent, A* and the random agent, all on the v2 game.",
            "fields": "summary.json levels[n].mean_over_agent_seeds.{success,caught,timeout}_rate; "
                      "levels[n].extra_rows.{v1_trained_q_on_v2,astar,random}.*_rate; "
                      "per_agent_seed[].test.episodes and extra_rows.*.episodes for the episode "
                      "count.",
            "caveat": f"{n_test} test episodes per agent and level, so one episode is 1 percentage "
                      "point. Level 1 v2-trained Q is a mean over 3 agent seeds, Levels 2 and 3 "
                      "are 1 seed. The v1-trained row is the partner's saved best agent per level. "
                      "The v2 episode budget was 3x the v1 budget."})
    fig.subplots_adjust(bottom=0.24)
    return fig


def fig_v1_vs_v2_game(summary, v1):
    rows = level_rows(summary)
    v1_on_v1 = [100 * np.mean([h["test"]["success_rate"] for h in v1[n]["histories"]])
                for n in (1, 2, 3)]
    n_v1 = {h["test"]["episodes"] for n in (1, 2, 3) for h in v1[n]["histories"]}.pop()
    lowest = min(h["test"]["success_rate"] for n in (1, 2, 3) for h in v1[n]["histories"])
    v1_note = ("all three seeds scored 100% on every level" if lowest == 1.0 else
               f"lowest single-seed success {100 * lowest:.0f}%")
    n_v2 = rows[0]["extra_rows"]["astar"]["episodes"]
    series = {
        "v1-trained Q on the v1 game": (v1_on_v1, COLORS[Q_V1]),
        "v1-trained Q on the v2 game": ([100 * r["extra_rows"]["v1_trained_q_on_v2"]["success_rate"]
                                         for r in rows], COLORS[Q_V1]),
        "v2-trained Q on the v2 game": ([100 * r["mean_over_agent_seeds"]["success_rate"]
                                         for r in rows], COLORS[Q_V2]),
    }
    hatches = {"v1-trained Q on the v2 game": "//", "v2-trained Q on the v2 game": "//"}
    fig, ax = plt.subplots(figsize=FIGSIZE)
    grouped(ax, series, hatches=hatches, ylim=(0, 140))
    ax.set_ylabel("test success (%)")
    handles = [Patch(facecolor=COLORS[Q_V1], label="v1-trained Q agent, v1 game"),
               Patch(facecolor=COLORS[Q_V1], hatch="//", edgecolor="white",
                     label="v1-trained Q agent, v2 game"),
               Patch(facecolor=COLORS[Q_V2], hatch="//", edgecolor="white",
                     label="v2-trained Q agent, v2 game")]
    ax.legend(handles=handles, loc="upper center", ncol=3, frameon=False)
    return finish(fig, "What the random patrol steps do to a table trained on the deterministic game",
                  summary, "q_v2_v1_vs_v2_game.png",
                  f"Hatched = played on the v2 game. v1 game: {n_v1} test episodes per seed, mean of "
                  f"the partner's 3 seeds; v2 game: {n_v2} test episodes (seeds 10,000-10,099).",
                  {"shows": "Test success of the v1-trained Q agent on the v1 game, the same kind of "
                            "agent on the v2 game, and the v2-trained agent on the v2 game.",
                   "fields": "v1: learning/results/q_learning_level{n}.json histories[].test."
                             "success_rate (mean over the 3 seeds) and test.episodes; v2: summary."
                             "json levels[n].extra_rows.v1_trained_q_on_v2.success_rate and "
                             "mean_over_agent_seeds.success_rate.",
                   "caveat": f"The v1 bar is the mean over the partner's 3 training seeds ({n_v1} "
                             f"test episodes each; {v1_note}); the v2 bars use {n_v2} test "
                             "episodes (seeds 10,000-10,099, which include the v1 test seeds "
                             "10,000-10,049). The v1 JSON does not say which seed is "
                             "the saved best agent, so the middle bar (the saved best agent on v2) "
                             "is compared with the mean of all 3 seeds. Level 1 v2-trained is a "
                             "mean over 3 seeds, Levels 2 and 3 one seed."})


def fig_behaviour(summary, v1):
    rows = level_rows(summary)
    fig, axes = plt.subplots(1, 3, figsize=FIGSIZE)
    v2_vals = {"mean_reward": [r["mean_over_agent_seeds"]["mean_reward"] for r in rows],
               "mean_coins": [r["mean_over_agent_seeds"]["mean_coins"] for r in rows],
               "mean_steps": [r["mean_over_agent_seeds"]["mean_steps"] for r in rows]}
    v1_vals = {k: [float(np.mean([h["test"][k] for h in v1[n]["histories"]])) for n in (1, 2, 3)]
               for k in ("mean_coins", "mean_steps")}
    for ax, key, title, fmt in (
            (axes[0], "mean_reward", "mean return", "{:.1f}"),
            (axes[1], "mean_coins", "mean coins collected", "{:.2f}"),
            (axes[2], "mean_steps", "mean steps per episode", "{:.0f}")):
        series = {Q_V2: (v2_vals[key], COLORS[Q_V2])}
        if key in v1_vals:
            series = {Q_V1: (v1_vals[key], COLORS[Q_V1]), Q_V2: (v2_vals[key], COLORS[Q_V2])}
        grouped(ax, series, fmt=fmt)
        ax.set_title(title)
        ax.set_xticklabels([f"L{i}" for i in (1, 2, 3)])
        ax.margins(y=0.15)
    handles = [Patch(color=COLORS[Q_V2], label="Q (trained on v2), v2 game"),
               Patch(color=COLORS[Q_V1], label="Q (trained on v1), v1 game")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.085))
    finish(fig, "How the Q agents play", summary, "q_v2_behaviour.png",
           "Test episodes: 100 per level on v2 (seeds 10,000-10,099), 50 per seed on v1; means over "
           "agent seeds. Return is not drawn for v1: coin rewards differ between the games.",
           {"shows": "Mean return, mean coins collected and mean steps per level for the v2-trained "
                     "agent on v2, and (coins, steps) of the v1-trained agents on v1.",
            "fields": "v2: summary.json levels[n].mean_over_agent_seeds.{mean_reward,mean_coins,"
                      "mean_steps}; v1: learning/results/q_learning_level{n}.json histories[].test."
                      "{mean_coins,mean_steps} (mean over 3 seeds).",
            "caveat": "A coin is worth 2.0 on v2 and 1.0 on v1, so returns are not comparable and the "
                      "v1 return is left out. Steps and coins are counted over all test episodes "
                      "(successes and failures) and failed episodes end early. v1 used 50 test "
                      "episodes per seed, v2 100. Level 1 v2 is a mean over 3 seeds, Levels 2 and 3 "
                      "one seed."})
    fig.subplots_adjust(bottom=0.24)
    return fig


def fig_table_size(summary, v1):
    rows = level_rows(summary)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=FIGSIZE)
    x = np.arange(3)
    w = 0.36
    bar_sets = []
    for offset, label, sizes, color in (
            (-w / 2, "v1 game (partner's seeds)", [v1[n]["summary"]["q_table_sizes"] for n in (1, 2, 3)],
             COLORS[Q_V1]),
            (w / 2, "v2 game (our seeds)",
             [[r["q_table_size"] for r in row["per_agent_seed"]] for row in rows], COLORS[Q_V2])):
        means = [np.mean(s) for s in sizes]
        bars = ax1.bar(x + offset, means, w * 0.9, color=color, label=label)
        for i, s in enumerate(sizes):
            ax1.scatter(np.full(len(s), i + offset) + np.linspace(-0.05, 0.05, len(s)), s,
                        color="black", s=45, zorder=5)
        bar_sets.append(bars)
    ax1.set_yscale("log")
    ax1.set_ylim(bottom=ax1.get_ylim()[0] / 5, top=ax1.get_ylim()[1] * 2.5)
    for bars in bar_sets:          # mean value at the foot of each bar (clear of the dots)
        for b in bars:
            ax1.annotate(human(b.get_height()), (b.get_x() + b.get_width() / 2, ax1.get_ylim()[0]),
                         xytext=(0, 8), textcoords="offset points", ha="center", va="bottom",
                         fontsize=14, fontweight="bold", color="white")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"L{i}" for i in (1, 2, 3)])
    ax1.set_ylabel("states in the Q-table (log scale)")
    ax1.set_title("Q-table size")
    ax1.legend(loc="upper left", frameon=False)

    share_v2 = [np.mean([100 * s["test"]["unseen_state_decisions"] / s["test"]["decisions"]
                         for s in row["per_agent_seed"]]) for row in rows]
    share_v1_agent = [100 * r["extra_rows"]["v1_trained_q_on_v2"]["unseen_state_decisions"]
                      / r["extra_rows"]["v1_trained_q_on_v2"]["decisions"] for r in rows]
    series = {"v2-trained Q on v2": (share_v2, COLORS[Q_V2]),
              "v1-trained Q on v2": (share_v1_agent, COLORS[Q_V1])}
    grouped(ax2, series, fmt="{:.1f}")
    ax2.set_xticklabels([f"L{i}" for i in (1, 2, 3)])
    ax2.set_ylabel("decisions in states missing from the table (%)")
    ax2.set_title("Share of unseen-state decisions (v2 game)")
    ax2.margins(y=0.15)
    ax2.legend(handles=[Patch(color=COLORS[Q_V2], label="v2-trained Q on v2"),
                        Patch(color=COLORS[Q_V1], label="v1-trained Q on v2")],
               loc="upper left", frameon=False)
    return finish(fig, "Q-table size and decisions in unseen states", summary, "q_v2_table_size.png",
                  "Left: bars = mean, dots = seeds (v1: 3 per level; v2: 3 on Level 1, 1 on Levels 2-3). "
                  "Right: test episodes on v2, seeds 10,000-10,099; the v1 JSON has no unseen-state counts, "
                  "so v1 on the v1 game is not shown.",
                  {"shows": "Left: Q-table size per level, v1 against v2. Right: share of test "
                            "decisions taken in states that are not in the Q-table, for the "
                            "v2-trained agent and for the v1-trained agent, both on the v2 game.",
                   "fields": "v1: learning/results/q_learning_level{n}.json summary.q_table_sizes; "
                             "v2: summary.json levels[n].per_agent_seed[].q_table_size and "
                             "per_agent_seed[].test.{unseen_state_decisions,decisions}; "
                             "levels[n].extra_rows.v1_trained_q_on_v2.{unseen_state_decisions,"
                             "decisions}.",
                   "caveat": "The v1 JSON does not contain unseen-state counts, so there is no v1-on-"
                             "v1 value (not estimated). The v2 tables come from a 3x larger episode "
                             "budget and a stochastic game, so a larger table is expected. 1 seed on "
                             "Levels 2 and 3. A missing state makes the agent play UP."})


# ------------------------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--force", action="store_true", help="overwrite existing figure files")
    args = parser.parse_args()
    out = Path(args.out_dir)
    names = ["q_v2_learning_curves.png", "q_v2_sample_efficiency.png", "q_v2_agents_comparison.png",
             "q_v2_v1_vs_v2_game.png", "q_v2_behaviour.png", "q_v2_table_size.png",
             "FIGURES_Q_V2.md"]
    existing = [n for n in names if (out / n).exists()]
    if existing and not args.force:
        raise SystemExit(f"refusing to overwrite {existing} in {out} (use --force)")
    out.mkdir(parents=True, exist_ok=True)

    summary, v2, v1 = load_all()
    figures = {
        "q_v2_learning_curves.png": fig_learning_curves(summary, v2),
        "q_v2_sample_efficiency.png": fig_sample_efficiency(summary, v1),
        "q_v2_agents_comparison.png": fig_agents_comparison(summary),
        "q_v2_v1_vs_v2_game.png": fig_v1_vs_v2_game(summary, v1),
        "q_v2_behaviour.png": fig_behaviour(summary, v1),
        "q_v2_table_size.png": fig_table_size(summary, v1),
    }
    for name, fig in figures.items():
        fig.savefig(out / name, dpi=200)
        plt.close(fig)
        print("saved", out / name)

    lines = ["# Q-learning v2 figures", "",
             f"Drawn only from saved JSON files; nothing recomputed. Game: {game_title(summary)}. "
             "Colours: v2-trained Q green, v1-trained Q reddish purple, A* orange, random grey.", ""]
    for name in names[:-1]:
        d = DOC[name]
        lines += [f"## {name}", f"- Shows: {d['shows']}", f"- Source fields: {d['fields']}",
                  f"- Caveat: {d['caveat']}", ""]
    (out / "FIGURES_Q_V2.md").write_text("\n".join(lines), encoding="utf-8")
    print("saved", out / "FIGURES_Q_V2.md")


if __name__ == "__main__":
    main()
