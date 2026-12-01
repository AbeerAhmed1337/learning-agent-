"""Measure object movement by tick phase and save a JSON report and plot."""

import argparse
import json
import os
import pickle
from collections import defaultdict

import matplotlib.pyplot as plt


KINDS = ("patrol", "chaser")


def measure(data_path):
    if "eval" in os.path.basename(data_path).lower():
        raise ValueError("refusing to measure an evaluation file")

    with open(data_path, "rb") as f:
        records = pickle.load(f)

    counts = {kind: defaultdict(lambda: [0, 0]) for kind in KINDS}
    for rec in records:
        tick = int(rec["obs"][3])
        before = rec["obs"][2]
        after = rec["next_obs"][2]
        if len(before) != len(after):
            raise ValueError("enemy count changed between observations")

        for old, new in zip(before, after):
            kind = old[0]
            if kind not in counts:
                continue
            if new[0] != kind:
                raise ValueError("enemy order or kind changed between observations")
            row = counts[kind][tick]
            row[0] += 1
            row[1] += tuple(old[1]) != tuple(new[1])

    by_kind = {}
    for kind in KINDS:
        ticks = sorted(counts[kind])
        by_kind[kind] = {
            "objects_by_tick": {str(t): counts[kind][t][0] for t in ticks},
            "moved_by_tick": {str(t): counts[kind][t][1] for t in ticks},
            "movement_rate_by_tick": {
                str(t): counts[kind][t][1] / counts[kind][t][0] for t in ticks
            },
            "phases_with_movement": [t for t in ticks if counts[kind][t][1] > 0],
            "phases_without_movement": [t for t in ticks if counts[kind][t][1] == 0],
        }

    return {
        "data_file": os.path.basename(data_path),
        "records": len(records),
        "movement_definition": "position changed between obs and next_obs",
        "by_kind": by_kind,
    }


def save_plot(report, path):
    fig, ax = plt.subplots(figsize=(9, 5))
    for kind, color in (("patrol", "#2878B5"), ("chaser", "#D9534F")):
        rates = report["by_kind"][kind]["movement_rate_by_tick"]
        ticks = sorted(int(t) for t in rates)
        ax.plot(ticks, [rates[str(t)] for t in ticks], marker="o",
                linewidth=2, label=kind.capitalize(), color=color)

    ax.set(
        title=f"Observed movement by tick phase ({report['records']:,} training transitions)",
        xlabel="Tick phase",
        ylabel="Fraction of objects that moved",
        xticks=sorted({int(t) for data in report["by_kind"].values()
                       for t in data["movement_rate_by_tick"]}),
        ylim=(-0.03, 1.05),
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="transitions_game2_train.pkl")
    parser.add_argument("--out-dir", default="poe/results")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    json_path = os.path.join(args.out_dir, "movement_phase_check.json")
    plot_path = os.path.join(args.out_dir, "movement_phase_rates.png")
    if os.path.exists(json_path) or os.path.exists(plot_path):
        raise SystemExit("movement phase outputs already exist; move them or choose new names")

    report = measure(args.data)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    save_plot(report, plot_path)

    print(f"saved {json_path}")
    print(f"saved {plot_path}")
    for kind in KINDS:
        phases = report["by_kind"][kind]["phases_with_movement"]
        print(f"{kind}: movement observed at tick phases {phases}")


if __name__ == "__main__":
    main()
