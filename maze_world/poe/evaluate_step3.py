"""Compare PoE and MLP predictions on held-out transitions with matched set metrics."""

import argparse
import json
import math
import os
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import torch

from learning.evaluate_game2 import patrol_probabilities, run_oracle
from learning.results_io import weights_path
from learning.world_model import WorldModel, build_inputs
from poe.framework import compute_samples, load_experts, load_records
from poe.objects import level_map, make_scene, next_cells


FIT_REPORTS = (
    "poe/results/step3_base_local_eval.json",
    "poe/results/step3_base_local_planner_eval.json",
    "poe/results/step3_base_walkable_eval.json",
    "poe/results/step3_base_walkable_planner_eval.json",
    "poe/results/step3_aug_local_eval.json",
    "poe/results/step3_aug_local_planner_eval.json",
    "poe/results/step3_aug_walkable_eval.json",
    "poe/results/step3_aug_walkable_planner_eval.json",
)

MLP_REPORTS = {
    ("transitions_game2_train.pkl", "transitions_game2_eval.pkl"):
        "results/uniform_ce_all_e30_game2_guard_channels.json",
    ("transitions_game2_train.pkl", "transitions_game2_planner_eval.pkl"):
        "results/step3_mlp_base_planner_eval_guard_channels.json",
    ("transitions_game2_planner_augmented_train.pkl", "transitions_game2_eval.pkl"):
        "results/uniform_ce_all_e30_game2_planner_aug_eval_original_guard_channels.json",
    ("transitions_game2_planner_augmented_train.pkl", "transitions_game2_planner_eval.pkl"):
        "results/uniform_ce_all_e30_game2_planner_aug_eval_planner_visits_guard_channels.json",
}

MLP_VARIANTS = {
    "transitions_game2_train.pkl": "uniform_ce_all_e30_game2",
    "transitions_game2_planner_augmented_train.pkl":
        "uniform_ce_all_e30_game2_planner_aug",
}

BASE_TRAIN_FILE = "transitions_game2_train.pkl"
BASE_TRAIN_RECORDS = 479036


def load_fit_reports(paths):
    reports = []
    seen = set()
    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            report = json.load(f)
        if not report.get("eval_data"):
            raise ValueError(f"{path} has no evaluation data")
        key = (report["train_data"]["file"], report["hyperparameters"]["support"],
               report["eval_data"]["file"], report["train_data"]["records_used"])
        if key in seen:
            raise ValueError(f"duplicate fit report for {key}")
        seen.add(key)
        report["_path"] = path
        reports.append(report)
    return reports


def build_sample_metadata(records, kind, support):
    metadata = []
    sample_ids_by_record = [[] for _ in records]
    skipped_records = set()
    true_by_record = {}

    for record_index, rec in enumerate(records):
        lm = level_map(rec["level"])
        scene = make_scene(rec["obs"], lm)
        truths = next_cells(rec["next_obs"], lm)[kind]
        instances = scene.instances(kind)
        true_by_record[record_index] = truths
        for object_index, me in enumerate(instances):
            if support == "local":
                candidates = {me.pos, *lm.neighbors(me.pos)}
            else:
                candidates = set(lm.cells)
            true_cell = truths[object_index]
            if true_cell not in candidates:
                skipped_records.add(record_index)
                sample_ids_by_record[record_index].append(None)
                continue
            sample_id = len(metadata)
            sample_ids_by_record[record_index].append(sample_id)
            metadata.append({
                "record": record_index,
                "level": rec["level"],
                "candidate_ids": sorted(lm.index[cell] for cell in candidates),
                "true_cell": true_cell,
            })
    return metadata, sample_ids_by_record, skipped_records, true_by_record


def score_votes(samples, weights, nu):
    scores = [defaultdict(float) for _ in range(samples.n)]
    for sid, cell, expert, count in zip(
            samples.vote_sample, samples.vote_cell, samples.vote_expert, samples.vote_m):
        a = max(math.log((1.0 / nu) / float(count)), 0.0)
        scores[int(sid)][int(cell)] += float(weights[int(expert)]) * a
    return scores


def sample_predictions(records, metadata, scores):
    predictions = [[] for _ in records]
    for sample_id, item in enumerate(metadata):
        candidate_ids = item["candidate_ids"]
        row_scores = scores[sample_id]
        winner = min(candidate_ids, key=lambda cell: (-row_scores.get(cell, 0.0), cell))
        lm = level_map(item["level"])
        predictions[item["record"]].append(tuple(lm.cells[winner]))
    return predictions


def exact_set_report(records, predictions, skipped_records, true_by_record, kind):
    by_level = defaultdict(lambda: {"n": 0, "correct": 0})
    by_level["overall"]
    for i, rec in enumerate(records):
        true_cells = true_by_record[i]
        if not true_cells or i in skipped_records:
            continue
        predicted = predictions[i]
        if len(predicted) != len(true_cells):
            raise ValueError(f"missing {kind} prediction at transition {i}")
        ok = set(predicted) == set(true_cells)
        for key in ("overall", str(rec["level"])):
            by_level[key]["n"] += 1
            by_level[key]["correct"] += int(ok)
    return {
        key: {"n": value["n"], "correct": value["correct"],
              "accuracy": value["correct"] / value["n"] if value["n"] else None}
        for key, value in by_level.items()
    }


def route_probability_report(records, pairs, sample_ids_by_record, metadata, scores, support):
    ordinal = defaultdict(int)
    move_probs, followed = [], []
    for row, route, true, move in zip(
            pairs["row"], pairs["route"], pairs["true"], pairs["move_tick"]):
        row = int(row)
        patrol_index = ordinal[row]
        ordinal[row] += 1
        if not move:
            continue
        if patrol_index >= len(sample_ids_by_record[row]):
            raise ValueError(f"route-oracle patrol count mismatch at transition {row}")
        sample_id = sample_ids_by_record[row][patrol_index]
        if sample_id is None:
            continue
        route_cell = (int(route) // 10, int(route) % 10)
        item = metadata[sample_id]
        lm = level_map(item["level"])
        route_id = lm.index.get(route_cell)
        candidates = item["candidate_ids"]
        if route_id is None or (support == "local" and route_id not in candidates):
            probability = 0.0
        else:
            row_scores = scores[sample_id]
            values = [row_scores.get(cell, 0.0) for cell in candidates]
            maximum = max(values)
            denominator = sum(math.exp(value - maximum) for value in values)
            probability = math.exp(row_scores.get(route_id, 0.0) - maximum) / denominator
        move_probs.append(probability)
        followed.append(int(true) == int(route))

    for row, sample_ids in enumerate(sample_ids_by_record):
        if ordinal[row] != len(sample_ids):
            raise ValueError(f"route-oracle patrol count mismatch at transition {row}")
    n = len(followed)
    observed = float(np.mean(followed)) if n else None
    predicted = float(np.mean(move_probs)) if n else None
    return {
        "move_tick_patrols": n,
        "observed_route_follow": observed,
        "mean_probability_route_cell": predicted,
        "calibration_gap": predicted - observed if n else None,
    }


def mlp_metrics(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {
        kind: data["results"][kind]["overall"]["all"]
        for kind in ("player", "patrol", "chaser")
    }


def mlp_model_reference(train_file, records_used):
    if train_file == BASE_TRAIN_FILE and records_used < BASE_TRAIN_RECORDS:
        variant = f"step3_mlp_sample_{records_used}"
        return variant, f"poe/results/{variant}.pth"
    variant = MLP_VARIANTS[train_file]
    return variant, str(weights_path(variant))


def mlp_report_reference(train_file, eval_file, records_used):
    if train_file == BASE_TRAIN_FILE and records_used < BASE_TRAIN_RECORDS:
        return f"poe/results/step3_mlp_sample_{records_used}.json"
    return MLP_REPORTS[(train_file, eval_file)]


def mlp_route_calibration(train_file, records_used, records, oracle_pairs, game_p):
    variant, model_path = mlp_model_reference(train_file, records_used)
    model = WorldModel(hidden_size=256)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
    inputs = build_inputs(records)
    with torch.no_grad():
        report = patrol_probabilities(model, inputs, records, oracle_pairs, game_p)
    patrol = report["overall"]["patrol_move_ticks"]
    return {
        "model_variant": variant,
        "move_tick_patrols": patrol["pairs"],
        "observed_route_follow": patrol["observed_route_follow"],
        "mean_probability_route_cell": patrol["model_prob_route_cell"],
        "calibration_gap": patrol["calibration_gap_model_minus_observed"],
    }


def evaluate_fit_group(records, oracle_pairs, fit_reports, experts, support):
    examples = {}
    for kind, samples in compute_samples(records, experts, support).items():
        metadata, sample_ids, skipped, true_by_record = build_sample_metadata(
            records, kind, support)
        if len(metadata) != samples.n:
            raise ValueError(f"{kind}: sample mapping mismatch ({len(metadata)} != {samples.n})")

        per_fit = {}
        for report in fit_reports:
            rows = report["kinds"][kind]["experts"]
            names = [row["expert"].rsplit(".", 1)[-1] for row in rows]
            if names != [name.rsplit(".", 1)[-1] for name in samples.expert_names]:
                raise ValueError(f"{kind}: expert order mismatch in {report['_path']}")
            weights = np.array([row["weight"] for row in rows], dtype=np.float64)
            nu = report["hyperparameters"]["nu"]
            scores = score_votes(samples, weights, nu)
            predictions = sample_predictions(records, metadata, scores)
            per_fit[report["_path"]] = {
                "exact_set_top1": exact_set_report(
                    records, predictions, skipped, true_by_record, kind),
                "skipped_outside_support_objects": samples.skipped_outside,
            }
            if kind == "patrol":
                per_fit[report["_path"]]["route_calibration"] = route_probability_report(
                    records, oracle_pairs, sample_ids, metadata, scores, support)
        examples[kind] = per_fit
    return examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fits", nargs="+", default=list(FIT_REPORTS))
    parser.add_argument("--experts", default="poe/experts/batch02.py")
    parser.add_argument("--out", default="poe/results/step3_comparable_metrics.json")
    parser.add_argument("--plot", default=None, help="optional sample-efficiency PNG output")
    args = parser.parse_args()

    if os.path.exists(args.out):
        raise SystemExit(f"{args.out} already exists; choose a new name")
    if args.plot and os.path.exists(args.plot):
        raise SystemExit(f"{args.plot} already exists; choose a new name")
    reports = load_fit_reports(args.fits)
    experts = load_experts(args.experts)
    eval_files = sorted({r["eval_data"]["file"] for r in reports})
    results = {}

    for eval_file in eval_files:
        if eval_file not in ("transitions_game2_eval.pkl", "transitions_game2_planner_eval.pkl"):
            raise ValueError(f"unexpected evaluation file: {eval_file}")
        records, provenance = load_records(eval_file)
        _, oracle_pairs = run_oracle(records)
        results[eval_file] = {"data": provenance, "fits": {}}
        game_p = float(provenance["meta"]["game"]["patrol_random_p"])
        mlp_route_cache = {}
        for support in ("local", "walkable"):
            subset = [r for r in reports
                      if r["eval_data"]["file"] == eval_file
                      and r["hyperparameters"]["support"] == support]
            if not subset:
                continue
            poe_metrics = evaluate_fit_group(records, oracle_pairs, subset, experts, support)
            for report in subset:
                train_file = report["train_data"]["file"]
                records_used = report["train_data"]["records_used"]
                mlp_path = mlp_report_reference(train_file, eval_file, records_used)
                model_key = (train_file, records_used)
                if model_key not in mlp_route_cache:
                    mlp_route_cache[model_key] = mlp_route_calibration(
                        train_file, records_used, records, oracle_pairs, game_p)
                results[eval_file]["fits"][report["_path"]] = {
                    "train_file": train_file,
                    "train_records_used": records_used,
                    "support": support,
                    "per_object_metrics": {
                        kind: report["kinds"][kind]["eval"]
                        for kind in ("player", "patrol", "chaser")
                    },
                    "poe_exact_set_top1": {
                        kind: poe_metrics[kind][report["_path"]]["exact_set_top1"]
                        for kind in ("player", "patrol", "chaser")
                    },
                    "patrol_route_calibration":
                        poe_metrics["patrol"][report["_path"]]["route_calibration"],
                    "mlp_patrol_route_calibration": mlp_route_cache[model_key],
                    "skipped_outside_support_objects": {
                        kind: poe_metrics[kind][report["_path"]][
                            "skipped_outside_support_objects"]
                        for kind in ("player", "patrol", "chaser")
                    },
                    "mlp_exact_set_reference_file": mlp_path,
                    "mlp_exact_set_reference": mlp_metrics(mlp_path),
                }

    output = {
        "definitions": {
            "poe_exact_set_top1": (
                "Select each object's maximum-score cell (ties choose lowest walkable-cell "
                "index); compare predicted and true unique cell sets exactly per transition."),
            "patrol_route_calibration": (
                "On route-oracle patrol move ticks, mean PoE probability assigned to the "
                "deterministic route cell versus the observed fraction that followed it."),
            "note": (
                "MLP references use its existing top-k exact-set metric, where k is the true "
                "number of occupied cells. PoE uses per-object MAP cells; exact-set scoring is "
                "shared, but the MLP's true-k selection is a generous oracle input."),
        },
        "fit_reports": list(args.fits),
        "expert_file": args.experts,
        "results": results,
    }
    if args.plot:
        make_sample_efficiency_plot(results, args.plot)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(f"saved {args.out}")
    if args.plot:
        print(f"saved {args.plot}")


def make_sample_efficiency_plot(results, path):
    eval_group = results.get("transitions_game2_eval.pkl")
    if eval_group is None:
        raise ValueError("sample-efficiency plot requires transitions_game2_eval.pkl")

    points = {"mlp": defaultdict(dict), "local": defaultdict(dict),
              "walkable": defaultdict(dict)}
    for report_path, fit in eval_group["fits"].items():
        if fit["train_file"] != BASE_TRAIN_FILE:
            continue
        n = fit["train_records_used"]
        for kind in ("player", "patrol", "chaser"):
            points[fit["support"]][kind][n] = (
                fit["poe_exact_set_top1"][kind]["overall"]["accuracy"])
            points["mlp"][kind][n] = (
                fit["mlp_exact_set_reference"][kind]["model_accuracy"])

    sizes = sorted(points["mlp"]["player"])
    if not any(n < BASE_TRAIN_RECORDS for n in sizes):
        raise ValueError("sample-efficiency plot needs at least one sub-full training size")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)
    colors = {"MLP": "#333333", "PoE local": "#2878B5", "PoE walkable": "#D9534F"}
    series = (
        ("MLP", points["mlp"]),
        ("PoE local", points["local"]),
        ("PoE walkable", points["walkable"]),
    )
    for ax, kind in zip(axes, ("player", "patrol", "chaser")):
        for label, values in series:
            xs = [n for n in sizes if n in values[kind]]
            if xs:
                ax.plot(xs, [values[kind][n] * 100 for n in xs],
                        marker="o", linewidth=2, label=label, color=colors[label])
        ax.set_title(kind.capitalize())
        ax.set_xscale("log")
        ax.set_xticks(sizes)
        ax.set_xticklabels([f"{n:,}" for n in sizes], rotation=25, ha="right")
        ax.set_ylim(0, 102)
        ax.grid(alpha=0.25)
        ax.set_xlabel("Training transitions")
    axes[0].set_ylabel("Exact-set top-1 accuracy (%)")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("PoE and MLP sample efficiency on held-out transitions")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
