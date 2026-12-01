"""Helpers for saving experiment results and variant-specific model weights.

Every run is identified by a variant name (e.g. "uniform_ce"). Results go to
maze_world/results/<variant>.json and weights to maze_world/world_model_<variant>.pth,
so runs never overwrite each other.
"""

import json
from datetime import date
from pathlib import Path

MAZE_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = MAZE_ROOT / "results"


def weights_path(variant):
    return MAZE_ROOT / f"world_model_{variant}.pth"


def results_path(variant):
    return RESULTS_DIR / f"{variant}.json"


def update_result(variant, **sections):
    """Merge the given top-level sections into results/<variant>.json.

    Existing sections not mentioned here are kept, so training and evaluation
    can write to the same file at different times.
    """
    RESULTS_DIR.mkdir(exist_ok=True)
    path = results_path(variant)
    data = json.loads(path.read_text()) if path.exists() else {"variant": variant}
    data.update(sections)
    data["last_updated"] = date.today().isoformat()
    path.write_text(json.dumps(data, indent=2) + "\n")
    return path


def seed_range(records):
    seeds = [r["seed"] for r in records]
    return [min(seeds), max(seeds)]


def read_data_meta(data_path):
    """The .meta.json sidecar of a transition file (game parameters, seeds, counts), or None.
    transitions_game2_train.pkl -> transitions_game2_train.meta.json (relative paths are
    taken from the maze_world directory, like the training scripts)."""
    path = Path(data_path)
    if not path.is_absolute():
        path = MAZE_ROOT / path
    meta = path.with_suffix(".meta.json")
    return json.loads(meta.read_text()) if meta.exists() else None
