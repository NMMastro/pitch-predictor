"""Export the website's chart data: results -> small JSON files in site/src/data/.

The site never reads the prediction parquets or the scoreboard directly. Each
function below boils one chart's data down to what it plots, so the JSON stays
small enough to commit. Numbers are from the 2024 validation season.

Usage:
    python src/visualization/site_data.py                 # every export
    python src/visualization/site_data.py --only scoreboard
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from evaluation import load_scoreboard  # noqa: E402
from features.schema import PITCH_CLASSES  # noqa: E402
from models.tabular.train import RESULTS  # noqa: E402
from visualization.charts import RUN_NAMES  # noqa: E402
from visualization.data import PITCH_NAMES, Inputs, rank, read_predictions  # noqa: E402

OUT_DIR = Path(__file__).resolve().parents[2] / "site" / "src" / "data"

NAMES = {**RUN_NAMES, "transformer": "Transformer"}


def kind(model: str) -> str:
    """The colour group a model is drawn in on the site."""
    return "baseline" if model.startswith("baseline_") else model


def top3_accuracy() -> dict[str, float]:
    """Top-3 accuracy on 2024 pitch type for every scoreboard model (the log only records top-1 and top-2)."""
    top_k = Inputs().top_k("pitch_type")   # baselines, logreg, xgb; one column per k
    out = top_k[3].to_dict()
    proba, actual = model_predictions()["transformer"]
    out["transformer"] = float((rank(proba, actual, PITCH_CLASSES) <= 3).mean())
    return out


def scoreboard() -> dict:
    """Every baseline and model on 2024 pitch type: top-1, top-2 and log loss, weakest first."""
    runs = load_scoreboard(RESULTS / "scoreboard.jsonl")
    runs = runs[(runs["split"] == "val") & (runs["target"] == "pitch_type") & runs["model"].isin(NAMES)]
    best = runs.loc[runs.groupby("model")["log_loss"].idxmin()].sort_values("accuracy")
    if best["n"].nunique() != 1:
        raise ValueError("scoreboard rows were scored on different pitch counts")
    top3 = top3_accuracy()
    return {
        "season": 2024,
        "pitches": int(best["n"].iloc[0]),
        "models": [
            {
                "id": row.model,
                "name": NAMES[row.model],
                "kind": kind(row.model),
                "top1": round(row.accuracy, 4),
                "top2": round(row.top2_accuracy, 4),
                "top3": round(top3[row.model], 4),
                "log_loss": round(row.log_loss, 4),
                "perplexity": round(math.exp(row.log_loss), 2),  # exp(log loss)
            }
            for row in best.itertuples()
        ],
    }


# Transformer runs on 2024 validation, copied from the team's Drive run notes (not in scoreboard.jsonl,
# except the final epoch). Each step adds one change to the one above it. (step, seed, log loss, run)
ABLATION_RUNS = [
    ("64-pitch window", 1, 1.1908, "all-pitchers-baseline-w64-seed1"),
    ("+ history context", 1, 1.1658, "all-pitchers-context-w64-seed1"),
    ("+ history context", 2, 1.1689, "all-pitchers-context-w64-seed2"),
    ("128-pitch window", 1, 1.1599, "all-pitchers-context-w128-seed1"),
    ("128-pitch window", 2, 1.1565, "all-pitchers-context-w128-seed2"),
    ("256-pitch window", 2, 1.1456, "all-pitchers-context-w256-seed2"),
    ("3 epochs", 2, 1.1401, "all-pitchers-context-w256-seed2-3ep, epoch 3"),
    ("4 epochs", 2, 1.1375, "all-pitchers-context-w256-seed2-3ep, epoch 4"),
]


def ablation() -> dict:
    """The transformer's validation log loss as each change was added, with XGBoost's for reference."""
    runs = load_scoreboard(RESULTS / "scoreboard.jsonl")
    val = runs[(runs["split"] == "val") & (runs["target"] == "pitch_type")]
    final = val.loc[val["model"] == "transformer", "log_loss"].min()
    if round(final, 4) != ABLATION_RUNS[-1][2]:
        raise ValueError(f"final transformer log loss {final:.4f} differs from the run notes")
    return {
        "season": 2024,
        "xgb_log_loss": round(val.loc[val["model"] == "xgb", "log_loss"].min(), 4),
        "runs": [{"step": step, "seed": seed, "log_loss": loss, "run": run} for step, seed, loss, run in ABLATION_RUNS],
    }


COMPARED = {"xgb": "XGBoost", "transformer": "Transformer"}   # the two models drawn side by side


def model_predictions() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Each compared model's 2024 probabilities (PITCH_CLASSES order) and actual classes, same pitches in the same order."""
    out = {}
    for model in COMPARED:
        rows = read_predictions(model).sort_values("rid")
        out[model] = (rows[[f"prob_type_{c}" for c in PITCH_CLASSES]].to_numpy(), rows["pitch_class"].astype(str).to_numpy())
    if not np.array_equal(out["xgb"][1], out["transformer"][1]):
        raise ValueError("the two prediction files cover different pitches")
    return out


def per_type() -> dict:
    """Per-pitch-type precision, recall and F1 of each model's top-1 call, with how often each type is thrown."""
    preds = model_predictions()
    actual = preds["xgb"][1]
    types = []
    for c in PITCH_CLASSES:
        row = {"id": c, "name": PITCH_NAMES[c], "share": round(float((actual == c).mean()), 4)}
        for model, (proba, y) in preds.items():
            called = np.asarray(PITCH_CLASSES, dtype=object)[proba.argmax(axis=1)] == c
            is_c = y == c
            precision = (called & is_c).sum() / max(called.sum(), 1)
            recall = (called & is_c).sum() / is_c.sum()
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            row[model] = {"precision": round(float(precision), 4), "recall": round(float(recall), 4),
                          "f1": round(float(f1), 4)}
        types.append(row)
    return {"season": 2024, "pitches": len(actual), "types": sorted(types, key=lambda t: -t["share"])}


CALIBRATION_BIN = 0.05
MIN_BIN_PITCHES = 500   # bins with fewer pitches are too noisy to plot
SURE = [0.0, 0.7, 0.8, 0.9]   # confidence floors for the confident-calls view; 0 = every call


def calibration() -> dict:
    """Reliability of each model's top-1 call: mean confidence vs top-1 accuracy in 5-point confidence bins."""
    out = {"season": 2024, "bin_width": CALIBRATION_BIN, "min_pitches": MIN_BIN_PITCHES, "models": []}
    for model, (proba, y) in model_predictions().items():
        confidence = proba.max(axis=1)
        correct = np.asarray(PITCH_CLASSES, dtype=object)[proba.argmax(axis=1)] == y
        bins = pd.DataFrame({"bin": np.floor(confidence / CALIBRATION_BIN), "confidence": confidence, "correct": correct})
        bins = bins.groupby("bin").agg(confidence=("confidence", "mean"), accuracy=("correct", "mean"), n=("correct", "size"))
        ece = float((bins["n"] * (bins["accuracy"] - bins["confidence"]).abs()).sum() / bins["n"].sum())
        bins = bins[bins["n"] >= MIN_BIN_PITCHES]
        out["models"].append({
            "id": model, "name": COMPARED[model], "ece": round(ece, 4),
            "confident": [{"min_confidence": t, "accuracy": round(float(correct[confidence >= t].mean()), 4),
                           "share": round(float((confidence >= t).mean()), 4), "n": int((confidence >= t).sum())}
                          for t in SURE],
            "bins": [{"confidence": round(r.confidence, 4), "accuracy": round(r.accuracy, 4), "n": int(r.n)}
                     for r in bins.itertuples()],
        })
    return out


EXPORTS = {"scoreboard": scoreboard, "ablation": ablation, "per_type": per_type, "calibration": calibration}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=sorted(EXPORTS), action="append", help="an export to write (repeatable)")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name in args.only or EXPORTS:
        path = OUT_DIR / f"{name}.json"
        path.write_text(json.dumps(EXPORTS[name](), indent=2) + "\n")
        print(f"wrote {path.relative_to(OUT_DIR.parents[2])} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
