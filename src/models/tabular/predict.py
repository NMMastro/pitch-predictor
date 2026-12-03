"""Write a fitted tabular model's probabilities for every val and test pitch.

Input:  data/features/tabular.parquet, data/clean/pitches.parquet, and the
        models train.py saved: for each target, the val run with the lowest
        log loss on the scoreboard.
Output: results/predictions/{model}.parquet, one row per eligible val and test
        pitch, in rid order:
    context      the game and the situation before the pitch (clean table)
    actual       what was thrown: pitch_class, zone_class, and its speed,
                 location and result, for display only
    prob_type_*  one column per pitch class
    prob_zone_*  one column per Statcast zone (not the batter's view)

Charts and the demo read this file, so nothing after it loads a model. It
holds test predictions: metrics worked out from them are a test score, which
is taken once, at the end.

Usage:
    python src/models/tabular/predict.py --model xgb
    python src/models/tabular/predict.py --model xgb --split val
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation import load_scoreboard  # noqa: E402
from features.schema import CLEAN_PATH  # noqa: E402
from features.tabular_features import FEATURE_COLUMNS  # noqa: E402
from models.tabular.train import MODELS, RESULTS, TARGETS, predict, read_pitches  # noqa: E402

PREFIXES = {"pitch_type": "prob_type_", "zone": "prob_zone_"}

# From the clean table: known before the pitch.
CONTEXT_COLUMNS = [
    "game_date", "game_pk", "game_type", "home_team", "away_team",
    "inning", "inning_topbot", "at_bat_number", "pitch_number", "outs_when_up",
    "balls", "strikes", "on_1b", "on_2b", "on_3b", "bat_score", "fld_score",
    "pitcher", "player_name", "p_throws", "batter", "stand", "n_thruorder_pitcher",
]
# From the clean table: measured from the pitch.
ACTUAL_COLUMNS = ["release_speed", "plate_x", "plate_z", "description", "events"]


def run(model_name: str, splits: list[str]) -> None:
    """Write ``model_name``'s probabilities for the eligible pitches of ``splits``."""
    model = MODELS[model_name]
    fitted = {target: model.load(best_model_path(model_name, target)) for target in TARGETS}

    parts = []
    for split in splits:
        for rows in read_pitches(split, ["pitch_class", "rid", "zone_class", *FEATURE_COLUMNS]):
            part = [rows[["rid", "pitch_class", "zone_class"]]]
            for target, (_, classes) in TARGETS.items():
                proba = predict(model, fitted[target], target, rows).astype(np.float32)  # half the file size
                part.append(pd.DataFrame(proba, index=rows.index, columns=[f"{PREFIXES[target]}{c}" for c in classes]))
            parts.append(pd.concat(part, axis=1))
        print(f"  {split}: done")
    predictions = pd.concat(parts, ignore_index=True)
    predictions["zone_class"] = predictions["zone_class"].astype("Int8")

    context = pd.read_parquet(CLEAN_PATH, columns=["rid", "split", *CONTEXT_COLUMNS, *ACTUAL_COLUMNS],
                              filters=[("split", "in", splits)])
    table = context.merge(predictions, on="rid", how="inner", validate="1:1").sort_values("rid")
    first = ["rid", "split", *CONTEXT_COLUMNS, "pitch_class", "zone_class", *ACTUAL_COLUMNS]
    table = table[first + [c for c in table.columns if c not in first]]

    out = RESULTS / "predictions" / f"{model_name}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)
    print(f"  wrote {len(table):,} pitches to {out}")


def best_model_path(model_name: str, target: str) -> Path:
    """The saved model of the val run with the lowest log loss."""
    runs = load_scoreboard(RESULTS / "scoreboard.jsonl")
    saved = runs["model_path"].map(lambda p: isinstance(p, str) and Path(p).exists())
    runs = runs[(runs["model"] == model_name) & (runs["target"] == target) & (runs["split"] == "val") & saved]
    if runs.empty:
        raise FileNotFoundError(f"no saved {model_name} / {target} model on the scoreboard; run train.py first")
    best = runs.loc[runs["log_loss"].idxmin()]
    print(f"{target}: {best['model_path']} (val log loss {best['log_loss']:.4f})")
    return Path(best["model_path"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=sorted(MODELS), required=True)
    parser.add_argument("--split", choices=["val", "test"], action="append",
                        help="a split to write (repeatable); default both")
    args = parser.parse_args()
    run(args.model, args.split or ["val", "test"])


if __name__ == "__main__":
    main()
