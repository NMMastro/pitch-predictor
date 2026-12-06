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

from evaluation import load_scoreboard  # noqa: E402
from models.tabular.train import RESULTS  # noqa: E402
from visualization.charts import RUN_NAMES  # noqa: E402

OUT_DIR = Path(__file__).resolve().parents[2] / "site" / "src" / "data"

NAMES = {**RUN_NAMES, "transformer": "Transformer"}


def kind(model: str) -> str:
    """The colour group a model is drawn in on the site."""
    return "baseline" if model.startswith("baseline_") else model


def scoreboard() -> dict:
    """Every baseline and model on 2024 pitch type: top-1, top-2 and log loss, weakest first."""
    runs = load_scoreboard(RESULTS / "scoreboard.jsonl")
    runs = runs[(runs["split"] == "val") & (runs["target"] == "pitch_type") & runs["model"].isin(NAMES)]
    best = runs.loc[runs.groupby("model")["log_loss"].idxmin()].sort_values("accuracy")
    if best["n"].nunique() != 1:
        raise ValueError("scoreboard rows were scored on different pitch counts")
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
                "log_loss": round(row.log_loss, 4),
                "perplexity": round(math.exp(row.log_loss), 2),  # exp(log loss)
            }
            for row in best.itertuples()
        ],
    }


EXPORTS = {"scoreboard": scoreboard}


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
