"""What the charts read, each loaded the first time a chart asks for it.

Only val pitches: charts are for exploring, and exploring test would spend it.
"""

from __future__ import annotations

from functools import cache, cached_property

import numpy as np
import pandas as pd
import xgboost

from evaluation import load_scoreboard
from features.schema import FAMILIES, PITCH_CLASSES, ZONE_CLASSES
from models.tabular import baselines, xgb
from models.tabular.predict import PREFIXES, best_model_path
from models.tabular.train import RESULTS, labels, read_pitches

PREDICTIONS = RESULTS / "predictions"
MAX_K = 4   # top-k accuracy is shown for k = 1..MAX_K

PITCH_NAMES = {
    "FF": "Four-seam", "SI": "Sinker", "SL": "Slider", "CH": "Changeup", "FC": "Cutter",
    "CU": "Curveball", "FS": "Splitter", "KC": "Knuckle curve", "SV": "Slurve", "OTHER": "Other",
}

FAMILY_NAMES = {"fastball": "Fastball", "breaking": "Breaking ball", "offspeed": "Off-speed"}
FAMILY_OF = {c: f for f, cs in FAMILIES.items() for c in cs}   # OTHER has no family

# target -> its actual-label column and classes, and how charts name it
TARGETS = {
    "pitch_type": ("pitch_class", PITCH_CLASSES, "Pitch type"),
    "zone": ("zone_class", ZONE_CLASSES, "Zone"),
}


class Inputs:
    @cached_property
    def predictions(self) -> pd.DataFrame:
        """XGBoost's val predictions, from predict.py."""
        return read_predictions("xgb")

    @cached_property
    def scoreboard(self) -> pd.DataFrame:
        """Each model's best val run per target: the lowest log loss."""
        runs = load_scoreboard(RESULTS / "scoreboard.jsonl")
        runs = runs[runs["split"] == "val"]
        return runs.loc[runs.groupby(["model", "target"])["log_loss"].idxmin()].reset_index(drop=True)

    @cache
    def booster(self, target: str) -> xgboost.Booster:
        """The XGBoost model predict.py used for ``target``."""
        return xgb.load(best_model_path("xgb", target))

    @cache
    def proba(self, target: str) -> np.ndarray:
        _, classes, _ = TARGETS[target]
        return self.predictions[[f"{PREFIXES[target]}{c}" for c in classes]].to_numpy()

    @cache
    def predicted(self, target: str) -> np.ndarray:
        """The most likely class of each pitch."""
        _, classes, _ = TARGETS[target]
        return np.asarray(classes, dtype=object)[self.proba(target).argmax(axis=1)]

    @cache
    def actual(self, target: str) -> np.ndarray:
        label, _, _ = TARGETS[target]
        values = self.predictions[label]
        return values.astype(str if target == "pitch_type" else int).to_numpy(dtype=object)

    @cache
    def correct(self, target: str) -> np.ndarray:
        return self.predicted(target) == self.actual(target)

    @cache
    def rank(self, target: str) -> np.ndarray:
        """Where the actual class sits in XGBoost's order of likelihood: 1 = its top pick."""
        return rank(self.proba(target), self.actual(target), TARGETS[target][1])

    @cache
    def model_probas(self, target: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Each scoreboard model's val probabilities (class order) and the actual classes, by
        scoreboard name: every baseline, logreg, xgb."""
        label, classes, _ = TARGETS[target]
        probas = {}

        # Baselines, rebuilt the way baselines.py scores them.
        mix_cols = [c for s in baselines.PITCHER_SLICES.values() for c in baselines.mix_columns(target, s)]
        rows = pd.concat(read_pitches("val", [label, "is_LHB", *mix_cols]), ignore_index=True)
        train = pd.concat(read_pitches("train", [label]), ignore_index=True)
        actual = labels(rows[label])
        league = baselines.league_mix(labels(train[label]), classes)
        probas["baseline_league"] = (np.broadcast_to(league, (len(rows), len(classes))), actual)
        for name, slice_name in baselines.PITCHER_SLICES.items():
            probas[f"baseline_{name}"] = (baselines.pitcher_mix(rows, target, slice_name), actual)

        logreg = read_predictions("logreg")
        probas["logreg"] = (logreg[[f"{PREFIXES[target]}{c}" for c in classes]].to_numpy(),
                            labels(logreg[label]))
        probas["xgb"] = (self.proba(target), self.actual(target))
        return probas

    @cache
    def top_k(self, target: str) -> pd.DataFrame:
        """Share of val pitches whose actual class is in the top k, k = 1..MAX_K: one row per model."""
        classes = TARGETS[target][1]
        k = np.arange(1, MAX_K + 1)
        return pd.DataFrame({name: (rank(proba, y, classes)[:, None] <= k).mean(axis=0)
                             for name, (proba, y) in self.model_probas(target).items()}, index=k).T


def read_predictions(model: str) -> pd.DataFrame:
    """A model's val predictions, from predict.py."""
    path = PREDICTIONS / f"{model}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run src/models/tabular/predict.py --model {model}")
    return pd.read_parquet(path, filters=[("split", "==", "val")])


def rank(proba: np.ndarray, actual: np.ndarray, classes: list) -> np.ndarray:
    """Where each actual class sits in its row's order of likelihood: 1 = the top pick."""
    position = pd.Series(range(len(classes)), index=classes)[actual].to_numpy()
    own = proba[np.arange(len(proba)), position]
    return (proba > own[:, None]).sum(axis=1) + 1
