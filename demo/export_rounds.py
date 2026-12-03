"""Reproduce the demo CSV from held-out Statcast pitches and saved model weights."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import parse_qs, urlsplit
from uuid import UUID

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from features.schema import PITCH_CLASSES, PITCH_KEY
from models.transformer.config import SCHERZER, ModelConfig, TrainConfig
from models.transformer.dataset import load_splits, make_loaders
from models.transformer.train import predict_proba, restrict
from models.transformer.transformer import build_model

DEMO = Path(__file__).resolve().parent
CLOSE_GAP = 0.05
CONFIDENT_TOP = 0.65
CATEGORIES = {"correct", "close", "confident_wrong"}
URL_FIELDS = ["mlb_url", "mp4_url", "embed_url"]
MANIFEST_FIELDS = [
    *PITCH_KEY, "pitcher_id", "batter_id", "pitcher", "batter", "play_id", "category",
    *URL_FIELDS,
]
ROUND_FIELDS = [
    *PITCH_KEY, "date", "pitcher", "batter", "balls", "strikes", "inning", "half",
    "away", "home", "sz_bot", "sz_top", "history", "choices", "actual", "plate_x",
    "plate_z", "outcome", "category", "transformer", "xgb", "logreg", *URL_FIELDS,
]
CANDIDATE_OBSERVED_FIELDS = [
    *PITCH_KEY, "pitch_class", "game_date", "game_type", "balls", "strikes",
    "description", "events", "batter", "plate_x", "plate_z",
]
CANDIDATE_FIELDS = [
    *CANDIDATE_OBSERVED_FIELDS, "probabilities", "top_class", "top_probability", "gap",
    "correct", "category",
]
FIELD_OUTS = {
    "ground_ball": "Groundout", "fly_ball": "Flyout", "line_drive": "Lineout", "popup": "Popout",
}


def compact_json(value) -> str:
    return json.dumps(value, separators=(",", ":"), allow_nan=False)


def transformer_predictions(clean_path: Path, checkpoint_path: Path) -> pd.DataFrame:
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = ModelConfig(**saved["model_config"])
    splits = load_splits(
        clean_path, SCHERZER, saved["window"], verbose=False, history_context=config.history_context,
    )
    model = build_model(splits, config)
    if model.config != config or splits.train_classes != saved["train_classes"]:
        raise ValueError("The checkpoint configuration does not match the reconstructed pitch dataset")
    model.load_state_dict(saved["state_dict"])
    _, _, loader = make_loaders(splits, TrainConfig(batch_size=32))
    probabilities = restrict(predict_proba(model, loader), splits.train_classes)
    columns = ["rid", *CANDIDATE_OBSERVED_FIELDS]
    pitches = pd.read_parquet(
        clean_path, columns=columns, filters=[("pitcher", "=", SCHERZER), ("game_year", "=", 2025)],
    ).set_index("rid")
    if not pitches.index.is_unique:
        raise ValueError("Statcast row IDs are not unique")
    pitches = pitches.loc[splits.table["rid"].iloc[splits.test.rows]].copy()
    actual = pitches["pitch_class"].astype(str).to_numpy()
    if not np.array_equal(actual, np.array(PITCH_CLASSES)[splits.test.labels]):
        raise ValueError("The predictions and Statcast pitch labels are out of alignment")
    if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(axis=1), 1):
        raise ValueError("The Transformer produced invalid probabilities")
    pitches["probabilities"] = [
        compact_json(dict(zip(splits.class_names, row, strict=True))) for row in probabilities
    ]
    pitches["top_class"] = np.array(splits.class_names)[probabilities.argmax(axis=1)]
    ranked = np.sort(probabilities, axis=1)
    pitches["top_probability"] = ranked[:, -1]
    pitches["gap"] = ranked[:, -1] - ranked[:, -2]
    pitches["correct"] = pitches["top_class"] == pitches["pitch_class"]
    pitches["category"] = [category_for(row) for row in pitches.itertuples()]
    pitches = pitches.reset_index().set_index(PITCH_KEY)
    if not pitches.index.is_unique:
        raise ValueError("Statcast pitch keys are not unique")
    return pitches


def category_for(prediction, requested: str = "") -> str:
    correct = bool(prediction.correct)
    close = prediction.gap <= CLOSE_GAP
    confident_wrong = not correct and prediction.top_probability >= CONFIDENT_TOP
    categories = {"correct": correct, "close": close, "confident_wrong": confident_wrong}
    if requested:
        if not categories.get(requested, False):
            raise ValueError(f"Pitch does not meet the criteria for category {requested!r}")
        return requested
    return next((name for name, applies in categories.items() if applies), "")


def keyed_csv(path: Path, required_fields: list[str]) -> dict[tuple[int, ...], dict[str, str]]:
    rows = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if set(required_fields) - set(fields) or len(set(fields)) != len(fields):
            raise ValueError(f"{path}: expected unique columns including {', '.join(required_fields)}")
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path}:{reader.line_num} has the wrong number of columns")
            row = {column: value.strip() for column, value in row.items()}
            key = tuple(int(row[column]) for column in PITCH_KEY)
            if min(key) < 1 or key in rows:
                raise ValueError(f"{path}:{reader.line_num} duplicates or has an invalid pitch key {key}")
            rows[key] = row
    return rows


def read_footage(path: Path) -> dict[tuple[int, ...], dict[str, str]]:
    clips = keyed_csv(path, MANIFEST_FIELDS)
    play_ids = set()
    for key, row in clips.items():
        play_id = UUID(row["play_id"])
        if play_id in play_ids or not row["pitcher"] or not row["batter"]:
            raise ValueError(f"{key}: duplicate play ID or missing display name")
        play_ids.add(play_id)
        if not row["mlb_url"] or not (row["mp4_url"] or row["embed_url"]):
            raise ValueError(f"{key}: an MLB clip page and an inline source are required")
        linked_id = parse_qs(urlsplit(row["mlb_url"]).query).get("playId")
        if linked_id and linked_id != [str(play_id)]:
            raise ValueError(f"{key}: the MLB link play ID does not match the manifest")
        for field in URL_FIELDS:
            if row[field]:
                url = urlsplit(row[field])
                host = url.hostname or ""
                if url.scheme != "https" or url.username or url.password or not (
                    host == "mlb.com" or host.endswith((".mlb.com", ".mlbstatic.com"))
                ):
                    raise ValueError(f"{key}: {field} must use an HTTPS MLB host")
    if len(clips) != len(CATEGORIES):
        raise ValueError(f"{path}: expected exactly three pitch keys")
    return clips


def import_tabular(path: Path, keys: list[tuple[int, ...]]) -> list[str]:
    rows = keyed_csv(path, [*PITCH_KEY, "probabilities"])
    predictions = []
    for key in keys:
        if key not in rows:
            raise ValueError(f"{path}: missing tabular prediction for {key}")
        pairs = json.loads(rows[key]["probabilities"], object_pairs_hook=lambda pairs: pairs)
        if not isinstance(pairs, list) or not all(isinstance(pair, tuple) for pair in pairs):
            raise ValueError(f"{path}: expected a probability object for {key}")
        probabilities = dict(pairs)
        if len(pairs) != len(probabilities) or not probabilities or not all(
            name in PITCH_CLASSES and type(value) in (int, float) and 0 <= value <= 1
            for name, value in probabilities.items()
        ) or not math.isclose(sum(probabilities.values()), 1, abs_tol=1e-6):
            raise ValueError(f"{path}: invalid pitch-class probabilities for {key}")
        predictions.append(compact_json(probabilities))
    return predictions


def infer_tabular(name: str, weights: Path, features_path: Path, pitches: pd.DataFrame) -> list[str]:
    from features.tabular_features import FEATURE_COLUMNS

    rids = pitches["rid"]
    columns = ["rid", "split", "eligible", "pitch_class", *FEATURE_COLUMNS]
    features = pd.read_parquet(features_path, columns=columns, filters=[("rid", "in", rids.tolist())])
    features = features.set_index("rid")
    if not features.index.is_unique or not rids.isin(features.index).all():
        raise ValueError("Tabular features must cover each selected row ID exactly once")
    features = features.loc[rids]
    if not features["eligible"].all() or not features["split"].eq("test").all() or not np.array_equal(
        features["pitch_class"].to_numpy(), pitches["pitch_class"].to_numpy(),
    ):
        raise ValueError("Tabular rows do not match the selected eligible test pitches")
    inputs = features[FEATURE_COLUMNS]
    if name == "xgb":
        from xgboost import Booster

        from models.tabular import xgb

        model = Booster()
        model.load_model(weights)
        learner = json.loads(model.save_config())["learner"]
        if (
            int(learner["learner_model_param"]["num_class"]) != len(PITCH_CLASSES)
            or learner["objective"]["name"] != "multi:softprob"
            or (model.feature_names is not None and model.feature_names != FEATURE_COLUMNS)
        ):
            raise ValueError("XGBoost weights must use the repo pitch-type classes and feature order")
        probabilities = xgb.predict_proba(model, inputs).astype(np.float64)
    else:
        import joblib

        from models.tabular import logreg

        model = joblib.load(weights)
        if (
            list(model.classes_) != list(range(len(PITCH_CLASSES)))
            or list(getattr(model, "feature_names_in_", FEATURE_COLUMNS)) != FEATURE_COLUMNS
        ):
            raise ValueError("Logistic regression weights must use the repo pitch-type classes and feature order")
        probabilities = logreg.predict_proba(model, inputs).astype(np.float64)
    if probabilities.shape != (len(inputs), len(PITCH_CLASSES)) or not np.isfinite(probabilities).all():
        raise ValueError(f"{name} weights must be a repo-format pitch-type model")
    if np.any(probabilities < 0) or not np.allclose(probabilities.sum(axis=1), 1):
        raise ValueError(f"{name} produced invalid probabilities")
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return [compact_json(dict(zip(PITCH_CLASSES, row, strict=True))) for row in probabilities]


def observed_fields(clean_path: Path, key: tuple[int, ...], clip: dict[str, str]) -> dict:
    game_pk, at_bat_number, pitch_number = key
    columns = [
        *PITCH_KEY, "game_date", "pitcher", "batter", "balls", "strikes", "inning",
        "inning_topbot", "away_team", "home_team", "sz_bot", "sz_top", "pitch_class",
        "plate_x", "plate_z", "events", "description", "bb_type",
    ]
    pa = pd.read_parquet(clean_path, columns=columns, filters=[
        ("game_pk", "=", game_pk), ("at_bat_number", "=", at_bat_number),
        ("pitch_number", "<=", pitch_number),
    ]).set_index("pitch_number").sort_index()
    if not pa.index.is_unique or pitch_number not in pa.index:
        raise ValueError(f"{key}: expected a unique pitch in the Statcast plate appearance")
    actual = pa.loc[pitch_number]
    for person in ("pitcher", "batter"):
        if int(clip[f"{person}_id"]) != int(actual[person]):
            raise ValueError(f"{key}: footage {person} ID does not match Statcast")
    history = pa.loc[pa.index < pitch_number]
    bounds = history[np.isfinite(history["sz_bot"]) & np.isfinite(history["sz_top"])
                     & (history["sz_top"] > history["sz_bot"])]
    if bounds.empty:
        raise ValueError(f"{key}: no observed pre-pitch zone bounds in this plate appearance")
    zone = bounds.iloc[-1]
    if not math.isfinite(actual.plate_x) or not math.isfinite(actual.plate_z):
        raise ValueError(f"{key}: missing Statcast location for the selected pitch")
    plotted = history[np.isfinite(history["plate_x"]) & np.isfinite(history["plate_z"])]
    result = actual.events if pd.notna(actual.events) else actual.description
    outcome = result.replace("_", " ").capitalize()
    if result == "field_out":
        outcome = FIELD_OUTS.get(actual.bb_type, outcome)
    return {
        **dict(zip(PITCH_KEY, key, strict=True)),
        "date": actual.game_date.date().isoformat(),
        "pitcher": clip["pitcher"],
        "batter": clip["batter"],
        "balls": int(actual.balls),
        "strikes": int(actual.strikes),
        "inning": int(actual.inning),
        "half": {"Top": "Top", "Bot": "Bottom"}[actual.inning_topbot],
        "away": actual.away_team,
        "home": actual.home_team,
        "sz_bot": float(zone.sz_bot),
        "sz_top": float(zone.sz_top),
        "history": compact_json([
            {"n": row.Index, "type": row.pitch_class, "x": row.plate_x, "z": row.plate_z}
            for row in plotted.itertuples()
        ]),
        "actual": actual.pitch_class,
        "plate_x": float(actual.plate_x),
        "plate_z": float(actual.plate_z),
        "outcome": outcome,
        **{field: clip[field] for field in URL_FIELDS},
    }


def tabular_predictions(args, pitches: pd.DataFrame) -> dict[str, list[str]]:
    keys = list(pitches.index)
    tabular = {}
    for name in ("xgb", "logreg"):
        prediction_file = getattr(args, f"{name}_predictions")
        weights = getattr(args, f"{name}_weights")
        if prediction_file:
            tabular[name] = import_tabular(prediction_file, keys)
        elif weights:
            tabular[name] = infer_tabular(name, weights, args.tabular_features, pitches)
    return tabular


def make_rounds(args, candidates: pd.DataFrame) -> list[dict]:
    clips = read_footage(args.manifest)
    keys = list(clips)
    missing = set(keys) - set(candidates.index)
    if missing:
        raise ValueError(f"Clip keys are not eligible 2025 Scherzer test pitches: {sorted(missing)}")
    pitches = candidates.loc[keys]
    tabular = tabular_predictions(args, pitches)

    rounds = []
    for index, key in enumerate(keys):
        clip = clips[key]
        pitch = pitches.loc[key]
        transformer = json.loads(pitch.probabilities)
        fields = observed_fields(args.clean, key, clip)
        if fields["actual"] != pitch.pitch_class or fields["actual"] not in transformer:
            raise ValueError(f"{key}: the actual pitch must match an in-scope Transformer class")
        rounds.append({
            **fields,
            "category": category_for(pitch, clip["category"]),
            "choices": compact_json(PITCH_CLASSES if tabular else list(transformer)),
            "transformer": pitch.probabilities,
            **{name: tabular[name][index] if name in tabular else "" for name in ("xgb", "logreg")},
        })
    if {row["category"] for row in rounds} != CATEGORIES:
        raise ValueError(f"Select one pitch for each category: {', '.join(sorted(CATEGORIES))}")
    return rounds


def update_rounds(args) -> list[dict]:
    rounds = keyed_csv(args.output, ROUND_FIELDS)
    if {row["category"] for row in rounds.values()} != CATEGORIES or len(rounds) != len(CATEGORIES):
        raise ValueError("Expected three existing demo rounds with one round in each category")
    pitches = pd.read_parquet(
        args.clean, columns=[*PITCH_KEY, "rid", "pitch_class"],
        filters=[
            ("pitcher", "=", SCHERZER), ("split", "=", "test"), ("game_year", "=", 2025),
            ("eligible", "=", True), ("game_pk", "in", sorted({key[0] for key in rounds})),
        ],
    ).set_index(PITCH_KEY)
    if not pitches.index.is_unique or set(rounds) - set(pitches.index):
        raise ValueError("Existing rounds must have unique eligible 2025 Scherzer test pitch keys")
    pitches = pitches.loc[list(rounds)]
    if any(pitches.at[key, "pitch_class"] != row["actual"] for key, row in rounds.items()):
        raise ValueError("An existing round's actual pitch class does not match Statcast")
    tabular = tabular_predictions(args, pitches)
    for index, row in enumerate(rounds.values()):
        for name, probabilities in tabular.items():
            row[name] = probabilities[index]
        row["choices"] = compact_json(PITCH_CLASSES)
    return list(rounds.values())


def write_csv(path: Path, fields: list[str], rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        dir=path.parent, mode="w", encoding="utf-8", newline="", delete=False,
    ) as stream:
        temporary = Path(stream.name)
        try:
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean", type=Path, required=True, help="Path to the original clean pitch parquet")
    parser.add_argument("--checkpoint", type=Path, help="Scherzer Transformer inference checkpoint")
    parser.add_argument("--manifest", type=Path, default=DEMO / "footage.csv")
    parser.add_argument("--output", type=Path, default=DEMO / "rounds.csv")
    parser.add_argument("--candidates", type=Path, help="Also write all keyed eligible 2025 predictions")
    parser.add_argument("--candidates-only", action="store_true", help="Skip the three-round export")
    parser.add_argument("--update-models", action="store_true", help="Add tabular predictions to the existing --output CSV")
    parser.add_argument("--tabular-features", type=Path, help="Tabular features built from --clean")
    for name in ("xgb", "logreg"):
        options = parser.add_mutually_exclusive_group()
        options.add_argument(f"--{name}-predictions", type=Path, help="Keyed CSV of genuine pitch-type probabilities")
        options.add_argument(f"--{name}-weights", type=Path, help="Trusted saved repo pitch-type model")
    args = parser.parse_args()
    if args.update_models:
        if not (args.xgb_weights or args.xgb_predictions or args.logreg_weights or args.logreg_predictions):
            parser.error("--update-models requires at least one tabular model input")
        if args.candidates or args.candidates_only:
            parser.error("--update-models cannot be combined with a candidate export")
    elif not args.checkpoint:
        parser.error("--checkpoint is required to export Transformer predictions")
    if args.candidates_only and not args.candidates:
        parser.error("--candidates-only requires --candidates")
    if (args.xgb_weights or args.logreg_weights) and not args.tabular_features:
        parser.error("--tabular-features is required with tabular weights")
    if args.update_models:
        rows = update_rounds(args)
        write_csv(args.output, ROUND_FIELDS, rows)
        print(f"Updated tabular predictions for {len(rows)} demo rounds in {args.output}")
        return

    torch.set_num_threads(4)
    candidates = transformer_predictions(args.clean, args.checkpoint)
    if args.candidates:
        rows = candidates.reset_index()[CANDIDATE_FIELDS].to_dict(orient="records")
        write_csv(args.candidates, CANDIDATE_FIELDS, rows)
        print(f"Wrote {len(rows)} eligible test predictions to {args.candidates}")
    if not args.candidates_only:
        rows = make_rounds(args, candidates)
        write_csv(args.output, ROUND_FIELDS, rows)
        print(f"Wrote {len(rows)} demo rounds to {args.output}")


if __name__ == "__main__":
    main()
