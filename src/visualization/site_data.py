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
from functools import cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from evaluation import load_scoreboard  # noqa: E402
from features.schema import PITCH_CLASSES  # noqa: E402
from models.tabular.train import RESULTS  # noqa: E402
from visualization.data import PITCH_NAMES, Inputs, rank, read_predictions  # noqa: E402

OUT_DIR = Path(__file__).resolve().parents[2] / "site" / "src" / "data"

NAMES = {
    "baseline_league": "League-wide mix",
    "baseline_pitcher_career": "Pitcher's career mix",
    "baseline_pitcher_count": "Pitcher's mix in this count",
    "baseline_pitcher_vs_hand": "Pitcher's mix vs this hand",
    "baseline_pitcher_last200": "Pitcher's last 200 pitches",
    "logreg": "Logistic regression",
    "xgb": "XGBoost",
    "transformer": "Transformer",
}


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
                "top1": round(row.accuracy, 6),
                "top2": round(row.top2_accuracy, 6),
                "top3": round(top3[row.model], 6),
                "log_loss": round(row.log_loss, 6),
                "perplexity": round(math.exp(row.log_loss), 4),  # exp(log loss); 6 places elsewhere, so the site rounds once
            }
            for row in best.itertuples()
        ],
    }


COMPARED = {"xgb": "XGBoost", "transformer": "Transformer"}   # the two models drawn side by side


@cache
def model_predictions() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Each compared model's 2024 probabilities (PITCH_CLASSES order) and actual classes, same pitches in the same order."""
    out = {}
    for model in COMPARED:
        rows = read_predictions(model).sort_values("rid")
        out[model] = (rows[[f"prob_type_{c}" for c in PITCH_CLASSES]].to_numpy(), rows["pitch_class"].astype(str).to_numpy())
    if not np.array_equal(out["xgb"][1], out["transformer"][1]):
        raise ValueError("the two prediction files cover different pitches")
    return out


@cache
def pitches() -> pd.DataFrame:
    """The 2024 pitches in model_predictions() order, with whether each compared model's top-1 call was right."""
    p = read_predictions("xgb").sort_values("rid").reset_index(drop=True)
    for model, (proba, y) in model_predictions().items():
        p[model] = np.asarray(PITCH_CLASSES, dtype=object)[proba.argmax(axis=1)] == y
    return p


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


def by_count() -> dict:
    """Per ball-strike count: each model's top-1 and top-2 accuracy."""
    p = pitches()
    hits = {}
    for model, (proba, y) in model_predictions().items():
        r = rank(proba, y, PITCH_CLASSES)
        hits[f"{model}_top1"], hits[f"{model}_top2"] = r <= 1, r <= 2
    g = pd.DataFrame(hits).groupby([p["balls"].to_numpy(), p["strikes"].to_numpy()])
    accuracy, n = g.mean(), g.size()
    return {
        "season": 2024, "pitches": len(p),
        "counts": [{"balls": int(b), "strikes": int(s), "n": int(n[b, s]),
                    **{m: {k: round(float(accuracy.loc[(b, s), f"{m}_{k}"]), 4) for k in ("top1", "top2")}
                       for m in COMPARED}}
                   for b, s in accuracy.index],
    }


MIN_PITCHER_PITCHES = 1000   # pitchers with fewer 2024 pitches are left off the pitcher chart


def pitchers() -> dict:
    """Per pitcher: each model's top-1 accuracy, and how often he throws his most common pitch type."""
    p = pitches()
    mix = pd.crosstab(p["pitcher"], p["pitch_class"].astype(str))
    out = p.groupby("pitcher").agg(name=("player_name", "first"), n=("xgb", "size"),
                                   **{m: (m, "mean") for m in COMPARED})
    out["main_share"] = mix.max(axis=1) / mix.sum(axis=1)
    out["main"] = mix.idxmax(axis=1).map(PITCH_NAMES)
    out = out[out["n"] >= MIN_PITCHER_PITCHES]
    return {
        "season": 2024, "min_pitches": MIN_PITCHER_PITCHES,
        "pitchers": [{"name": " ".join(reversed(str(r.name).split(", "))), "n": int(r.n), "main": r.main,
                      "main_share": round(r.main_share, 4), **{m: round(getattr(r, m), 4) for m in COMPARED}}
                     for r in out.itertuples()],
    }


SURPRISE_BINS = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
MIN_BIN_SWINGS = 500   # bins with fewer swings are too noisy to plot
SWINGS = ["swinging_strike", "swinging_strike_blocked", "foul", "foul_tip", "foul_bunt", "missed_bunt", "hit_into_play"]
WHIFFS = ["swinging_strike", "swinging_strike_blocked", "foul_tip", "missed_bunt"]
SITUATIONS = {"batter": "Batter ahead", "even": "Even count", "pitcher": "Pitcher ahead"}


def surprise() -> dict:
    """Whiff rate on swings, by each model's probability for the pitch actually thrown and by who leads the count."""
    p = pitches()
    swung = p["description"].isin(SWINGS).to_numpy()
    b, s_ = p["balls"].to_numpy(), p["strikes"].to_numpy()
    situation = np.select([s_ > b, s_ == b], ["pitcher", "even"], "batter")
    out = {"season": 2024, "swings": int(swung.sum()), "min_swings": MIN_BIN_SWINGS,
           "situations": [{"id": k, "name": v} for k, v in SITUATIONS.items()], "models": []}
    for model, (proba, y) in model_predictions().items():
        column = pd.Series(range(len(PITCH_CLASSES)), index=PITCH_CLASSES)[y].to_numpy()
        expected = proba[np.arange(len(y)), column]   # the model's probability for the pitch thrown
        df = pd.DataFrame({"bin": pd.cut(expected, SURPRISE_BINS, labels=False), "situation": situation,
                           "expected": expected, "whiff": p["description"].isin(WHIFFS).to_numpy()})[swung]
        g = df.groupby(["situation", "bin"]).agg(expected=("expected", "mean"), whiff=("whiff", "mean"), n=("whiff", "size"))
        g = g[g["n"] >= MIN_BIN_SWINGS]
        out["models"].append({"id": model, "name": COMPARED[model], "bins": [
            {"situation": sit, "low": SURPRISE_BINS[int(i)], "high": SURPRISE_BINS[int(i) + 1],
             "expected": round(r.expected, 4), "whiff": round(r.whiff, 4), "n": int(r.n)}
            for (sit, i), r in zip(g.index, g.itertuples())]})
    return out


GROUP_NAMES = {   # tabular feature groups, as the Models page names them
    "game_state": "Game state", "pitcher_types": "Pitcher's pitch-type mix", "pitcher_zones": "Pitcher's location mix",
    "batter_mix": "How this batter gets pitched", "previous_pitches": "His last few pitches",
    "at_bat": "This at-bat so far", "workload": "Workload",
}
TRANSFORMER_CHECKPOINT = RESULTS / "checkpoints" / "pitch_type_w256_history_context.pt"


def models() -> dict:
    """How the three models are built: XGBoost's total gain per feature group, and each model's size."""
    import torch
    from features.tabular_features import FEATURE_GROUPS
    runs = Inputs().scoreboard.set_index(["model", "target"])
    gain = pd.Series(Inputs().booster("pitch_type").get_score(importance_type="total_gain"))
    group_of = {c: g for g, cols in FEATURE_GROUPS.items() for c in cols}
    share = gain.groupby(gain.index.map(group_of)).sum().pipe(lambda s: s / s.sum()).sort_values(ascending=False)
    checkpoint = torch.load(TRANSFORMER_CHECKPOINT, map_location="cpu", weights_only=False)
    config = checkpoint["model_config"]
    return {
        "train_seasons": "2016–2023",
        "train_pitches": int(pd.read_parquet(Path("data/features/tabular.parquet"), columns=["split", "eligible"])
                             .query("split == 'train' and eligible").shape[0]),
        "features": len(group_of),
        "groups": [{"id": g, "name": GROUP_NAMES[g], "features": len(FEATURE_GROUPS[g]), "share": round(s, 4)}
                   for g, s in share.items()],
        "xgb": {"rounds": int(runs.loc[("xgb", "pitch_type"), "best_iteration"]) + 1},
        "transformer": {"window": config["window"], "layers": config["n_layers"],
                        "heads": config["n_heads"], "width": config["d_model"],
                        "params": sum(t.numel() for t in checkpoint["state_dict"].values())},
    }


DEMO_ROUNDS = Path("demo/demo.csv")   # 16 pitches from Game 7 of the 2025 World Series, with the models' probabilities


def play() -> dict:
    """The Play page's rounds: each pitch's pre-pitch situation, its clip, and every model's and baseline's probabilities."""
    from features.schema import PITCH_KEY
    from models.tabular.baselines import PITCHER_SLICES, league_mix, mix_columns, pitcher_mix

    demo = pd.read_csv(DEMO_ROUNDS, keep_default_na=False)
    keys = list(demo[PITCH_KEY].itertuples(index=False, name=None))
    clean = pd.read_parquet(Path("data/clean/pitches.parquet"), columns=[*PITCH_KEY, "rid", "stand", "pitch_class"],
                            filters=[("game_pk", "in", sorted({k[0] for k in keys}))]).set_index(PITCH_KEY).loc[keys]
    mixes = [c for s in PITCHER_SLICES.values() for c in mix_columns("pitch_type", s)]
    table = pd.read_parquet(Path("data/features/tabular.parquet"), columns=["rid", "pitch_class", *mixes],
                            filters=[("rid", "in", clean["rid"].tolist())]).set_index("rid").loc[clean["rid"]]
    if list(table["pitch_class"]) != list(demo["actual"]) or list(clean["pitch_class"]) != list(demo["actual"]):
        raise ValueError("the demo rounds and the feature table disagree on the pitches thrown")
    train = pd.read_parquet(Path("data/features/tabular.parquet"), columns=["pitch_class"],
                            filters=[("split", "=", "train"), ("eligible", "=", True)])["pitch_class"]

    # Baselines read the same pre-pitch mixes they are scored on in Results.
    baselines = {"baseline_league": np.tile(league_mix(train.to_numpy(), PITCH_CLASSES), (len(demo), 1))}
    for name, slice_name in PITCHER_SLICES.items():
        baselines[f"baseline_{name}"] = pitcher_mix(table.reset_index(), "pitch_type", slice_name)

    def probs(values) -> dict[str, float]:
        return {c: round(float(p), 4) for c, p in zip(PITCH_CLASSES, values, strict=True)}

    rounds = []
    for i, row in enumerate(demo.itertuples()):
        models = {m: json.loads(getattr(row, m)) for m in ("transformer", "xgb", "logreg")}
        rounds.append({
            "pitcher": row.pitcher, "batter": row.batter, "bats": clean["stand"].iloc[i],
            "inning": row.inning, "half": row.half, "balls": row.balls, "strikes": row.strikes, "outs": row.outs_when_up,
            "score": {"away": row.away_score, "home": row.home_score}, "bases": [row.on_1b, row.on_2b, row.on_3b],
            "zone": {"top": round(row.sz_top, 3), "bottom": round(row.sz_bot, 3)},
            "pitch": row.pitch_number,
            "history": [{**h, "x": round(h["x"], 3), "z": round(h["z"], 3)} for h in json.loads(row.history)],
            "actual": row.actual, "x": round(row.plate_x, 3), "z": round(row.plate_z, 3), "outcome": row.outcome,
            "clip": {"mp4": row.mp4_url, "embed": row.embed_url, "mlb": row.mlb_url},
            "predictions": {**{m: probs([p.get(c, 0) for c in PITCH_CLASSES]) for m, p in models.items()},
                            **{b: probs(p[i]) for b, p in baselines.items()}},
        })
    order = ["transformer", "xgb", "logreg", *baselines]
    return {
        "game": {"name": "Game 7 of the 2025 World Series", "date": demo["date"].iloc[0],
                 "away": demo["away"].iloc[0], "home": demo["home"].iloc[0]},
        "names": PITCH_NAMES,
        "predictors": [{"id": m, "name": NAMES[m], "kind": kind(m)} for m in order],
        "rounds": rounds,
    }


EXPORTS = {"scoreboard": scoreboard, "per_type": per_type, "calibration": calibration, "by_count": by_count,
           "pitchers": pitchers, "surprise": surprise, "models": models, "play": play}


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
