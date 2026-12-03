# Beat the Pitch Model data

`rounds.csv` contains three 2025 World Series Game 7 pitches by Max Scherzer. The ordered `footage.csv` manifest records the Statcast pitch key, MLB player IDs, names, play ID, public clip page, and inline source for each round. The exporter checks each pitch against the eligible 2025 test split and confirms the player IDs against Statcast.

The strike-zone outline takes its measurements from the latest earlier pitch in the same plate appearance with valid bounds. The display history shows earlier pitches from that plate appearance with measured locations. The target pitch location and result are reveal fields.

## Rebuild the rounds

Run from the repository root with the dependencies in `requirements.txt`. Set these paths to the original clean parquet and the November 29, 2026 Scherzer context-256 inference checkpoint. This checkpoint was selected at epoch 7. The exporter runs the saved Transformer on the 2025 test split and applies the repo’s standard restriction to the pitch types seen in Scherzer’s training data.

```sh
PITCH_CLEAN=data/clean/pitches.parquet
PITCH_CHECKPOINT=results/scherzer-history-20261129-170740-767769/context-256/pitch_type_w256_history_context.pt

python demo/export_rounds.py --clean "$PITCH_CLEAN" --checkpoint "$PITCH_CHECKPOINT"
```

Use `--manifest path/to/footage.csv` or `--output path/to/rounds.csv` to override the defaults. To look for replacement pitches, add `--candidates /tmp/pitch-candidates.csv --candidates-only`. The candidate file includes the actual pitch, top prediction, top probability, and top-two gap. A correct round requires the top class to match the actual pitch. A close round has a top-two gap of at most 0.05. A high-confidence miss has an incorrect top class with probability of at least 0.65. Each export needs one round of each category. A round can explicitly use the close category when it also meets the correct criterion.

## Add fitted tabular models

Once genuine pitch-type weights are available, build the tabular features from the same clean parquet. Then use `--update-models` to add the fitted XGBoost `.ubj` or trusted logistic-regression `.joblib` file to the existing rounds CSV. The exporter joins the feature rows by Statcast row ID and preserves the existing round content and any other model's predictions.

```sh
python src/features/tabular_features.py --clean "$PITCH_CLEAN" --out data/features/tabular.parquet
python demo/export_rounds.py --update-models --clean "$PITCH_CLEAN" \
  --tabular-features data/features/tabular.parquet \
  --xgb-weights results/models/your_xgb_pitch_type.ubj \
  --logreg-weights results/models/your_logreg_pitch_type.joblib
```

You can omit either weights flag to add the models one at a time. For existing per-pitch predictions, use `--xgb-predictions` and/or `--logreg-predictions` with a CSV containing `game_pk,at_bat_number,pitch_number,probabilities`. Each probabilities cell contains a JSON object keyed by repo pitch code. Include each pitch selected in the footage manifest and use probability values on the 0–1 scale that sum to 1. The three-round CSV uses the ten repository pitch choices once any tabular prediction is available. The Transformer’s exported probabilities continue to cover its five Scherzer classes.
