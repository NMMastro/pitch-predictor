# Beat the Pitch Model data

`goodrun.csv` contains 16 pitches by Max Scherzer and Shane Bieber from Game 7 of the 2025 World Series. The ordered `footage.csv` manifest records the Statcast pitch key, MLB player IDs, names, play ID, public clip page, and inline source for each round. The exporter checks each pitch against the eligible 2025 test split and confirms the player IDs against Statcast.

The CSV stores the pre-pitch score, bases, and outs, along with the strike-zone outline and the measured locations of earlier pitches from the same plate appearance. The target pitch location and result are reveal fields. Build the standalone version with `python3 demo/build_standalone.py` and open `demo/build/goodrun.html`.

## Rescore the current rounds

Use the best checkpoint from `all-pitchers-context-w256-seed2-3ep`, selected at epoch 3. The exporter reconstructs the all-pitcher feature encoding and scores the matched 2025 pitches using their 256-pitch histories with full context.

```sh
PITCH_CLEAN=data/clean/pitches.parquet
python demo/export_rounds.py --update-transformer --clean "$PITCH_CLEAN" \
  --checkpoint /path/to/pitch_type_w256_history_context.pt
```

This updates the Transformer probabilities, pitch choices, and round categories in `goodrun.csv`. The saved probabilities cover all ten pitch types. To refresh only the pre-pitch context, run `python demo/export_rounds.py --clean "$PITCH_CLEAN" --update-context`.

## Add tabular model predictions

The `xgb` and `logreg` columns hold the tabular model probabilities. From the repository root, use the project environment with `requirements.txt` installed. Build the tabular features and train either or both pitch-type models. Each training run prints the path of its saved weights under `results/models/`.

```sh
PITCH_CLEAN=data/clean/pitches.parquet
python src/features/tabular_features.py --clean "$PITCH_CLEAN" --out data/features/tabular.parquet
python src/models/tabular/train.py --model xgb --target pitch_type
python src/models/tabular/train.py --model logreg --target pitch_type
```

Use `--update-models` to score the existing rounds with the fitted XGBoost `.ubj` or trusted logistic-regression `.joblib` file. Replace the example filenames with the saved paths. The exporter joins the feature rows by Statcast row ID and preserves the other models' predictions.

```sh
python demo/export_rounds.py --update-models --clean "$PITCH_CLEAN" \
  --tabular-features data/features/tabular.parquet \
  --xgb-weights results/models/your_xgb_pitch_type.ubj \
  --logreg-weights results/models/your_logreg_pitch_type.joblib
```

You can omit either weights flag to add the models one at a time. For existing per-pitch predictions, use `--xgb-predictions` and/or `--logreg-predictions` with a CSV containing `game_pk,at_bat_number,pitch_number,probabilities`. Each probabilities cell contains a JSON object keyed by repo pitch code. Include each pitch selected in the footage manifest and use probability values on the 0–1 scale that sum to 1.

Rebuild the standalone HTML after updating `goodrun.csv`. Keep the feature table, fitted weights, and any intermediate prediction CSVs under `data/` or `results/`.

## Build a separate three-round Scherzer demo

Use a checkpoint trained only on Max Scherzer and a separate footage manifest with the same columns as `footage.csv`. Select three eligible 2025 Scherzer pitches, one each for `correct`, `close`, and `confident_wrong`. A close call has a gap of at most 0.05 between the top two probabilities. A confident miss has an incorrect top prediction of at least 0.65. To find candidates, run the exporter with `--candidates-only --candidates results/demo/scherzer_candidates.csv` along with `--clean` and `--checkpoint`.

```sh
PITCH_CLEAN=data/clean/pitches.parquet
python demo/export_rounds.py --clean "$PITCH_CLEAN" \
  --checkpoint /path/to/scherzer_checkpoint.pt \
  --manifest results/demo/scherzer_footage.csv --output results/demo/scherzer_rounds.csv
python demo/build_standalone.py --rounds results/demo/scherzer_rounds.csv \
  --output demo/build/scherzer.html
```
