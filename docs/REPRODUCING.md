# Reproducing the results

Every number on the website comes from the steps below, run in order from the repository root. Each step reads the previous step's files, so you can stop and resume between them.

| Step | Writes |
|---|---|
| 1. Download Statcast | `data/raw/statcast_YYYY.parquet` |
| 2. Clean | `data/clean/pitches.parquet` |
| 3. Tabular features | `data/features/tabular.parquet` (about 4.6 GB) |
| 4. Baselines | rows on `results/scoreboard.jsonl` |
| 5. Logistic regression and XGBoost | `results/models/`, scoreboard rows |
| 6. Tabular predictions | `results/predictions/{logreg,xgb}.parquet` |
| 7. Transformer, on a GPU | a checkpoint in `results/checkpoints/` |
| 8. Transformer predictions | `results/predictions/transformer.parquet`, scoreboard rows |
| 9. Site data and site | `site/src/data/*.json`, the website |

`data/` and `results/` are ignored by Git. Only the site's small JSON files and the Play rounds in `demo/` are committed.

## 0. Set up

Python 3.11 or newer (we used 3.13) and a current Node.js (we used 25) for the website.

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 1. Download Statcast

Pull 2016 to 2025. 2016 is the first season with spin and extension for nearly every pitch. The default is only 2022–2025, so list the seasons. Each month is saved as it lands, so an interrupted run picks up where it stopped.

```sh
python src/data-retrieval/fetch_seasons.py --seasons 2016 2017 2018 2019 2020 2021 2022 2023 2024 2025
```

## 2. Clean

One table of real pitches in time order. Spring training and non-pitches are dropped. Seasons are split 2016–2023 train, 2024 validation, 2025 test. A pitch is only an example once its pitcher has thrown 25 earlier pitches.

```sh
python src/features/clean.py
```

## 3. Tabular features

The 195 hand-built features that logistic regression and XGBoost read. Every one uses only earlier pitches.

```sh
python src/features/tabular_features.py
```

## 4. Baselines

Five simple guesses, such as the pitcher's career mix, scored on the 2024 season.

```sh
python src/models/tabular/baselines.py
```

## 5. Logistic regression and XGBoost

Train both models on both targets. Pitch type is what the site shows, but step 6 also needs the zone models.

```sh
python src/models/tabular/train.py --model logreg --target pitch_type
python src/models/tabular/train.py --model logreg --target zone
python src/models/tabular/train.py --model xgb --target pitch_type
python src/models/tabular/train.py --model xgb --target zone
```

The settings are in `src/models/tabular/logreg.py` and `xgb.py`. Both train on a sample of the 2016–2023 pitches, and XGBoost stops once 50 rounds pass without a better validation score. XGBoost needs a lot of memory: on an 8 GB machine, run it on a high-RAM Colab runtime instead.

## 6. Tabular predictions

Each model's probabilities for every 2024 and 2025 pitch. `predict.py` picks the run with the lowest validation log loss from the scoreboard.

```sh
python src/models/tabular/predict.py --model logreg
python src/models/tabular/predict.py --model xgb
```

## 7. Transformer

Train on a GPU with the Colab notebook. See [TRANSFORMER_GPU_TRAINING.md](TRANSFORMER_GPU_TRAINING.md) for setup. The run on the site used every pitcher, a 256-pitch window with each earlier pitch's context, and seed 2. Its best epoch was 4.

```sh
python colab/run_cli.py --window 256 --seed 2 --epochs 4 --run-name all-pitchers-w256-seed2
```

History context is on by default. When the run finishes, copy `pitch_type_w256_history_context.pt` from the run's `checkpoints/` folder in Google Drive to `results/checkpoints/` here.

## 8. Transformer predictions

The same step as 6, for the transformer. It scores the checkpoint on every 2024 and 2025 pitch and logs both scores. Use `--device cuda` on an NVIDIA GPU or `--device mps` on an Apple Silicon Mac. `cpu` works but is slow.

```sh
python src/models/transformer/predict.py --checkpoint results/checkpoints/pitch_type_w256_history_context.pt --device mps
```

## 9. Site data and site

Boil the results down to the JSON the charts read, then run the site.

```sh
python src/visualization/site_data.py
cd site
npm install
npm run dev
```

The Play page's 16 rounds and their model probabilities are committed in `demo/demo.csv`. To rescore them with new models, see [demo/README.md](../demo/README.md).

## Checking your numbers

On the 2024 season, pitch type, our runs scored:

| Model | Validation log loss |
|---|---|
| Logistic regression | 1.1728 |
| XGBoost | 1.1349 |
| Transformer | 1.1375 |

Expect to land close to these, not exactly on them. The models train on random samples and GPU arithmetic isn't bit-for-bit repeatable. Two settings of the original runs also aren't recorded in the repo:

- The transformer's batch size. The notebook's default is 128.
- The XGBoost settings at the time of its run. Saved XGBoost models don't keep their training settings, so the current `xgb.py` is the best record.

The 2025 test season is held back. Score it once, at the end, with `--split test` on `baselines.py` and `train.py`. Step 8 already logs the transformer's test score.
