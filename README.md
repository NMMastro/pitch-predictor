# Pitch Predictor

Before every MLB pitch, the batter has a fraction of a second to guess what's coming. We trained three models to make that guess: logistic regression, XGBoost and a transformer. Each one reads only what was known before the pitch and gives every pitch type a probability.

A data visualization project for the University of Waterloo Data Science Club. The website in `site/` walks through the approach, the models and the results, and has a game where you call 16 real pitches against the model.

## Results

All three models were trained on 2016–2023 and scored on every one of the 717,247 eligible pitches of 2024, a season none of them trained on.

| Model | Top-1 accuracy | Top-3 accuracy | Log loss | Perplexity |
|---|---|---|---|---|
| League-wide mix (always the same guess) | 31.9% | 69.8% | 1.835 | 6.27 |
| Pitcher's last 200 pitches (best baseline) | 42.7% | 87.2% | 1.280 | 3.60 |
| Logistic regression | 47.1% | 91.3% | 1.173 | 3.23 |
| XGBoost | 49.2% | 91.9% | 1.135 | 3.11 |
| **Transformer** | **49.5%** | **92.3%** | 1.138 | 3.12 |

Lower log loss and perplexity are better. The transformer and XGBoost finish level: the transformer is slightly more accurate, and XGBoost has slightly better log loss. The difference is that XGBoost needed 195 features built by hand, and the transformer learned from raw pitch sequences.

## The task

Before each pitch, predict which of ten pitch types is coming:

| Code | Pitch | Code | Pitch |
|---|---|---|---|
| `FF` | Four-seam fastball | `CU` | Curveball (includes slow curves) |
| `SL` | Slider (includes sweepers) | `FS` | Splitter (includes forkballs) |
| `SI` | Sinker | `KC` | Knuckle curve |
| `CH` | Changeup | `SV` | Slurve |
| `FC` | Cutter | `OTHER` | Knuckleballs, eephus pitches and screwballs |

**No peeking.** Every input is something a batter could know before the pitch: the count, outs, runners, inning and score, who is pitching, batting and catching, the batter's strike zone, and every earlier pitch. Nothing about the pitch itself, its speed, spin, location or result, is allowed in.

Models are scored mainly on **log loss**. It looks at the probability a model gave the pitch that was actually thrown, so it rewards honest uncertainty and punishes confident misses. [DESIGN_DECISIONS.md](docs/DESIGN_DECISIONS.md) has the full rules.

## The data

Every pitch comes from [Statcast](https://baseballsavant.mlb.com/), MLB's pitch-tracking system, downloaded from Baseball Savant with [pybaseball](https://github.com/jldbc/pybaseball).

- **Seasons:** from 2016, the first season Statcast records spin and release extension for nearly every pitch.
- **Split by season:** 2016–2023 for training (5.3 million pitches) and 2024 for scoring. Splitting by season means no model ever sees a game from the season it's scored on.
- **Regular season and postseason only.** Spring training is dropped: pitchers try out new pitches, and lineups are full of minor leaguers.
- **25 pitches of history first.** A pitch only counts as an example once its pitcher has thrown 25 earlier pitches. A pitcher's history carries across seasons.

## The models

**Baselines.** Five guesses that need no training, like "the pitcher's mix over his last 200 pitches". A model is only worth something if it beats them.

**Logistic regression.** One weighted sum per pitch type over 195 hand-built features, trained on a 20% sample of the training pitches. It shows how far a simple, interpretable model gets.

**XGBoost.** Gradient-boosted trees over the same 195 features, trained on a 30% sample. Training stopped at 601 rounds, once the validation score stopped improving. The features fall into seven groups. About three quarters of XGBoost's gain comes from one of them: how often the pitcher throws each pitch type, measured five ways (career, last 200 pitches, against this batter's hand, in this count and in this game).

**Transformer.** No hand-built features. It reads the pitcher's last 256 pitches one by one, each with its type, location, result, speed and the situation it was thrown in, plus the current situation. It uses attention to pick out the earlier pitches that matter for this one. It has 2 layers, 4 attention heads, a width of 64 and 376,330 parameters, and was trained on every pitcher at once on a Google Colab GPU.

## The website

Built with [Astro](https://astro.build/) and [Observable Plot](https://observablehq.com/plot/).

| Page | What it covers |
|---|---|
| Overview | The project, the headline numbers and the team |
| Approach | The task, the data and the no-peeking rule |
| Models | The baselines, the hand-built features and the transformer |
| Results | Accuracy, perplexity, F1 by pitch type and confidence for every model, and how they compare with published models |
| Insights | Accuracy by count, which pitchers are predictable, and whether surprising pitches pay off |
| Play | Call 16 pitches from Max Scherzer and Shane Bieber in Game 7 of the 2025 World Series, then compare your calls with the model's |

To run it locally:

```sh
cd site
npm install
npm run dev
```

The charts read small JSON files in `site/src/data/`, which are committed, so the site runs without any of the data or models. `src/visualization/site_data.py` writes them from the results.

## Repository layout

```
src/
  data-retrieval/       download Statcast from Baseball Savant
  features/             clean the pitches, then build the features for each model
  models/tabular/       baselines, logistic regression and XGBoost: train and predict
  models/transformer/   the transformer: dataset, model, train and predict
  evaluation/           metrics and the shared scoreboard of every run
  visualization/        exports the website's JSON
site/                   the website
demo/                   the Play page's 16 rounds and the script that scores them
colab/                  runs transformer training on a Google Colab GPU
docs/                   design decisions, guides and the pipeline diagram
tests/
```

`data/` and `results/` hold downloaded data, features, models and predictions. They're too big for Git and are ignored.

## Reproducing the results

[docs/REPRODUCING.md](docs/REPRODUCING.md) walks through every step, from downloading Statcast to running the website. In short:

```sh
pip install -r requirements.txt
python src/data-retrieval/fetch_seasons.py --seasons 2016 2017 2018 2019 2020 2021 2022 2023 2024
python src/features/clean.py
python src/features/tabular_features.py
python src/models/tabular/baselines.py
python src/models/tabular/train.py --model xgb --target pitch_type   # and the others, see the guide
```

Tests run with `pytest`.

## Documentation

- [Reproduce every result](docs/REPRODUCING.md)
- [Design decisions](docs/DESIGN_DECISIONS.md): pitch classes, data scope, the split, metrics and the leakage rule
- [Train the transformer on a GPU](docs/TRANSFORMER_GPU_TRAINING.md) with Google Colab or an NVIDIA GPU
- [Pipeline diagram](docs/UML.mmd): every script and file, and how they connect
- [Play page data](demo/README.md): rescoring the game's 16 rounds

## Team

- [Alexander Ioanidis](https://www.linkedin.com/in/alexander-ioanidis-735880345/)
- [Evan Lamb](https://www.linkedin.com/in/evanlamb11/)
- [James Knowles](https://www.linkedin.com/in/james-knowles18/)
- [Nate Mastronardi](https://www.linkedin.com/in/natemastronardi/)
