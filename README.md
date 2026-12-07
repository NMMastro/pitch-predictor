# Pitch Predictor

Predict the next baseball pitch type from the pitcher's previous pitches and the current game state.

- [Reproduce every result, from raw Statcast to the website](docs/REPRODUCING.md)
- [Train the transformer on a GPU](docs/TRANSFORMER_GPU_TRAINING.md) with Google Colab or a CUDA-capable NVIDIA GPU.
- [Data and model design decisions](docs/DESIGN_DECISIONS.md)
- [Score the Play page's rounds with each model](demo/README.md)

## The website

The project site lives in `site/`, built with Astro and Observable Plot. It explains the approach, compares the models on the 2024 season, and has a game where you call 16 pitches from Game 7 of the 2025 World Series against the transformer.

```sh
cd site
npm install
npm run dev
```

The charts read JSON in `site/src/data/`, written by `python src/visualization/site_data.py`. The game's rounds come from `demo/demo.csv`.

Git ignores downloaded Statcast data, generated feature tables, model weights and run logs.
