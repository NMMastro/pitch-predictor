# Pitch Predictor

Predict the next baseball pitch type from the pitcher's previous pitches and the current game state.

- [Train the transformer on a GPU](docs/TRANSFORMER_GPU_TRAINING.md) with Google Colab or a CUDA-capable NVIDIA GPU.
- [Data and model design decisions](docs/DESIGN_DECISIONS.md)
- [Add XGBoost and logistic regression predictions to the demo](demo/README.md#add-tabular-model-predictions)
- [Tabular model validation results](tabular_findings.pdf)

## Play Beat the Pitch Model

Call 16 pitches from Max Scherzer and Shane Bieber in Game 7 of the 2025 World Series. Each round plays the matching MLB broadcast clip and compares your call with the saved model predictions.

Run `python3 demo/build_standalone.py` and open `demo/build/goodrun.html`. The game runs from the file. Video playback uses MLB’s servers.

To serve the demo directly from its editable CSV, run `python3 -m http.server 4173 --bind 127.0.0.1 --directory demo` and open <http://127.0.0.1:4173>. Refresh the page after updating `demo/goodrun.csv`, or rebuild the standalone copy. [Round selection and model-weight instructions](demo/README.md)

The repository tracks the demo’s curated rounds, footage manifest, and local artwork. Git ignores downloaded Statcast data, generated feature tables, model weights and run logs, and the generated HTML under `demo/build/`.
