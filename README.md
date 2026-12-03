# Pitch Predictor

Predict the next baseball pitch type from the pitcher's previous pitches and the current game state.

- [Train the transformer on a GPU](docs/TRANSFORMER_GPU_TRAINING.md) with Google Colab or a CUDA-capable NVIDIA GPU.
- [Data and model design decisions](docs/DESIGN_DECISIONS.md)

## Play Beat the Pitch Model

Call three of Max Scherzer’s pitches from Game 7 of the 2025 World Series. Each round plays the matching MLB broadcast clip and compares your call with the saved predictions.

Run `python3 demo/build_standalone.py` and open `demo/build/beat-the-pitch-model.html`. The game runs from the file. Video playback uses MLB’s servers.

To serve the demo directly from its editable CSV, run `python3 -m http.server 4173 --bind 127.0.0.1 --directory demo` and open <http://127.0.0.1:4173>. Refresh the page after replacing `demo/rounds.csv`, or rebuild the standalone copy. [Round selection and model-weight instructions](demo/README.md)
