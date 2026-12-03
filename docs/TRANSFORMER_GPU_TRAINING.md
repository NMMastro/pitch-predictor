# Train the transformer on a GPU

The examples train one model across all pitchers. Each prediction uses up to 256 previous pitches from the same pitcher. Historical context attaches the count, batter handedness, inning, outs, runners, and score from before each of those pitches.

## Prepare the data

Run the terminal commands from the repository root. Use the full cleaned dataset at `data/clean/pitches.parquet`. If you need to build it from Statcast, install the project dependencies in a virtual environment, download the seasons, and run the cleaner.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python src/data-retrieval/fetch_seasons.py --seasons 2016 2017 2018 2019 2020 2021 2022 2023 2024 2025
.venv/bin/python src/features/clean.py
```

Use the same cleaned dataset when resuming. Rebuilding it from a fresh download can change the data, and the trainer checks that the model inputs match the checkpoint.

## Google Colab from the terminal

Install the [Google Colab CLI](https://github.com/googlecolab/google-colab-cli#installation) in your local environment. Follow its sign-in prompt using the account that owns the Drive run folder.

```bash
.venv/bin/python -m pip install google-colab-cli
.venv/bin/colab new -s pitch-training --gpu T4 &&
.venv/bin/python colab/run_cli.py -s pitch-training \
  --window 256 --seed 2 --epochs 3 --run-name all-pitchers-w256-seed2
```

The launcher sends the current local training code to Colab, including local edits. It looks for `pitches.parquet` under `MyDrive/pitch-predictor/` or `MyDrive/pitch-predictor/data/clean/`, and uploads the local Parquet to the runtime if needed. Batch size 128 and historical context come from the notebook settings. Results go under `MyDrive/pitch-predictor/results/<run-name>/`. Choose a new run name for each fresh experiment.

To resume after a runtime disconnect, first check whether the session and trainer are still running. Avoid running two trainers against the same run folder.

```bash
.venv/bin/colab sessions
.venv/bin/colab ssh -s pitch-training -- pgrep -af '[t]rain.py'
```

If the session expired, recreate it with the same `colab new` command. When the session is ready and the trainer is idle, resume with the original run name and settings.

```bash
.venv/bin/python colab/run_cli.py -s pitch-training \
  --window 256 --seed 2 --epochs 3 --run-name all-pitchers-w256-seed2 --resume
```

## Compare with pitcher pitch mix

Use an idle Colab GPU session to start a separate three-epoch run. This uses the same 256-pitch window, full historical context, seed 2, and batch size 128 as the control.

```bash
.venv/bin/python colab/run_cli.py -s pitch-training-new \
  --window 256 --seed 2 --epochs 3 --pitch-mix \
  --run-name all-pitchers-context-w256-seed2-3ep-pitch-mix
```

The experiment adds 50 smoothed probabilities to the current pitch's context. Each of the ten pitch classes gets a share for career to date, last 200 pitches, this game, this count, and batter handedness. The percentages use only earlier pitches, with a league prior based on earlier dates. Add `--resume` to continue this same experiment. For a direct local training command, add `--pitch-mix` with `--pitcher 0` and use a dedicated checkpoint directory.

## Google Colab in the browser

1. Open [train_all_pitchers.ipynb](../colab/train_all_pitchers.ipynb) in Colab and select a GPU under **Runtime → Change runtime type**.
2. Put the full Parquet in `MyDrive/pitch-predictor/` or set `CLEAN_DATA` in the settings cell to its Drive path. The notebook clones the GitHub branch specified by `BRANCH`, which defaults to `main`. Set `BRANCH` to `beat-the-pitch-model` to use the branch before it is merged. Push any code changes you want the browser notebook to use.
3. Set `WINDOW = 256`, `BATCH_SIZE = 128`, `SEED = 2`, `EPOCHS = 3`, and `HISTORY_CONTEXT = True`. Set `RUN_NAME` to a new folder name and run the cells in order. To resume, use the existing folder name and set `RESUME = True`.

## Local NVIDIA GPU

Use a machine with a CUDA-capable NVIDIA GPU and compatible driver. Install the CUDA build of PyTorch for your platform in the same virtual environment as the project dependencies. The CLI can also launch Colab from a Mac, where the NVIDIA GPU is on the remote runtime. [PyTorch installation selector](https://pytorch.org/get-started/locally/)

```bash
.venv/bin/python -c 'import torch; print(torch.cuda.is_available())'
.venv/bin/python src/models/transformer/train.py \
  --device cuda --pitcher 0 --window 256 --history-context \
  --batch-size 128 --seed 2 --epochs 3 \
  --checkpoint-dir results/all-pitchers-w256-seed2/checkpoints \
  --scoreboard results/all-pitchers-w256-seed2/scoreboard.jsonl
```

The CUDA check should print `True` on the machine running training. To resume locally, add `--resume` to the same training command.

## Read results and troubleshoot

- **Resume progress.** Look for `Resuming after epoch N`. The latest `*_last.pt` checkpoint restores training state from the last completed epoch. An interrupted epoch starts again. `--epochs 3` means three total epochs, so a checkpoint after epoch 1 has two epochs left.
- **Model selection.** The other `.pt` file holds the model with the lowest 2024 validation log loss. After training, the trainer scores that model on 2025 pitches and appends the result to `scoreboard.jsonl`.
- **`503 Service Unavailable` during `colab new`.** The runtime assignment request failed before the trainer started. Check whether a T4 connects in the Colab browser UI using the same account. A GPU usage limit message identifies a quota issue. The 503 alone leaves the cause open. [Colab resource limits](https://research.google.com/colaboratory/faq.html#resource-limits)
- **CUDA out of memory.** Try a smaller batch size for a new run. The CLI reads `BATCH_SIZE` from the notebook settings. Resume requires the original training settings, including batch size.
