#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
exec .venv/bin/python colab/run_cli.py \
  --window 256 --seed 2 --epochs 3 --pitch-mix \
  --run-name all-pitchers-context-w256-seed2-3ep-pitch-mix "$@"
