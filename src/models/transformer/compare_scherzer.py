"""Run the Scherzer history experiment with your editor's Run Python File action."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
EPOCHS = 10
INCLUDE_512 = False  # Set to True to also try a longer history window.


def main() -> None:
    python = PROJECT_ROOT / ".venv" / "bin" / "python"
    if not python.is_file():
        python = Path(sys.executable)

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run_dir = PROJECT_ROOT / "results" / f"scherzer-history-{timestamp}"
    scoreboard = run_dir / "scoreboard.jsonl"
    common = [
        str(python), "-u", "src/models/transformer/train.py",
        "--pitcher", "453286", "--device", "cpu", "--seed", "1",
        "--epochs", str(EPOCHS), "--batch-size", "32", "--scoreboard", str(scoreboard),
    ]
    experiments = [
        ("baseline-256", ["--window", "256"]),
        ("context-256", ["--window", "256", "--history-context"]),
    ]
    if INCLUDE_512:
        experiments.append(("context-512", ["--window", "512", "--history-context"]))

    print(f"Saving experiment results to {run_dir}", flush=True)
    for name, options in experiments:
        print(f"\nRunning {name}", flush=True)
        subprocess.run(
            [*common, *options, "--checkpoint-dir", str(run_dir / name)],
            cwd=PROJECT_ROOT,
            check=True,
        )

    print("\nBest validation log loss (lower is better)")
    for (name, _), line in zip(experiments, scoreboard.read_text(encoding="utf-8").splitlines(), strict=True):
        print(f"  {name:<14} {json.loads(line)['log_loss']:.4f}")


if __name__ == "__main__":
    main()
