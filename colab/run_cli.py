"""Sync local training code and run the all-pitcher notebook on a Colab session."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = PROJECT_ROOT / "colab" / "train_all_pitchers.ipynb"
DATA_MARKER = "PITCH_PREDICTOR_DATA="

# SSH streams the Parquet as bytes. Only publish it after verifying the upload.
RECEIVE_DATA = """\
import hashlib
import shutil
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

target = Path(sys.argv[1])
with NamedTemporaryFile(dir=target.parent, delete=False) as staging:
    partial = Path(staging.name)
    try:
        shutil.copyfileobj(sys.stdin.buffer, staging)
        staging.flush()
        with partial.open('rb') as received:
            if hashlib.file_digest(received, 'sha256').hexdigest() != sys.argv[2]:
                raise RuntimeError('Incomplete Parquet transfer. Rerun the launcher to retry.')
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
"""


def resolve_data(cli: str, session: str, notebook_settings: str) -> str:
    """Find the full dataset in Drive or stage the local copy in this runtime."""
    local = PROJECT_ROOT / "data" / "clean" / "pitches.parquet"
    cached = None
    if local.is_file():
        with local.open("rb") as data:
            digest = hashlib.file_digest(data, "sha256").hexdigest()
        cached = f"/content/pitch-predictor-{digest[:16]}.parquet"

    probe = f"""\
{notebook_settings}

candidates = [CLEAN_DATA, DRIVE_PROJECT / 'data' / 'clean' / 'pitches.parquet']
cached_path = {cached!r}
if cached_path is not None:
    candidates.append(Path(cached_path))
found = next((str(path) for path in candidates if path.is_file()), '')
print({DATA_MARKER!r} + found)
"""
    result = subprocess.run(
        [cli, "exec", "-s", session], input=probe, text=True, capture_output=True, check=True,
    )
    markers = [line for line in result.stdout.splitlines() if line.startswith(DATA_MARKER)]
    if not markers:
        raise RuntimeError(f"Could not check the dataset in Colab.\n{result.stdout}{result.stderr}")
    found = markers[-1].removeprefix(DATA_MARKER)
    if found:
        print(f"Using Colab dataset at {found}", flush=True)
        return found
    if cached is None:
        raise FileNotFoundError(f"No Parquet file found in Drive or at {local}")

    print(f"Transferring {local.stat().st_size / 1024**2:.0f} MiB of pitch data to Colab…", flush=True)
    with local.open("rb") as data:
        subprocess.run(
            [cli, "ssh", "-s", session, "--", "python3", "-c", RECEIVE_DATA, cached, digest],
            stdin=data, check=True,
        )
    return cached


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-s", "--session", default="pitch-training", help="Existing Colab session name")
    parser.add_argument("--window", type=int, help="History length in pitches (defaults to the notebook setting)")
    parser.add_argument("--seed", type=int, help="Training seed (defaults to the notebook setting)")
    parser.add_argument("--epochs", type=int, help="Passes over the training set (defaults to the notebook setting)")
    parser.add_argument("--run-name", help="Use this folder name under Drive's pitch-predictor/results")
    parser.add_argument("--resume", action="store_true", help="Continue an existing named run to the total --epochs target")
    parser.add_argument("--pitch-mix", action="store_true", help="Add pitcher pitch-type percentages to the current context")
    parser.add_argument(
        "--no-history-context", action="store_true",
        help="Run the baseline without historical context, keeping the other notebook settings",
    )
    args = parser.parse_args()
    if args.window is not None and args.window < 1:
        parser.error("--window must be at least 1")
    if args.seed is not None and not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 4294967295")
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be at least 1")
    if args.resume and args.run_name is None:
        parser.error("--resume requires --run-name")

    local_cli = PROJECT_ROOT / ".venv" / "bin" / "colab"
    cli = str(local_cli) if local_cli.is_file() else shutil.which("colab")
    if cli is None:
        parser.error("Google Colab CLI was not found in .venv or on PATH.")

    src = PROJECT_ROOT / "src"
    directories = [src / "evaluation", src / "features", src / "models" / "transformer"]
    source_paths = [src / "models" / "__init__.py"]
    for directory in directories:
        source_paths.extend(sorted(directory.glob("*.py")))
    files = {
        path.relative_to(PROJECT_ROOT).as_posix(): path.read_text(encoding="utf-8")
        for path in source_paths
    }
    sync = f"""\
import os
from pathlib import Path
from tempfile import mkdtemp

checkout = Path(mkdtemp(prefix='pitch-predictor-', dir='/content'))
sources = {files!r}
for name, contents in sources.items():
    target = checkout / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(contents, encoding='utf-8')
os.environ['PITCH_PREDICTOR_CHECKOUT'] = str(checkout)
print(f'Synced {{len(sources)}} source files to {{checkout}}')
"""
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cells = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    if args.window is not None:
        cells[0] += f"\nWINDOW = {args.window}"
    if args.seed is not None:
        cells[0] += f"\nSEED = {args.seed}"
    if args.epochs is not None:
        cells[0] += f"\nEPOCHS = {args.epochs}"
    if args.run_name is not None:
        cells[0] += f"\nRUN_NAME = {args.run_name!r}"
    if args.resume:
        cells[0] += "\nRESUME = True"
    if args.pitch_mix:
        cells[0] += "\nPITCH_MIX = True"
    if args.no_history_context:
        cells[0] += "\nHISTORY_CONTEXT = False"
    program = "\n\n".join([sync, *cells])

    subprocess.run([cli, "drivemount", "-s", args.session], check=True)
    clean_data = resolve_data(cli, args.session, cells[0])
    subprocess.run(
        [cli, "exec", "-s", args.session, "--timeout", "0", "--env", f"PITCH_PREDICTOR_CLEAN_DATA={clean_data}"],
        input=program, text=True, check=True,
    )


if __name__ == "__main__":
    main()
