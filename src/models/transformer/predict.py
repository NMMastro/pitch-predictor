"""Score a trained transformer checkpoint on every val and test pitch, and log it.

Input:  a checkpoint train.py saved (results/checkpoints/pitch_type_w*.pt) and
        data/clean/pitches.parquet.
Output: results/predictions/transformer.parquet, one row per eligible val and
        test pitch in rid order (rid, split, pitch_class, prob_type_*), and one
        val and one test row on results/scoreboard.jsonl.

The tabular models have the same step in models/tabular/predict.py. The site
and the demo read the parquet, so nothing after this loads the model.

Usage:
    python src/models/transformer/predict.py --checkpoint results/checkpoints/pitch_type_w256_history_context.pt
    python src/models/transformer/predict.py --checkpoint ... --device mps --no-log
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation import log_run  # noqa: E402
from features.schema import CLEAN_PATH, PITCH_CLASSES  # noqa: E402
from models.transformer.config import ModelConfig, TrainConfig  # noqa: E402
from models.transformer.dataset import load_splits, make_loaders  # noqa: E402
from models.transformer.train import SCOREBOARD, restrict, score, to_device  # noqa: E402
from models.transformer.transformer import build_model  # noqa: E402

OUT = Path("results/predictions/transformer.parquet")


@torch.no_grad()
def predict_proba(model: torch.nn.Module, loader) -> np.ndarray:
    """train.predict_proba, but the float64 softmax runs on the CPU: Apple's MPS has no float64."""
    model.eval()
    device = next(model.parameters()).device
    return torch.cat([torch.softmax(model(to_device(batch, device)).cpu().double(), dim=-1)
                      for batch in loader]).numpy()


def run(checkpoint: Path, clean: Path, device: str, batch_size: int, log: bool) -> None:
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = ModelConfig(**saved["model_config"])
    classes = saved["train_classes"]

    # Every pitcher, built the way the checkpoint was trained.
    splits = load_splits(clean, None, saved["window"], history_context=config.history_context,
                         pitch_mix=bool(config.n_pitch_mix))
    model = build_model(splits, config)
    if model.config != config or splits.train_classes != classes:
        raise ValueError(f"{checkpoint} was trained on different data than {clean}")
    model.load_state_dict(saved["state_dict"])
    model.to(device)

    _, val_loader, test_loader = make_loaders(splits, TrainConfig(batch_size=batch_size, device=device))
    parts = []
    for name, loader in (("val", val_loader), ("test", test_loader)):
        split = getattr(splits, name)
        proba = predict_proba(model, loader)
        metrics = score(split.labels, proba, classes)
        print(f"{name}: {len(split):,} pitches  log loss {metrics['log_loss']:.4f}  "
              f"accuracy {metrics['accuracy']:.3f}  top2 {metrics['top2_accuracy']:.3f}")
        if log:
            log_run(SCOREBOARD, metrics, model="transformer", target="pitch_type", split=name,
                    features_version="sequence_features@shifted-codes+pad-mask", pitcher=0,
                    classes=[PITCH_CLASSES[i] for i in classes], window=splits.window,
                    history_context=config.history_context, pitch_mix=bool(config.n_pitch_mix),
                    epoch=saved.get("epoch"), model_path=str(checkpoint), scored_from=str(OUT))

        # Every class gets a column; ones the model never trained on stay at 0.
        full = np.zeros((len(proba), len(PITCH_CLASSES)), dtype=np.float32)
        full[:, classes] = restrict(proba, classes)
        frame = pd.DataFrame(full, columns=[f"prob_type_{c}" for c in PITCH_CLASSES])
        frame.insert(0, "pitch_class", pd.Categorical([PITCH_CLASSES[i] for i in split.labels], categories=PITCH_CLASSES))
        frame.insert(0, "split", name)
        frame.insert(0, "rid", splits.table["rid"].to_numpy()[split.rows])
        parts.append(frame)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(parts, ignore_index=True).sort_values("rid").to_parquet(OUT, index=False)
    print(f"wrote {OUT}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--clean", type=Path, default=CLEAN_PATH)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--no-log", action="store_true", help="skip the scoreboard rows")
    args = parser.parse_args()
    run(args.checkpoint, args.clean, args.device, args.batch_size, not args.no_log)


if __name__ == "__main__":
    main()
