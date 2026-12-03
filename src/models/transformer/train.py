"""Train the pitch-type transformer and score it against a baseline.

One run: build the arrays, fit the model on 2016-2023, pick the epoch with the
best validation log loss, and score that checkpoint. Every run appends a row to
``results/scoreboard.jsonl`` through ``evaluation.log_run``, so runs stay
comparable.

The baseline matters more than it sounds. Predicting the training pitch mix for
every pitch, ignoring all features, is already a decent model of a pitcher --
Scherzer throws a fastball about half the time. A transformer that does not
clearly beat that has learned nothing, and it is easy to build one that looks
fine by accuracy alone while doing exactly as well as the baseline.

Scoring follows DESIGN_DECISIONS.md "v1 scope": the head stays ten-wide,
but metrics are computed over only the classes the pitcher actually throws, by
slicing those columns out and renormalising.

Usage:
    python src/models/transformer/train.py                        # Scherzer, window 64
    python src/models/transformer/train.py --epochs 20 --window 400
    python src/models/transformer/train.py --window 512 --history-context
    python src/models/transformer/train.py --pitcher 0            # every pitcher (slow)
    python src/models/transformer/train.py --epochs 3 --resume   # continue with the original settings
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation import evaluate, log_run  # noqa: E402
from features.schema import CLEAN_PATH, PITCH_CLASSES  # noqa: E402
from models.transformer.checkpoint import RESUME_VERSION, atomic_save, capture_rng, dataset_digest, restore_rng  # noqa: E402
from models.transformer.config import SCHERZER, ModelConfig, TrainConfig  # noqa: E402
from models.transformer.dataset import load_splits, make_loaders  # noqa: E402
from models.transformer.transformer import build_model, count_parameters  # noqa: E402

SCOREBOARD = Path("results/scoreboard.jsonl")
CHECKPOINT_DIR = Path("results/checkpoints")


# ==============================================================================
# TRAINING AND INFERENCE
# ==============================================================================

def train_one_epoch(
    model: nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    config: TrainConfig,
) -> float:
    """One pass over the training data. Returns the mean loss per example.

    The standard PyTorch training step, in order: zero the gradients, run the
    forward pass, compute the loss, backpropagate, optionally clip, then step.
    Getting the order wrong usually still runs -- it just does not learn, which
    is why ``tests/models/transformer/test_train.py`` checks that the loss actually falls.

    Parameters
    ----------
    model:
        The :class:`~models.transformer.transformer.PitchTransformer`. Its forward takes the
        whole batch dict and returns ``(B, n_classes)`` logits.
    loader:
        Yields batch dicts with ``y`` holding the labels.
    criterion:
        ``nn.CrossEntropyLoss``, which expects logits and integer labels.
    config:
        ``config.grad_clip`` is the maximum gradient norm, or None.

    Returns
    -------
    float
        Mean loss per example over the epoch. Weight each batch by its size,
        because the last batch is usually smaller than the rest.
    """
    # Enable training behavior such as dropout.
    model.train()

    # Track loss and example counts across all batches in this epoch.
    device = torch.device(config.device)
    total_loss = torch.zeros((), dtype=torch.float64, device=device)
    total_examples = 0

    for batch in loader:
        batch = to_device(batch, device)

        # Clear gradients from the previous batch.
        optimizer.zero_grad()

        # Predict pitch-class scores using the whole batch dictionary.
        logits = model(batch)

        # Compare predictions with the labels, then calculate gradients.
        loss = criterion(logits, batch["y"])
        loss.backward()

        # Limit the gradient norm when clipping is enabled.
        if config.grad_clip is not None:
            nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)

        # Update the model's weights using the gradients.
        optimizer.step()

        # Weight each batch's mean loss by its number of examples.
        batch_size = len(batch["y"])
        # Keep the running total on device. Calling .item() here would make
        # the CPU wait for the GPU on every batch.
        total_loss.add_(loss.detach(), alpha=batch_size)
        total_examples += batch_size

    # Return the mean loss per example as a Python number.
    return total_loss.item() / total_examples


@torch.no_grad()
def predict_proba(model: nn.Module, loader) -> np.ndarray:
    """Class probabilities for every row of ``loader``, in loader order.

    Inference, not training: the model goes into eval mode so dropout is off,
    and no gradients are needed. The head returns logits, so this is where the
    softmax happens -- exactly once, because ``evaluation.evaluate`` rejects
    anything whose rows do not sum to 1.

    Returns
    -------
    np.ndarray
        ``(n_rows, n_classes)`` float64, each row summing to 1. Row order must
        match the loader's, or the predictions will be scored against the wrong
        labels; the val and test loaders do not shuffle, for this reason.
    """
    # Disable training behavior such as dropout. The decorator above already
    # prevents PyTorch from building gradient graphs during inference.
    model.eval()

    # Save each batch so their original loader order is preserved.
    probability_batches = []

    device = next(model.parameters()).device

    for batch in loader:
        batch = to_device(batch, device)

        # Use float64 for precise probability sums, then normalize over classes.
        logits = model(batch).double()
        probabilities = torch.softmax(logits, dim=-1)
        probability_batches.append(probabilities.cpu())

    # Join the batches into (n_rows, n_classes) and return a NumPy array.
    probabilities = torch.cat(probability_batches, dim=0)
    return probabilities.numpy()


def to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    """Move every tensor in a batch dict to ``device`` (a no-op on CPU)."""
    return {key: value.to(device, non_blocking=device.type == "cuda") for key, value in batch.items()}


# ==============================================================================
# RUN: BASELINE, TRAINING LOOP, SCORING
# ==============================================================================

def set_seed(seed: int) -> None:
    """Seed every generator a run touches, so two runs of a config match."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def restrict(proba: np.ndarray, classes: list[int]) -> np.ndarray:
    """Keep only ``classes``' columns and renormalise the rows.

    The head predicts all ten classes, but a single pitcher
    throws about five, so macro metrics over ten would be dragged down by
    classes that cannot occur. Whatever probability the model put on those is
    redistributed proportionally rather than dropped.
    """
    kept = proba[:, classes]
    totals = kept.sum(axis=1, keepdims=True)
    return kept / np.where(totals > 0, totals, 1.0)


def score(y: np.ndarray, proba: np.ndarray, classes: list[int]) -> dict:
    """Score predictions over the restricted label set.

    ``y`` holds indices into :data:`~features.schema.PITCH_CLASSES`; ``evaluate``
    wants the class values themselves, so they are mapped to names here.
    """
    names = [PITCH_CLASSES[i] for i in classes]
    keep = np.isin(y, classes)
    if not keep.all():
        unexpected = sorted({PITCH_CLASSES[i] for i in y[~keep]})
        print(f"  dropping {int((~keep).sum())} rows of classes unseen in train: {unexpected}")
    return evaluate([PITCH_CLASSES[i] for i in y[keep]], restrict(proba, classes)[keep], names)


def baseline_proba(class_counts: np.ndarray, n_rows: int) -> np.ndarray:
    """The training pitch mix, predicted for every row. The bar to beat."""
    mix = class_counts / class_counts.sum()
    return np.tile(mix, (n_rows, 1))


def run(
    splits, model_config: ModelConfig, train_config: TrainConfig,
    *, checkpoint_dir: Path = CHECKPOINT_DIR, resume: bool = False,
) -> dict:
    """Train, keep the best epoch by validation log loss, and score it."""
    if train_config.epochs < 1:
        raise ValueError("--epochs must be at least 1")
    set_seed(train_config.seed)
    train_loader, val_loader, test_loader = make_loaders(splits, train_config)

    # The baseline first: it needs no model, and it is the number every epoch
    # below is judged against.
    y_val = splits.val.labels
    classes = splits.train_classes
    base = score(y_val, baseline_proba(splits.class_counts, len(y_val)), classes)
    print(f"baseline (train pitch mix)  val log loss {base['log_loss']:.4f}  "
          f"accuracy {base['accuracy']:.3f}\n")

    device = torch.device(train_config.device)
    model = build_model(splits, model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=train_config.lr, weight_decay=train_config.weight_decay
    )
    criterion = nn.CrossEntropyLoss()
    print(f"{count_parameters(model):,} trainable parameters on {next(model.parameters()).device}\n")

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_history_context" if model.config.history_context else ""
    if model.config.n_pitch_mix:
        suffix += "_pitch_mix"
    stem = f"pitch_type_w{splits.window}{suffix}"
    checkpoint = checkpoint_dir / f"{stem}.pt"
    latest = checkpoint_dir / f"{stem}_last.pt"
    saved_config = asdict(model.config)
    if not model.config.n_pitch_mix:
        # Preserve the settings of any no-mix runs already on Drive.
        saved_config.pop("n_pitch_mix")
    inference_metadata = {
        "model_config": saved_config,
        "train_classes": classes,
        "window": splits.window,
    }
    settings = {
        **inference_metadata,
        "training": {key: value for key, value in asdict(train_config).items() if key != "epochs"},
        "dataset": dataset_digest(splits),
    }
    best = {"log_loss": float("inf"), "epoch": -1}
    best_weights = {}
    completed_epoch = 0
    if resume and latest.is_file():
        saved = torch.load(latest, map_location="cpu", weights_only=True)
        if saved.get("version") != RESUME_VERSION:
            raise ValueError(f"Unsupported resume checkpoint format: {latest}")
        if saved["settings"] != settings:
            mismatches = [key for key, value in settings.items() if saved["settings"].get(key) != value]
            raise ValueError(f"Resume settings differ from the saved run: {', '.join(mismatches)}")
        completed_epoch = saved["epoch"]
        if train_config.epochs < completed_epoch:
            raise ValueError(f"--epochs is the total target and must be at least {completed_epoch}")
        model.load_state_dict(saved["state_dict"])
        optimizer.load_state_dict(saved["optimizer"])
        best, best_weights = saved["best"], saved["best_weights"]
        restore_rng(saved["rng"], device)
        del saved
        print(f"Resuming after epoch {completed_epoch} from {latest}\n")
    elif resume:
        if any(checkpoint_dir.glob("*.pt")):
            raise FileNotFoundError(
                f"No matching resume checkpoint at {latest}. A weights-only checkpoint cannot resume training."
            )
        print("No epoch completed in this run. Starting at epoch 1.\n")

    for epoch in range(completed_epoch + 1, train_config.epochs + 1):
        start = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, train_config)
        val = score(y_val, predict_proba(model, val_loader), classes)

        improved = val["log_loss"] < best["log_loss"]
        current_weights = model.state_dict()
        if improved:
            best = {**val, "epoch": epoch}
            best_weights = {key: tensor.detach().to("cpu", copy=True) for key, tensor in current_weights.items()}
        # The resume file commits the epoch and its best weights together, so
        # an interruption between writes cannot lose the best epoch.
        atomic_save({
            "version": RESUME_VERSION,
            "settings": settings,
            "epoch": epoch,
            "state_dict": best_weights if improved else current_weights,
            "optimizer": optimizer.state_dict(),
            "rng": capture_rng(device),
            "best": best,
            "best_weights": best_weights,
        }, latest)
        if improved:
            atomic_save({**inference_metadata, "state_dict": best_weights, "epoch": best["epoch"]}, checkpoint)
        flag = "  <- best" if improved else ""

        print(f"epoch {epoch:3d}  train {train_loss:.4f}  val {val['log_loss']:.4f}  "
              f"acc {val['accuracy']:.3f}  top2 {val['top2_accuracy']:.3f}  "
              f"{time.time() - start:.0f}s{flag}")

    if best["epoch"] < 0:
        raise RuntimeError("no finite validation result was saved")

    # Repair the inference file if an earlier interruption happened after the
    # resume state was committed but before the best checkpoint was published.
    if resume:
        atomic_save({**inference_metadata, "state_dict": best_weights, "epoch": best["epoch"]}, checkpoint)

    print(f"\nbest epoch {best['epoch']}, val log loss {best['log_loss']:.4f} "
          f"vs baseline {base['log_loss']:.4f} -> saved {checkpoint}")

    model.load_state_dict(best_weights)
    y_test = splits.test.labels
    test = score(y_test, predict_proba(model, test_loader), classes)
    print(f"test log loss {test['log_loss']:.4f}  accuracy {test['accuracy']:.3f}  "
          f"top2 {test['top2_accuracy']:.3f}")

    return {
        "model": model,
        "baseline": base,
        "val": best,
        "test": test,
        "checkpoint": checkpoint,
        "resume_checkpoint": latest,
        "classes": [PITCH_CLASSES[i] for i in classes],
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    data = parser.add_argument_group("data")
    data.add_argument("--clean", type=Path, default=CLEAN_PATH)
    data.add_argument("--pitcher", type=int, default=SCHERZER, help="MLBAM id; 0 = every pitcher")
    data.add_argument("--window", type=int, default=ModelConfig.window)
    data.add_argument(
        "--history-context", action="store_true",
        help="include each historical pitch's pre-pitch context in its token",
    )
    data.add_argument(
        "--pitch-mix", action="store_true",
        help="add smoothed pitcher pitch-type percentages to the current context (requires --pitcher 0)",
    )

    net = parser.add_argument_group("model")
    net.add_argument("--d-model", type=int, default=ModelConfig.d_model)
    net.add_argument("--n-heads", type=int, default=ModelConfig.n_heads)
    net.add_argument("--n-layers", type=int, default=ModelConfig.n_layers)
    net.add_argument("--d-ff", type=int, default=ModelConfig.d_ff)
    net.add_argument("--dropout", type=float, default=ModelConfig.dropout)

    fit = parser.add_argument_group("training")
    fit.add_argument("--device", choices=("cpu", "cuda"), default=TrainConfig.device)
    fit.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    fit.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    fit.add_argument("--lr", type=float, default=TrainConfig.lr)
    fit.add_argument("--weight-decay", type=float, default=TrainConfig.weight_decay)
    fit.add_argument("--seed", type=int, default=TrainConfig.seed)

    parser.add_argument("--scoreboard", type=Path, default=SCOREBOARD)
    parser.add_argument("--checkpoint-dir", type=Path, default=CHECKPOINT_DIR)
    parser.add_argument("--resume", action="store_true", help="continue from the last completed epoch in --checkpoint-dir")
    parser.add_argument("--no-log", action="store_true", help="skip the scoreboard row")
    args = parser.parse_args(argv)
    if args.pitch_mix and args.pitcher != 0:
        parser.error("--pitch-mix requires --pitcher 0")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    model_config = ModelConfig(
        d_model=args.d_model, n_heads=args.n_heads, n_layers=args.n_layers,
        d_ff=args.d_ff, dropout=args.dropout, window=args.window,
    )
    train_config = TrainConfig(
        batch_size=args.batch_size, lr=args.lr, weight_decay=args.weight_decay,
        epochs=args.epochs, seed=args.seed, device=args.device,
    )

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check the NVIDIA driver and PyTorch CUDA build.")

    splits = load_splits(
        args.clean, args.pitcher or None, args.window, history_context=args.history_context,
        pitch_mix=args.pitch_mix,
    )
    print(f"\n{splits.summary()}\n")

    result = run(splits, model_config, train_config, checkpoint_dir=args.checkpoint_dir, resume=args.resume)

    if not args.no_log:
        row = log_run(
            args.scoreboard,
            result["val"],
            model="transformer",
            target="pitch_type",
            features_version="sequence_features@shifted-codes+pad-mask",
            split="val",
            pitcher=args.pitcher,
            classes=result["classes"],
            window=splits.window,
            history_context=splits.history_context,
            pitch_mix=bool(splits.n_pitch_mix),
            baseline_log_loss=result["baseline"]["log_loss"],
            test_log_loss=result["test"]["log_loss"],
            **{f"cfg_{k}": v for k, v in asdict(train_config).items()},
        )
        print(f"\nlogged run to {args.scoreboard} at {row['run_at']}")


if __name__ == "__main__":
    main()
