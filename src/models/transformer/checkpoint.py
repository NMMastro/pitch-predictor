"""Persistence and random state for resuming at a completed epoch."""

from __future__ import annotations

import hashlib
import random
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from models.transformer.dataset import SPLIT_NAMES, SplitData

RESUME_VERSION = 1


def atomic_save(checkpoint: dict, path: Path) -> None:
    """Keep the previous checkpoint if the runtime dies during the write."""
    with NamedTemporaryFile(prefix=f".{path.name}.", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        torch.save(checkpoint, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def dataset_digest(splits: SplitData) -> str:
    """Identify the model inputs and split order independently of the file path."""
    digest = hashlib.sha256()
    arrays = dict(splits.arrays)
    for name in SPLIT_NAMES:
        arrays[f"{name}_rows"] = getattr(splits, name).rows
    for name, array in sorted(arrays.items()):
        digest.update(f"{name}:{array.dtype.str}:{array.shape}\n".encode())
        digest.update(memoryview(np.ascontiguousarray(array)).cast("B"))
    return digest.hexdigest()


def capture_rng(device: torch.device) -> dict:
    """Store RNG state as primitives and tensors for weights-only loading."""
    algorithm, keys, position, has_gaussian, cached_gaussian = np.random.get_state()
    state = {
        "python": random.getstate(),
        "numpy": (algorithm, keys.tolist(), position, has_gaussian, cached_gaussian),
        "torch": torch.get_rng_state(),
    }
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    return state


def restore_rng(state: dict, device: torch.device) -> None:
    random.setstate(state["python"])
    algorithm, keys, position, has_gaussian, cached_gaussian = state["numpy"]
    np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), position, has_gaussian, cached_gaussian))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)
