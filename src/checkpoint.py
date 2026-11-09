"""Training checkpoints for iterative models.

A checkpoint is written after the epoch that completes 25%, 50% and 75% of the
planned ``max_epochs`` and holds everything needed to

* resume training bit-for-bit where it stopped: model weights, optimizer state,
  epoch counter, early-stopping state (best loss, best weights, patience
  counter), loss history, and the python / numpy / torch / DataLoader RNG states;
* evaluate on its own: the model hyperparameters, input shape, class names,
  the fitted train-only channel scaler, and which fold (test subject/session)
  and run configuration it belongs to.

``final.pt`` is written when training ends (early stop or max_epochs) and holds
the best-validation weights plus the same metadata; it is what inference loads.

Layout:  model_weights/<run_name>/fold_XX/{ckpt_025.pt, ckpt_050.pt, ckpt_075.pt, final.pt}
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch


def checkpoint_epochs(max_epochs: int, fractions: list[float]) -> dict[int, float]:
    """Map epoch number (1-based, after which to save) -> fraction."""
    return {max(1, int(round(f * max_epochs))): f for f in fractions}


def ckpt_name(fraction: float) -> str:
    return f"ckpt_{int(round(fraction * 100)):03d}.pt"


def capture_rng(loader_gen: torch.Generator | None = None) -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "loader": loader_gen.get_state() if loader_gen is not None else None,
    }


def restore_rng(state: dict, loader_gen: torch.Generator | None = None) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if loader_gen is not None and state.get("loader") is not None:
        loader_gen.set_state(state["loader"])


def save(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)  # atomic on the same filesystem: no half-written checkpoints


def load(path: Path) -> dict:
    # weights_only=False because the state includes numpy RNG tuples and config dicts.
    # Only load checkpoints this project wrote.
    return torch.load(path, map_location="cpu", weights_only=False)


def latest_resumable(fold_dir: Path) -> Path | None:
    ckpts = sorted(fold_dir.glob("ckpt_*.pt"))
    return ckpts[-1] if ckpts else None
