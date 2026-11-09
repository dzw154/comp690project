"""Training checkpoints for iterative models.

A checkpoint is written after the epoch that completes 25%, 50% and 75% of the
planned ``max_epochs`` and holds everything needed to

* resume training bit-for-bit where it stopped: model weights, optimizer state,
  epoch counter, early-stopping state (best loss, best weights, patience
  counter), loss history, and the python / numpy / torch / DataLoader RNG states;
* evaluate on its own: the model hyperparameters, input shape, class names,
  the fitted train-only channel scaler, and which fold (test subject/session)
  and run configuration it belongs to.

``EEGNet_final.pt`` is written when training ends (early stop or max_epochs) and holds
the best-validation weights plus the same metadata; it is what inference loads.

Layout:  model_weights/<run_name>/fold_XX/EEGNet_checkpoint_{25,50,75}%.pt, EEGNet_final.pt
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch


def checkpoint_epochs(max_epochs: int, fractions: list[float]) -> dict[int, float]:
    """Map epoch number (1-based, after which to save) -> fraction."""
    return {max(1, int(round(f * max_epochs))): f for f in fractions}


def ckpt_name(model_name: str, fraction: float, ext: str = ".pt") -> str:
    """e.g. EEGNet_checkpoint_25%.pt"""
    return f"{model_name}_checkpoint_{int(round(fraction * 100))}%{ext}"


def final_name(model_name: str, ext: str = ".pt") -> str:
    return f"{model_name}_final{ext}"


def capture_rng(loader_gen: torch.Generator | None = None) -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "loader": loader_gen.get_state() if loader_gen is not None else None,
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng(state: dict, loader_gen: torch.Generator | None = None) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if loader_gen is not None and state.get("loader") is not None:
        loader_gen.set_state(state["loader"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all(state["cuda"])
        except RuntimeError:  # different number of GPUs than when saved
            pass


def save(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)  # atomic on the same filesystem: no half-written checkpoints


def load(path: Path) -> dict:
    # weights_only=False because the state includes numpy RNG tuples and config dicts.
    # Only load checkpoints this project wrote.
    return torch.load(path, map_location="cpu", weights_only=False)


def latest_resumable(fold_dir: Path, model_name: str, ext: str = ".pt") -> Path | None:
    ckpts = sorted(fold_dir.glob(f"{model_name}_checkpoint_*%{ext}"),
                   key=lambda p: int(p.stem.rsplit("_", 1)[1].rstrip("%")))
    return ckpts[-1] if ckpts else None
