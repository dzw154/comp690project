"""Load config.yaml and expose resolved paths plus a global seeding helper."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config.yaml"


def _resolve(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else REPO_ROOT / path


def load_config(path: Path | str = CONFIG_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["data_root"] = Path(cfg["data_root"])
    for key in ("cache_dir", "results_dir", "weights_dir"):
        cfg[key] = _resolve(cfg[key])
        cfg[key].mkdir(parents=True, exist_ok=True)
    return cfg


CFG = load_config()


def set_seed(seed: int | None = None) -> int:
    """Seed python, numpy and torch. Returns the seed used."""
    seed = CFG["seed"] if seed is None else seed
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:  # torch is optional for classical-only use
        pass
    return seed
