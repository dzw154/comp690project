"""Load config.yaml (+ optional machine-local overrides) and expose resolved paths,
a global seeding helper and a config fingerprint.

Machine-specific settings (where the raw datasets live) do not go in config.yaml.
Each person puts them in ``config.local.yaml`` (git-ignored), which is deep-merged
over config.yaml, e.g.

    data_root: "D:/comp690/Project"                       # Windows
    data_root: ".."                                       # macOS, datasets next to the repo
    hinss:   {subdir: "hinss dataset/sourcedata"}
    gameemo: {subdir: "GAMEEMO/GAMEEMO"}

The environment variables ``EEG_DATA_ROOT`` (data root only) and ``EEG_CONFIG_LOCAL``
(path of a different override file) take precedence. Relative paths are resolved
against the repo root, so the same file works on macOS and Windows.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config.yaml"
LOCAL_CONFIG_PATH = REPO_ROOT / "config.local.yaml"


def _resolve(p: str | Path) -> Path:
    path = Path(p).expanduser()
    return path if path.is_absolute() else (REPO_ROOT / path).resolve()


def _deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in (over or {}).items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: Path | str = CONFIG_PATH, local: Path | str | None = None) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    local = Path(local or os.environ.get("EEG_CONFIG_LOCAL") or LOCAL_CONFIG_PATH)
    if local.exists():
        with open(local, "r", encoding="utf-8") as f:
            cfg = _deep_merge(cfg, yaml.safe_load(f) or {})
        cfg["_local_config"] = str(local)
    if os.environ.get("EEG_DATA_ROOT"):
        cfg["data_root"] = os.environ["EEG_DATA_ROOT"]
    cfg["data_root"] = _resolve(cfg["data_root"])
    for key in ("cache_dir", "results_dir", "weights_dir"):
        cfg[key] = _resolve(cfg[key])
        cfg[key].mkdir(parents=True, exist_ok=True)
    return cfg


CFG = load_config()


def dataset_dir(name: str) -> Path:
    """Raw-data folder of one dataset, with a readable error when it is missing."""
    path = CFG["data_root"] / CFG[name]["subdir"]
    if not path.is_dir():
        raise FileNotFoundError(
            f"{name} data not found at {path}\n"
            f"Set data_root / {name}.subdir in config.local.yaml (see config.local.example.yaml) "
            f"or the EEG_DATA_ROOT environment variable.")
    return path


def fingerprint(*parts) -> str:
    """Short stable hash of config sections / run settings. Stored with results and
    model files so a changed preprocessing or model setting is never silently mixed
    with outputs produced under the old one."""
    blob = json.dumps(parts, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:12]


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
