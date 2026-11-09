"""Per-window feature extractors. None of these learn from data, so they can be
computed once per dataset, before the folds are split, without leakage."""
from __future__ import annotations

import numpy as np
from scipy.signal import welch

from .config import CFG

F = CFG["features"]


def band_log_power(X: np.ndarray, sfreq: float, bands: dict[str, list[float]]) -> np.ndarray:
    """Log10 band power per channel and band via Welch (1 s segments, 50% overlap).

    X: (n, channels, times) -> (n, channels, bands). For a Gaussian signal this is an
    affine function of differential entropy, so it doubles as the DE feature."""
    nper = int(round(F["welch_seg_s"] * sfreq))
    nover = int(round(nper * F["welch_overlap"]))
    freqs, psd = welch(X, fs=sfreq, nperseg=nper, noverlap=nover, axis=-1)
    df = freqs[1] - freqs[0]
    out = np.empty(X.shape[:2] + (len(bands),), dtype=np.float64)
    for i, (lo, hi) in enumerate(bands.values()):
        m = (freqs >= lo) & (freqs < hi)
        out[..., i] = np.log10(psd[..., m].sum(axis=-1) * df + 1e-12)
    return out


def band_power_features(X: np.ndarray, sfreq: float, ch_names: list[str], dataset: str,
                        drop_gamma: bool = False) -> tuple[np.ndarray, list[str]]:
    """Return (n, n_features) features and their names.

    Hinss  : theta/alpha/beta log power per channel (61 x 3 = 183).
    GAMEEMO: delta..gamma log power per channel (14 x 5 = 70) plus frontal alpha
             asymmetry log(alpha_right) - log(alpha_left) for F4-F3, AF4-AF3, F8-F7.
    """
    bands = dict(F["bands_hinss"] if dataset == "hinss" else F["bands_gameemo"])
    if drop_gamma:
        bands.pop("gamma", None)
    bp = band_log_power(X, sfreq, bands)
    names = [f"{ch}_{b}" for ch in ch_names for b in bands]
    feats = [bp.reshape(len(X), -1)]
    if dataset == "gameemo" and "alpha" in bands:
        ai = list(bands).index("alpha")
        asym = []
        for right, left in F["asymmetry_pairs"]:
            if right in ch_names and left in ch_names:
                asym.append(bp[:, ch_names.index(right), ai] - bp[:, ch_names.index(left), ai])
                names.append(f"asym_alpha_{right}-{left}")
        if asym:
            feats.append(np.stack(asym, axis=1))
    return np.concatenate(feats, axis=1).astype(np.float32), names


def covariances(X: np.ndarray, estimator: str = "oas") -> np.ndarray:
    """Per-window spatial covariance with OAS shrinkage (keeps Hinss's
    rank-deficient, average-referenced data positive definite)."""
    from pyriemann.estimation import Covariances

    est = Covariances(estimator=estimator)
    # chunked: the whole Hinss set as float64 would need ~3.3 GB at once
    return np.concatenate([est.transform(X[i:i + 1000].astype(np.float64))
                           for i in range(0, len(X), 1000)])
