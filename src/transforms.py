"""Scaling and cross-subject alignment.

Two kinds of transform live here:

* ``ChannelScaler`` is a normal scikit-learn transformer. It is fitted on the
  training fold only (the ``train-only`` scaling option).
* ``per_group_*`` functions use each calibration unit's own data (one
  subject-session) and never look at labels. They model a short, unlabeled
  calibration recording from a new user. Results that use them are reported as
  calibration-assisted (``subject-calibrated`` scaling, re-centering, EA).
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class ChannelScaler(BaseEstimator, TransformerMixin):
    """Z-score each channel of (n, channels, times) data with training statistics."""

    def fit(self, X, y=None):
        self.mean_ = X.mean(axis=(0, 2), keepdims=True)[0]
        self.std_ = X.std(axis=(0, 2), keepdims=True)[0] + 1e-8
        return self

    def transform(self, X):
        return ((X - self.mean_) / self.std_).astype(np.float32)


class CovChannelScaler(BaseEstimator, TransformerMixin):
    """Train-only per-channel scaling applied to covariance matrices: C' = D^-1 C D^-1
    with D = per-channel standard deviation estimated from the training windows'
    covariance diagonals. This is the covariance-space version of ChannelScaler."""

    def fit(self, X, y=None):
        self.std_ = np.sqrt(np.mean(np.einsum("nii->ni", X), axis=0)) + 1e-12
        return self

    def transform(self, X):
        return X / np.outer(self.std_, self.std_)[None]


class Flatten(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.asarray(X).reshape(len(X), -1)


def per_group_zscore(Z: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Z-score each group with its own statistics. 3D input: per channel over
    windows and time. 2D input: per feature over windows."""
    out = np.empty_like(Z, dtype=np.float32)
    axes = (0, 2) if Z.ndim == 3 else (0,)
    for g in np.unique(groups):
        m = groups == g
        mu = Z[m].mean(axis=axes, keepdims=True)
        sd = Z[m].std(axis=axes, keepdims=True) + 1e-8
        out[m] = (Z[m] - mu) / sd
    return out


def _inv_sqrtm(C: np.ndarray) -> np.ndarray:
    w, V = np.linalg.eigh(C)
    return (V / np.sqrt(np.clip(w, 1e-12, None))) @ V.T


def per_group_recenter(covs: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Riemannian re-centering: move each group's covariance mean to identity,
    C' = M^-1/2 C M^-1/2 with M the group's Riemannian mean."""
    from pyriemann.utils.mean import mean_riemann

    out = np.empty_like(covs)
    for g in np.unique(groups):
        m = groups == g
        W = _inv_sqrtm(mean_riemann(covs[m]))
        out[m] = W @ covs[m] @ W
    return out


def per_group_euclidean_align(X: np.ndarray, groups: np.ndarray, shrink: float = 1e-3) -> np.ndarray:
    """Euclidean Alignment (He & Wu 2019): X' = R^-1/2 X with R the group's mean
    spatial covariance. A small ridge keeps rank-deficient (CAR) data invertible."""
    out = np.empty_like(X, dtype=np.float32)
    for g in np.unique(groups):
        m = groups == g
        Xg = X[m].astype(np.float64)
        R = np.einsum("nct,ndt->cd", Xg, Xg) / (Xg.shape[0] * Xg.shape[2])
        R += shrink * np.trace(R) / len(R) * np.eye(len(R))
        out[m] = np.einsum("cd,ndt->nct", _inv_sqrtm(R), Xg)
    return out


def lowpass(X: np.ndarray, sfreq: float, h_freq: float = 30.0) -> np.ndarray:
    """Zero-phase low-pass, used for the 'no gamma' ablation on raw-input models."""
    import mne

    return mne.filter.filter_data(X.astype(np.float64), sfreq, None, h_freq,
                                  verbose="ERROR").astype(np.float32)
