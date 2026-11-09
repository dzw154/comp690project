"""EEGNet (braindecode ``EEGNet``, the v4 architecture) with a scikit-learn-style
interface, early stopping on held-out training subjects, and resumable
25/50/75% checkpoints (see ``src/checkpoint.py``).

Training loop for one fold:

    training windows ──► split by subject ──► train subjects ──► mini-batches ──► Adam step
                                         └─► val subjects   ──► val loss ──► early stopping
    after epoch 25 / 50 / 75 (of max 100) ──► EEGNet_checkpoint_25%/50%/75%.pt (full resumable state)
    on stop                                ──► EEGNet_final.pt (best-val weights)
"""
from __future__ import annotations

import copy
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from torch import nn

from .. import checkpoint as ck
from ..config import CFG

E = CFG["eegnet"]


def _rocm_windows_fix() -> None:
    """ROCm on Windows: MIOpen compiles some kernels (e.g. batch norm) at runtime with
    hiprtc, which picks up Visual Studio's C++ headers but not clang's own C headers
    (and this PC has no Windows SDK), so the build fails with "'stddef.h' file not
    found". Pointing hiprtc at the clang resource headers shipped in the ROCm wheel
    fixes it. Must run before the first GPU kernel is compiled."""
    import os
    import sys
    from glob import glob

    if sys.platform != "win32" or not getattr(torch.version, "hip", None):
        return
    if "HIPRTC_COMPILE_OPTIONS_APPEND" in os.environ:
        return
    site = Path(torch.__file__).resolve().parents[1]
    inc = sorted(glob(str(site / "_rocm_sdk_core" / "lib" / "llvm" / "lib" / "clang" / "*" / "include")))
    if inc:
        os.environ["HIPRTC_COMPILE_OPTIONS_APPEND"] = f"-isystem {Path(inc[-1]).as_posix()}"


def resolve_device(device: str | None = None) -> torch.device:
    """'auto' (default, from config) -> the GPU if PyTorch sees one (CUDA or ROCm/HIP), else CPU."""
    device = device or E.get("device", "auto")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda"):
        _rocm_windows_fix()
    return torch.device(device)


def _cpu_state(sd: dict) -> dict:
    """Copy a state dict to CPU so checkpoints load on any machine."""
    return {k: v.detach().cpu().clone() for k, v in sd.items()}


def build_eegnet(n_chans: int, n_outputs: int, n_times: int, drop_prob: float,
                 F1: int = E["F1"], D: int = E["D"], F2: int = E["F2"],
                 kernel_length: int = E["kernel_length"]) -> nn.Module:
    from braindecode.models import EEGNet

    return EEGNet(n_chans=n_chans, n_outputs=n_outputs, n_times=n_times, F1=F1, D=D, F2=F2,
                  kernel_length=kernel_length, drop_prob=drop_prob)


class EEGNetClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, n_classes: int, drop_prob: float = 0.25, lr: float = E["lr"],
                 batch_size: int = E["batch_size"], max_epochs: int = E["max_epochs"],
                 patience: int = E["patience"], val_fraction: float = E["val_subject_fraction"],
                 checkpoint_fractions=tuple(CFG["checkpoint_fractions"]), seed: int = CFG["seed"],
                 channel_scale: bool = True, fold_dir: str | None = None,
                 meta: dict | None = None, verbose: bool = True, device: str | None = None):
        self.n_classes = n_classes
        self.drop_prob = drop_prob
        self.lr = lr
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.val_fraction = val_fraction
        self.checkpoint_fractions = checkpoint_fractions
        self.seed = seed
        self.channel_scale = channel_scale
        self.fold_dir = fold_dir
        self.meta = meta
        self.verbose = verbose
        self.device = device

    # ---------------------------------------------------------------- helpers
    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg, flush=True)

    def _scale(self, X: np.ndarray) -> np.ndarray:
        if self.scaler_ is None:
            return X.astype(np.float32)
        mean, std = self.scaler_
        return ((X - mean) / std).astype(np.float32)

    def _split_val(self, groups, protect_group, rng: np.random.RandomState):
        cand = np.unique(groups)
        if protect_group is not None:
            cand = cand[cand != protect_group]
        n_val = max(1, int(round(self.val_fraction * len(np.unique(groups)))))
        if len(cand) <= n_val:  # too few groups: fall back to a random window split
            idx = rng.permutation(len(groups))
            cut = int(len(idx) * self.val_fraction)
            val = np.zeros(len(groups), bool)
            val[idx[:cut]] = True
            return ~val, val, []
        val_groups = rng.choice(cand, size=n_val, replace=False)
        val = np.isin(groups, val_groups)
        return ~val, val, sorted(int(g) for g in val_groups)

    def _hparams(self) -> dict:
        return dict(n_chans=self.n_chans_, n_outputs=self.n_classes, n_times=self.n_times_,
                    drop_prob=self.drop_prob, F1=E["F1"], D=E["D"], F2=E["F2"],
                    kernel_length=E["kernel_length"])

    def _state(self, epoch, model, opt, best, history, loader_gen, val_groups) -> dict:
        return {
            "kind": "eegnet",
            "epoch": epoch,
            "max_epochs": self.max_epochs,
            "model_state": _cpu_state(model.state_dict()),
            "optimizer_state": copy.deepcopy(opt.state_dict()),
            "early_stopping": copy.deepcopy(best),
            "history": list(history),
            "rng": ck.capture_rng(loader_gen),
            "hparams": self._hparams(),
            "device": str(self.device_),
            "train_config": dict(lr=self.lr, batch_size=self.batch_size, patience=self.patience,
                                 seed=self.seed, val_fraction=self.val_fraction,
                                 checkpoint_fractions=list(self.checkpoint_fractions)),
            "scaler": self.scaler_,
            "val_groups": val_groups,
            "meta": self.meta or {},
        }

    # ---------------------------------------------------------------- fit
    def fit(self, X, y, groups=None, protect_group=None):
        torch.set_num_threads(E["num_threads"])
        self.device_ = dev = resolve_device(self.device)
        fold_dir = Path(self.fold_dir) if self.fold_dir else None
        final_path = fold_dir / ck.final_name("EEGNet") if fold_dir else None
        self.n_chans_, self.n_times_ = X.shape[1], X.shape[2]
        self.classes_ = np.arange(self.n_classes)

        if final_path is not None and final_path.exists():
            self._log(f"  [eegnet] {final_path} exists, loading instead of training")
            self._load_final(final_path)
            return self

        # train-only channel scaler (fitted on all training windows of this fold)
        if self.channel_scale:
            mean = X.mean(axis=(0, 2), keepdims=True)[0].astype(np.float32)
            std = (X.std(axis=(0, 2), keepdims=True)[0] + 1e-8).astype(np.float32)
            self.scaler_ = (mean, std)
        else:
            self.scaler_ = None

        groups = np.zeros(len(y), int) if groups is None else np.asarray(groups)
        rng = np.random.RandomState(self.seed)
        tr, va, val_groups = self._split_val(groups, protect_group, rng)
        # Whole fold on the device once (Hinss, the largest, is ~0.8 GB as float32);
        # batches are index slices, shuffled by a CPU generator so the order is
        # reproducible and its state can be checkpointed.
        Xs = torch.from_numpy(self._scale(X))
        yt = torch.from_numpy(np.asarray(y, dtype=np.int64))
        Xtr, ytr = Xs[tr].to(dev), yt[tr].to(dev)
        Xva, yva = Xs[va].to(dev), yt[va].to(dev)
        del Xs

        torch.manual_seed(self.seed)
        loader_gen = torch.Generator().manual_seed(self.seed)

        model = build_eegnet(**self._hparams()).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=self.lr)
        loss_fn = nn.CrossEntropyLoss()
        best = {"val_loss": float("inf"), "epoch": 0, "state": _cpu_state(model.state_dict()),
                "bad_epochs": 0}
        history: list[dict] = []
        start_epoch = 0

        resume = ck.latest_resumable(fold_dir, "EEGNet") if fold_dir else None
        if resume is not None:
            st = ck.load(resume)
            model.load_state_dict(st["model_state"])
            opt.load_state_dict(st["optimizer_state"])
            best, history, start_epoch = st["early_stopping"], st["history"], st["epoch"]
            self.scaler_ = st["scaler"]
            ck.restore_rng(st["rng"], loader_gen)
            self._log(f"  [eegnet] resumed from {resume.name} at epoch {start_epoch}")

        save_at = ck.checkpoint_epochs(self.max_epochs, list(self.checkpoint_fractions))
        stopped_early = best["bad_epochs"] >= self.patience
        for epoch in range(start_epoch + 1, self.max_epochs + 1):
            if stopped_early:
                break
            t0 = time.time()
            model.train()
            tl, n = 0.0, 0
            perm = torch.randperm(len(ytr), generator=loader_gen).to(dev)
            for i in range(0, len(perm), self.batch_size):
                idx = perm[i:i + self.batch_size]
                xb, yb = Xtr[idx], ytr[idx]
                opt.zero_grad()
                loss = loss_fn(model(xb), yb)
                loss.backward()
                opt.step()
                tl += loss.item() * len(yb)
                n += len(yb)
            vl, vacc = self._evaluate_loss(model, Xva, yva, loss_fn)
            history.append(dict(epoch=epoch, train_loss=tl / max(n, 1), val_loss=vl, val_acc=vacc,
                                seconds=time.time() - t0))
            if vl < best["val_loss"] - 1e-4:
                best = {"val_loss": vl, "epoch": epoch, "state": _cpu_state(model.state_dict()),
                        "bad_epochs": 0}
            else:
                best["bad_epochs"] += 1
            self._log(f"  [eegnet] epoch {epoch:3d}/{self.max_epochs} train {tl / max(n, 1):.4f} "
                      f"val {vl:.4f} acc {vacc:.3f} ({time.time() - t0:.1f}s)")
            if fold_dir is not None and epoch in save_at:
                path = fold_dir / ck.ckpt_name("EEGNet", save_at[epoch])
                ck.save(path, self._state(epoch, model, opt, best, history, loader_gen, val_groups))
                self._log(f"  [eegnet] checkpoint {path.name} ({int(save_at[epoch] * 100)}%)")
            if best["bad_epochs"] >= self.patience:
                self._log(f"  [eegnet] early stop at epoch {epoch} (best {best['epoch']})")
                stopped_early = True

        model.load_state_dict(best["state"])  # CPU tensors are copied onto the model's device
        self.model_ = model.eval()
        self.history_ = history
        self.best_epoch_ = best["epoch"]
        if final_path is not None:
            st = self._state(len(history), model, opt, best, history, None, val_groups)
            st["final"] = True
            st.pop("optimizer_state")
            st["early_stopping"] = {k: v for k, v in best.items() if k != "state"}
            ck.save(final_path, st)
        return self

    @torch.no_grad()
    def _evaluate_loss(self, model, Xva, yva, loss_fn):
        model.eval()
        tot, correct, n = 0.0, 0, 0
        for i in range(0, len(yva), 512):
            xb, yb = Xva[i:i + 512], yva[i:i + 512]
            out = model(xb)
            tot += loss_fn(out, yb).item() * len(yb)
            correct += (out.argmax(1) == yb).sum().item()
            n += len(yb)
        return tot / max(n, 1), correct / max(n, 1)

    # ---------------------------------------------------------------- load / predict
    def _load_final(self, path: Path) -> None:
        st = ck.load(path)
        self.load_state(st)

    def load_state(self, st: dict) -> "EEGNetClassifier":
        """Build the network from any checkpoint (25/50/75% or final) for evaluation."""
        hp = st["hparams"]
        self.n_chans_, self.n_times_ = hp["n_chans"], hp["n_times"]
        self.n_classes = hp["n_outputs"]
        self.classes_ = np.arange(self.n_classes)
        self.scaler_ = st["scaler"]
        self.device_ = resolve_device(self.device)
        model = build_eegnet(**hp)
        model.load_state_dict(st["model_state"])
        self.model_ = model.to(self.device_).eval()
        self.history_ = st.get("history", [])
        return self

    @torch.no_grad()
    def predict_proba(self, X):
        Xs = torch.from_numpy(self._scale(X))
        out = [torch.softmax(self.model_(Xs[i:i + 512].to(self.device_)), dim=1).cpu()
               for i in range(0, len(Xs), 512)]
        return torch.cat(out).numpy()

    def predict(self, X):
        return self.predict_proba(X).argmax(1)
