# model_weights/

Fitted models and training checkpoints, one folder per run and fold. Git-ignored.

```
model_weights/<run_name>/fold_<id>/
    model.joblib      classical models: fitted scikit-learn pipeline + run config + fold
    ckpt_025.pt       EEGNet only: full resumable state after 25% of max_epochs
    ckpt_050.pt       ... 50%
    ckpt_075.pt       ... 75%
    final.pt          EEGNet only: best-validation weights + metadata (used for inference)
```

`<run_name>` is `<dataset>_<model>_<scheme>_<scaling>[_14ch][_nogamma][_tag]`,
the same name as the matching `results/<run_name>.json`.
