# model_weights/

Fitted models and training checkpoints, one folder per run and fold. Contents are git-ignored.

```
model_weights/<run_name>/fold_<id>/
    <Model>_checkpoint_25%.<ext>   state after 25% of max_epochs (resumable)
    <Model>_checkpoint_50%.<ext>   ... 50%
    <Model>_checkpoint_75%.<ext>   ... 75%
    <Model>_final.<ext>            finished model (EEGNet: best-validation weights)
```

`<Model>` is `EEGNet` (.pt), `BandPowerLR` or `TangentSpaceLR` (.joblib). The
single-fit models (`BandPowerLDA`, `MDM`, `Dummy`) only write `<Model>_final.joblib`.

`<run_name>` is `<dataset>_<model>_<scheme>_<scaling>[_14ch][_nogamma][_tag]`, the
same name as the matching `results/<run_name>.json`. See the main README for what
each checkpoint contains.
