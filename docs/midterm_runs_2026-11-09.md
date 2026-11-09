# Midterm runs, 9 Nov 2026

Run with a 3-hour cap from 08:01 to 11:01 EST. The CPU and GPU queues ran in parallel.
GPU: AMD Radeon RX 9060 XT, ROCm 10.1. Balanced accuracy is mean ± SD across folds.
"+rc" means Riemannian re-centering per subject-session (uses that session's unlabeled data).

## Status at the cap

| Run | Device | Status |
|---|---|---|
| GAMEEMO valence EEGNet, leave-one-subject-out | GPU | complete, 20/20 folds, 14 min |
| Hinss EEGNet, cross-session | GPU | complete, 30/30 folds, 24 min (finished before the cap, not stopped) |
| Hinss MDM + re-centering, leave-one-subject-out | CPU | complete, 15/15 folds, 27 min |
| Hinss MDM, leave-one-subject-out | CPU | complete, 15/15 folds, 28 min |
| Hinss tangent space + LR + re-centering, leave-one-subject-out | CPU | complete, 15/15 folds, 82 min |
| Hinss tangent space + LR, leave-one-subject-out | CPU | **stopped at the cap**: 3/15 folds done (S01-S03); fold S04 had not reached its 25% checkpoint. Re-run the same command to resume at S04. |

Resume command for the stopped run:

```bash
.venv/Scripts/python scripts/run.py --dataset hinss --model ts_lr --scheme loso
```

## All results so far

Recording-level = majority vote over a GAMEEMO recording's windows, pooled over folds.

| Run | Folds | Complete | Balanced accuracy | Macro F1 | Chance | Recording-level bal. acc. |
|---|---|---|---|---|---|---|
| gameemo-game_dummy_loso_train-only | 20 | yes | 0.250 ± 0.000 | 0.096 ± 0.012 | 0.25 | 0.250 |
| gameemo-valence_bp_lda_loso_train-only | 20 | yes | 0.597 ± 0.071 | 0.585 ± 0.080 | 0.50 | 0.738 |
| gameemo-valence_bp_lr_loso_subject-calibrated | 20 | yes | 0.588 ± 0.087 | 0.587 ± 0.087 | 0.50 | 0.725 |
| gameemo-valence_bp_lr_loso_train-only | 20 | yes | 0.597 ± 0.074 | 0.578 ± 0.087 | 0.50 | 0.637 |
| gameemo-valence_dummy_loso_train-only | 20 | yes | 0.500 ± 0.000 | 0.336 ± 0.018 | 0.50 | 0.500 |
| gameemo-valence_eegnet_loso_train-only | 20 | yes | 0.697 ± 0.166 | 0.685 ± 0.178 | 0.50 | 0.750 |
| gameemo-valence_mdm+rc_loso_train-only | 20 | yes | 0.593 ± 0.093 | 0.591 ± 0.094 | 0.50 | 0.688 |
| gameemo-valence_ts_lr+rc_loso_train-only | 20 | yes | 0.619 ± 0.094 | 0.617 ± 0.094 | 0.50 | 0.725 |
| gameemo-valence_ts_lr_loso_train-only | 20 | yes | 0.592 ± 0.074 | 0.571 ± 0.092 | 0.50 | 0.663 |
| hinss_bp_lda_cross_session_train-only | 30 | yes | 0.465 ± 0.096 | 0.401 ± 0.135 | 0.33 |  |
| hinss_bp_lr_cross_session_subject-calibrated | 30 | yes | 0.554 ± 0.070 | 0.552 ± 0.072 | 0.33 |  |
| hinss_bp_lr_cross_session_train-only | 30 | yes | 0.486 ± 0.076 | 0.434 ± 0.099 | 0.33 |  |
| hinss_bp_lr_loso_train-only | 15 | yes | 0.510 ± 0.068 | 0.465 ± 0.072 | 0.33 |  |
| hinss_dummy_cross_session_train-only | 30 | yes | 0.333 ± 0.000 | 0.167 ± 0.000 | 0.33 |  |
| hinss_dummy_loso_train-only | 15 | yes | 0.333 ± 0.000 | 0.167 ± 0.000 | 0.33 |  |
| hinss_eegnet_cross_session_train-only | 30 | yes | 0.422 ± 0.098 | 0.319 ± 0.147 | 0.33 |  |
| hinss_mdm+rc_cross_session_train-only | 30 | yes | 0.528 ± 0.079 | 0.509 ± 0.077 | 0.33 |  |
| hinss_mdm+rc_loso_train-only | 15 | yes | 0.522 ± 0.053 | 0.504 ± 0.052 | 0.33 |  |
| hinss_mdm_cross_session_train-only | 30 | yes | 0.469 ± 0.091 | 0.395 ± 0.122 | 0.33 |  |
| hinss_mdm_loso_train-only | 15 | yes | 0.456 ± 0.064 | 0.403 ± 0.102 | 0.33 |  |
| hinss_ts_lr+rc_cross_session_train-only | 30 | yes | 0.471 ± 0.107 | 0.395 ± 0.155 | 0.33 |  |
| hinss_ts_lr+rc_loso_train-only | 15 | yes | 0.548 ± 0.066 | 0.545 ± 0.065 | 0.33 |  |
| hinss_ts_lr_cross_session_train-only | 30 | yes | 0.373 ± 0.108 | 0.238 ± 0.127 | 0.33 |  |
| hinss_ts_lr_loso_train-only | 3 | no | 0.517 ± 0.070 | 0.460 ± 0.094 | 0.33 |  |
