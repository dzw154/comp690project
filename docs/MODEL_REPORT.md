# Model Report: Workload (Hinss) and Emotion (GAMEEMO) Classifiers

Dec 7, 2026 · MVP results · all numbers are leave-one-subject-out (each test subject unseen during training)

Companion files: full generated tables in [model_results.md](model_results.md) (re-generate with
`python scripts/make_report.py`), how to reproduce in [MODEL_EVALUATION.md](MODEL_EVALUATION.md),
record and label definitions in the [Data Model Contract v0.3](Data%20Model%20Contract.md).

## 1. Summary

| Task | Chance | Best model | Balanced accuracy ± SD | 95% CI over subjects | Subjects above chance | Status vs MVP floor |
|---|---|---|---|---|---|---|
| Hinss workload, 3 classes (easy / medium / difficult) | 0.33 | `bp_lr` | 0.512 ± 0.066 | [0.480, 0.543] | 15/15 (p = 3e-4) | Meets floor (0.50), below target (0.55) |
| Hinss high vs not-high workload | 0.50 | `bp_lr` | **0.670 ± 0.057** | [0.642, 0.696] | 15/15 (p = 3e-4) | Meets floor (0.65) |
| GAMEEMO valence (negative / positive) | 0.50 | EEGNet (calibrated) | **0.695 ± 0.154** | [0.628, 0.760] | 18/20 (p = 2e-5) | Above target (0.65); SD too high |
| GAMEEMO arousal (low / high) | 0.50 | EEGNet (calibrated) | 0.669 ± 0.197 | [0.587, 0.756] | 16/20 (p = 5e-4) | At target (0.62–0.68) |

*p = one-sided Wilcoxon signed-rank test of per-subject balanced accuracy against chance.*

**Main conclusions**

1. Every trained model beats chance for unseen people on every task, and the majority-class dummy sits exactly at chance, so the evaluation itself is sound.
2. **Workload:** a simple linear model (band power + logistic regression) is the best and most stable choice. Three-class workload is hard because "medium" is not separable from its neighbours; **high vs not-high**, which is the only distinction the joint-state rule uses, reaches 0.67.
3. **Emotion:** the deep model (EEGNet) is best on GAMEEMO and gives the most usable confidence (calibrated: at confidence ≥ 0.8 it keeps 41% of windows at 0.89 balanced accuracy). The RBF SVM is the best classical model (0.655).
4. Results vary a lot between people, especially on GAMEEMO (some subjects > 0.9, others ≈ 0.5). The mean alone overstates how reliably the system works for a given person.

**Models used in the replay demo** (picked automatically by the backend): the **binary `bp_lr` high-workload model** (`hinss-workload_high_bp_lr`, labels `not_high` / `high`, contract v0.3) and `gameemo-valence_eegnet+cal`, with the default 0.70 confidence gate.

## 2. Data and evaluation setup

| | Hinss 2021 (workload) | GAMEEMO (emotion) |
|---|---|---|
| Subjects | 15 (× 2 sessions) | 20 of 28 (8 excluded: > 50% of windows over 150 µV peak-to-peak) |
| Input per window | 61 channels × 2 s (250 Hz; 128 Hz for EEGNet) | 14 channels × 2 s (128 Hz) |
| Windows | 13,410 (4,470 per condition) | 9,538 (valence 4,853 / 4,685; arousal 4,725 / 4,813) |
| Labels | MATB-II easy / medium / difficult; binary: difficult vs easy + medium | Game-based: valence G1 + G3 vs G2 + G4; arousal G1 + G2 vs G3 + G4 |

- **Split:** leave-one-subject-out (LOSO). 15 folds for Hinss, 20 for GAMEEMO. Hyper-parameter search (C), probability calibration and EEGNet early stopping use **training subjects only**.
- **Headline metric:** balanced accuracy (mean recall over classes), reported as mean ± SD over held-out subjects with the worst subject. Also reported: accuracy, macro precision/recall/F1, per-class recall, confusion matrix, high-workload precision/recall, calibration (ECE, Brier), accuracy vs coverage after a confidence gate, inference time.
- **Significance:** per-subject scores tested against chance with a one-sided Wilcoxon signed-rank test and a bootstrap 95% CI over subjects. Subjects are the independent units; individual windows are not.

## 3. Models: what each one is and why it is in the comparison

| Model | What it is | Why we need it |
|---|---|---|
| `dummy` | Always predicts the most frequent training class; ignores the EEG | **Sanity check.** Its balanced accuracy must equal chance exactly (1/number of classes). If it did not, the evaluation code would be wrong (label leakage, broken folds or metrics). |
| `bp_lr` | Log band power per channel (Hinss: θ, α, β × 61 = 183 features; GAMEEMO: δ–γ × 14 + 3 frontal-alpha asymmetry pairs = 73) → standardization → L2 logistic regression with balanced class weights. C chosen by inner subject-grouped CV | **Main classical baseline.** Band power is the standard, interpretable EEG feature (frontal θ ↑ and parietal α ↓ with workload; frontal α asymmetry for valence). A linear model has one tuning knob, generalizes well with few subjects, gives probabilities and runs in microseconds. |
| `bp_lda` | Same features → shrinkage LDA | **Textbook BCI baseline**, closed-form, no tuning. Cross-checks `bp_lr`. |
| `bp_rf` | Same features → random forest (300 trees, balanced class weights) | **Named in the proposal.** Tests whether a non-linear, tree-based model helps. Trees use absolute thresholds, which tend to transfer poorly between people. |
| `bp_svm` | Same features → RBF-kernel SVM; probabilities from Platt scaling fitted on held-out *training subjects* | **Named in the proposal.** A smooth non-linear boundary; the subject-grouped calibration avoids the leakage in scikit-learn's default SVM probabilities. |
| `eegnet` (+cal) | EEGNet v4 on the raw 2 s window (~2.5k weights): temporal filters → per-band spatial filters → separable convolution. Class-weighted loss, early stopping on held-out training subjects, temperature scaling on those same subjects | **Proposal's primary end-to-end deep model.** Learns its own filters instead of fixed bands; compact enough for 15–20 subjects and fast at inference. |

Not part of this MVP report (see Section 7): Riemannian tangent space with re-centering (`ts_lr+rc`), ShallowFBCSPNet, extra EEGNet seeds, permutation tests.

## 4. Results by task

### 4.1 Hinss workload, 3 classes (chance 0.33)

| Model | Bal. acc. ± SD (worst) | 95% CI | Macro F1 | Recall easy / medium / difficult | High-workload precision / recall | ECE |
|---|---|---|---|---|---|---|
| **bp_lr** | **0.512 ± 0.066** (0.41) | [0.480, 0.543] | 0.467 | 0.68 / 0.26 / 0.60 | 0.55 / 0.60 | 0.074 |
| bp_svm | 0.496 ± 0.070 (0.37) | [0.463, 0.529] | 0.454 | 0.60 / 0.32 / 0.57 | 0.54 / 0.57 | 0.084 |
| bp_lda | 0.494 ± 0.072 (0.36) | [0.458, 0.528] | 0.459 | 0.61 / 0.34 / 0.53 | 0.54 / 0.53 | 0.199 |
| bp_rf | 0.491 ± 0.072 (0.37) | [0.457, 0.525] | 0.446 | 0.63 / 0.26 / 0.58 | 0.53 / 0.58 | 0.084 |
| dummy | 0.333 | – | 0.167 | 1.00 / 0 / 0 | – | 0.667 |

Confusion matrix of `bp_lr` (pooled, rows = true class):

| true \ predicted | easy | medium | difficult |
|---|---|---|---|
| easy | **68%** | 16% | 16% |
| medium | 33% | **26%** | 42% |
| difficult | 21% | 19% | **60%** |

**What it showed**

- All four classical models are above chance for **all 15 subjects**, but they cluster at 0.49–0.51: the limit is the feature/label signal, not the classifier. The simplest model wins, and the flexible ones (RF, SVM) add nothing.
- **"Medium" is the problem class.** Only 26% of medium windows are recognized; 42% are read as difficult and 33% as easy. Easy and difficult are distinguishable (68% and 60% recall).
- The 3-class model is **not confident**: only 28% of windows reach a 0.6 confidence (balanced accuracy 0.58 on those). At the contract's 0.70 gate it would label just 8% of windows, so most workload predictions would come out "unknown". This is one reason the runtime uses the binary high-workload model instead (Section 4.2).
- Same result as the midterm on the earlier code (`bp_lr` 0.510), so the result is reproducible across machines (Windows PC vs Mac).

### 4.2 Hinss high vs not-high workload (chance 0.50)

This task matches the joint-state rule, which only asks "is workload high?".

| Model | Bal. acc. ± SD (worst) | 95% CI | Macro F1 | Recall not-high / high | High precision | ECE | Coverage at p ≥ 0.7 (bal. acc.) |
|---|---|---|---|---|---|---|---|
| **bp_lr** | **0.670 ± 0.057** (0.54) | [0.642, 0.696] | 0.630 | 0.66 / **0.68** | 0.54 | 0.078 | 51% (0.754) |
| bp_lda | 0.627 ± 0.076 (0.51) | [0.591, 0.664] | 0.599 | 0.77 / 0.48 | 0.56 | 0.128 | 72% (0.654) |
| bp_rf | 0.617 ± 0.073 (0.51) | [0.581, 0.653] | 0.585 | 0.81 / 0.42 | 0.58 | 0.076 | 31% (0.564) |
| bp_svm | 0.598 ± 0.061 (0.50) | [0.567, 0.626] | 0.575 | 0.89 / 0.31 | 0.61 | 0.071 | 49% (0.563) |
| dummy | 0.500 | – | 0.400 | 1.00 / 0 | – | 0.333 | – |

**What it showed**

- `bp_lr` reaches **0.670**, above the 0.65 MVP floor, with the **lowest spread** (SD 0.057, worst subject 0.54) and all 15 subjects above chance.
- It is the only model that catches most high-workload windows (recall 0.68). RF and SVM look accurate (raw accuracy 0.68–0.70) but mostly predict "not high" (high recall 0.31–0.42): their calibrated probabilities follow the 2:1 class ratio, so they **miss overload**. This shows why balanced accuracy and per-class recall, not raw accuracy, are the right headline metrics.
- The trade-off is false alarms: 34% of not-high windows are flagged high (precision 0.54). The 30 s persistence rule in the policy exists to absorb exactly this kind of window-level noise.
- Its confidence is usable: at p ≥ 0.7 it keeps half of the windows at 0.754 balanced accuracy, and at p ≥ 0.8 29% of windows at 0.80. **This is the better runtime workload model** than the 3-class one.

### 4.3 GAMEEMO valence (chance 0.50)

| Model | Bal. acc. ± SD (worst) | 95% CI | Subjects > chance | Macro F1 | Recall neg / pos | ECE | Recording-level bal. acc. | Coverage at p ≥ 0.8 (bal. acc.) |
|---|---|---|---|---|---|---|---|---|
| **eegnet+cal** | **0.695 ± 0.154** (0.44) | [0.628, 0.760] | 18/20 | 0.681 | 0.66 / 0.73 | **0.073** | **0.787** | **41% (0.891)** |
| bp_svm | 0.655 ± 0.133 (0.44) | [0.599, 0.712] | 17/20 | 0.634 | 0.68 / 0.63 | 0.138 | 0.750 | 2% (0.721) |
| bp_rf | 0.613 ± 0.159 (0.32) | [0.547, 0.681] | 17/20 | 0.593 | 0.56 / 0.66 | 0.129 | 0.700 | 1% |
| bp_lda | 0.597 ± 0.071 (0.46) | [0.566, 0.626] | 17/20 | 0.585 | 0.61 / 0.59 | 0.098 | 0.738 | 19% (0.707) |
| bp_lr | 0.592 ± 0.072 (0.43) | [0.560, 0.622] | 18/20 | 0.573 | 0.60 / 0.59 | 0.078 | 0.625 | 11% (0.697) |
| dummy | 0.500 | – | 0/20 | 0.336 | 1.00 / 0 | 0.492 | 0.500 | – |

**What it showed**

- Here the **non-linear models help**: EEGNet (0.695) > SVM (0.655) > linear models (≈ 0.59–0.60). With only 14 channels, learned filters and non-linear boundaries extract more than fixed band powers with a linear read-out.
- EEGNet's probabilities are **trustworthy** after temperature scaling (ECE 0.073). That matters for the runtime confidence gate: at p ≥ 0.8 it still covers 41% of windows at 0.891 balanced accuracy, whereas the SVM almost never reaches 0.8.
- **Majority vote over a whole game** (recording level) raises EEGNet to 0.787. Consistent with the policy's 30 s persistence: decisions over many windows are more reliable than single windows.
- **Subjects split into two groups.** EEGNet scores 0.81–0.93 on S01–S04 and S16–S18 but 0.44–0.58 on S06–S09, S11 and S15. The SD (0.154) is above the target of ≤ 0.12. The linear models are much more even (SD ≈ 0.07) but lower.
- Reproduces the midterm (EEGNet 0.697, `bp_lr` 0.597, `bp_lda` 0.597).

### 4.4 GAMEEMO arousal (chance 0.50)

| Model | Bal. acc. ± SD (worst) | 95% CI | Subjects > chance | Macro F1 | Recall low / high | ECE | Recording-level bal. acc. |
|---|---|---|---|---|---|---|---|
| **eegnet+cal** | **0.669 ± 0.197** (0.33) | [0.587, 0.756] | 16/20 | 0.644 | 0.57 / 0.77 | 0.143 | 0.738 |
| bp_svm | 0.650 ± 0.105 (0.43) | [0.605, 0.694] | 18/20 | 0.618 | 0.60 / 0.70 | 0.113 | 0.688 |
| bp_rf | 0.618 ± 0.127 (0.38) | [0.566, 0.675] | 18/20 | 0.588 | 0.63 / 0.61 | 0.105 | 0.662 |
| bp_lda | 0.615 ± 0.082 (0.42) | [0.578, 0.648] | 17/20 | 0.592 | 0.62 / 0.61 | 0.118 | 0.700 |
| bp_lr | 0.601 ± 0.069 (0.47) | [0.572, 0.630] | 18/20 | 0.566 | 0.63 / 0.57 | 0.107 | 0.662 |
| dummy | 0.500 | – | 0/20 | 0.335 | 0 / 1.00 | 0.495 | 0.500 |

**What it showed**

- Same ranking as valence. EEGNet has the highest mean but the widest spread (worst subject 0.33, below chance); **`bp_svm` is the more dependable choice** (0.650, SD 0.105, 18/20 above chance).
- Arousal is evaluation-only in v0.2 (the joint-state rule uses valence). Treat it as supporting evidence that GAMEEMO EEG carries affect-related signal.
- **Caution:** arousal compares the first two games (G1, G2) with the last two (G3, G4). If the games were played in a fixed order, this label is partly "early vs late in the session" (electrode drift, fatigue). Check the GAMEEMO protocol before interpreting it as arousal.

### 4.5 EEGNet on Hinss (reported from the midterm run)

EEGNet was evaluated on Hinss in the midterm round (9 Nov 2026, AMD RX 9060 XT GPU, 30 folds, 24 min). That run used the **cross-session** scheme: for each subject and session, the model trained on all other subjects plus the subject's *other* session, and was tested on the held-out session. This is an easier setting than leave-one-subject-out, because the subject's own data is in training. It is compared here with the classical models evaluated the same way in the same round.

| Hinss 3-class, cross-session (midterm, 30 folds) | Balanced accuracy ± SD | Macro F1 |
|---|---|---|
| MDM + re-centering | 0.528 ± 0.079 | 0.509 |
| `bp_lr` | 0.486 ± 0.076 | 0.434 |
| `bp_lda` | 0.465 ± 0.096 | 0.401 |
| **EEGNet** | **0.422 ± 0.098** | **0.319** |
| dummy | 0.333 | 0.167 |

**What it showed**

- EEGNet is above chance but **below every classical model**, even though this scheme gives it data from the test subject. Its macro F1 (0.319) is far below its balanced accuracy, i.e. it predicted some classes rarely.
- Because it did not beat the classical baseline even in the easier setting, it was not carried into this round's leave-one-subject-out evaluation, and the workload model is classical (`bp_lr`). (A leave-one-subject-out re-run was started but stopped after 4 of 15 subjects; those partial numbers are not reported.)
- On GAMEEMO, by contrast, EEGNet is the best model (Section 4.3), so the limitation is specific to the workload data, not the method.

**What would need to improve before EEGNet is worth running on Hinss**

| Area | Problem in the midterm run | Improvement | Status in the code |
|---|---|---|---|
| Training data per parameter | 61 channels, only 15 subjects; the model latches onto subject-specific patterns | Fewer channels (the 14-channel subset, `--channels14`, or frontal/parietal channels where workload effects are known); data augmentation | Channel subset implemented, not yet run with EEGNet |
| Differences between people | Each subject's covariance structure differs, so filters learned on others do not transfer | Euclidean alignment per subject (`--align`), using a short unlabeled calibration recording such as the Hinss resting-state block | Alignment implemented; needs a resting-state calibration path for replay |
| Uneven predictions | Macro F1 0.319 vs balanced accuracy 0.422: some classes were rarely predicted, and its probabilities were not calibrated | Class-weighted loss (needed for the 2:1 high-vs-rest task), temperature calibration on held-out training subjects, early stopping on held-out subjects only | **Added in this round** (`src/models/eegnet.py`), not yet re-evaluated on Hinss |
| Architecture fit | EEGNet's strength is event-related/short-latency patterns; workload shows up as sustained band-power changes | ShallowFBCSPNet (a learned band-power network) | Implemented (`--model shallow`), not yet run |
| Personalization | One model for everyone | Fine-tune on a few minutes of the new user's labeled data | Not implemented (P2 in the design) |
| Compute | Each fold trains a 61-channel network on ~12,500 windows | Use a GPU. Measured on GAMEEMO EEGNet: ~0.7 s per epoch on the Apple M3 GPU vs ~24 s on the M3 CPU (≈ 35×, CPU shared with another job). Hinss folds took ~90 s each on the M3 GPU (≈ 25 min for 15 subjects); at the same ratio a CPU run would take an estimated 10–15 hours | Runs on CUDA, ROCm and Apple `mps` (`eegnet.device` in `config.local.yaml`) |

Suggested next experiment, if time allows (about 30 min each on a GPU): `--model eegnet --align --channels14` and `--model shallow` on `hinss/workload_high`, compared against `bp_lr` (0.670) with the paired test in `scripts/compare.py`.

## 5. Cross-cutting findings

| Finding | Evidence | Consequence |
|---|---|---|
| Linear wins on 61-channel workload, non-linear wins on 14-channel emotion | Hinss: `bp_lr` best on both tasks; GAMEEMO: EEGNet > SVM > linear | Pick the model per dataset, not one family for everything |
| Raw accuracy can mislead | Hinss binary: SVM raw accuracy 0.695 but high recall 0.31 | Report balanced accuracy and per-class recall first |
| Confidence quality decides how often the system can act | At p ≥ 0.7: Hinss 3-class `bp_lr` keeps 8% of windows; binary `bp_lr` 51%; EEGNet valence 57% | Use the binary workload model and calibrated emotion model at runtime; freeze the gate from these coverage numbers |
| People differ a lot | GAMEEMO EEGNet per-subject range 0.44–0.93; Hinss `bp_lr` 0.41–0.61 | Report SD, worst subject and subject CI, not only the mean |
| Aggregating windows helps | GAMEEMO recording-level vote: EEGNet 0.695 → 0.787 | Supports the policy's 30 s persistence before acting |
| Inference is cheap | All models ≤ 0.9 ms per window (batched, M3 CPU; EEGNet on MPS); replay p95 processing ≈ 2 ms per interval | Model inference is not a bottleneck for the 2 s cadence |
| Training cost | Classical: seconds to ~5 min per full LOSO run; EEGNet GAMEEMO ≈ 7–10 min on the M3 GPU | Classical models are the practical default; deep models need a GPU |

## 6. Recommended models

| Use | Workload | Emotion (valence) |
|---|---|---|
| Report (best offline) | `bp_lr`: 0.512 (3-class), **0.670** (high vs not-high) | **EEGNet+cal** 0.695 (classical best: `bp_svm` 0.655) |
| Runtime demo (since contract v0.3) | **Binary `bp_lr`** high-workload model (auto-selected; 3-class model is the fallback) | `gameemo-valence_eegnet+cal` (auto-selected); `bp_svm` also works and needs no PyTorch |

With the binary workload model and the default 0.70 gate, both trained-model replay scenarios behave as declared: focus mode at 80 s and the break suggestion at 160 s in "Focus, then overload"; no break in "Negative mood, light workload" (`tests/test_backend.py`).

## 7. Not done in this round, and why

| Item | Why it was left out | What to say in the report |
|---|---|---|
| Permutation tests | ~15 min per GAMEEMO task and ~1.5 h per Hinss task; replaced by the subject-level Wilcoxon test and bootstrap CI | "Significance was tested at the subject level (Wilcoxon, bootstrap CI over subjects)" |
| Riemannian `ts_lr` with re-centering | Needs the test subject's unlabeled data, so it cannot run in replay; its midterm result was 0.548 (Hinss 3-class, earlier code) | Cite as the best offline Hinss result from the midterm, not deployable |
| ShallowFBCSPNet, extra EEGNet seeds | Time; EEGNet is reported with one seed (42) | "Single seed; deep-model variance across seeds not measured" |
| SAM-based valence labels | SAM ratings are scanned forms only | "Valence labels are game-based" |
| EEGNet on Hinss, leave-one-subject-out | Below the classical models in the midterm cross-session run (0.422 vs `bp_lr` 0.486); a LOSO run needs ~25 min on a GPU and the improvements in Section 4.5 to be worthwhile | "EEGNet on Hinss is reported from the midterm cross-session evaluation; see Section 4.5 for what is needed to make it competitive" |
| Final runs on a reproducible device | EEGNet runs used the Apple GPU (`mps`), which is fast but not bit-for-bit reproducible | Note the device; classical runs are deterministic on CPU |

## 8. Limitations

- **Labels are per recording.** Every window of a MATB block or game shares one label, so a model can partly learn recording-level drift rather than the state itself. LOSO removes subject leakage but not this.
- **Game-based valence.** Labels describe the game, not each participant's rated feeling (boring is counted as negative).
- **Possible order confound** for GAMEEMO arousal (and, if blocks were not counterbalanced, for Hinss workload).
- **Different people in the two datasets.** No joint workload × emotion accuracy can be claimed; the joint state in the demo is simulated.
- **Offline preprocessing.** GAMEEMO filtering is zero-phase over the whole recording, so the replay is not a causal real-time pipeline.
- **Not comparable to published GAMEEMO accuracies of 95–99%**, which split windows randomly so the same person appears in training and testing.

## 9. Reproduce

```bash
python scripts/preprocess.py
python scripts/run_queue.py --hours 2 --job "--dataset hinss --task workload_high --scheme loso --model bp_lr"   # etc., see MODEL_EVALUATION.md
python scripts/make_report.py            # regenerates model_results.md with all tables and subject statistics
python scripts/report.py results/<run>.json --plot   # confusion matrix + reliability diagram for one model
```
