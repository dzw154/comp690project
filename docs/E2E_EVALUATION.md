# End-to-End Evaluation (replay system)

Dec 7, 2026 · `python scripts/eval_e2e.py --gates 0.55 0.6 0.7` · raw output: `results/e2e_eval.json`

This evaluates the whole loop, not the classifiers alone: recorded EEG window → model → confidence gate → joint state → 30 s persistence → action. Scenarios run through the real backend engine (`backend/engine.py`) with the trained held-out fold models, on a simulated clock (1.85 h of replay in about 16 s).

Models: workload `hinss-workload_high_bp_lr_loso_train-only`, emotion `gameemo-valence_eegnet+cal_loso_train-only_mps`. Each recording is scored by the model trained without that person.

## How it is scored

- **Ground truth** per 2 s interval: the true joint state from the recordings' labels (Hinss difficult = high workload; GAMEEMO calm/funny = positive mood) through the same rule the policy uses. It is the intended state of the simulated scenario, not a measured state of a person.
- **Correct action:** focus mode fired while the true state is productive focus, or a break fired while it is overload. Anything else is a **false trigger**.
- **Episode:** a stretch of true productive focus or overload lasting at least 30 s. It is **caught** if its action fires during it (or within 10 s after).
- **Trigger precision** = correct / all actions; **trigger recall** = caught / all episodes; **false triggers per hour** = false triggers / replay hours.

### Scenario sets

| Set | What | Why |
|---|---|---|
| **shipped** | The 2 trained-model demo scenarios (`backend/scenarios/`) | Shows the demo behaves as declared. Subjects were chosen because their held-out models read them well, so this is a best case. |
| **generated** | 30 scenarios, one pair per held-out Hinss subject (all 15) with a GAMEEMO subject, two templates: **focus → overload** (easy 60 s → difficult; positive game → negative game at 130 s; expects 1 focus + 1 break) and **medium + negative** (3 min; expects nothing) | Not hand-picked: the fair estimate of how often the system acts wrongly or misses. |

## Results

| Set | Gate | Replay | Actions | False triggers | Trigger precision | Trigger recall | False triggers / h | Onset → action (median) | Unknown time |
|---|---|---|---|---|---|---|---|---|---|
| shipped | 0.70 | 0.09 h | 2 | 0 | 1.00 | 1.00 (2/2) | 0 | 30 s | 16% |
| **generated** | **0.70** (default) | 1.75 h | 5 | 1 | **0.80** | **0.13** (4/30) | **0.57** | 32 s | 81% |
| generated | 0.60 | 1.75 h | 15 | 5 | 0.67 | 0.33 (10/30) | 2.86 | 39 s | 59% |
| generated | 0.55 | 1.75 h | 21 | 8 | 0.62 | 0.43 (13/30) | 4.57 | 46 s | 38% |

| Runtime metric | Value | Target (design.md) |
|---|---|---|
| Processing latency per 2 s interval (window → decision), p50 / p95 | **1.3 ms / 1.5 ms** (Apple M3, CPU inference) | p95 < 1 s ✓ |
| Processing latency through the HTTP server, one session at 8× speed, p50 / p95 | 6.5 ms / 12 ms | p95 < 1 s ✓ |
| Webhook round trip, local receiver, p50 / p95 | 0.5 ms / 0.6 ms (all succeeded) | Measures only the local HTTP stack; run with `--webhook-url <Slack incoming webhook>` for a network number |
| Onset → action | ~30–46 s median | Expected: dominated by the 30 s persistence rule by design |

## What it shows

1. **The demo is not a fluke of the pipeline.** On the shipped scenarios every declared action fires at the right time and nothing else fires.
2. **At the default 0.70 gate the system is cautious.** On subjects nobody picked, it makes 0.57 false triggers per hour (within the design target of at most 1) and 80% of its actions are correct, but it catches only 13% of focus/overload episodes and spends 81% of the time in "Unknown".
3. **The gate trades false triggers against misses.** Lowering it to 0.55 triples recall (0.43) but raises false triggers to 4.6 per hour. For an assistant that interrupts people, few false triggers is the safer default, so 0.70 stays.
4. **The emotion side is the bottleneck.** In the generated set 20% of GAMEEMO windows are rejected for artifacts and 45% of the remaining ones fall below the 0.70 gate; either breaks the 30 s run the policy needs. Workload windows are rarely rejected.
5. **Speed is not a concern.** Inference and policy take about 1.5 ms per 2 s interval; the delay a user sees comes from the deliberate 30 s persistence rule.

## Ways to raise recall (not done)

- Better artifact handling for GAMEEMO (repair instead of reject windows), so fewer intervals are invalid.
- A longer stale-input bridge (currently 2 intervals) so one rejected window does not break a 30 s run.
- A separate gate per model (the calibrated emotion model could use a different threshold from the workload model).
- Aggregating over several windows before gating (the recording-level vote raises valence accuracy from 0.70 to 0.79, MODEL_REPORT §4.3).

## Limitations

- Ground truth is the scenario's intended state from dataset labels (game-based mood, task-level workload), not an observed state of a real person; the two signals come from different people.
- 30 generated scenarios, 1.75 h of replay: small; the numbers will move with more scenarios.
- Webhook latency here excludes network time unless a real URL is passed.
