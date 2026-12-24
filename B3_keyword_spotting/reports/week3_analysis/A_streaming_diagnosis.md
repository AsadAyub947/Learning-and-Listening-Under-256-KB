# Objective A: streaming diagnosis (B3 keyword spotting)

**Scope.** Every number here was produced in our Colab runtime (week3.ipynb, cells appended after M71) by the scripts in `PersonC_Final/scripts/` (s01, s02, s02b, s02c, s03). Logs are in `PersonC_Final/logs/` and CSV/PNG outputs in `results/` and `plots/`.

**Scoring S1 is unchanged from notebook cell M70:**
- Each window is 1 s long and ends at `t`.
- An episode is a firing that starts > 1 s after the previous episode start.
- An episode is a true positive (TP) if `[t−1, t]` overlaps an unmatched ground-truth interval.
- A later hit on an already-matched interval is a duplicate, and duplicates count as false positives (FP).
- FP/h = FP / (1200 s / 3600).

## Confirmed findings

### A-1. The audio file and the ground-truth file did not belong together (root cause)

| | |
|---|---|
| **Issue** | Stream recall was low (TP 21/50 at threshold 0.5) and did not improve with any detector change. 8 of the 50 ground-truth intervals lay over exact digital silence. |
| **Experiment** | s02c: sparse-checkout of the MLPerf `benchmark/runner/sd_card` copy of the stream. Burst detection in the word-only region (0–100 s) of both wav copies, compared against `sww_long_test.json`. |
| **Result** | See the table below. |
| **Interpretation** | The mono file in `sww_data_dir` is a **different, unseeded regeneration** of the stream. MLPerf's `build_long_wav_def.py` uses `np.random.default_rng()` with no seed. The burst durations in the mono file are a reshuffle of the ground-truth durations (same clips, new positions). **All stream metrics computed before this work (Week 1–2 and A1–A7) used mismatched ground truth.** They describe a broken benchmark, not the models. |
| **Action** | All later stream work uses `sd_card/long_wav.wav`, channel 0 (s03 onwards). The old numbers are kept in `results/A1…A7*` for traceability and must not be quoted as model performance. |

| | `sww_data_dir/long_wav.wav` (used before) | `sd_card/long_wav.wav` |
|---|---|---|
| Format | mono | stereo, L == R |
| SHA-256 (first 16 hex) | 88fac49666d13f85 | acb95161fce395ab |
| Ground-truth intervals in 0–100 s that contain audio | 1/8 | 8/8 |
| Bursts in 0–100 s that fall inside a ground-truth interval | 1/7 | 8/8 (±10 ms) |
| Ground-truth intervals over digital silence (whole stream) | 8/50 | 0/50 |

### A-2. The old timing constant was in seconds, not milliseconds

| | |
|---|---|
| **Issue** | The Week-2 notebook had `T_CMD = 5.31 / 12` labelled "ms" (value 0.44). |
| **Result** | 5.31 M MAC ÷ 12 M MAC/s = 0.4425 **s** = 442.5 ms. This matches the device-measured 440 ms. |
| **Interpretation** | The duty cycles computed from it were understated by 1000×. Corrected in Objective E. |

### A-3. Re-measured wake curves on the matched stream (s03, A10–A13)

Wake model (DS-CNN16, 3 classes), reset frontend, all 50 events:

| Threshold | TP | FP | FP/h | Recall |
|---|---|---|---|---|
| 0.3 | 33 | 401 | 1203 | 0.66 |
| 0.5 | 28 | 364 | 1092 | 0.56 |
| 0.7 | 24 | 303 | 909 | 0.48 |
| 0.9 | 21 | 227 | 681 | 0.42 |

Best recall under an FP/h cap (A11):

V0 to V5 are numbers of detector settings, not model versions.

| Detector | ≤1000/h | ≤300/h | ≤100/h | ≤30/h |
|---|---|---|---|---|
| V0 wake, reset frontend (as trained) | 50% | 18% | none | none |
| **V1 wake, continuous frontend (as on device)** | 60% | 48% | **32% (78/h)** | 12% (15/h) |
| V2 11-class DS-CNN64 P(marvin) | 84% | none | none | none |
| V4 wake, 3-window mean | 52% | 26% | 6% | 2% |
| V5 11-class P(marvin), 2-window mean | 86% | 56% | none | none |

Per background condition (A12), wake model at threshold 0.5:

| Segment | Background | Events | TP | FP | FP/h (local) |
|---|---|---|---|---|---|
| 0–100 s | words only | 8 | 5 | 0 | 0 |
| 100–300 s | speech babble ×8 @0.05 | 18 | 16 | 101 | 1818 |
| 300–450 s | classical music @0.5 | 14 | 4 | 1 | 24 |
| 450–600 s | jamendo music @0.5 | 10 | 3 | 2 | 48 |
| 600–750 s | speech @0.75 | 0 | — | 49 | 1176 |
| 750–900 s | speech @0.75 + music @0.5 | 0 | — | 53 | 1272 |
| 900–1200 s | speech babble ×7 @0.2 | 0 | — | 158 | 1896 |

**Interpretation.**
- Misses are concentrated in **music** segments: 7/24 detected. The event SNR there is low (median event SNR 5.0 dB; minimum −5.9 dB, under classical music).
- False alarms come almost entirely from **speech** backgrounds; there are none in the word-only region.
- The 11-class DS-CNN64 hears Marvin much better (P(marvin) ≥ 0.5 at the best offset for 47/50 events, against 34/50 for the wake model). However, its false alarms on speech are just as high.
- The binding constraint is **false alarms on speech**, which is a property of the training data: the "unknown" class does not contain running speech. It is not a scoring artefact.

## Rejected hypotheses

| Hypothesis | Experiment | Verdict |
|---|---|---|
| Ground truth is shifted by a constant offset | A4 shift scan ±2 s | Best TP 19 at the edge (+2 s) of the scan range. No clean offset exists, which is consistent with a reshuffle, not a shift. Superseded by A-1. |
| Ground truth needs an affine time warp (a·t + b) | s02b grid search | Optimum at the boundary (a = 0.5). Identity scored 18 hits, below the null-distribution median of 24. Rejected as an artefact. |
| Feature-domain mismatch (stream louder or quieter than training) | A5 feature means | Means: stream 8.70, test Marvin 8.99, unknown 8.44. No gross mismatch. |
| The detector post-processing is the bottleneck | A7 detector variants on the old stream | All variants ≤23% recall. Meaningless on the mismatched stream; re-run as A11. |

## Open hypotheses (not verified)

- **H-1. Frontend state on the device.** The micro_speech frontend runs continuously on the Arduino (noise reduction and PCAN state carry over), while training resets it per clip. On the host, continuous features change wake behaviour substantially (V0 vs V1: at ≤100 FP/h, 0% vs 32% recall). Whether the device frontend matches the host `audio_microfrontend` op bit-exactly is **not verified**. It needs a device dump of feature frames for a known wav.
- **H-2. Wake-model training data.** The wake model's misses in music suggest too little music in its augmentation. Not tested (it would require retraining the wake model).

## Next step

Retrain the wake model with MLPerf-style backgrounds (music and running speech) as negatives, using the continuous frontend. This is the largest remaining lever (see Objective B funnel: the wake stage loses 58% of events).
