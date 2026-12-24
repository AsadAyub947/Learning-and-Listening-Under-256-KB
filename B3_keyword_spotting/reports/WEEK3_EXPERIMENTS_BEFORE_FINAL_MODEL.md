# B3 keyword spotting: every experiment after Progress Presentation 2

AI624 · Track B · Person C (B3). State of 2026-12-20.

> **This is the record of the work up to 20 December.** It ends with DS-CNN64-noise and its wake model DS-CNN16-noise. The final model came two days later: see `B3_FINAL_MODEL_REPORT.md`. That report also explains a fault in the last layer that affects the board accuracy of every model in this file. Cell numbers refer to the original `week3.ipynb`; `notebooks/B3_Week3.ipynb` shows the same work in sections 3.1 to 3.16.

**Labels used for every number:**
- **host**: INT8 or FP32 TFLite run in Colab;
- **device**: measured on the Nano 33 BLE Sense (all from Week 2);
- **ESTIMATE**: calculated, not measured.

**"Deployed" in this file always means the Week-2 models, never the noise-retrained ones:**
- **Deployed command model** = DS-CNN64, stride (2,4), PTQ INT8, `model_b3.tflite` (also named `model_b3_ds64_s24.tflite`): 22,539 params, 5.31 M MACs, 47.2 KB, 85.33 % test, 440 ms on the board.
- **Deployed wake model** = DS-CNN16, 2 blocks, 3 classes, `model_b3_wake.tflite`: 0.36 M MACs, 9.9 KB.
- **DS-CNN64-noise** (command) and **DS-CNN16-noise** (wake), Part D: the same two architectures retrained with noise, so new weights. They are never called "deployed".
- **DS-CNN16** in the Part D tables (for example "DS-CNN16 + model_b3") = the deployed wake model.
- **QAT candidate** = the same DS-CNN64 s(2,4) after the QAT fine-tune (Part B7), 86.87 %.

Parts A–F are host work: none of it was flashed by Person C. [Part G](#part-g) adds the first board runs of the packaged sketches (flashed and logged by the team on 2026-12-20).

**Parts:**
- [Part A](#part-a): first Week 3 experiments (cells 0–68).
- [Part B](#part-b): the follow-up work in `PersonC_Final`.
- [Part C](#part-c): the firmware package `B3_Deploy`.
- [Part D](#part-d): retraining with noise (DS-CNN64-noise and DS-CNN16-noise).
- [Part E](#part-e): the lineage across all of it.
- [Part F](#part-f): corrections and limits.
- [Part G](#part-g): first runs on the board (device).

---

<a id="part-a"></a>
## Part A: first Week 3 experiments (cells 0–68)

### A1. Retraining the chosen DS-CNN64 s(2,4) in FP32 (cells 6–13, 18)

The Week-2 FP32 weights of the selected model had not been saved; only the INT8 `.tflite` existed. We retrained the same architecture three times on `X_train_augmented` (49,089 clips), using Adam 1e-3, batch 100 and at most 30 epochs.

| Run | Setup | Val | Test (FP32, host) |
|---|---|---|---|
| Run 1 | seed 42, early stop patience 5 (stopped at epoch 6; best was epoch 1) | 80.28 % | 78.10 % |
| Run 2 | seed 123, patience 8 | **84.34 %** | **82.00 %** |
| Run 3 | no seed, patience 5 | – | 78.49 % |
| Week-2 deployed DS-CNN64 s(2,4) (reference) | INT8 `model_b3_ds64_s24.tflite` | – | 85.33 % |

**Finding:** none of the three runs reproduced the Week-2 model, and results varied from 78 to 82 % depending on seed and early stopping. Run 2 (82.00 %) became the KD teacher.

**What happened next:** Part B (D0) solved this by rebuilding an FP32 copy directly from the INT8 weights of the deployed DS-CNN64 s(2,4). That copy scores 85.95 % FP32 and 85.33 % INT8, exactly matching the deployed DS-CNN64 s(2,4).

### A2. QAT feasibility check (cells 19–20)

| Check | Result |
|---|---|
| TensorFlow / Keras | 2.22.0 / 3.15.1 |
| TF-MOT (`tensorflow_model_optimization`) | **not installed** |
| QAT API in Keras 3 | none (only `keras.Quantizer` and `keras.quantizers`) |

**Finding:** QAT was not possible in that environment as it was, so no QAT model was trained in these cells. Part B (D2) ran genuine QAT afterwards: TF-MOT 0.8.1 with legacy `tf_keras`, in a separate process.

### A3. Knowledge distillation: DS-CNN64 → DS-CNN32 (cells 21–28)

**Setup:**

| Item | Value |
|---|---|
| Teacher | Run 2: 82.00 % FP32 test, 24,267 params |
| Student | DS-CNN32 s(2,4): 8,043 params, 66.9 % fewer |
| Temperature / α | T = 3, α = 0.5 (hard-label CE + T²-scaled KL) |
| Training | Adam 1e-3, batch 128, at most 20 epochs, patience 4 |
| Stop | early stop at epoch 16; best val **79.98 %** |
| INT8 export | PTQ with 300 calibration clips, int8 in/out (input scale 0.1017, zp −128) |

**Results:**

| Model | Test (host) | Size |
|---|---|---|
| Teacher, FP32 | 82.00 % | – |
| Student, FP32 | 78.65 % (−3.35 pts vs teacher) | – |
| **Student, INT8** | **78.67 %** | **26.07 KB** |
| B3-0 baseline CNN, INT8 | 87.55 % | 83.77 KB |
| Deployed DS-CNN64 s(2,4), INT8 (`model_b3`) | 85.33 % | 47.2 KB |

**Finding:** the student is 69 % smaller than the baseline but loses 6.7 points against the deployed DS-CNN64 s(2,4). The teacher was the limit: 82 % against 85.95 % for the rebuilt teacher. Part B (D1) repeated KD with that better teacher; the DS-CNN32 student then reached 83.63 %.

### A4. Deployment handoff and spot-check (cells 29–41)

1. Before this step, `deployment/model_b3.tflite` was still the old 83.77 KB baseline CNN. We replaced it with the Week-2 DS-CNN64 s(2,4):
   - 47.2 KB;
   - SHA-256 starting `6682b12dc0c5`;
   - input scale 0.10196, zp −128;
   - output scale 1/256, zp −128;
   - SHA verified after copying.

   We also regenerated `model_b3.h` (291 KB).
2. The old spot-check file matched **0 of 100** clips in train, validation or test. It was int8 data from an unknown source. We therefore built a new deterministic spot-check: 100 test clips with seed 42.
   - **Host accuracy: 84 / 100.**
   - Saved files: input, labels and host predictions.
3. Wrote `model_b3_spec.txt`, which records:
   - architecture, quantisation, labels and frontend (30/20 ms, 40 channels, ×10/256, clip [0, 26]);
   - the device numbers from Week 2: 440 ms and 38.9 KB arena.
4. Built `PersonC_B3_Deployment_Handoff.zip` (190.6 KB, 6 files) for Person A.

### A5. Wake model on clips (cells 45–49)

The wake model is `model_b3_wake.tflite`: 3 classes (Marvin, other speech, silence), int8.

**Sanity check, 100 clips per class:**
- Marvin: 68 / 100 predicted as Marvin;
- silence: 99 / 100 correct;
- other speech: 100 / 100 correct.

**Threshold sweep on the full test split** (195 Marvin clips, 5,450 other clips, host):

| Threshold | TP | FP | FN | Recall | Precision |
|---|---|---|---|---|---|
| 0.10 | 163 | 58 | 32 | 83.6 % | 73.8 % |
| 0.30 | 147 | 18 | 48 | 75.4 % | 89.1 % |
| 0.50 | 127 | 8 | 68 | 65.1 % | 94.1 % |
| 0.70 | 107 | 4 | 88 | 54.9 % | 96.4 % |
| 0.90 | 74 | 2 | 121 | 38.0 % | 97.4 % |
| 0.95 | 60 | 0 | 135 | 30.8 % | 100 % |

### A6. Stream investigation: the start of the benchmark finding (cells 52–68)

**Stream:** we cloned MLPerf Tiny and loaded `sww_data_dir/long_wav.wav`:
- 1,200 s at 16 kHz;
- 50 labelled wake-word intervals;
- we built our own frontend with `audio_microfrontend`, 4,797 windows at a 250 ms hop.

**What we found:**
- The first 16 s of the file are digital silence, but labels sit at 9.5 s and 14.9 s.
- **7 of the 50 labelled events lie over pure silence** (peak < 0.001).
- The other stereo copy, `sd_card/long_wav.wav`, was not in the sparse checkout at that point.

**Wake-model stream results on that file** (1 s refractory; these numbers are superseded, see below):

| Threshold | TP / 50 | FP | FP/h | Recall on the 43 audible events |
|---|---|---|---|---|
| 0.1 | 21 | 423 | 1,269 | 48.8 % |
| 0.5 | 16 | 325 | 975 | 37.2 % |
| 0.9 | 12 | 205 | 615 | 27.9 % |

**Finding:** we suspected the benchmark itself. Part B (A-1) confirmed it:
- the mono file is an unseeded regeneration of the stream, so it does not match its labels (8 / 50 events over silence with a stricter test);
- the `sd_card` stereo copy matches all 50 labels.

**These stream numbers are therefore withdrawn, but the finding stands.**

---

<a id="part-b"></a>
## Part B: follow-up work (PersonC_Final, scripts s01–s11)

### B1. Benchmark fix (A-1)

| Check | Old mono file | `sd_card` stereo file |
|---|---|---|
| Labelled events in 0–100 s that contain audio | 1 / 8 | 8 / 8 |
| Audio bursts in 0–100 s inside a label | 1 / 7 | 8 / 8 (±10 ms) |
| Labelled events over digital silence | 8 / 50 | 0 / 50 |
| Constant shift (±2 s) or affine time-warp fix | no clean fit | not needed |

**Every stream number from Weeks 1–2 (and A6) is withdrawn.** All later work uses `sd_card/long_wav.wav`, channel 0.

### B2. Stream diagnosis on the matched file (A-3)

**Wake model, reset frontend, threshold 0.5:** 28 / 50 found, 364 FP (1,092 / h).

**By background:**

| Segment | Background | Events | Found | False alarms / h |
|---|---|---|---|---|
| 0–100 s | words only | 8 | 5 | 0 |
| 100–300 s | speech babble | 18 | 16 | 1,818 |
| 300–450 s | classical music | 14 | 4 | 24 |
| 450–600 s | jamendo music | 10 | 3 | 48 |
| 600–1200 s | speech, speech + music, babble | 0 | – | 1,176–1,896 |

**Findings:**
- Misses are concentrated under music (7 / 24 found). The median wake-word SNR is 5 dB, with a minimum of −5.9 dB.
- False alarms come from running speech.
- Running the frontend continuously, as the Nano does, raises recall at ≤ 100 FP/h from 0 % to **32 %** (78 / h).
- The 11-class model hears Marvin better (47 / 50 against 34 / 50) but fires just as often on speech.

### B3. Duty-cycle units (E)

The Week-2 constant `T_CMD = 5.31/12` was **0.4425 s**, labelled as ms, which understated duty by 1000×. Duty is compute time per 250 ms hop.

| Configuration | Duty | Source |
|---|---|---|
| B3-0 CNN on every hop | 474 % | device (reported) |
| DS-CNN64 on every hop (28.9 + 440 ms) | 187.6 % | device inputs |
| Wake only, idle (28.9 + wake) | 23.5 % with the wake at 29.8 ms (ESTIMATE) | see correction F1 |
| Gate closed (features only) | 11.6 % | device input |
| Cascade average at the operating point | 23.0 % (ESTIMATE) | host simulation |

### B4. Cascade: gate → wake → command (B)

**Test stream:** one test-split command word was inserted 0.2–0.6 s after each real Marvin (seed 2026, RMS-matched).

**Scoring:** a command counts only if all three hold: the wake was right, the label is right, and the window covers the word.

**Sweep:** 3,072 settings. The rule, fixed before looking: the most correct commands with ≤ 8 false per 20 min and duty ≤ 100 %.

**Chosen setting:**
- reset frontend;
- gate −35 dBFS;
- wake threshold 0.8;
- refractory 2.5 s;
- command 1.25 s after the wake;
- confidence ≥ 0.9.

**Result: 11 / 50 correct, 7 false (21 / h), precision 61 %, duty 23 % (ESTIMATE).** This is a host result, and the setting was tuned on this same stream.

**Funnel** (% of the 50 events kept at each stage, deployed DS-CNN64 s(2,4) + deployed wake DS-CNN16):

| Stage | % |
|---|---|
| Command model on the clean clip | 76 |
| Best window in the stream | 68 |
| Window centred on the word | 52 |
| Once per wake with the true wake | 52 |
| Wake detected | **42** |
| Full cascade | 22 |

**Wake detected, by background:** words 50 %, babble 67 %, jamendo 30 %, classical 14 %.

### B5. Ring buffer (C)

This is a host discrete-event simulation of one core.

| Policy | Runs per wake | Dropped windows | Correct | Decision latency, median / max | Back to real time | Ring needed |
|---|---|---|---|---|---|---|
| **Once per wake** | 1.0 | 0 | 11 | **0.57 / 1.03 s** | 1.75 s | 22 KB |
| Repeated, every hop | 5.3 | 0 | 12 | 1.36 / 2.14 s | 3.24 s | 29 KB |
| Repeated, newest window | 3.8 | 292 | 6 | 0.95 / 1.37 s | 2.24 s | 29 KB |

**Chosen:** once per wake with a **1.0 s int16 ring (32 KB)**. A hop that runs the command model is busy for 468.9 ms against a 250 ms budget, so the buffer is required.

### B6. Per-layer cost (F)

| Model | Params | MACs | Peak activations |
|---|---|---|---|
| B3-0 plain CNN | 76,875 | 13.86 M (second 3×3 conv alone: 8.85 M) | 76.3 KB |
| **DS-CNN64 s(2,4)** | 22,539 (TFLite, BN folded) | 5.31 M (pointwise 1×1 = **77 %**) | 31.3 KB; measured arena 38.9 KB |
| DS-CNN40 | 10,251 | 2.36 M | 19.5 KB |
| Wake DS-CNN16, 2 blocks | 1,571 | 0.36 M | 7.8 KB |

### B7. Compression: rebuilt FP32, KD and QAT (D0–D7)

**D0, rebuilding the FP32 model:**
- Dequantising the INT8 weights of the deployed DS-CNN64 s(2,4) into the same graph (BN folded) gives **85.95 % FP32**, and 85.33 % INT8 when re-quantised the same way.
- A different calibration draw alone moves accuracy by about 0.5 pts. Single-run differences under 1 pt are therefore not meaningful.

**D1, KD with the rebuilt teacher** (T = 4, α = 0.5, 30 epochs):

| Student, INT8 | Seed 42 | Seed 1 | Seed 2 | Mean ± sd | MACs | Size |
|---|---|---|---|---|---|---|
| DS-CNN40, KD | 86.27 | 83.56 | 83.97 | **84.60 ± 1.46** | 2.36 M | 31.0 KB |
| DS-CNN40, no KD (control) | 85.39 | 82.23 | 83.70 | 83.77 ± 1.58 | 2.36 M | 31.0 KB |
| DS-CNN32, KD | 83.63 | – | – | single run | 1.63 M | 26.1 KB |
| *DS-CNN32, KD, first run, A3 (82 % teacher)* | *78.67* | – | – | – | 1.63 M | 26.1 KB |

**D1 findings:**
- KD helps by about +0.8 pts on average, and a better teacher helps the DS-CNN32 student by +5 pts.
- On average, though, the DS-CNN40 student stays **below the deployed DS-CNN64 s(2,4) (85.33 %)**. The 86.27 % single run was seed luck: seeds 1 and 2 are significantly worse than the deployed DS-CNN64 s(2,4).
- **Not adopted.**

**D2/D7, genuine QAT** (TF-MOT 0.8.1, `tf_keras`, separate process), with a matched fine-tune + PTQ control:

| Arm, INT8, 3 seeds | Mean ± sd | vs deployed DS-CNN64 s(2,4), 85.33 % |
|---|---|---|
| **QAT** (9 epochs, LR 1e-4, from the rebuilt weights) | **86.81 ± 0.05** | +1.48 pts; McNemar p ≤ 1e-4 on every seed |
| Fine-tune + PTQ (control) | 86.72 ± 0.10 | +1.39 pts; p ≤ 3e-4 on every seed |
| QAT vs control, paired | – | p = 0.32 / 0.87 / 0.71, so **no difference** |

**D2/D7 findings:**
- The gain comes from the extra fine-tuning, not from quantisation awareness.
- QAT seed 42 was packaged as the **candidate**:
  - val 89.02 %, test 86.87 %;
  - 46,744 B;
  - same MACs; one extra QUANTIZE op.

**D3, candidates in the same cascade:**

| Command model | Correct / false |
|---|---|
| Deployed DS-CNN64 s(2,4) (`model_b3`) | 11 / 7 |
| QAT | 11 / 2 |
| FT + PTQ | 10 / 11 |
| DS-CNN40 KD | 10 / 2 |

**Pruning:** not tried. The Nano runtime gains no speed from unstructured sparsity, and structured pruning amounts to the width reduction already covered by D1.

### B8. 2D simulator (G)

`sim2d.py` drives a 2D robot from BLE NUS, USB serial or CSV replay. The protocol is `CMD,<label>,<conf>,<ms>`. Replay was tested locally; the BLE path is untested with hardware.

---

<a id="part-c"></a>
## Part C: ready-to-flash firmware package (B3_Deploy)

There are two complete folders:
- `b3_candidate_qat`: wake DS-CNN16 + QAT command model;
- `b3_backup_model_b3`: deployed wake DS-CNN16 + deployed DS-CNN64 s(2,4) (`model_b3`).

Each folder holds the sketch, model headers, config, golden vectors, `EXPECTED_RESULTS.md`, a host serial logger, a README and a zip.

**Pipeline in the sketch:**
1. PDM microphone at 16 kHz.
2. 1.024 s int16 ring (32 KB).
3. Continuous micro frontend (30/20 ms, 40 channels).
4. Energy gate (dBFS per hop).
5. Wake model on every open hop.
6. Command model once per wake, on the window ending D s later.
7. `CMD,<label>,<conf>,<ms>` over Serial and BLE NUS.

**Checks:**
- **Frontend against the TF source:** noise reduction and PCAN are on in both training and the device.
  - The micro_speech example's int8 mapping differs from the training mapping on **8.5 % of values**, so the sketch uses the training mapping (`q = round(min(raw·10/256, 26)/0.10196) − 128`).
- **Boot self-test:** golden vectors (audio → features → int8 input → output) from the host. The sketch prints SELFTEST and TIMING lines (latency, arena).
- **Resolver ops:** checked against the model ops.

**Host replay of the firmware logic** (continuous frontend, gate −35 dBFS, wake 0.7, refractory 2.5 s, D 1.0 s, confidence 0.5; settings tuned on the test stream):

| Command model | Correct | False |
|---|---|---|
| `model_b3` | 7 / 50 | 3 |
| QAT candidate | 7 / 50 | 6 |

**Stack:** Arduino Mbed OS Nano 4.6.0, Harvard_TinyMLx 1.2.4-Alpha, ArduinoBLE. **Not compiled or flashed by us.**

---

<a id="part-d"></a>
## Part D: retraining for noise (DS-CNN64-noise and wake DS-CNN16-noise)

### D1. What changed

The architectures, ops and memory are unchanged.

1. **Noise in training:** babble, synthetic music and background noise at −3 to 20 dB SNR on 80 % of clips. The noise banks are split train / val / test, with no leakage.
2. **Time shifts** of ±250 ms.
3. **Board-like features:** the frontend runs over 0.6–1.6 s of background before each clip (continuous state).
4. **Hard negatives:**
   - 3,000 background-only windows;
   - 2,000 partial words;
   - extra Marvin copies.

   That gives 66,509 training examples (51,509 new + 15,000 original).
5. **Fine-tuning from current weights:**
   - wake DS-CNN16-noise: fine-tuned from the deployed wake DS-CNN16 weights, 12 epochs;
   - command DS-CNN64-noise: from the FT+PTQ seed-1 model, 6 epochs, LR 2e-4;
   - every choice made on validation only.
6. **New firmware rule `B3_WAKE_CONSEC = 2`:** the board acts only when Marvin is above threshold on 2 hops in a row.
7. **Re-export at batch 1:** same 5 ops. Argmax agreement with the trained models is 100 %.

**Sizes:** wake 8.5 KB (was 9.9 KB), command 44.7 KB (was 47.2 KB).

### D2. Clip results (held-out test, INT8, host)

**Command model:**

| Model | Clean test | Noisy test | Clean val | Noisy val |
|---|---|---|---|---|
| model_b3 = deployed DS-CNN64 s(2,4) | 85.3 % | 51.3 % | 87.6 % | 52.5 % |
| QAT candidate | 86.9 % | 51.0 % | 88.8 % | 51.8 % |
| **DS-CNN64-noise** | **89.4 %** | **64.6 %** | 90.3 % | 66.1 % |

McNemar p ≈ 0 against both references.

**Wake model** (Marvin recall at a fixed false-accept rate):

| Model | Set | @ 1 % FA | @ 0.3 % FA | 3-class acc |
|---|---|---|---|---|
| Deployed wake DS-CNN16 | clean test | 82.6 % | 72.3 % | 98.1 % |
| Deployed wake DS-CNN16 | noisy test | 17.4 % | 7.7 % | 81.5 % |
| **Wake DS-CNN16-noise** | clean test | 84.1 % | 68.2 % | 96.3 % |
| **Wake DS-CNN16-noise** | noisy test | **37.4 %** | **23.1 %** | 76.0 % |

**Trade-off:** 3-class accuracy fell (98.1 → 96.3 % clean), and recall at 0.3 % FA on clean clips fell (72.3 → 68.2 %).

### D3. Full pipeline (test stream, settings chosen on a separate validation stream)

**Validation stream:**
- 1,200 s with 60 events and 80 distractors;
- built from validation words and validation noise;
- backgrounds: quiet, babble, music, background, mixed.

| Wake + command | Val correct / false | **Test correct / false** | Test wakes ok / false | Tuned on test (reference) |
|---|---|---|---|---|
| DS-CNN16 + model_b3 | 3 / 0 | **2 / 1** | 10 / 15 | 7 / 2 |
| DS-CNN16 + QAT | 2 / 0 | 2 / 3 | 6 / 12 | 7 / 2 |
| DS-CNN16 + DS-CNN64-noise | 6 / 2 | 11 / 4 | 18 / 36 | 12 / 5 |
| DS-CNN16-noise + model_b3 | 7 / 3 | 7 / 3 | 38 / 93 | 14 / 8 |
| DS-CNN16-noise + QAT | 6 / 2 | 8 / 9 | 38 / 93 | 12 / 7 |
| **DS-CNN16-noise + DS-CNN64-noise (recommended)** | 11 / 1 | **9 / 3** | 40 / 131 | 19 / 7 |

**Chosen setting for DS-CNN16-noise + DS-CNN64-noise:**
- no gate;
- wake threshold 0.5;
- 2 hops in a row;
- refractory 1.5 s;
- command 1.0 s after the wake;
- confidence ≥ 0.7.

**Stated openly:**
- The first rule (≤ 8 false on validation) gave DS-CNN16-noise + DS-CNN64-noise **15 right / 14 false** on the test stream. Real music caused 151 false wakes, against 5 on the validation stream.
- **After seeing that**, the cap was tightened to ≤ 2 false, giving 9 / 3. Both results are kept: `I4_streams_summary_cap8.csv` and `I4c_final_op.json`.

**Same setting for every pair** (the one chosen for the old pair), test stream:

| Pair | Correct / false |
|---|---|
| DS-CNN16 + model_b3 | 2 / 1 |
| DS-CNN16-noise + DS-CNN64-noise | 7 / 7 |

---

<a id="part-e"></a>
## Part E: lineage across all of it

| ID | Change | Clip accuracy (host) | Stream right / false | Cost | Status |
|---|---|---|---|---|---|
| B3-0 | Plain CNN | 87.55 %† | – | 1,155 ms, 474 % duty (device) | rejected |
| B3-3 | DS-CNN64 s(2,4), PTQ | 85.33 % | – | 440 ms, 38.9 KB arena (device) | deployed (`model_b3`) |
| W3-a | FP32 retrains of B3-3 (A1) | 78.1–82.0 % FP32 | – | – | not reproducible; replaced by D0 |
| W3-b | KD → DS-CNN32, 82 % teacher (A3) | 78.67 % | – | 26.1 KB, 1.63 M MACs | not adopted |
| B3-4 | Cascade + once-per-wake ring | – | 11 / 7 * | duty ≈ 28 % (ESTIMATE, wake 59.5 ms) | kept |
| B3-5 | QAT fine-tune | 86.81 ± 0.05 % | 11 / 2 * | same graph, 45.6 KB | B3_Deploy candidate |
| B3-6 | KD → DS-CNN40, rebuilt teacher | 84.60 ± 1.46 % | 10 / 2 * | 2.36 M MACs, 31.0 KB | not adopted |
| B3-7 | Firmware package, continuous frontend | – | 7 / 3 * (model_b3) | device: wake 62 ms, command 444 ms, duty 11–25 % | B3_Deploy backup folder runs on the board (Part G) |
| **B3-8** | **DS-CNN64-noise + wake DS-CNN16-noise, 2-hop wake rule** | **89.4 % clean / 64.6 % noisy** | **9 / 3 (val-chosen)** | 8.5 + 44.7 KB; device duty 37–40 % | **recommended; runs on the board (Part G)** |

**Notes:**
- \* Setting tuned on the test stream itself. With settings chosen on the validation stream, the old pair gets 2 / 1.
- † B3-0 may have been trained before the Week-3 split was fixed; possible leakage, not verified.

---

<a id="part-f"></a>
## Part F: corrections and limits

**F1. Wake-model latency.**
- Progress 2 measured the wake model at **59.5 ms on the Nano** (device). The Week-3 simulations (B3, B4, B5, D3) used 29.8 ms, a MAC-based ESTIMATE.
- Using the measured 59.5 ms:
  - wake-only idle duty is 35.4 %;
  - the cascade averages are about 28 % for the old pair and about 40 % for the noise-retrained pair (ESTIMATE; the host simulations gave 23.0 % and 27.6 %).
- Small models run at fewer MACs per second on the Nano: about 6 M MAC/s for the wake model against 12 M for the command model. MAC-based latency estimates for small models (DS-CNN40 "196 ms") are therefore optimistic. At the 8.8 M MAC/s seen for narrow models, DS-CNN40 would take about 270 ms.

**F2. Withdrawn numbers.** Every stream result computed on `sww_data_dir/long_wav.wav` (Weeks 1–2, A6, and the old A1–A7 results) is withdrawn.

**F3. Sample size.** There are 50 test events and 60 validation events, so differences of 1–3 commands are within noise.

**F4. Synthetic vs real music.** The noise-retrained models learned from synthetic music; the test stream has real music. That is why validation under-predicts false wakes.

**F5. Device runs.** Parts A–F use Week-2 device numbers only. Part G adds the first board runs of the packaged sketches; they confirm F1 (wake model ≈ 62 ms on the board).

**F6. Still open on the board:**
- a scripted live test with known words, so device accuracy can be scored;
- BLE link timing (`link_ms` was 0.0 because commands went over USB serial);
- a SELFTEST line for each folder.

<a id="part-g"></a>
## Part G: first runs on the board (device, 2026-12-20)

The team flashed the packaged sketches to the Nano 33 BLE Sense (nRF52840) and logged them over USB serial with `host/b3_serial_logger.py` and `host/sim2d.py`. All numbers in this part are **device**.

**Which run is which:**
- **Backup run:** the `b3_backup_model_b3` folder (deployed DS-CNN64 s(2,4) `model_b3` + deployed wake DS-CNN16). Settings: gate −35 dBFS, wake 0.7, refractory 2.5 s, D 1.0 s, confidence ≥ 0.5.
  - It was logged twice: a 140 s boot check and a 15-minute session in the 2D simulator.
- **DS-CNN64-noise run:** about 30 s of log. We identify it as the sketch with DS-CNN16-noise + DS-CNN64-noise from the log itself, not from a label:
  - a command at confidence 0.641 is rejected, which matches the DS-CNN64-noise threshold of 0.7 (the sketch with the Week 2 models uses 0.5);
  - the gate is open on 70–90 % of hops, which matches this sketch having the energy gate off (only refractory hops are skipped).

### G1. Build (as reported by the Arduino IDE)

| Item | Value |
|---|---|
| Flash | 276,848 B of 983,040 B (28 %) |
| RAM, static (globals incl. tensor arena and 32 KB audio ring) | 173,608 B of 262,144 B (66 %) |
| RAM left for stack and heap | 88,536 B |
| Board | nRF52840-QIAA, 1 MB flash, upload OK |

Everything fits with room to spare. As predicted, the noise retraining did not need more memory.

### G2. Timing measured on the board

| Measurement (device) | Backup run (Week 2 models) | DS-CNN64-noise run | What we had assumed |
|---|---|---|---|
| Frontend per 250 ms hop | 26.7–27.1 ms | 26.9–27.0 ms | 28.9 ms (Week 2) |
| **Wake model per invoke** | **61.8–61.9 ms (max 62.2)** | **62.7–62.8 ms (max 63.0)** | 59.5 ms (Week 2); 29.8 ms was a wrong ESTIMATE |
| Command model per invoke | 443.3–445.6 ms | 445.3–446.0 ms | 440 ms (Week 2) |
| Worst hop (features + command) | 470–473 ms | 472–473 ms | 468.9 ms (host simulation) |
| Max audio backlog | 462 ms of the 1,024 ms ring | 462 ms | 0.47 s (host simulation) |
| Ring overruns / ISR overflows | **0 / 0** | **0 / 0** | – |
| Duty, 10 s blocks | 10.8 % (quiet, gate closed) to 25.1 % | **37.2–39.8 %** | ≈ 40 % (ESTIMATE, Part F1) |
| Command window end → command sent | 447–462 ms | 448–462 ms | 0.57 s median decision latency (host simulation) |

**What this shows:**
1. **The ring buffer works on the board.** One command invoke makes a hop take about 470 ms, but the backlog never passes 462 ms of the 1,024 ms ring, and no audio was lost (0 resyncs, 0 overflows).
2. **The wake model really costs about 62 ms**, not 29.8 ms. The corrected duty estimate for the DS-CNN64-noise sketch (≈ 40 %) matches the board (37–40 %). The original host figure of 27.6 % was too low.
3. **The DS-CNN64-noise sketch costs more CPU** (37–40 % against 11–25 %) because its gate is off, so the wake model runs on every hop. Memory and per-invoke times are the same. This is still well under 100 %.
4. **Time from wake to command:** the window ends 1.0 s after the wake, plus about 450 ms, so a command is sent about 1.45 s after "Marvin" is detected. BLE time was not measured: `link_ms` = 0.0 because these runs used USB serial.

### G3. What the board decided (no ground truth yet)

These runs were live speech without a written list of what was said. They show what the board **did**, not its accuracy.

| Run | Wakes | Commands sent | Rejected | Rejected as |
|---|---|---|---|---|
| Backup, boot check (140 s) | 16 | 7 (right, left, up, down, stop, go, on) | 9 | 8 "unknown", 1 "off" at 0.461 |
| Backup, 2D simulator session | 66 | 27 (all 8 commands appear) | 39 | 38 "unknown", 1 "off" at 0.461 |
| DS-CNN64-noise (about 30 s) | 6 | 4 (go, stop, right, off) | 2 | 1 "left" at 0.641 (below 0.7), 1 "unknown" |

**Observation:** with the backup models, most rejected wakes come back as "unknown". The command window starts at the wake and lasts 1.0 s, so a command said slowly or after a pause may fall partly outside it; the old command model is also weak in noise (51 % on noisy clips). These are two hypotheses we have not tested.

The DS-CNN64-noise sample (4 of 6 sent) is too small to compare. A fair comparison needs the same scripted test on both folders: for example, 40 × "Marvin, <command>" from a fixed list, and 2 minutes of talking without "Marvin" to count false wakes.

### G4. Two small logging issues found (do not affect detection)

- **One `window_end_to_send_ms=4295404`** in the backup boot check. The real value is about 437 ms.
  - Cause in the sketch (`b3_cascade.ino`, line 401): `micros() - g_last_cb_us` is computed while the microphone interrupt can update `g_last_cb_us`. When that happens, the unsigned difference wraps around by 2³² µs (4,294,967 ms).
  - Fix: read the interrupt variables with interrupts off, and use a signed difference.
- **`b3_serial_logger.py` averages:** the end-of-run means include 10 s blocks with no wake or command runs, counted as 0. That gives "wake_ms_avg mean 53.03" and "cmd_ms_avg mean 349.13". The true per-invoke times are the max/per-block values above: about 62 ms and 444 ms.

## Where things are
See the folder table in the main `README.md`.
