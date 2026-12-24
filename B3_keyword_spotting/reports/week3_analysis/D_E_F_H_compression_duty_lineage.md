# Objectives D, E, F, H: compression, duty cycle, per-layer cost, lineage

## Common protocol

- All accuracies are **INT8 TFLite** on the same **5645-clip test set** (`features/X_test.npy`, Week-3 split).
- Preprocessing is identical: microfrontend 30/20 ms, 40 channels, ×10/256, clip [0, 26].
- Training data is `X_train_augmented` (49,089 clips); selection uses `X_validation` (5091 clips).
- PTQ calibration: 500 random augmented clips, seed 1.
- Paired comparisons against the deployed model use an exact McNemar test on the same clips.
- **The deployed model `deployment/model_b3.tflite` was not modified.** All new models are written to `PersonC_Final/models/`.

## D0. Recovering an FP32 copy of the deployed model (needed for KD and QAT)

The Week-2 FP32 weights of the selected model were never saved; only the INT8 tflite exists. `dsq_build.py` rebuilds the DS-CNN64 s(2,4) graph with BatchNorm folded into the conv biases, then loads the **dequantised INT8 weights**.

| Check | Result |
|---|---|
| Dequantised FP32 copy | val 88.12%, **test 85.95%** |
| Deployed INT8 | test **85.33%** (reproduced exactly) |
| Re-PTQ of the dequantised copy (new calibration draw) | test 85.79%; argmax agrees with deployed on 98.46% of clips |

**Interpretation:** the reconstruction is faithful. The PTQ calibration draw alone moves accuracy by about 0.5 pp; McNemar p = 0.004 on 51 vs 25 discordant clips. **Any single-run difference below about 1 pp must therefore be treated with suspicion.**

## D1. Knowledge distillation (teacher = dequantised deployed model; T = 4, α = 0.5; 30 epochs)

| Student (INT8 PTQ) | Params | MACs | Flash | Seed 42 | Seed 1 | Seed 2 | **Mean ± sd** |
|---|---|---|---|---|---|---|---|
| DS-CNN40 s(2,4) **with KD** | 10,251 | 2.36 M | 31.0 KB | 86.27 | 83.56 | 83.97 | **84.60 ± 1.46** |
| DS-CNN40 s(2,4) **no KD** (control) | 10,251 | 2.36 M | 31.0 KB | 85.39 | 82.23 | 83.70 | **83.77 ± 1.58** |
| DS-CNN32 s(2,4) with KD | 7,179 | 1.63 M | 26.1 KB | 83.63 | — | — | single run |
| Week-3 DS-CNN32, KD from an 82% teacher | 7,179 | 1.63 M | 26.1 KB | 78.67 | — | — | earlier work |
| Deployed DS-CNN64 (PTQ) | 22,539 | 5.31 M | 47.2 KB | | | | 85.33 |

McNemar against the deployed model:
- Seed 42 KD student is better (298 vs 245 clips, p = 0.026).
- Seeds 1 and 2 KD students are **worse** (p < 0.003).

**Interpretation, as a negative result:**
- KD from the stronger teacher helps the 40-wide student by about +0.8 pp on average.
- It improves the 32-wide student by +5 pp over Week 3, mainly because the teacher is better (85.95% vs 82%).
- On average, **a 40-wide student does not match the deployed model**. The 86.27% single run was seed luck.
- DS-CNN40 is therefore **not** a defensible replacement on accuracy. It remains interesting for latency: 2.4 M MACs, an estimated 196 ms, against 440 ms measured for the deployed model.

## D2. Genuine QAT (TF-MOT 0.8.1, tf_keras 2.22)

QAT was run in a separate process because TF-MOT does not support Keras 3.
- `quantize_model` wraps 14 layers with fake-quant nodes.
- Training starts from the dequantised deployed weights: 9 epochs, LR 1e-4 halved every 3 epochs, best-val checkpoint.
- **Control arm:** identical fine-tune without fake-quant, followed by the same PTQ. This separates "QAT" from "trained longer".

| Model (INT8) | Test | Flash | Better / worse clips vs deployed | McNemar p |
|---|---|---|---|---|
| **QAT, seed 42** | **86.87** | 45.6 KB | 222 / 135 | < 0.0001 |
| FT + PTQ control, seed 42 | 86.63 | 44.7 KB | 237 / 164 | 0.0003 |
| QAT, seed 1 / seed 2 | 86.77 / 86.80 | 45.6 KB | 260 / 179, 267 / 184 | ≤ 0.0001 |
| FT + PTQ control, seed 1 / seed 2 | 86.82 / 86.71 | 44.7 KB | 242 / 158, 252 / 174 | ≤ 0.0002 |

- The QAT graph is the deployed graph (same ops, params 22,539, MACs 5.313 M) plus one `QUANTIZE` op before the FC. The latency should be unchanged, but it is **not measured on the device**.
- The fake-quant model starts at 19.6% val accuracy (uninitialised quantiser ranges) and recovers to 87.2% after one epoch.

### D7. QAT seed repeats (seeds 42, 1, 2): `results/D7_qat_seed_repeats.csv`

| Arm | INT8 test, mean ± sd (n = 3) | Range | vs deployed 85.33% |
|---|---|---|---|
| **QAT** | **86.81 ± 0.05** | 86.77–86.87 | +1.48 pp; p ≤ 1e-4 for every seed |
| FT + PTQ control | 86.72 ± 0.10 | 86.63–86.82 | +1.39 pp; p ≤ 3e-4 for every seed |
| QAT vs control (paired, same seed) | – | – | p = 0.32 / 0.87 / 0.71: **no significant difference** |

**Conclusion (defensible):**
- A short, low-LR fine-tune of the deployed DS-CNN64 from its own dequantised weights gives a **reproducible +1.4 to 1.5 pp INT8 test gain**: 3 of 3 seeds, each significant against the deployed model.
- **QAT itself adds nothing measurable over PTQ** for this model. PTQ loss was already small (FP32 85.95% → INT8 85.33%).
- The gain therefore comes from the extra training (the Week-2 model appears under-trained or early-stopped), not from quantisation awareness. Report it as "QAT ≈ PTQ, extra fine-tuning helps".

**Packaged candidate** in `deployment/candidate_b3_5/`, chosen by **validation** accuracy (not test): QAT seed 42.

| Property | Value |
|---|---|
| Accuracy | val 89.02%, INT8 test 86.87% |
| Size | 46,744 B |
| Input quantisation | same as deployed: scale 0.10196, zp −128 |
| Output quantisation | int8, scale 1/256, zp −128 |
| Ops | AVERAGE_POOL_2D, CONV_2D, DEPTHWISE_CONV_2D, FULLY_CONNECTED, QUANTIZE, RESHAPE, SOFTMAX |
| Files | `model_b3_candidate.tflite`, `model_b3_candidate.h` (C array, sha256 in the header), `MODEL_CARD.json` |

Person A must make sure every op above is registered in the op resolver.

**Status:** host-validated candidate only. It has **not** been flashed, and its latency and arena have **not** been measured on the device. **`deployment/model_b3.tflite` remains the selected model**; its sha256 prefix 6682b12dc0c565a8 was verified unchanged.

## D3. Candidates inside the same cascade (same wake stage, same operating point)

| Command model | End-to-end recall | Precision | Correct | False commands | Duty (est.) |
|---|---|---|---|---|---|
| Deployed DS-CNN64 PTQ | 0.22 | 0.61 | 11 | 7 | 23.0% |
| **DS-CNN64 QAT** | **0.22** | **0.85** | 11 | **2** | 23.0% |
| DS-CNN64 FT + PTQ control | 0.20 | 0.48 | 10 | 11 | 23.0% |
| DS-CNN40 KD, seed 42 | 0.20 | 0.83 | 10 | 2 | 19.8% (est. latency) |
| DS-CNN32 KD | 0.20 | 0.63 | 10 | 6 | 19.0% (est. latency) |

All differences in correct commands are ±1 event out of 50 and are not significant. QAT's drop in false commands (7 → 2) is suggestive but involves only 5 events.

## D4. Pruning

**Not done.** Pruning was not attempted because:
- TFLM on Cortex-M4 gains no speed from unstructured sparsity;
- structured pruning is, in effect, the width reduction already evaluated in D1 (64 → 40 → 32 channels).

## E. Duty cycle with correct units

Duty = compute time per 250 ms hop ÷ 250 ms.

| Configuration | Duty | Basis |
|---|---|---|
| Old Week-2 constant `T_CMD = 5.31/12` | 0.4425 **s**, not ms | bug: understated duty 1000× |
| B3-0 plain CNN every hop, reported | 474% (incl. features), 462% (inference only → 1155 ms) | reported by the team |
| B3-0 every hop, MAC model | 471% | estimate; cross-checks 474% |
| **B3-3 selected every hop** | **187.6%** (28.9 + 440 ms); inference only 176.0% | measured inputs |
| Wake-only idle (features + DS-CNN16 every hop) | 23.5% | 28.9 measured + 29.8 estimated |
| Gate closed (features only) | 11.6% | measured input |
| One hop containing a command invoke | 468.9 ms busy per 250 ms hop | needs the ring buffer (Objective C) |
| **Cascade at the chosen operating point, averaged over 1200 s** | **23.0%** (inference only: 11.5%) | host simulation, measured + estimated costs |

**Measured vs estimated:**
- **Measured** (reported by the team, device): 28.9 ms features, 440 ms command (selected model), the B3-0 474/462%.
- **Estimated**: wake model 29.8 ms; all other models' latency, scaled from MACs at 12.07 M MAC/s; gate cost ≈ 0.
- No new device measurements were made in this work.

## F. Per-layer parameters and MACs

Computed from the exported TFLite graphs (`results/per_layer/*.csv`). BatchNorm is folded, so TFLite params are smaller than Keras params: 24,267 in Keras − 2,304 BN + 576 folded biases = 22,539.

**B3-0 plain CNN:** 76,875 params, 13.857 M MACs, peak activation pair 76.3 KB.

| Op | Out | Params | MACs |
|---|---|---|---|
| Conv 3×3 | 49×40×32 | 320 | 0.564 M |
| MaxPool | 24×20×32 | – | – |
| Conv 3×3 | 24×20×64 | 18,496 | **8.847 M (64%)** |
| MaxPool | 12×10×64 | – | – |
| Conv 3×3 | 12×10×64 | 36,928 | 4.424 M |
| MaxPool + FC | 1920 → 11 | 21,131 | 0.021 M |

**B3-3 selected DS-CNN64 s(2,4)** (identical for the QAT model): 22,539 params, 5.313 M MACs, peak activation pair 31.3 KB (measured arena 38.9 KB).

| Op | Out | Params | MACs |
|---|---|---|---|
| Conv 10×4, stride (2,4) | 25×10×64 | 2,624 | 0.640 M |
| 4 × [DW 3×3 | 25×10×64 | 640 | 0.144 M |
| + PW 1×1] | 25×10×64 | 4,160 | **1.024 M each (77% total)** |
| AvgPool + FC | 64 → 11 | 715 | 0.0007 M |

**DS-CNN40 KD:** 10,251 params, 2.360 M MACs, peak activation pair 19.5 KB. Same layout at width 40: PW 1×1 is 0.40 M each, DW 0.09 M each, first conv 0.40 M.

**Wake DS-CNN16, 2 blocks:** 1,571 params, 0.360 M MACs, peak activation pair 7.8 KB.

**Where the cost is:** in the DS-CNN, the 1×1 pointwise convs dominate both MACs and params, and both scale with width². That is why going from width 64 to 40 cuts MACs 2.25×. In B3-0 the second 3×3 conv at 24×20 resolution alone costs 8.8 M MACs.

## H. Lineage B3-0 → B3-7, re-evaluated on one protocol

Stream columns use the 11-class model's P(marvin) as a standalone detector on the **matched** stream (S1 scoring).

| Step | What changed | Test acc. | Flash | MACs | Latency | Stream TP/FP @0.5 | Status |
|---|---|---|---|---|---|---|---|
| **B3-0** | plain CNN baseline | 87.55%† | 84.7 KB | 13.86 M | 1155 ms (reported) | 40 / 62 | rejected: 474% duty, cannot run in real time |
| **B3-1** | Week-2 data fixes (`b3_baseline_int8_w2`)† | 78.46%† | 84.7 KB | 13.86 M | ≈1148 ms (est.) | 48 / 250 | superseded |
| **B3-2** | smoothing / refractory sweep (post-processing only) | – | – | – | – | Week-2 numbers were on the mismatched stream: **invalid**. Re-measured as A11 | kept as detector variants V0–V5 |
| **B3-3** | **DS-CNN64 s(2,4) PTQ (selected, deployed)** | **85.33%** | 47.2 KB | 5.31 M | **440 ms measured** | 46 / 415 | **kept**: 2.6× faster than B3-0 |
| B3-3 alternatives | DS-CNN64 s(2,2) / DS-CNN32 s(2,2) | 81.20 / 70.84% | 47.2 / 24.7 KB | 10.6 / 3.3 M | est. 880 / 270 ms | 42/352, 43/491 | rejected |
| **B3-4** | cascade: gate → wake DS-CNN16 → command once per wake | – | +9.9 KB | +0.36 M per hop | – | **end-to-end 22% recall, 7 false cmds / 20 min, duty 23%** | kept for compute; accuracy is the open problem |
| **B3-5** | genuine QAT from deployed weights | 86.81 ± 0.05% (3 seeds) | 45.6 KB | 5.31 M | est. = 440 ms | 45 / 356 | **candidate, packaged**: +1.5 pp and significant; QAT ≈ FT + PTQ; needs a device check before it replaces B3-3 |
| B3-5 control | same fine-tune, PTQ | 86.72 ± 0.10% (3 seeds) | 44.7 KB | 5.31 M | est. = 440 ms | 44 / 325 | control |
| **B3-6** | KD to DS-CNN40 / DS-CNN32 | 84.60 ± 1.46% (3 seeds) / 83.63% | 31.0 / 26.1 KB | 2.36 / 1.63 M | est. 196 / 135 ms | 46/360, 44/297 | not adopted (below deployed on average); latency option |
| **B3-7** | integration: ring buffer + once-per-wake firmware + BLE/serial to the 2D sim | – | – | – | – | design + host simulation + local replay test | **not integrated on the device** (Person A) |

† **Caveat on B3-0 / B3-1:**
- The mapping of `b3_baseline_int8*.tflite` files to B3-0 and B3-1 is inferred from file names.
- These models may have been trained before the Week-3 split was fixed. Their test numbers (87.55% and 78.46%) are therefore **not guaranteed leak-free** on this split; this was not verified.
- Their stream numbers on the matched stream are valid.
