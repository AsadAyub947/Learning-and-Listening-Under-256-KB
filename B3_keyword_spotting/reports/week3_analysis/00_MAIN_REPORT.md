# Person C / B3 keyword spotting: final report

## 0. Ground rules followed

**Where the numbers come from:**
- Everything ran in the existing Colab runtime (`week3.ipynb`, cells appended). Nothing was run locally and presented as Colab output.
- **No hardware was touched in this work. Nothing was flashed.**
- Device numbers are the **reported by the team** measurements: features 28.9 ms per hop, command model 440 ms, arena 38.9 KB, B3-0 duty 474% / 462%.
- Every other latency is an **estimate** from MACs at the effective device rate (5.313 M MAC / 0.440 s = 12.07 M MAC/s). It is labelled `ESTIMATE` in every table.

**Metric conventions:**
- Clip-level metrics (accuracy on 5645 test clips) and stream-level metrics (TP, FP, FP/h, recall on the 20-minute stream) are kept in separate tables.
- Stream scoring definition S1 (`b3lib.score_s1`) is fixed for all stream numbers:
  - detections are refractory episodes;
  - a TP is an episode whose 1 s window overlaps an unmatched GT interval;
  - duplicates count as FP.

**Preserved artifacts:** `deployment/model_b3.tflite` and the handoff zip were not modified (sha256 verified).

## 1. Headline findings

1. **Earlier stream metrics were invalid** (Objective A).
   - The stream wav used in Weeks 2 and 3 (`sww_data_dir/long_wav.wav`, mono) does **not** match the ground-truth annotations.
   - The stereo `sd_card/long_wav.wav` (channel 0) does match: L == R, all 50 GT events are audible, and the GT timestamps align with energy.
   - All stream numbers here are re-measured on the matched wav. **Week-2/3 stream numbers must not be quoted.**

2. **On the matched stream, the standalone wake detector is weak.**
   - At threshold 0.5: 28/50 events found, with 364 FP (1092 FP/h).
   - Best variant under 100 FP/h (continuous frontend): 32% recall at 78 FP/h.
   - Cause: the events sit at a median **5 dB SNR** under music and babble. Recall is 4/14 in the classical-music segment and 3/10 in the jamendo segment.
   - Most FPs come from long background-only segments.

3. **The cascade (Objective B) fixes compute but not accuracy.**
   - Chain: energy gate → DS-CNN16 wake → DS-CNN64 command once per wake.
   - Average duty falls from **187.6% to 23%** (estimated).
   - End-to-end recall is only **22%** (11/50), with 7 false commands per 20 min and precision 0.61.
   - The funnel shows the losses:
     - wake stage: 42%;
     - command accuracy on in-stream audio, given a correct wake: about 52%, against 76% on the clean inserted clips.

4. **Ring buffer (Objective C):** run the command model once per wake on a stored **≥1.0 s (32 KB int16) audio ring**.
   - A command invoke makes one hop 468.9 ms busy, so real time is lost for about 1.75 s.
   - That is acceptable with a ring buffer.
   - Repeated-hop policies double the decision latency (median 1.36 s) and gain only +1 correct command.

5. **Compression (Objective D):**
   - **KD to DS-CNN40 is not a defensible replacement**: 84.60 ± 1.46% over 3 seeds, against 85.33% deployed.
   - **A short fine-tune of the deployed model from its dequantised weights gives a reproducible +1.4 to 1.5 pp**:
     - QAT: 86.81 ± 0.05%;
     - FT + PTQ: 86.72 ± 0.10%;
     - 3 of 3 seeds are significant against the deployed model (McNemar p ≤ 3e-4);
     - QAT vs PTQ is not significant.
   - The QAT model is packaged as a **candidate** (`deployment/candidate_b3_5`) at the same MACs and graph. **It is not flashed and has no device latency or arena yet**, so B3-3 stays selected until Person A measures it.

6. **Duty cycle units (Objective E):** the Week-2 `T_CMD = 5.31/12` was **0.4425 s labelled as ms**, which understated duty 1000×. Corrected figures:

   | Configuration | Duty |
   |---|---|
   | B3-0 every hop (reported by the team) | 474% |
   | B3-3 every hop | 187.6% |
   | Wake-only idle | 23.5% |
   | Cascade average | 23.0% |

## 2. Milestone log

| # | What changed | What ran (script → outputs) | Result | Remaining issue | Next action |
|---|---|---|---|---|---|
| M1 | Audit; set up `PersonC_Final/` and the `pc_run` logger | s00 | Folder tree on Drive; all originals untouched | Plan PDF missing | – |
| M2 | Cached stream features and probabilities | s01 → `cache/` | Old stream: wake TP 21/50 @0.5; 8 of 50 GT intervals lie over digital silence | Impossible GT | Diagnose |
| M3 | Diagnosis | s02, s02b, s02c → A0x CSVs and plots | Shift and affine searches fail (no clean offset); the mono wav is an unseeded regeneration of the stream; sd_card stereo wav matches GT | Old stream numbers invalid | Re-evaluate on the matched wav |
| M4 | Matched-stream evaluation, detector variants V0–V5, per segment, SNR | s03 → A10–A13, A11 plot | Wake 28/50 @0.5, 364 FP; median SNR 5 dB | Wake model weak in music and noise | Cascade with a gate; report honestly |
| M5 | Per-layer tables | s04 → `results/per_layer`, F summary | PW 1×1 = 77% of DS-CNN64 MACs | – | – |
| M6 | FP32 reconstruction and KD | dsq_build, s05 → D0, D1 | Reconstruction faithful (85.95 FP32 / 85.33 INT8); DS-CNN40 KD 86.27% (seed 42) | Single seed | Seed repeats |
| M7 | KD seed repeats and McNemar | s05b → D3 | KD 84.60 ± 1.46, no-KD 83.77 ± 1.58: **not better than deployed** | – | Try QAT |
| M8 | Genuine QAT (TF-MOT, subprocess) and FT + PTQ control | s06 → D2, models | QAT 86.87, control 86.63 (seed 42) | Single seed | Seed repeats |
| M9 | Cascade simulation, 3072-config sweep, operating point | s07 → B0–B3, plots | E2E recall 22%, 7 false, duty 23% | Wake stage is the bottleneck | Funnel analysis |
| M10 | Cascade funnel and candidates in the cascade | s07b → B4, D4 | Wake 42% → command 52% in-stream | – | – |
| M11 | Ring-buffer simulation | s08 → C0–C2 | Once-per-wake recommended; ring ≥ 1.0 s | Not on the device | Person A firmware |
| M12 | QAT McNemar, QAT in the cascade, per-layer of the candidates | s10 → D5, D6 | QAT p < 1e-4 vs deployed; in the cascade 11 correct / 2 false | – | – |
| M13 | Lineage and duty table on one protocol | s09 → H1, E1 | Table H; units fixed | B3-0/B3-1 split leakage unverified | – |
| M14 | QAT seed repeats (seeds 1, 2) | s06 ×2 (subprocess), s10b → D7 | QAT 86.81 ± 0.05, FT + PTQ 86.72 ± 0.10; QAT ≈ PTQ | – | Package the candidate |
| M15 | Package the B3-5 candidate | s11 → `deployment/candidate_b3_5` | tflite, C header and model card; deployed model hash unchanged | Not flashed | Person A: measure latency and arena |
| M16 | 2D simulator (BLE / serial / replay) | sim2d.py (local test only) | Headless replay passed locally | BLE path untested with hardware | Person A: flash the BLE snippet |

## 3. Limitations, stated plainly

- **No new device measurements.** The cascade duty, the ring-buffer latencies and every non-selected model's latency are host simulations built on 2–3 measured constants. The wake model's 29.8 ms is an estimate.
- **The cascade stream is synthetic:** test-split commands inserted 0.2–0.6 s after each real Marvin, RMS-matched. It measures the pipeline, not real user behaviour.
- **One 20-minute stream with 50 events.** Every stream-level difference of ±1–2 events is noise.
- **B3-0 / B3-1** test accuracies may include split leakage (trained before the Week-3 split; not verified). Their file-to-step mapping is inferred.
- **Pruning was not attempted** (see D4 for why). Distillation was attempted, and the negative result is reported.
- **B3-7 integration is not done on the device.** It exists as pseudocode, a host simulation and a simulator only.
