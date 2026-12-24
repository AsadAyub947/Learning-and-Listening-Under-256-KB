# Progress, Week 1 → Week 3

AI624 Track B, Group 17. Each week lists what was done and what was measured. The lineage tables at the end list every change: what measurement motivated it, its effect, and whether it was kept.

Labels: **DEVICE** = Nano, **HOST** = same INT8 model on a computer, **EMULATED** = real sketch on an emulated Cortex-M4, **ESTIMATE** = calculated. KB = 1,000 B; KiB = 1,024 B.

| Week | Dates | B1 Teach-a-Gesture | B3 Keyword spotting |
|---|---|---|---|
| 1 | to 29 Nov | Baseline, forgetting, memory wall | Baseline, real-time deficit, streaming failure |
| 2 | to 6 Dec | Replay under the SRAM budget | Streaming fixes, DS-CNN, cascade |
| 3 | to 20 Dec (board runs to 22 Dec) | Narrow network + QAT, the full loop on the board | Corrected benchmark, ring buffer, noise training, compression, final temporal model, BLE |

---

## Week 1

### B1
- **Data:** 6DMG MATLAB export, 21 right-handed users. Split 12 train / 2 validation / 7 visitors (1,686 / 280 / 981 samples). 14 base gestures pre-trained; 6 rotational gestures taught in a fixed order.
- **Baseline:** plain 1D CNN (16/32/64), 10,206 parameters, 106,880 MACs. HOST: 87.2 % FP32, 86.1 % INT8 on visitors.
- **Export fix:** the Nano runtime has no `EXPAND_DIMS` kernel, so the same network was re-expressed as Conv2D(k×1) with batch 1 (4 operators, 17.3 KB, same accuracy).
- **On the board (DEVICE):** 10.4 ms per inference (10.3 M MAC/s); arena 3.4 KB used of 32 KB reserved; 164 KiB SRAM free → learning budget; 268 KB flash image; spot-check 39/40.
- **Forgetting without replay (HOST):** old gestures 87 % → 0 % after the first new gesture, balanced 0.08. Training conv3 as well keeps 31.5 % at 3 epochs (head only: 0 %), a tie at 1 epoch, and nothing at 10 or more epochs.
- **Memory wall:** full-network training at batch 1 needs about 150 KB, 83 % of it weights + gradients + momentum (12 B per parameter). That leaves room for only 37 raw replay samples. At batch 5 the saved activations push the deeper settings over the budget.
- **IMU check (DEVICE):** |a| = 1.01 g at rest; gyro bias (1.7, 1.3, 2.5) °/s with 0.3 °/s noise. Segmentation thresholds: start above 30 °/s, end below 15 °/s for 150 ms.

### B3
- **Data:** Speech Commands V2, official splits (43,089 / 5,091 / 5,645 clips), 11 classes, wake word "Marvin".
- **Baseline:** plain 2D CNN (32/64/64), 76,875 parameters, 13.86 M MACs. HOST: 87.55 % INT8 (FP32 87.4 %).
- **Export fixes:** a dynamic-batch `Flatten` produced `SHAPE/STRIDED_SLICE/PACK`; it was replaced by one fixed `RESHAPE` and the orphan tensors were pruned. Outputs are identical on 100/100 clips. The model array was made `const` so it stays in flash.
- **On the board (DEVICE):** 1,156 ms per 1 s window (12.0 M MAC/s); arena 78.9 KB (the first conv output alone is 61 KB); 70 KB SRAM free. With 28.9 ms of features per hop → **474 % duty cycle**: cannot run always-on.
- **Streaming failure attributed by three tests:** keyword alignment in the window, negatives drawn only from isolated words, and no smoothing. *The stream numbers from this week were later withdrawn; see Week 3.*

## Week 2

### B1
- **Arena 32 → 4 KB:** free SRAM 164 → 192 KiB (**196,580 B**, DEVICE), exactly the 28 KiB predicted. Inference time and 39/40 agreement unchanged. The raw replay buffer grows from 38 to 112 samples.
- **Raw vs latent replay at 3 splits + pool, 2 budgets, 7 visitors (HOST, identical update rule):** at 192 KiB, raw replay reaches 0.79 ± 0.06, the best setting, and beats conv2 on 7/7 visitors. At 164 KiB conv2 had been best (0.76), because raw replay was starved. Pool stores everything but only the head learns (taught ≈ 0.5): a plasticity limit.
- **Policies:** herding loses to class-balanced random in 57 of 77 paired runs → discarded.
- **Storage precision:** 4-bit doubles capacity for about −0.01 on latent splits and made the starved conv1 split usable at 164 KiB. 2-bit collapses every split → discarded.
- **Per visitor:** old gestures stay at 82–87 % after every taught gesture; twist mirror confusion 0.50 → 0.07; balanced accuracy 0.72–0.85 across visitors.
- **Training time (DEVICE step × 600):** raw 27.5 s, conv1 20.2 s, conv2 9.6 s, pool 0.7 s per gesture. One training epoch on the board matched the host to 5 significant digits. Gesture end → label: 0.69 ms preprocessing + 10.4 ms inference.
- **Chosen:** raw replay, random, 8-bit, 112 samples.
- **Segmentation on board recordings:** 6 gesture-sized segments, 2 false triggers, 5 run-ons during continuous handling → fix planned for Week 3.

### B3
- **Streaming fixes:** random keyword placement, 4,000 partial-word negatives, background noise → silence, LibriSpeech → unknown; smoothing with a refractory period. Clip accuracy on centred test clips fell 87.6 → 78.5 %.
- **Architecture (all DEVICE-timed):**

  | Model | Clip accuracy | Time | Arena | Status |
  |---|---|---|---|---|
  | DS-CNN32, stride (2,2) | 71.0 % | 371 ms | 36.0 KB | too weak |
  | DS-CNN64, stride (2,2) | 81.1 % | 880 ms | 70.1 KB | too slow |
  | **DS-CNN64, stride (2,4)** | **85.3 %** | **440 ms** | **38.9 KB** | chosen |

  MACs predict time poorly: narrow depthwise layers run at 8.8 M MAC/s and the wake model at 6.0 M MAC/s, against 12.1 M MAC/s for the wider layers.
- **Wake model:** DS-CNN16, 0.36 M MACs, 97.9 % on 3-class clips, 59.5 ms (DEVICE).
- **Cascade gate → wake → command:** on the board with simulated 1-in-10 triggers, mean duty 41.4 % (no gate, features excluded), but the worst hop reached 200 %: one command invoke (440 ms) is longer than a hop.

## Week 3

### B1
- **Width reduction with QAT:** the 8/16/32 network has 2,934 parameters and 30,912 MACs (3.5× fewer), and the INT8 model is 8,952 B (wide: 17,736 B). PTQ drop 2.96 points → QAT drop 0.51 points; 90.6 % INT8 on visitors.
- **What the freed SRAM buys:** full training of the narrow network needs 56.4 KB instead of 153.3 KB, so raw replay holds 365 samples instead of 112. Replay after conv1 (256 B per sample) holds 573.
- **Narrow trained in full vs wide trained selectively, same budget:** 0.76–0.77 vs 0.765–0.791. All within the visitor spread, so it is a tie and we kept the cheapest option: **narrow, latent replay after conv1, random, 8-bit, 573 samples: 0.777 ± 0.058** (old 0.890, taught 0.665, mirror 0.24). A second notebook run chose narrow raw replay (0.782 ± 0.051), which is also a tie.
- **Full loop on the board (DEVICE):**
  - learning memory 192,573 B (plan 196,480 B, budget 196,580 B); total SRAM 249,344 of 262,144 B (95 %); peak while training 194,061 B;
  - training step 173–210 ms → 5.2–6.1 s per gesture (Week 2: 27.5 s);
  - inference 4.39 ms INT8, 38/40 agreement (37/40 for the float copy);
  - scripted continual-learning check, visitor J3 streamed over serial (1,372 test recordings in 34 s): balanced 0.605 on the board vs 0.662 on the host (old 0.826 vs 0.845, taught 0.384 vs 0.478, mirror 0.115);
  - live teaching with the Nano IMU: 18.4–22.4 s per gesture, up to 20 classes, with base and new gestures recognised;
  - end of gesture → label 307.1 ms (300 ms end-of-gesture wait + 1.2 ms preprocessing + 5.9 ms inference).
- **Host link fix:** large USB writes overran the CDC buffer (`E teach frame timeout`), so writes are now 64-byte chunks.

### B3
- **The benchmark file was wrong.** The mono `long_wav.wav` used in Weeks 1–2 is an unseeded regeneration of the stream: 8 of 50 labels sit on silence. The `sd_card` stereo copy matches all 50. All Week 1–2 stream numbers were withdrawn. On the matched file the Week 2 wake model finds 28/50 wake words with 364 false alarms in 20 minutes; misses cluster under music, false alarms under speech.
- **Ring buffer:** the command model runs once per wake on a 1 s int16 ring (32 KB). Simulated median decision latency 0.57 s; on the board the buffer never overflowed.
- **Units fix:** a Week 2 timing constant was in seconds but labelled ms (duty understated 1000×), corrected.
- **Compression of DS-CNN64 against PTQ (HOST):** QAT gives 86.81 ± 0.05 %, but the fine-tune + PTQ control gives 86.72 ± 0.10 %, which is not significant → the gain comes from fine-tuning. KD to DS-CNN40 gives 84.60 ± 1.46 %, still below the deployed 85.33 % → not adopted.
- **Noise training (DS-CNN64-noise, now the backup):** clean 85.3 → 89.4 %, noisy 51.3 → 64.6 %; wake noisy recall at 1 % false accepts 17.4 → 37.4 %; stream 2/1 → 9/3 (settings chosen on validation).
- **Board run of the backup firmware (20 Dec, DEVICE):** features 27 ms, wake 62 ms, command 444–446 ms, worst hop 473 ms, 0 audio lost, duty 10.8–25.1 %. With BLE on, every stage was 1.6–1.8× slower. The self-test showed a command-model difference of 51 → **TFLM dense-layer scale bug**.
- **Final model:**
  - search over 9 temporal networks, distilled from two host-side teachers;
  - Taylor structured pruning of 25 % of channels (−42 % MACs, −0.3 / −1.0 points);
  - noise stage with distillation (3 seeds);
  - last dense layer re-quantised to one scale (`fc_fix.py`).

  **TC-ResNet k5, pruned: 93.64 % clean, 74.88 % noisy, 1.04 M MACs, 105.7 KB, arena 10.7 KB.** Discarded: unstructured sparsity (no speed-up), hybrid 2D/temporal networks, half time resolution, and a first pruning score that was worse than random.
- **Final board runs (DEVICE):**

  | | USB | BLE on |
  |---|---|---|
  | Command invoke | 93.3–94.8 ms (boot 89.65, PASS) | 98.3–182.5 ms |
  | Worst hop | 121.4 ms | 230.5 ms |
  | Duty cycle | 10.7–17.2 % | 16.2–26.0 % |
  | Flash / RAM | 344,704 B / 173,656 B | 584,504 B / 198,784 B |
  | Audio lost | 0 | 0 |

  Self-test: wake 0, command 1, features 1,960/1,960 exact, end-to-end wake 0.992 on board and host. Stream (EMULATED): 15 correct / 1 false of 50 (backup: 10/3).

---

## Lineage: B1

| ID | Change | Motivated by | Effect (balanced, HOST, unless stated) | Status |
|---|---|---|---|---|
| B1-01 | Wide 16/32/64 CNN, FP32 | project baseline | 87.2 % on visitors | reference |
| B1-02 | Post-training INT8, Conv2D(k×1) export | TFLM on the Nano; missing `EXPAND_DIMS` | 86.1 %; 10.4 ms, 17.3 KB (DEVICE) | kept |
| B1-03/04 | Teach without replay, head only / conv3 + head | establish forgetting | 0.08; old 0.00 | control |
| B1-05 | Raw replay, 38 samples (164 KiB) | old 87 → 0 % | 0.69 | superseded |
| B1-06 | Latent replay conv1 / conv2 / pool | raw buffer starved (memory wall) | 0.71 / 0.76 / 0.66 at 164 KiB | conv2 best at 164 KiB |
| B1-07 | Herding instead of random | small buffers | −0.03 to −0.06 | discarded |
| B1-08 | 4-bit replay | conv1 starved | ±0.01 on latents, −0.02 raw | option, not used |
| B1-09 | 2-bit replay | push capacity | −0.25 to −0.52 | discarded |
| B1-10 | Arena 32 → 4 KB | 3.4 of 32 KB used | budget +28 KiB (DEVICE) | kept |
| B1-11 | Raw replay, 112 samples | B1-10 | 0.791 ± 0.057, mirror 0.07; 27.5 s per gesture | kept (Week 2) |
| B1-12 | Narrow 8/16/32, PTQ | 12 B/param training cost; flash, MACs | 88.2 %, −2.96 pt vs FP32 | superseded by B1-13 |
| B1-13 | Narrow + QAT | PTQ drop | 90.6 %, −0.51 pt; 4.39 ms (DEVICE) | kept |
| B1-14 | Narrow, latent replay after conv1, 573 samples | freed training SRAM | 0.777 ± 0.058 (tie with B1-11), mirror 0.24 | kept (final) |
| B1-15 | Live teach-and-recognise loop on the Nano | integration | 5.2–6.1 s training, 307 ms to label, J3 0.605 | done |

## Lineage: B3

| ID | Change | Motivated by | Effect | Status |
|---|---|---|---|---|
| B3-0 | Plain CNN | baseline | 87.55 %; 1,156 ms; 474 % duty | baseline |
| B3-1/2 | Data fixes + smoothing | alignment, negatives, repeated firing | clip 78.5 %; stream withdrawn | superseded |
| B3-3 | DS-CNN64, stride (2,4) | 61 KB first activation; 1,156 ms | 85.33 %; 440 ms; arena 38.9 KB | kept (Week 2) |
| B3-3x | DS-CNN32 (2,2) / DS-CNN64 (2,2) | same | 71.0 % / 81.1 %; 371 / 880 ms | discarded |
| B3-4 | Cascade + 1 s ring, command once per wake | worst hop 200 % | 0 audio lost; duty 10.8–25.1 % (DEVICE) | kept |
| B3-5 | QAT fine-tune | PTQ | 86.81 ± 0.05 % = control 86.72 ± 0.10 % | not adopted |
| B3-6 | KD → DS-CNN40 | cheaper command model | 84.60 ± 1.46 % < 85.33 % | not adopted |
| B3-7 | Noise training, 2-hop wake | misses under music, false alarms on speech | 89.4 / 64.6 %; stream 9/3 | kept (backup) |
| B3-8 | TC-ResNet k5 + KD | command 445 ms > hop | 89.6 %; 1.79 M MACs | parent |
| B3-9 | Taylor channel pruning 25 % | MACs | 1.04 M MACs; −0.3 pt | kept |
| B3-9x | Unstructured 50/80 %, random/L1 scores, hybrids, half time | – | no speed-up / 74–89 % | discarded |
| B3-10 | Noise KD stage + last-layer fix | noisy accuracy; self-test diff 51 | **93.64 / 74.88 %; 93–95 ms; 15/1 stream** | **final** |

## Still open
- Scored live tests: B3 spoken words were not recorded; the B1 live demo was not scored.
- B3 per-operator profile with CMSIS-NN vs reference kernels.
- B1 segmentation misses and false triggers re-counted after the Week 3 fix.
- Wake-word robustness under real music (174 false wakes in 20 minutes; the command model rejects almost all of them).
