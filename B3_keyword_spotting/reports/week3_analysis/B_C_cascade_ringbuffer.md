# Objectives B and C: host cascade and ring-buffer scheduling

**These are host-simulation results** from INT8 TFLite posteriors computed in Colab (scripts s07, s07b, s08). Device costs are inputs to the simulation, not measurements made here. Costs used:

| Cost | Value | Source |
|---|---|---|
| Features per hop | 28.9 ms | device-measured, reported by the team |
| Command model (DS-CNN64) per invoke | 440 ms | device-measured, reported by the team |
| Wake model (DS-CNN16) per invoke | 29.8 ms | **estimate**: 0.360 M MAC ÷ 12.07 M MAC/s, the rate implied by 5.313 M MAC in 440 ms |
| Energy gate | 0 ms | not measured |

**Check on the MAC-rate estimate.** At 12.07 M MAC/s, B3-0 (13.86 M MAC) would take 1148 ms per invoke. The reported B3-0 inference-only duty of 462% implies 1155 ms. The estimate agrees to within 1%.

## Test stream for the cascade (protocol fixed before any result was seen)

- **Base stream:** MLPerf `sd_card/long_wav.wav`, channel 0, with the 50 Marvin ground-truth intervals (the matched copy; see Objective A).
- **Inserted commands:** after each Marvin, one **test-split** command word (left/right/up/down/go/stop/on/off, 8 classes balanced). Details:
  - inserted 0.2–0.6 s after the Marvin ends (seed 2026);
  - trimmed to its energy extent with 50 ms padding;
  - mixed in at the Marvin's background-subtracted RMS.
  - All 50 were inserted (`results/B0_inserted_commands.csv`); the audio is in `results/cache/B_cascade_stream.wav`.
- **Background-only stretch:** 575–1200 s contains no events (speech, music, babble). Every command emitted there is a false command.

### Scoring

- A wake is correct under the S1 rule; a duplicate wake counts as false.
- A command is **correct only if all three hold:**
  - it follows a correct wake for that event;
  - its predicted label equals the inserted label;
  - its window overlaps the inserted word.
- Everything else emitted is a **false command**: commands after false wakes, and wrong labels after true wakes.
- **End-to-end recall** = correct commands / 50.
- **Operating-point rule (declared before looking):** the highest end-to-end recall with **≤ 8 false commands per 1200 s** (24/h, the project's ≤8 FP reference) and **estimated duty ≤ 100%**. Ties go to the lower duty.

## B1. Sweep and operating point

The sweep covered 3072 configurations (`results/B1_cascade_sweep.csv`; plot `plots/B1_cascade_operating_curve.png`):
- frontend ∈ {reset, continuous};
- gate ∈ {off, −60, −50, −45, −40, −35 dBFS};
- wake threshold ∈ {0.3 … 0.99};
- refractory ∈ {1.5, 2.5 s};
- policy ∈ {once with D = 0.75/1.0/1.25 s, repeated over 1.5 s};
- command threshold ∈ {0, 0.5, 0.7, 0.9}.

**Chosen operating point** (`results/B2_operating_point.json`): reset frontend, gate −35 dBFS, wake threshold 0.8, refractory 2.5 s, once-per-wake with D = 1.25 s, command confidence ≥ 0.9.

| Metric | Value |
|---|---|
| Wake detections: correct / false / duplicate | 21 / 140 / 0 |
| Command predictions emitted | 18 |
| **Correct events (end-to-end)** | **11 / 50 → recall 22%** |
| False commands | 7 (21/h) |
| Missed events | 39 |
| End-to-end precision | 61% |
| Command invocations | 161 |
| Estimated average duty | 23.0% |

Best configuration per frontend and policy under the same rule:

| Frontend | Policy | End-to-end recall | False commands | Duty (est.) |
|---|---|---|---|---|
| reset | once, D = 1.25 | 22% | 7 | 23–25% |
| continuous | once, D = 1.25 | 20% | 4 | 23.5% |
| continuous | repeated | 18% | 5 | 39% |

With false commands unconstrained, the best end-to-end recall is 36% (reset, repeated, 122 false commands).

**Interpretation: this is a weak result and it is reported as such.** The cascade solves the compute problem, cutting duty from 188% (command model on every hop) to about 23%. It does not yet solve accuracy.

## B2. Where events are lost (funnel, s07b, `results/B4_cascade_funnel_summary.csv`)

Values are % of the 50 events, reset frontend.

| Stage | Selected DS-CNN64 | DS-CNN40 KD | DS-CNN40 no-KD | DS-CNN32 KD |
|---|---|---|---|---|
| F0: command model on the clean inserted clip | 76 | 82 | 82 | 84 |
| F1: best in-stream window (oracle) | 68 | 66 | 84 | 66 |
| F2: window centred on the word | 52 | 52 | 54 | 48 |
| F3: once, D = 1.25 s after the true Marvin end (oracle wake) | 52 | 50 | 58 | 48 |
| F4: wake stage detects the Marvin (operating point) | 42 | 42 | 42 | 42 |
| F5: full cascade (≤ 8 false commands) | 22 | 20 | 16–20 | 20–22 |

Wake detection by background condition, selected operating point:
- words only: 50%;
- speech babble: 67%;
- jamendo music: 30%;
- classical music: 14%.

**Conclusions.**

1. **The wake stage is the largest loss.** 58% of Marvins are not woken at a threshold that keeps false commands ≤ 8. Music segments are worst.
2. **Command recognition in-stream at realistic timing is about 50%** (F2/F3), against 76–84% on the same clips without background. Noise at a median event SNR of 5 dB costs about 25 points.
3. The 50-clip F0 sample is small: 76% for the selected model, against 85.3% on the full test set. Differences between models of a few events (2 events = 4%) are within sampling noise.

**Next steps, in order of expected gain:**
- Retrain the wake model with music and running-speech negatives on the continuous frontend.
- Add background-noise augmentation at 0–10 dB SNR to command training.
- Align the command window to energy onset after the wake instead of using a fixed D.

## C. Ring buffer: once-per-wake vs repeated-hop (s08, `results/C2_ringbuffer_summary.csv`)

This is a discrete-event model of one core with non-preemptive invokes:
- audio arrives by DMA into a ring at no CPU cost;
- features have priority between invokes;
- 161 wake episodes come from the operating point;
- decisions use the same host posteriors.

| Metric | once (D = 1.25 s) | repeated, all hops (1.5 s) | repeated, newest window only |
|---|---|---|---|
| Command invocations per wake (mean / max) | 1.0 / 1 | 5.3 / 6 | 3.8 / 4 |
| Dropped windows (total) | 0 | 0 | 292 |
| Audio coverage of the 1.5 s listen period | 66% | 88% | 93% |
| Correct commands (same thresholds) | 11 | 12 | 6 |
| Detection latency, median (wake decision − Marvin end) | −0.02 s | −0.02 s | −0.02 s |
| Decision latency, median / max (command decision − word end) | **0.57 / 1.03 s** | 1.36 / 2.14 s | 0.95 / 1.37 s |
| CPU busy per wake (mean) | 0.44 s | 2.33 s | 1.66 s |
| Worst hop (features + one command invoke) | 468.9 ms | 468.9 ms | 468.9 ms |
| Idle hop (features + wake) | 58.7 ms | 58.7 ms | 58.7 ms |
| Max backlog of unfeaturised audio | 0.47 s | 0.69 s | 0.69 s |
| Time to get back to real time after a wake (max) | 1.75 s | 3.24 s | 2.24 s |
| **Audio ring needed (backlog + 1 hop)** | **0.72 s = 22 KB** int16 | 0.94 s = 29 KB | 0.94 s = 29 KB |

**Interpretation.** Every policy needs a ring buffer, because one command invoke (440 ms) is longer than a hop (250 ms).
- **Repeated-hop** gains one event (12 vs 11) for 5× the compute. It more than doubles the decision latency, because invokes queue behind each other.
- **Newest-window** repeated execution drops windows and loses events.
- **Recommendation: once-per-wake with a ≥ 1.0 s (32 KB) audio ring.** Firmware pseudocode is in `reports/C_firmware_pseudocode.md`.

All timings are simulated from the costs above. The wake-invoke time is an estimate and must be measured on the device.
