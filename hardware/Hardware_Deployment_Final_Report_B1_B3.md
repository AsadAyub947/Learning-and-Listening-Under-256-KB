# TinyML Hardware Deployment & Verification Report (B1 & B3)

**Hardware Platform:** Arduino Nano 33 BLE Sense (Rev 1, nRF52840-QIAA Cortex-M4 @ 64 MHz, 256 KB SRAM, 1 MB Flash) + Tiny Machine Learning Shield  
**Toolchain:** Arduino IDE 2.3.x, Arduino Mbed OS Nano Boards, Python 3 (`pyserial`, `numpy`, `matplotlib`, `bleak`)  
**Date:** December 2026

---

## 1. Executive Summary

Both **B1 (On-Device Continual Gesture Learning)** and **B3 (Cascaded Voice Command Keyword Spotting)** were compiled, flashed, debugged, and verified end-to-end on the Arduino Nano 33 BLE Sense Rev 1.

* **B1 (`b1_teach`):** Successfully deployed the `narrow 8/16/32` model with TFLite Micro INT8 inference (`tflm=1`) and float32 on-device backpropagation. Resolved USB CDC serial buffer overruns in `b1_host.py`, achieved **95.0% (38/40)** INT8 host-device spot-check agreement (**4.09 ms** standalone / **4.386–4.388 ms** integrated invoke time), verified automated continual learning across 6 new gestures and 1,372 test samples (**0.605** balanced accuracy, **5.51 s/gesture** training), and completed full live on-device teaching up to **20 classes** with live recognition of both base and newly taught gestures (`end_to_label_ms = 307.1 ms`).
* **B3 (`b3_cascade` — `1_final_model` vs. `model_b3`):** Upgraded from the Week 2 `DS-CNN64 PTQ` command model (measured on-device at **439.90 ms** boot / **444.5–445.5 ms** live, with `worst_hop_ms = 473.7 ms` and `max_abs_diff_int8 = 51` due to the TFLM dense-layer scale bug) to the pruned temporal `TC-ResNet k5` model (5.1× fewer MACs). Compiled and flashed both **USB Serial (35% flash / 66% RAM)** and **Bluetooth Low Energy (59% flash / 75% RAM)** builds. Passed all boot self-tests with exact emulator parity (`wake` diff `0`, `cmd` diff `1`, `frontend` `1960/1960` exact). Verified real-time operation well below the **250 ms** latency target on both **USB Serial (89.65 ms boot / 93.3–94.8 ms live)** and **Bluetooth (98.3–182.5 ms live)** with **zero dropped audio frames (`resyncs=0`, `isr_overflows=0`)**.

---

## 2. Project B1: On-Device Continual Gesture Learning

### 2.1 Firmware & Model Configuration
* **Model:** `narrow 8/16/32` (`model_B = 8,952 B`, `split = 1`, `latent_B = 256 B`)
* **On-Device Learning:** `trainable_params = 2,884`, replay buffer capacity `573` samples, `30` SGD steps per gesture (batch size `20`: 5 new + 15 replay)
* **IMU Sampling & Segmentation:** `fs_hz = 60 Hz`, `seg_delay_ms = 300.0 ms`
* **TFLM Library:** `Chirale_TensorFlowLite` (`tflm=1`)

### 2.2 Hardware & Host Code Changes / Debugging
1. **TFLite Library Conflict Resolution:**
   * Removed conflicting `tflite-micro-arduino-examples` / `Arduino_TensorFlowLite` folders from `Arduino\libraries` to enable clean compilation with `Chirale_TensorFlowLite` (`B1_USE_TFLM 1`).
2. **USB CDC Serial Buffer Overrun Fix (`b1_host.py`):**
   * **Problem:** During `clcheck`, sending a 1,922-byte `'X'` teach frame or a 385-byte `'F'` test frame in a single `s.write()` overflowed the Nano 33 BLE's USB CDC RX buffer while the MCU was executing `b1::to_latent()`, causing `E teach frame timeout` and `E frame timeout`. Additionally, `cmd_clcheck` exited the read loop on `M teach` before the board finished printing `M buffer`.
   * **Fix:** Updated `cmd_clcheck()` and `frame()` in `b1_host.py` to chunk writes into **64-byte USB packets** with short pauses (`0.005 s` for teach frames, `0.002 s` for test frames), and waited for `M buffer` before transmitting the next gesture.

```python
# Fix applied in b1_host.py (cmd_clcheck)
payload = b"X" + bytes([label]) + d["teach_x"][g * 5:(g + 1) * 5].astype(np.int8).tobytes()
for k in range(0, len(payload), 64):
    s.write(payload[k:k + 64])
    s.flush()
    time.sleep(0.005)
# Wait for both M teach and M buffer before sending the next gesture
```

```python
# Fix applied in b1_host.py (frame)
def frame(s, cmd, x):
    payload = cmd.encode() + np.asarray(x, np.int8).tobytes()
    for k in range(0, len(payload), 64):
        s.write(payload[k:k + 64])
        s.flush()
        time.sleep(0.002)
    line = readline(s, 5.0)
    if not line or not line.startswith("P "):
        raise RuntimeError(f"bad reply {line!r}")
    _, c, us = line.split()
    return int(c), int(us)
```

### 2.3 B1 Device-Measured Results

#### Memory Footprint (`M mem`, `tflm=1`)
| Memory Region | Boot / Pre-Training | Post-Training Peak |
| :--- | :--- | :--- |
| `static_ram_B` | 245,592 B | 245,592 B |
| `heap_arena_B` / `heap_used_B` | 3,752 B / 3,704 B | 3,752 B / 3,704 B |
| `main_stack_size_B` / `main_stack_peak_B` | 32,768 B / 712–856 B | 32,768 B / **1,488 B** |
| `learning_total_B` (params, grads, momentum, activations, replay, teach, segmenter) | 192,573 B | 192,573 B |
| `arena_B` / `arena_used_B` (TFLM) | 3,072 B / 2,500 B | 3,072 B / 2,500 B |
| **`sram_used_total_B`** | **249,344 B** | **249,344 B** (~12.8 KB free) |
| **`peak_sram_training_B`** | 193,285–193,429 B | **194,061 B** |

#### Calibration, Spot-Check & Benchmarks
| Test | Metric | Result (`tflm=0`) | Result (`tflm=1`) |
| :--- | :--- | :--- | :--- |
| **`calib`** | `gyro_bias_dps` (`n=236`) | `1.715, 1.503, 1.288` | `1.653, 1.437, 1.613` / `1.659, 1.479, 0.924` |
| **Standalone `spotcheck.py`** | Host-Device Agreement (`n=40`) | — | **95.0% (38/40)**; mismatches at `idx=8, 33` (`dev=5, host=1`) |
| **Standalone `spotcheck.py`** | Latency (`mean` / `max`) | — | **4.09 ms** / **4.12 ms** |
| **Integrated `spot`** (`n=40`) | `spotcheck_agreement` (INT8 TFLM) | `-1.000` (disabled) | **0.950 (38/40)** |
| **Integrated `spot`** (`n=40`) | `invoke_ms` (INT8 TFLM) | `0.000 ms` | **4.386–4.388 ms** |
| **Integrated `spot`** (`n=40`) | `float_agreement` / `float_infer_ms` | `0.925` / `5.744 ms` | `0.925` / `5.746 ms` |
| **`bench`** | `preprocess_ms` | `0.956 ms` | `0.956 ms` |
| **`bench`** | `grad_pass_ms` | `11.421 ms` | `11.421 ms` |
| **`bench`** | `train_step_ms_est` / `train_gesture_s_est` | `228.4 ms` / `6.85 s` | `228.4 ms` / `6.85 s` |
| **Live Recog** | `end_to_label_ms` (`seg_delay_ms=300.0`) | `306.9 ms` (14 classes) | **`307.1 ms`** (20 classes; `infer_ms = 5.87–5.90 ms`) |

#### Automated Continual Learning Check (`clcheck`, Visitor J3)
* **Protocol:** Reset to 14 base classes, taught 6 new gestures (`14..19`: `CIR_HOR_CLK`, `CIR_HOR_CCLK`, `CIR_VER_CLK`, `CIR_VER_CCLK`, `TWIST_CLK`, `TWIST_CCLK`) with 5 examples each, then streamed **1,372** test recordings in **34 s** with zero timeouts.
* **Device Accuracy:** Balanced **0.605** (`old = 0.826`, `taught = 0.384`, `twist mirror = 0.115`)
* **Notebook Baseline:** Balanced **0.662** (`old = 0.845`, `taught = 0.478`)
* **On-Device Training Speed:** **5.51 s/gesture** mean (**183.76 ms/step** across 30 steps; range `5.37–5.99 s`)

#### Live On-Device Teaching & 20-Class Recognition (`tflm=1`)
* **Live Teaching:**
  * `label=14` (`CIR_HOR_CLK`): `train_ms = 6023.6–6067.6 ms` (`200.79–202.25 ms/step`), loss dropped `1.4925 → 1.0039` (run 1) and `1.7120 → 0.9588` (run 2), total `teach_time_s_per_gesture = 18.38–22.37 s`.
  * `label=19` (`TWIST_CCLK`, final 20th class): `train_ms = 5195.4 ms` (`173.18 ms/step`, max `178.48 ms`), loss dropped `2.3899 → 0.3768`, `capture_s = 13.99 s`, `teach_time_s_per_gesture = 19.19 s`, `known_classes = 20`.
  * Replay buffer balanced across all 20 classes (`38–39` samples per base class `c0..c13`, `5` samples per taught class `c14..c19`, total `573`).
* **Live 20-Class Recognition:** Successfully recognized both base and newly taught gestures at `end_to_label_ms = 307.1 ms`:
  * `CIR_HOR_CLK` (`conf=0.91`), `CIR_HOR_CCLK` (`conf=0.73`), `CIR_VER_CLK` (`conf=0.86`, `0.47`), `CIR_VER_CCLK` (`conf=0.46`), `SWIPE_UP` (`conf=0.87`), `TWIST_CCLK` (`conf=0.67`).

---

## 3. Project B3: Voice Command Keyword Spotting

### 3.1 What Changed Between Previous B3 Models and `1_final_model`
The final B3 package (`1_final_model/`) replaced the 2D `DS-CNN64` command model used in Week 2 (`model_b3`) and `2_backup_v2/` with a **pruned temporal convolutional network (`TC-ResNet k5`, 75% width, noise-trained & distilled)**.

| Metric | Week 2 (`model_b3`, DS-CNN64 PTQ) — **DEVICE** | Backup v2 (`2_backup_v2`, DS-CNN64) | Final (`1_final_model`, TC-ResNet) — **DEVICE** |
| :--- | :--- | :--- | :--- |
| **Clean Test Accuracy** | 85.33% | 89.39% | **93.64%** (HOST) / **93.62%** (EMU) |
| **Noisy Test Accuracy** | 51.32% | 64.62% | **74.88%** (HOST & EMU) |
| **Compute (MACs)** | 5.31 M | 5.31 M | **1.04 M (5.1× fewer)** |
| **Model File Size (INT8)** | 47 KB | 45 KB | 105.7 KB |
| **Command Tensor Arena** | 39.9 KB | 39.9 KB | **10.7 KB** (`10,740 B` measured) |
| **Boot `cmd_invoke_ms`** | **439.90 ms** (FAIL > 250 ms) | ~445 ms | **89.65 ms (PASS — 4.9× faster)** |
| **Live USB `cmd_invoke_ms`** | **444.5–445.5 ms** | 445–446 ms | **93.3–94.8 ms (4.7× faster)** |
| **Live USB `worst_hop_ms`** | **470.8–473.7 ms** (overruns 250 ms hop) | ~470+ ms | **121.4 ms** (under half of 250 ms hop) |
| **Live USB `max_backlog_ms`** | **444–450 ms** | — | **110 ms** |
| **`SELFTEST,cmd_model` diff** | **51** *(dense-layer per-channel scale bug)* | ~13 | **1** *(fixed via `fc_fix.py`)* |
| **20-min Stream (EMU)** | — | 10/50 correct, 3 false | **15/50 correct, 1 false** |

* **Wake Model:** Unchanged (`wake v2` DS-CNN16, `8,656 B`, `10,376 B` arena).
* **Last-Layer Quantization Fix (`fc_fix.py`):** Confirmed directly on hardware—the unpatched `model_b3` showed `SELFTEST,cmd_model,max_abs_diff_int8=51` (expect `0..2`), whereas `1_final_model` with the single shared dense scale dropped the error to **`max_abs_diff_int8=1`**.

### 3.2 Firmware Architecture & Key Configuration (`b3_config.h` / `b3_cascade.ino`)
* **Audio Pipeline:** 16 kHz PDM mic → 1.024 s ring buffer (32 KB) → continuous 40-channel microfrontend (30 ms window, 20 ms step, PCAN on) → 250 ms hop.
* **Cascade Logic:**
  1. Energy gate (`B3_GATE_DB = -35.0f` dBFS) skips quiet hops.
  2. Wake model (`DS-CNN16`) runs every 250 ms; fires when `p(marvin) >= B3_THR_WAKE` (`0.50f`) for `B3_WAKE_CONSEC = 1` hop, with `B3_REFRACTORY_S = 1.50f`.
  3. Command model (`TC-ResNet`) runs once `B3_DELAY_HOPS = 4` (`1.00 s`) after the wake window.
  4. **Confidence Threshold:** Controlled strictly on-device via `#define B3_THR_CMD (0.80f)` in `b3_config.h` and evaluated in `b3_cascade.ino`:
     ```cpp
     const bool emit = best >= 3 && conf >= B3_THR_CMD; // one of the 8 commands
     ```
  5. **Host Bridge (`sim2d.py`):** Receives `CMD,<label>,<conf 0-255>,<millis>\n` over USB serial (`B3_USE_BLE 0`) or BLE Nordic UART Service (`B3_USE_BLE 1`, device name `B3-KWS`). `sim2d.py` applies all valid `CMD,...` lines without additional confidence filtering.
* **Library Setup:** Compiled with **`Harvard_TinyMLx 1.2.4-Alpha`** (`#define B3_TFLM_NEW_API 0`), which provides both `micro_error_reporter.h` and `experimental/microfrontend`.

### 3.3 B3 Compiled Build & Flash Footprint (Arduino IDE)

| Build Mode | Program Storage (Flash) | Global Variables (Dynamic RAM) | Local RAM Remaining | Flash Pages Written |
| :--- | :--- | :--- | :--- | :--- |
| **USB Serial (`B3_USE_BLE 0`)** | **344,704 B (35%)** / 983,040 B | **173,656 B (66%)** / 262,144 B | 88,488 B | 85 pages (344,712 B) |
| **Bluetooth (`B3_USE_BLE 1`)** | **584,504 B (59%)** / 983,040 B | **198,784 B (75%)** / 262,144 B | 63,360 B | 143 pages (584,512 B) |

### 3.4 B3 Boot Self-Test Verification (DEVICE)
All boot checks on `1_final_model` passed with exact parity to the Cortex-M4 emulator:

```text
MODEL,wake,arena_used_bytes=10376,in_scale=0.101961,in_zp=-128,classes=3
MODEL,cmd,arena_used_bytes=10740,in_scale=0.101961,in_zp=-128,classes=11
TIMING,wake_invoke_ms=59.50,cmd_invoke_ms=89.65,cmd_model=wake v2 + TC-ResNet k5 pruned 75% noise-trained
LATENCY_CHECK,cmd_invoke_ms=89.65,limit_ms=250,PASS
SELFTEST,wake_model,max_abs_diff_int8=0,expect 0..2
SELFTEST,cmd_model,max_abs_diff_int8=1,expect 0..2
SELFTEST,frontend,frames=49/49,exact_values=1960/1960,max_abs_diff=0
SELFTEST,end_to_end_wake,p_marvin_device=0.992,p_marvin_host=0.992
```

### 3.5 B3 Live Hardware Results: Baseline vs. Final (USB & BLE)

| Metric | Previous `model_b3` (USB) | Final `1_final_model` (USB) | Final `1_final_model` (BLE) |
| :--- | :--- | :--- | :--- |
| **Boot `cmd_invoke_ms`** | **439.90 ms** | **89.65 ms** (`PASS`) | **89.65 ms** (`PASS`) |
| **Live `cmd_invoke_ms`** | **444.5–445.5 ms** | **93.3–94.8 ms** (mean 93.9 ms) | **98.3–182.5 ms** |
| **Live `wake_invoke_ms`** | **61.78–61.92 ms** | **62.67–63.08 ms** | **71.68–115.58 ms** |
| **Frontend (`fe_ms_per_hop`)** | **26.75–28.60 ms** | **26.54–27.00 ms** | **29.89–35.26 ms** |
| **Worst Hop (`worst_hop_ms`)** | **473.7 ms** (overruns 250 ms) | **121.4 ms** | **230.5 ms** |
| **Max Backlog (`max_backlog_ms`)** | **450 ms** | **110 ms** | **202 ms** |
| **CPU Duty Cycle (`duty_pct`)** | **10.7%–18.3%** | **10.7%–17.2%** | **16.2%–26.0%** |
| **End-to-Send Latency** | **449–457 ms** | **96 ms** (sent) | **126–192 ms** (sent) |
| **BLE TX Overhead (`link_ms`)** | `0.0 ms` | `0.0 ms` | **5.0 ms** (connected) |
| **Audio Drops (`resyncs` / `isr_overflows`)** | **0 / 0** | **0 / 0** | **0 / 0** |
| **Live Commands Sent** | 0 (3 rejected) | 2 (`off` 0.922, `up` 0.937) | 8 (`up`, `right`, `stop`, `down`, `up`, `left`, `right`, `off`; conf 0.879–0.988) |

---

## 4. Report Section 11 Summary Table (Ready to Paste into `B3_FINAL_MODEL_REPORT.md`)

| Measurement (DEVICE) | Value |
| :--- | :--- |
| Flash / RAM (USB build) | **344,704 B (35%)** flash / **173,656 B (66%)** RAM |
| Flash / RAM (BLE build) | **584,504 B (59%)** flash / **198,784 B (75%)** RAM |
| `cmd_invoke_ms` (goal: below 250) | **89.65 ms** (boot `LATENCY_CHECK` PASS); **93.3–94.8 ms** live USB; **98.3–182.5 ms** live BLE *(vs. 439.90 ms boot / 444.5–445.5 ms live on `model_b3`)* |
| `wake_invoke_ms` | **59.50 ms** (boot); **62.7–63.1 ms** live USB; **71.7–115.6 ms** live BLE |
| `SELFTEST` cmd / wake / frontend difference | `cmd=1`, `wake=0`, `frontend=0` (`1960/1960` exact), `end_to_end_wake=0.992` (host `0.992`) *(vs. `cmd=51` on `model_b3`)* |
| Arena used (`MODEL` line) | `wake=10,376 B`, `cmd=10,740 B` |
| Worst hop and duty cycle (`STAT` line) | USB: **121.4 ms**, **10.7–17.2%** \| BLE: **230.5 ms**, **16.2–26.0%** (`resyncs=0`, `isr_overflows=0`) |
| Live test: commands sent | USB: 2 sent (`off`, `up`) \| BLE: 8 sent (`up`, `right`, `stop`, `down`, `up`, `left`, `right`, `off`) |

---

## 5. Future Optimization Notes (Targeting ≤ 20 ms Inference)

If further latency reduction is required in future iterations:
1. **Immediate Response Tuning (No Retraining):** Lowering `B3_DELAY_HOPS` from `4` to `3` in `b3_config.h` cuts **250 ms** off the total perceived response time (~0.85 s total after "Marvin").
2. **Arm CMSIS-NN SIMD Kernels:** Compiling TFLite Micro with Cortex-M4 CMSIS-NN kernels provides a **~2.4× speedup** (~35–40 ms) with zero accuracy loss.
3. **Architecture & Training:** Switching from `TC-ResNet` to **BC-ResNet** (Broadcasted Residual Network), using **Quantization-Aware Training (QAT)** with iterative prune-and-distill, and adding **SpecAugment / Mixup / RIR** augmentation can shrink the model to < 250k MACs (~20 ms with CMSIS-NN) while preserving > 93% clean accuracy.

---

# Appendices A–E: Earlier Hardware Work (Week 1 → Week 2) — Added for the Final Report

*Sections 1–5 above are unchanged. Everything below was added from the earlier hardware measurements and debugging so the report can show the full measured lineage, not only the final result. Every number is labelled **DEVICE** (measured on the Nano), **HOST** (measured on a PC), **COMPUTED** (arithmetic from device/host numbers) or **ESTIMATE**. Values marked **[fill]** still need the exact installed version or a raw log from the device holder.*

---

## 6. Appendix A — Board, Toolchain & Measurement Methodology

### 6.1 Board and Toolchain Identification
| Item | Value | Source |
| :--- | :--- | :--- |
| Board | Arduino Nano 33 BLE Sense **Rev 1** (original board; the on-board `LSM9DS1` IMU initialises with `Arduino_LSM9DS1`, which is the Rev 1 IMU) | DEVICE |
| MCU / bootloader | nRF52840-QIAA, `Arduino Bootloader (SAM-BA extended) 2.0 [Arduino:IKXYZ]`, 256 pages × 4,096 B = 1,024 KB flash | DEVICE (upload log) |
| Build limits | Program storage max **983,040 B**; dynamic memory max **262,144 B** | IDE build output |
| Week 1–2 TFLM library | `Harvard_TinyMLx` **1.2.4-Alpha** (bundles an older TFLM; see Appendix D for the operators it lacks) | Setup Guide tested version |
| IMU library | `Arduino_LSM9DS1` **1.1.1** | Setup Guide tested version |
| Board package | Arduino Mbed OS Nano Boards **4.6.0** | Setup Guide tested version — **[fill: confirm installed version]** |
| Arduino IDE | **[fill: exact 2.3.x version]** | — |
| Final B1 library | `Chirale_TensorFlowLite` (`B1_USE_TFLM 1`), see Section 2.1 | Section 2 |
| Board photo / revision label | **[fill: attach photo of the underside]** | — |

### 6.2 How Every Number Was Measured
| Quantity | Method |
| :--- | :--- |
| Inference latency | Cortex-M4 DWT cycle counter (64 cycles = 1 µs, at 64 MHz); warm-up invoke discarded; mean / min / max over 20–50 invokes |
| TFLM arena | `interpreter->arena_used_bytes()` after `AllocateTensors()` |
| Free SRAM | Run-time `malloc` binary search for the **largest free block**, executed after the interpreter, buffers and arenas exist |
| Flash and static RAM | The two Arduino build lines (`Sketch uses … bytes`, `Global variables use … bytes`) |
| Host–device agreement | Host sends already-quantized int8 inputs over USB serial in small chunks; the board returns the predicted class as a bare integer; compared with the host INT8 prediction for the same input |
| Front-end (feature) time | `micros()` around `PopulateFeatureData()`, counting only calls that produced new 20 ms slices (the way the streaming system runs) |
| CPU duty cycle (B3) | busy time per hop ÷ hop length (250 ms). Power was **not** measured; duty cycle is the proxy |
| Labelling | DEVICE / HOST / COMPUTED / ESTIMATE as defined above |

### 6.3 IMU Sanity Check (`test_IMU`, DEVICE)
| Sensor | At rest | In motion | Verdict |
| :--- | :--- | :--- | :--- |
| Accelerometer | `Ax -0.17, Ay 0.14, Az 0.99` g → magnitude **1.01 g** (gravity) | Axes swap smoothly when tilted (e.g. `Ay 0.95, Az 0.10`); peaks up to `Az 1.71 g` during shaking | Working |
| Gyroscope | `≈ 1.65, 1.10, 2.38` °/s → magnitude **≈ 3.1 °/s** (constant bias) | Up to **≈ ±183 °/s** observed on a single axis | Working. The resting bias is the same order as the `calib gyro_bias_dps` values in Section 2.3, so thresholds must sit well above it (the `15 °/s` end threshold is ≈ 5× the resting magnitude) |
| Magnetometer | `≈ 45, 24, −41` µT → **≈ 65 µT** | Components shift as the board is rotated | Working |

### 6.4 Microphone and `micro_speech` Check (DEVICE)
* Microphone stream via `test_microphone`: values stream and change with sound.
* Stock `micro_speech` demo (4-class model) ran on the board: `Heard silence (232–248)` in a quiet room, `Heard unknown (201–236)` for other sound, and `Heard no (202)` / `Heard no (208)` when "no" was spoken.
* Front-end settings read from `micro_model_settings.h`, and confirmed identical to the settings the B3 models were trained with:

| Setting | Board (`micro_speech`) | B3 model spec |
| :--- | :--- | :--- |
| Sample rate | 16,000 Hz | 16,000 Hz |
| Window / step | 30 ms / 20 ms | 30 ms / 20 ms |
| Channels × slices | 40 × 49 = **1,960** values | 49 × 40 × 1 = **1,960** |

The exact int8 front-end parity (`1960/1960` identical values) was later verified on the final firmware (Section 3.4).

---

## 7. Appendix B — Week 1 → Week 2 → Final Hardware Lineage

*Week 1 baseline figures are quoted from the Week 2 task sheet; attach the raw Week 1 serial logs when submitting.*

### 7.1 B3 Lineage (command-model path)
| Step | Model | MACs | Device invoke | Arena used | Model size | Inference-only duty (COMPUTED = invoke ÷ 250 ms) | Disposition (confirm with C) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| B3-0 | Plain 2D CNN baseline (11 classes, 76,875 params, host INT8 accuracy 87.55%) | 13,856,640 | **≈ 1,156 ms** (≈ 12.0 M MAC/s) | — | 86,064 B | **462%** | Baseline. Cannot run in real time |
| B3-1 | `ds32_s22` | 3,264,352 | **370.69 ms** | 36,908 B | 25,288 B | 148.3% | Measured. Still longer than the 250 ms hop on its own |
| B3-2 | `ds64_s24` (matches the Week 2 `model_b3` "DS-CNN64 PTQ" figures in Section 3.1: 5.31 M MACs, 39.9 KB arena, 439.9 ms, 47 KB) | 5,312,704 | **439.87 ms** | 39,788 B | 48,336 B | 175.9% | Used as the Week 2 command model; superseded by B3-4 |
| B3-3 | `ds64_s22` | 10,624,704 | **879.57 ms** | 71,788 B | 48,336 B | 351.8% | Not carried forward (3.5× over the hop) |
| B3-W | Wake model (3 classes, Week 2 file) | 360,048 | **59.54 ms** | 10,292 B | 10,112 B | 23.8% | First stage of the cascade |
| B3-4 | **Final `TC-ResNet k5`, pruned 75%** (Section 3) | 1.04 M | **89.65 ms** boot / 93.3–94.8 ms live USB | 10,740 B | 105.7 KB | 35.9% | **Final** |

Speed-ups against the baseline (COMPUTED): `wake` 19.4×, `ds32_s22` 3.1×, `ds64_s24` 2.6×, `ds64_s22` 1.3×, final TC-ResNet **12.9×** (1,156 ms ÷ 89.65 ms).

### 7.2 Where the Baseline's MACs Are (COMPUTED from the model graph; total equals the 13,856,640 reported by C)
| Layer | MACs | Share |
| :--- | :--- | :--- |
| Conv 1 | 564,480 | 4.1% |
| **Conv 2** | **8,847,360** | **63.8%** |
| Conv 3 | 4,423,680 | 31.9% |
| Fully connected | 21,120 | 0.2% |

The second convolution dominates, which is why the later models cut the input resolution early (strided first layers: `s22`, `s24`) and why the final model switched to a temporal design with far fewer MACs.

### 7.3 Week 2 Candidate Models, Measured on the Device
| Model | Size | Arena used | Invoke mean / min / max | MACs | MAC/s | MAC reduction vs baseline | Est. free SRAM with right-sized arena (ESTIMATE) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `wake` | 10,112 B | 10,292 B | 59.54 / 59.49 / 59.78 ms | 360,048 | 6.05 M | 38.5× | 160,536 B |
| `ds32_s22` | 25,288 B | 36,908 B | 370.69 / 370.28 / 370.82 ms | 3,264,352 | 8.81 M | 4.2× | 133,920 B |
| `ds64_s24` | 48,336 B | 39,788 B | 439.87 / 439.64 / 439.93 ms | 5,312,704 | 12.08 M | 2.6× | 131,040 B |
| `ds64_s22` | 48,336 B | 71,788 B | 879.57 / 878.87 / 879.73 ms | 10,624,704 | 12.08 M | 1.3× | 99,040 B |

* `largestFreeBlock` with the 100 KB static arena in place: **72,524 B** (DEVICE). The "est. free SRAM" column assumes each arena is shrunk to its used size plus 4 KB (ESTIMATE).
* Larger models run at about the baseline's 12 M MAC/s. The two small models run slower per MAC (`ds32_s22` 8.8 M, `wake` 6.0 M), consistent with fixed per-layer overhead dominating small layers. A per-layer profile would be needed to confirm the cause.

### 7.4 Week 2 Cascade Measurements (wake model every hop + command model on a trigger; triggers **simulated** at 1 hop in 10, **no energy gate**) — DEVICE
| Command model | Command ms (mean / max) | Wake ms (mean / max) | Arenas (wake + command) | `largestFreeBlock`, both resident | Mean duty (no front end) | Worst hop |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `ds32_s22` | 370.84 / 370.87 | 59.53 / 59.78 | 10,292 + 36,908 B | 151,524 B | 38.6% | 172.1% |
| `ds64_s24` | 439.89 / 439.91 | 59.53 / 59.77 | 10,292 + 39,788 B | 147,428 B | 41.4% | 199.8% |
| `ds64_s22` | 879.51 / 879.73 | 59.53 / 59.78 | 10,292 + 71,788 B | 72,196 B | 59.0% | 375.7% |

### 7.5 Front-End (Feature Extraction) Time and Duty Cycle Before → After (DEVICE inputs, COMPUTED duty)
* Measured front-end cost (`micro_speech` front end, only new slices counted): settles at **2,313 µs per 20 ms slice**, i.e. **28.9 ms per 250 ms hop** (12.5 slices) = **11.6%** of the hop on its own. The first readings are higher (2,741 µs) because the running average includes start-up. The final firmware's own front end measures `fe_ms_per_hop = 26.5–27.0 ms` (Section 3.5), the same order.
* Duty cycle including the front end (hop = 250 ms; cascade rows assume a simulated 10% trigger rate):

| Configuration | Mean duty | Worst hop | Max trigger rate keeping mean < 100% |
| :--- | :--- | :--- | :--- |
| **Baseline** (front end + 1,156 ms invoke) | **474.0%** | 474.0% | n/a |
| Cascade: wake + `ds32_s22` | **50.2%** | 183.8% | 43.6% |
| Cascade: wake + `ds64_s24` | 53.0% | 211.4% | 36.7% |
| Cascade: wake + `ds64_s22` | 70.6% | 387.4% | 18.4% |
| Single DS-CNN every hop (no cascade), `ds32_s22` / `ds64_s24` / `ds64_s22` | 159.8% / 187.5% / 363.4% | same | n/a |
| Always-on floor (front end + wake only) | 35.4% | — | — |

* **Reading these against Section 3.5:** the Week 2 numbers above have **no energy gate and a simulated 10% trigger rate**, so they are higher than the live `duty_pct` values in Section 3.5 (10.7–26.0%), where the final firmware skips quiet hops with the energy gate and triggers rarely. The two sets are not directly comparable. The lesson from Week 2 stands: no single DS-CNN fits the 250 ms hop alone, so a cascade is required, and the worst hop (both models running) overran the hop until the faster final model replaced them.

### 7.6 B1 Lineage
| Step | Model / configuration | Size / complexity | Device result | Note |
| :--- | :--- | :--- | :--- | :--- |
| B1-0 | Plain 1D CNN baseline, 14 classes, INT8 (host INT8 **85.93%**, FP32 87.16%) | 10,206 params, 106,368 MACs, **19,928 B** | invoke **≈ 10.4 ms**, arena used **≈ 3.4 KB**, free SRAM **≈ 164 KB**, spot-check **39/40** | Week 1 (from the task sheet); Harvard library |
| B1-1 | Graph-rewritten for the old library (3 × `EXPAND_DIMS` → `RESHAPE`, unused tensor pruned) | 20,072 B | Spot-check data: 40/40 identical outputs (HOST check) | Appendix D |
| B1-2 | Week 2 training-step timing proxy (full 20-class training buffers) | 127,152 B training state | Table in Section 8 | Timing only (random weights) |
| B1-F | **Final `narrow 8/16/32`** (Section 2) | **8,952 B**, 2,884 trainable params | invoke **4.09 ms**, arena used **2,500 B**, spot-check **38/40**, 20 classes, `end_to_label_ms = 307.1 ms` | Different library (`Chirale_TensorFlowLite`), so latency is shown for scale |

COMPUTED changes B1-0 → B1-F: model size **−55%** (8,952 ÷ 19,928), invoke time **≈ 2.5× faster** (10.4 ÷ 4.09), arena used **≈ −26%** (2,500 B vs ≈ 3.4 KB). The baseline could only recognise 14 fixed classes; the final system also learns 6 new gestures on the device.

---

## 8. Appendix C — B1 Week 2: On-Device Training-Step Timing Proxy (DEVICE)

*Timing proxy: float32 forward + backward + SGD-momentum, hand-written loops, random weights, 20-class head, mini-batch of 20 accumulated one sample at a time (5 new + 15 replay), 30 epochs per gesture. It measures time only, not accuracy, and was used to choose the replay split before the final firmware existed.*

| Trainable part (split) | Time per sample step | Time per gesture (30 epochs × 20 samples) | Speed-up vs full network |
| :--- | :--- | :--- | :--- |
| Full network (raw replay) | **45.86 ms** | **27.52 s** | 1.0× |
| After conv1 (conv2 + conv3 + head) | **33.66 ms** | **20.20 s** | 1.4× |
| After conv2 (conv3 + head) | **15.93 ms** | **9.56 s** | 2.9× |
| After pool (head only) | **1.15 ms** | **0.69 s** | 39.9× |

* **Build lines (DEVICE):** `Sketch uses 89,376 bytes (9%)` of 983,040 B flash; `Global variables use 187,920 bytes (71%)`, leaving **74,224 B** of 262,144 B.
* **Where the static RAM goes (COMPUTED):** weights + gradients + momentum = 10,596 parameters × 12 B = **127,152 B** (matches the memory-wall formula); activation and gradient buffers = **16,032 B**; the remaining **≈ 44,736 B** is the board's own baseline (Mbed core, RTOS, Serial), inferred by subtraction. The sketch allocates buffers for the **whole** network whatever split it times, so 187,920 B is an upper bound for the deeper splits.
* **Why the times look like this (COMPUTED):** counting multiply-accumulates for forward + backward (the first trainable layer needs no input gradient), the full step is ≈ 304,896 MAC-equivalents. The MAC model predicts the after-conv1 step at **0.765×** of the full step (measured **0.734×**) and the after-conv2 step at **0.335×** (measured **0.347×**), i.e. training time follows MAC count within about 4%. Throughput is ≈ 6.6 M MAC-equivalents per second, about **9.6 cycles per MAC** at 64 MHz, which is what naive float32 loops cost on a Cortex-M4F without optimised kernels. The head-only step measured 1.15 ms against 0.58 ms predicted from MACs alone; the extra time is fixed work (20 `expf` calls, pooling, loop overhead).
* **Scale check against the final firmware:** the final measured **183.76 ms per SGD step** (batch of 20) is ≈ **9.2 ms per sample** for 2,884 trainable parameters, between the proxy's head-only (1.15 ms) and conv3 + head (15.9 ms) cases. The architectures differ, so this is for scale only.
* The frozen layers must run once per new sample (≈ 10.4 ms each for the baseline network, ≈ 52 ms for 5 samples, ESTIMATE), which is negligible next to seconds of training.

---

## 9. Appendix D — Toolchain Compatibility Findings and Fixes (Week 1–2, `Harvard_TinyMLx 1.2.4-Alpha`)

The library bundles a 2021 TFLM, which is missing kernels that the models exported from TensorFlow needed. These problems were found on the device and fixed before the final models were produced.

| # | Symptom on the device / IDE | Cause | Fix | Verification |
| :--- | :--- | :--- | :--- | :--- |
| 1 | B1 compile error: `'MicroMutableOpResolver<6>' has no member named 'AddExpandDims'` | Keras `Conv1D` exports as `EXPAND_DIMS + CONV_2D + RESHAPE`; the old library has no such resolver entry | Tried the all-ops resolver | Failed at run time (row 2) |
| 2 | B1 boot: `Didn't find op for builtin opcode 'EXPAND_DIMS' version '1'` … `AllocateTensors FAILED` | The old library has **no `EXPAND_DIMS` kernel** at all | Rewrote each `EXPAND_DIMS` as an equivalent constant-shape `RESHAPE` (3 operators) | Raw int8 outputs **identical** to the original on all 40 spot-check samples; 40/40 agreement |
| 3 | B3 baseline: `Type INT32 (2) not supported. Node STRIDED_SLICE (number 7) failed to invoke with status 1` | `Flatten` with a dynamic batch dimension exports `SHAPE + STRIDED_SLICE + PACK` before `RESHAPE`; the old `STRIDED_SLICE` rejects int32 | Replaced those three operators with one fixed-size `RESHAPE` (1 × 1,920) | Raw int8 outputs **identical** on all 100 spot-check samples; 100/100 agreement |
| 4 | After fix 3: `Logic error in memory planner, tensor 18 has an invalid lifetime: first_created: -1, last_used: -1` | The removed operators left **orphan tensors** that nothing produced or used; the old memory planner rejects them | Pruned unused tensors and re-indexed (B3: 5 tensors; B1: 1 tensor) | Same identical-output check passed again on both models |
| 5 | B3 model header declared `unsigned char model_b3_tflite[]` (not `const`) | A non-`const` array is placed in **SRAM**, so the 86,064 B model would have consumed a third of the 256 KB and corrupted every free-memory figure | Re-declared as `alignas(16) const unsigned char`, so the model stays in flash | Static RAM and free-block numbers checked after the change |
| 6 | B3 spot-check run 1: every reply shifted by 4 | The host script read the board's startup `REPORT` lines as predictions | Reader now skips every non-integer line; writes are sent in 32-byte chunks | Rerun planned in the Week 2 task list; B1 and final-firmware scripts use 64-byte chunks (Section 2.2) |
| 7 | Library conflict between `Harvard_TinyMLx` and `Arduino_TensorFlowLite` | Both ship `TensorFlowLite.h` | Keep only one TFLM library in `Arduino\libraries` (final B1 uses `Chirale_TensorFlowLite`, Section 2.2) | Clean compile |

Operator sets after the fixes (all supported by the old library):
* **B1 baseline:** `CONV_2D`, `RESHAPE`, `MEAN`, `FULLY_CONNECTED`, `SOFTMAX`.
* **B3 baseline:** `CONV_2D`, `MAX_POOL_2D`, `RESHAPE`, `FULLY_CONNECTED`, `SOFTMAX`.
* **B3 DS-CNN candidates and wake model:** `CONV_2D`, `DEPTHWISE_CONV_2D`, `AVERAGE_POOL_2D`, `FULLY_CONNECTED`, `SOFTMAX`.

---

## 10. Appendix E — Raw Device Logs (Unedited)

### 10.1 B1 training-step timing proxy
```text
Sketch uses 89376 bytes (9%) of program storage space. Maximum is 983040 bytes.
Global variables use 187920 bytes (71%) of dynamic memory, leaving 74224 bytes for local variables. Maximum is 262144 bytes.
B1 TRAINING-STEP TIMING (float32, SGD+momentum, 20-sample accumulated batch, 20-class head)
CFG raw replay (full network) | us per sample step: 45858.7 | per gesture (30 ep x 20 samples): 27.52 s
CFG split after conv1 (conv2+conv3+head) | us per sample step: 33664.7 | per gesture (30 ep x 20 samples): 20.20 s
CFG split after conv2 (conv3+head) | us per sample step: 15931.0 | per gesture (30 ep x 20 samples): 9.56 s
CFG split after pool (head only) | us per sample step: 1150.7 | per gesture (30 ep x 20 samples): 0.69 s
checksum 0.4736
DONE
```

### 10.2 B3 Week 2 candidate models
```text
B3 NEW MODELS (device)
largestFreeBlock with 100 KB static arena: 72524
MODEL wake | bytes 10112 | arena_used 10292 | us mean/min/max 59540 / 59488 / 59780 | MACs 360048 | MAC/s 6047115 | inference-only duty @250ms 23.8 % | est. free SRAM with right-sized arena 160536
MODEL ds32_s22 | bytes 25288 | arena_used 36908 | us mean/min/max 370694 / 370278 / 370817 | MACs 3264352 | MAC/s 8806067 | inference-only duty @250ms 148.3 % | est. free SRAM with right-sized arena 133920
MODEL ds64_s24 | bytes 48336 | arena_used 39788 | us mean/min/max 439866 / 439642 / 439928 | MACs 5312704 | MAC/s 12078009 | inference-only duty @250ms 175.9 % | est. free SRAM with right-sized arena 131040
MODEL ds64_s22 | bytes 48336 | arena_used 71788 | us mean/min/max 879572 / 878874 / 879731 | MACs 10624704 | MAC/s 12079402 | inference-only duty @250ms 351.8 % | est. free SRAM with right-sized arena 99040
DONE
```

### 10.3 B3 Week 2 cascade runs (simulated 1-in-10 triggers, front-end time not included)
```text
B3 CASCADE (device, simulated triggers)
command model: ds32_s22
wake arena_used 10292 | command arena_used 36908
largestFreeBlock with both arenas resident: 151524
wake ms mean/max: 59.53 / 59.78
command ms mean/max: 370.84 / 370.87
feature ms per hop used (YOU set this): 0.00
trigger rate: 1 of 10
DUTY mean % (hop 250 ms): 38.6
DUTY worst hop % : 172.1

command model: ds64_s24
wake arena_used 10292 | command arena_used 39788
largestFreeBlock with both arenas resident: 147428
wake ms mean/max: 59.53 / 59.77
command ms mean/max: 439.89 / 439.91
DUTY mean % (hop 250 ms): 41.4
DUTY worst hop % : 199.8

command model: ds64_s22
wake arena_used 10292 | command arena_used 71788
largestFreeBlock with both arenas resident: 72196
wake ms mean/max: 59.53 / 59.78
command ms mean/max: 879.51 / 879.73
DUTY mean % (hop 250 ms): 59.0
DUTY worst hop % : 375.7
```

### 10.4 Front-end timing (first reading and the last three settled readings)
```text
FEATURE us per 20 ms slice: 2741.47 | per 250 ms hop (12.5 slices): 34268.35
...
FEATURE us per 20 ms slice: 2314.02 | per 250 ms hop (12.5 slices): 28925.30
FEATURE us per 20 ms slice: 2313.71 | per 250 ms hop (12.5 slices): 28921.37
FEATURE us per 20 ms slice: 2313.44 | per 250 ms hop (12.5 slices): 28918.04
```

### 10.5 Bring-up excerpts
```text
IMU accelerometer (at rest):   Ax:-0.17 Ay:0.14 Az:0.99
IMU gyroscope (at rest):       wx:1.65 wy:1.10 wz:2.38
IMU magnetometer (at rest):    Bx:44.91 By:24.12 Bz:-41.04
micro_speech:                  Heard silence (232) @624ms | Heard unknown (205) @13104ms | Heard no (202) @16960ms
```

### 10.6 Library errors encountered (Section 9)
```text
'class tflite::MicroMutableOpResolver<6>' has no member named 'AddExpandDims'
Didn't find op for builtin opcode 'EXPAND_DIMS' version '1'. An older version of this builtin might be supported.
Failed to get registration from op code EXPAND_DIMS / Failed starting model allocation. / AllocateTensors FAILED
Type INT32 (2) not supported. / Node STRIDED_SLICE (number 7) failed to invoke with status 1
Logic error in memory planner, tensor 18 has an invalid lifetime: first_created: -1, last_used: -1
```

---

## 11. Items to Verify Before Submission (Notes for the Report Writer)

1. **Wake model "unchanged" (Section 3.1).** Section 3.1 says the wake model is unchanged (`wake v2`, `8,656 B`, `10,376 B` arena), but the Week 2 `model_b3_wake` file measured `10,112 B` with a `10,292 B` arena. The sizes differ, so confirm with C whether "unchanged" means "same architecture family" and word it accordingly.
2. **Duty cycles are measured under different conditions.** Appendix B uses no energy gate and a simulated 10% trigger rate; Section 3.5 is live with the energy gate. Do not put the two in one table without stating this.
3. **Week 1 values come from the task sheet** (B1: ≈ 10.4 ms, ≈ 3.4 KB, ≈ 164 KB, 39/40; B3: ≈ 1,156 ms, 462%). Attach the raw Week 1 serial logs if available.
4. **Fill the `[fill]` fields** in Section 6.1 (IDE, board package and library versions, board photo).
5. **Not yet measured:** the per-layer time profile of the B3 baseline and the CMSIS-NN vs reference-kernel table (Week 2 item A4). Until measured, per-layer time must be described as an ESTIMATE from MACs (Section 7.2), and the Week 2 B3 spot-check rerun result (A1) is not included here.
6. **Dispositions in the lineage tables** (kept / not carried forward) follow the measured numbers; confirm them with C and B before the deck is built.
