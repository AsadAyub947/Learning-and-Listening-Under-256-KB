# AI624 Track B, Group 17: Teach-a-Gesture (B1) and Cascaded Keyword Spotting (B3)

Arduino Nano 33 BLE Sense Rev 1 (Cortex-M4F at 64 MHz, 256 KB SRAM, 1 MB flash).
Group 17: Asad Ayub, Mukhammad Khasnen, Abdulala Taha. AI624 AI on Edge Devices, Fall 2026.

- **B1, Teach-a-Gesture:** the board learns 6 new motion gestures from 5 examples each, by itself, and still recognises the 14 it knew.
- **B3, Cascaded keyword spotting:** say "Marvin", then *left, right, up, down, go, stop, on* or *off*. The board listens all the time and moves a robot in a 2D simulator on the laptop.

The final report is in [`report/report.pdf`](report/report.pdf). The week-by-week progress, with every change and whether it was kept, is in [`PROGRESS.md`](PROGRESS.md).

## Results

| | Week 1 baseline | Final system |
|---|---|---|
| **B1** balanced accuracy (7 visitors, host) | 0.08 (forgets everything) | **0.78 ± 0.06** (old 0.89, taught 0.66) |
| B1 inference on the board | 10.4 ms, 17.3 KB model | **4.4 ms, 8.95 KB model** |
| B1 learning on the board | does not fit with replay | **5.2–6.1 s per gesture**, 192.6 of 196.6 kB, 573 replay samples |
| B1 end of gesture → label | – | **307 ms** (300 ms end-of-gesture wait + 1.2 + 5.9 ms) |
| **B3** command model, clip accuracy (host) | 87.6 % clean | **93.6 % clean, 74.9 % noisy** |
| B3 command model on the board | 1,156 ms, 13.86 M MACs | **93–95 ms, 1.04 M MACs** |
| B3 CPU duty cycle on the board | 474 % (cannot run always-on) | **10.7–17.2 % (USB), 16.2–26.0 % (BLE on)**, no audio lost |
| B3 20-minute noisy stream (50 commands) | – | **15 correct, 1–2 false** |

Labels used everywhere: **DEVICE** = measured on the Nano, **HOST** = same INT8 model on a computer, **EMULATED** = the real sketch on an emulated Cortex-M4, **ESTIMATE** = calculated.

## Repository structure

```
.
├── README.md                     this file
├── PROGRESS.md                   Week 1 → 3 progress and the improvement lineage
├── .gitignore
├── report/
│   ├── report.pdf                final report
│   ├── report.tex                LaTeX source
│   └── figures/                  b1_results.pdf, b3_results.pdf
├── presentations/                week1_progress.pptx, week2_progress.pptx, final_presentation.pptx
├── hardware/
│   ├── Hardware_Deployment_Final_Report_B1_B3.md   build, flash, debugging and device results
│   └── bringup_logs/             IMU test, IMU recording, B3 front-end timing + micro_speech
├── B1_teach_a_gesture/
│   ├── notebooks/                B1_Teach_a_Gesture_final.ipynb (+ _executed): data, baseline, forgetting,
│   │                             memory wall, replay study, narrow + QAT, deployment package
│   ├── models/                   b1_baseline_v2.keras, model_narrow.keras, model_narrow_qat.keras,
│   │                             model_b1.tflite (wide INT8), model_b1_narrow.tflite (narrow INT8)
│   ├── deploy/                   C headers for the board: model, float32 trainable weights, replay buffer
│   │                             image, preprocessing constants, spot-check and clcheck data
│   ├── firmware/b1_teach/        Arduino sketch (to add: see README inside)
│   ├── host/                     b1_host.py, spotcheck.py (to add: see README inside)
│   ├── results/
│   │   ├── final_run/            Colab run that produced the deployed model: replay summary, memory wall,
│   │   │                         quantisation, narrow vs wide, lineage, per-step curves, figures
│   │   ├── reference_run/        second (local) run of the same notebook, zipped
│   │   └── week1_week2/          Week 1-2 outputs: forgetting, memory wall, replay comparison, spot-check
│   └── logs/device/              20dec_spot_teach_clcheck.txt, 20dec_live_teach_and_recognition.txt
└── B3_keyword_spotting/
    ├── README.md                 B3 details and model names
    ├── notebooks/                B3_Week1_Week2.ipynb, B3_Week3.ipynb
    ├── src/                      week3_analysis/, week3_dscnn_noise/, week3_temporal/
    ├── models/                   every stage: baseline CNN, DS-CNN + wake, QAT/KD, noise, temporal + pruning
    ├── final_demo/
    │   ├── 1_final_model/        sketch to flash (b3_cascade/), host/sim2d.py, host/b3_serial_logger.py
    │   └── 2_backup_dscnn64_noise/
    ├── firmware_week2_models/
    ├── reports/                  B3_FINAL_MODEL_REPORT.md and the Week 3 analysis notes
    ├── results/                  week1_week2/, week3_analysis/, week3_dscnn_noise/, week3_temporal/
    ├── logs/                     training logs; logs/device/ holds the real board logs
    ├── data/                     label mapping and split manifests
    └── MANIFEST.csv
```

Large data is not included: 6DMG ([github.com/olivesgatech/6DMG](https://github.com/olivesgatech/6DMG)), Speech Commands v0.02, and the MLPerf Tiny streaming test ([github.com/mlcommons/tiny](https://github.com/mlcommons/tiny); use `benchmark/runner/sd_card/long_wav.wav`, **not** the mono copy in `sww_data_dir`, which does not match its labels).

## Toolchain

| Item | Version |
|---|---|
| Board | Arduino Nano 33 BLE Sense **Rev 1** (nRF52840, LSM9DS1 IMU) |
| Arduino core | Arduino Mbed OS Nano Boards 4.6.0 |
| Arduino IDE | 2.3.x |
| B1 runtime | `Chirale_TensorFlowLite` (`B1_USE_TFLM 1`), tensor arena 3,072 B |
| B3 runtime | `Harvard_TinyMLx` 1.2.4-Alpha (`B3_TFLM_NEW_API 0`), plus `ArduinoBLE` for the BLE build |
| IMU library | `Arduino_LSM9DS1` 1.1.1 |
| Host training | Google Colab, TensorFlow 2.22, Keras 3.15, TF-MOT 0.8.1 |
| Host tools | Python 3 with `pyserial`, `numpy`, `matplotlib`, `bleak` (BLE) |

Keep only **one** TensorFlow Lite library in `Arduino/libraries` at a time: `Harvard_TinyMLx` and `Arduino_TensorFlowLite` both ship `TensorFlowLite.h`.

## Run B1

1. Open the sketch in `B1_teach_a_gesture/firmware/b1_teach/`, select **Arduino Nano 33 BLE** and upload.
2. Open Serial Monitor at 115200. Check the boot `M info` and `M mem` lines: `known_classes=14`, `learning_total_B=192573`.
3. From `B1_teach_a_gesture/host/`:
   - `python b1_host.py spot --port COM5`: host–device agreement (expect 0.950, 38/40).
   - `python b1_host.py clcheck --port COM5`: resets to 14 classes, teaches the 6 gestures from visitor J3 and streams 1,372 test recordings (about 1 minute).
   - Live: type `help` in the serial console to list the commands. Run `calib` (keep the board still for 2 s), then start teaching a gesture and perform it 5 times. Recognition resumes on its own over all known classes.

## Run B3

1. Open `B3_keyword_spotting/final_demo/1_final_model/b3_cascade/b3_cascade.ino` and upload. Expected build output: 344,704 B flash (35 %), 173,656 B RAM (66 %).
2. Check the boot lines: `LATENCY_CHECK ... PASS`, `SELFTEST` differences 0–2, `frontend 1960/1960`.
3. Close Serial Monitor, then run `python host/sim2d.py --serial COM5` from inside `1_final_model`. For Bluetooth, set `B3_USE_BLE 1` in `b3_config.h` and run `python host/sim2d.py --ble`.
4. Say "Marvin", then the command straight after it, and wait about 2 s before the next one.

Full instructions are in `B3_keyword_spotting/final_demo/README.md`.

## Reproduce the host results

- **B1:** run `B1_Teach_a_Gesture_final.ipynb` top to bottom with the 6DMG MATLAB export. The output folder `b1_outputs/` holds every table and figure in the report. Results are not cached, so re-running repeats QAT and the replay sweeps, and the final choice can move between tied options.
- **B3:** run the setup cells of `B3_Week3.ipynb` first (sections 3.8 and 3.14 set the folder paths for the scripts), then the scripts in `src/` in their numbered order. `MANIFEST.csv` gives the original path of every file.

## Known limits

- Live accuracy of the B3 demo is not scored, because the spoken words were not recorded.
- B1 was checked end to end on the board for one visitor (J3: 0.605 on the board, 0.662 on the host).
- The B3 per-operator profile (CMSIS-NN vs reference kernels) was not measured.
- Power is not measured; the duty cycle is the proxy.
