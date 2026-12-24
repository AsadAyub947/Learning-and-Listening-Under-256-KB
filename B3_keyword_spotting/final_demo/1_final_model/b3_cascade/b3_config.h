#pragma once
// b3_config.h - generated 2026-12-22 16:22 by B3_TNN/scripts/package_final.py
#define B3_MODEL_NAME "wake DS-CNN16-noise + TC-ResNet k5 pruned 75% noise-trained"
// Operating point chosen on the VALIDATION stream only (at most 2 false commands in 20 min).
#define B3_GATE_DB (-35.0f)        // hop RMS in dBFS below which the wake model is skipped (-200 = gate off)
#define B3_THR_WAKE (0.50f)       // p(marvin) from the wake model
#define B3_WAKE_CONSEC (1)            // consecutive hops with p >= threshold before a wake
#define B3_REFRACTORY_S (1.50f)   // no new wake for this long after a wake
#define B3_DELAY_HOPS (4)             // command window ends 4 x 250 ms = 1.00 s after the wake window
#define B3_THR_CMD (0.80f)        // minimum command probability to send. Lower = more commands sent, more false ones
#define B3_WAKE_ARENA (16 * 1024)
#define B3_CMD_ARENA (60 * 1024)
#define B3_PDM_GAIN 20
#define B3_USE_BLE 0                  // 0 = USB serial (as in the earlier board runs). 1 = also Bluetooth, needs the ArduinoBLE library
#define B3_SELFTEST 1
#define B3_STAT_PERIOD_S 10
#define B3_TFLM_NEW_API 0             // 0 = Harvard_TinyMLx 1.2.4-Alpha; 1 = newer Arduino_TensorFlowLite
