#pragma once
// b3_config.h - generated 2026-12-19 22:22 by PersonC_Update/scripts/i05_package_dscnn_noise.py
#define B3_MODEL_NAME "wake DS-CNN16-noise + cmd DS-CNN64-noise"
// Operating point chosen on the VALIDATION stream (PersonC_Update i03/i04), continuous frontend.
#define B3_GATE_DB (-200.0f)        // hop RMS in dBFS below which the wake model is skipped (-200 = gate off)
#define B3_THR_WAKE (0.50f)       // p(marvin) from the wake model
#define B3_WAKE_CONSEC (2)            // NEW: consecutive hops with p >= threshold before a wake (1 = old rule)
#define B3_REFRACTORY_S (1.50f)   // no new wake for this long after a wake
#define B3_DELAY_HOPS (4)             // command window ends 4 x 250 ms = 1.00 s after the wake window
#define B3_THR_CMD (0.70f)        // minimum command probability to send
// Memory: same model architectures as before (model_b3 used 38.9 KB of arena on the device).
#define B3_WAKE_ARENA (16 * 1024)
#define B3_CMD_ARENA (60 * 1024)
#define B3_PDM_GAIN 20
#define B3_USE_BLE 0                  // 0 = USB serial (as in the earlier board runs). 1 = also Bluetooth, needs the ArduinoBLE library
#define B3_SELFTEST 1
#define B3_STAT_PERIOD_S 10
#define B3_TFLM_NEW_API 0             // 0 = Harvard_TinyMLx 1.2.4-Alpha; 1 = newer Arduino_TensorFlowLite
