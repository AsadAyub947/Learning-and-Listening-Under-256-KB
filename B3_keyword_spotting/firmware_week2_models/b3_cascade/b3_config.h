#pragma once
// b3_config.h - generated 2026-12-19 20:59 by PersonC_Update/scripts/u02_package_deploy.py
#define B3_MODEL_NAME "model_b3 DS-CNN64 PTQ (deployed)"
// Operating point: continuous frontend, chosen on the host replay of the 1200 s cascade stream (u01).
#define B3_GATE_DB (-35.0f)        // hop RMS in dBFS below which the wake model is skipped (-200 = gate off)
#define B3_THR_WAKE (0.70f)       // p(marvin) from the wake model
#define B3_REFRACTORY_S (2.50f)   // no new wake for this long after a wake
#define B3_DELAY_HOPS (4)             // command window ends 4 x 250 ms = 1.00 s after the wake window
#define B3_THR_CMD (0.50f)        // minimum command probability to send
// Memory (Nano 33 BLE Sense: 256 KB RAM). model_b3 used 38.9 KB of arena on the device.
#define B3_WAKE_ARENA (16 * 1024)
#define B3_CMD_ARENA (60 * 1024)
// Options
#define B3_PDM_GAIN 20                // same as the micro_speech example
#define B3_USE_BLE 1                  // set 0 if the ArduinoBLE library is not installed (USB serial only)
#define B3_SELFTEST 1                 // boot-time host/device check (needs golden_vectors.h)
#define B3_STAT_PERIOD_S 10           // print a STAT line every 10 s of audio
#define B3_TFLM_NEW_API 0             // 0 = Harvard_TinyMLx 1.2.4-Alpha; 1 = newer Arduino_TensorFlowLite
