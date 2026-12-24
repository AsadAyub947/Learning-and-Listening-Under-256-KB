# B1 firmware (to add)

Put the final Arduino sketch here: `b1_teach.ino` and its headers, as flashed on 20 Dec 2026
(`built="Dec 20 2026 16:43:19"` in the boot line). It uses the files in `../../deploy/`:
`model_b1_narrow.h`, `b1_weights_narrow.h`, `b1_replay_init_narrow.h`, `b1_preproc.h`.

Library: `Chirale_TensorFlowLite` with `B1_USE_TFLM 1`. Board: Arduino Mbed OS Nano Boards 4.6.0.
