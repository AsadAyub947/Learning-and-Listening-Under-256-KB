# B1 deployment package

Final configuration: **narrow 8/16/32, conv2-3 + head (split `conv1`), random replay at 8-bit, capacity 573 samples**
Host balanced accuracy 0.777 ± 0.058 (old 0.890, taught 0.665, twist mirror confusion 0.240).
Learning budget used for sizing: 196580 B (measured free SRAM after inference). Predicted training SRAM 49792 B + replay buffer 146688 B.

## Pipeline on the board
1. IMU stream -> segmentation (`b1_preproc.h` thresholds) -> linear resample to 64 samples -> (x - mean) / std -> INT8 with the model's input scale/zero point.
2. TFLM runs the frozen INT8 layers up to split `conv1`; its INT8 output is both the replay sample and the input of the trainable part.
3. AIfES (float32) holds the layers after the split, initialised from `b1_weights_narrow.h`; recognition uses these updated weights.
4. Teaching: host sends the label, the user performs the gesture 5 times, the board runs 30 steps of 5 new + 15 replayed samples (SGD lr 0.01, momentum 0.9), then adds the 5 samples to the buffer and rebalances it to equal shares per class.
5. Flash is read-only at run time: `b1_replay_init_*.h` is const and is copied into the SRAM buffer at boot.

## Serial spot-check protocol (used by section 9c of the notebook)
Host sends the byte `S` followed by 384 raw INT8 bytes (64 x 6, row-major). Board replies one line: `P <class> <invoke_us>`.

## Measure and record (fill `b1_device_measurements.csv`)
Board revision (Rev1 LSM9DS1 / Rev2 BMI270+BMM150), Arduino core, TFLM, AIfES versions, build flags, arena size; latency per stage (capture, segment, resample+quantise, invoke, train per step); flash and static RAM from the build output; peak SRAM as a run-time high-water mark (stack painting + arena_used_bytes); teaching time per gesture; end-of-gesture-to-label latency; spot-check agreement; segmentation misses and false triggers.
