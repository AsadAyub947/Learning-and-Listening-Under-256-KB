# B3 final model: pruned temporal network for keyword spotting

AI624, Track B, Person C (B3). 22 December 2026.

**Result in one line:** the final command model reaches **93.6 %** on clean and **74.9 %** on noisy test clips, against 85.3 % and 51.3 % for the deployed Week 2 model, with **5.1 times fewer multiplications** (1.04 M instead of 5.31 M). On the Nano it takes **93-95 ms** per command over USB, against 443-446 ms for the old model (both measured).

How each number was obtained:
- **HOST**: TensorFlow Lite on a computer, INT8 model.
- **EMULATED**: the real Arduino sketch and the library code compiled for the Nano, run on an emulated Cortex-M4 (QEMU). It shows what the board computes, not how fast.
- **DEVICE**: measured on the Nano 33 BLE.
- **ESTIMATE**: calculated, not measured.

## 1. Goal
The deployed command model (`model_b3`, DS-CNN64) needs 443-446 ms per command (DEVICE), longer than one 250 ms audio step. The goal was a model below 250 ms with at least the same accuracy.

## 2. The model
| | |
|---|---|
| Type | Temporal convolution network with residual blocks, TC-ResNet style ([Choi et al. 2019](https://arxiv.org/abs/1904.03814)) |
| Input | 49 time steps x 40 mel bins (1 s of audio), INT8 |
| Idea | The 40 mel bins are treated as channels, so the filters slide over time only |
| Layers | First convolution 24 channels, then 3 residual blocks with 36, 48 and 72 channels, time kernel 5, average pooling, one dense layer |
| Output | 11 classes: 8 commands, "marvin", unknown, silence |
| Size | 84,383 parameters, 105.7 KB INT8 file, 1.04 M MACs |
| Tensor memory | 10.7 KB (DEVICE), against 39.9 KB for the previous DS-CNN64 |

## 3. How it was trained
1. **Architecture search:** 9 temporal networks, plus DS-CNN64 with the same new training as a control.
2. **Distillation** from two larger teachers that never run on the board (loss: half labels, half teacher, temperature 3).
3. **Pruning:** 25 % of the channels removed (32/48/64/96 to 24/36/48/72), ranked by a first-order Taylor score, then 65 epochs of fine-tuning.
4. **Noise training:** 40 more epochs on 100,598 clean and noisy clips, distilled from two noise-trained teachers.
5. **INT8 conversion**, then a correction of the last layer (section 6).

All choices were made on validation data. In total 62 models were trained before the noise stage and 8 in it, teachers included. The noise stage was repeated with 3 seeds; seed 3 is the one deployed.

## 4. Accuracy
5,645 test clips per set, INT8. The noisy set has the same words mixed with noise at 0-15 dB.

| Model | Clean | Noisy | MACs | File | Time per command on the Nano |
|---|---|---|---|---|---|
| `model_b3`, DS-CNN64 (Week 2, deployed) | 85.33 % | 51.32 % | 5.31 M | 47 KB | 443-446 ms DEVICE |
| DS-CNN64-noise (the Week 2 network retrained with noise) | 89.39 % | 64.62 % | 5.31 M | 45 KB | 445-446 ms DEVICE |
| **Final model, packaged file (HOST)** | **93.64 %** | **74.88 %** | **1.04 M** | **106 KB** | **93-95 ms DEVICE** (USB), 98-183 ms with Bluetooth on |
| **Final model, board code (EMULATED)** | **93.62 %** | **74.88 %** | | | |

- Mean of 3 seeds before the last-layer correction (HOST): 93.52 % clean (93.55 / 93.38 / 93.64), 74.94 % noisy (75.24 / 74.65 / 74.93).
- Better than DS-CNN64-noise on both sets for every seed (McNemar p < 0.001).
- Macro F1 (EMULATED): 0.936 clean, 0.746 noisy.

Recall and precision per class (EMULATED, %):

| | silence | unknown | marvin | left | right | up | down | go | stop | on | off |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Recall, clean | 99.8 | 94.2 | 94.4 | 94.2 | 93.2 | 90.8 | 89.7 | 81.8 | 97.8 | 91.2 | 91.5 |
| Precision, clean | 98.8 | 84.8 | 98.4 | 95.8 | 98.9 | 93.9 | 92.6 | 92.9 | 96.2 | 95.8 | 93.4 |
| Recall, noisy | 89.0 | 79.9 | 88.2 | 67.7 | 72.7 | 59.3 | 75.4 | 59.2 | 77.1 | 73.5 | 56.2 |
| Precision, noisy | 91.0 | 55.1 | 73.2 | 82.8 | 85.2 | 76.8 | 81.0 | 73.2 | 85.7 | 79.1 | 76.6 |

Most errors are command words taken for "unknown", so the board stays silent rather than doing the wrong thing. "Go" is the weakest word on clean clips: 46 of 402 are taken for "unknown" and 16 for "down".

## 5. What each step contributed (HOST)
| Comparison | Clean | Noisy | Reading |
|---|---|---|---|
| DS-CNN64 with the same new training as the final model (`ds64_noise_kd`) | 92.26 % | 73.66 % | **Most of the gain comes from the training** |
| Final model, mean of 3 seeds | 93.52 % | 74.94 % | The temporal network adds about 1.3 points and needs 5.1 times fewer MACs |
| Same network before pruning (1.79 M MACs) | 93.78 % | 75.91 % | Pruning costs 0.3 and 1.0 points and removes 42 % of the MACs |
| Final network, noise stage without teachers (seed 3) | 93.48 % | 74.01 % | Distillation adds 0.2 and 0.9 points in this stage |

Before noise training:
- Distillation raised DS-CNN64 from 84.89 to 89.27 % and the unpruned temporal network (kernel 9) from 86.34 to 89.74 %. These runs also had more epochs.
- The pruned network reached 89.78 %; the same small network trained from scratch reached 88.54 % (3 seeds each). The pruned one had more training in total, so part of that gain may be training time.
- Setting single weights to zero (50 % or 80 %) does not reduce the work on the Nano. Only removing whole channels does.
- Did not work: mixed 2D/temporal networks (74-87 %), half time resolution (76.6 %), and our first pruning score, which was worse than random.

## 6. A library problem we found and fixed
The Nano library (TensorFlow Lite Micro in Harvard_TinyMLx 1.2.4-Alpha) supports one weight scale in a dense layer. The current TensorFlow converter writes one scale **per output class**. The library reads only the first and ignores the rest, so the board would compute different class scores from the host.

We converted the last layer to one shared scale; all other layers are unchanged. Effect on the 20-minute stream, at the final settings (HOST calculation of what the library does):

| | Correct commands (of 50) | False commands |
|---|---|---|
| Intended model | 15 | 2 |
| On the board without the fix | 22 | **18** |
| On the board with the fix | 15 | 2 |

For the final model, the fix costs at most 0.05 points of accuracy. **The earlier sketches have the same problem.** For `model_b3`, the board version scores 83.12 % clean and 50.10 % noisy by this calculation, not 85.33 % and 51.32 %. Earlier host accuracies are therefore not exactly what those boards ran.

## 7. The whole pipeline
Microphone (16 kHz) -> 1 s ring buffer -> 40-channel features -> energy gate -> wake model for "Marvin", every 250 ms -> **final command model, once per wake** -> USB serial (or Bluetooth) -> 2D simulator.

The wake model is DS-CNN16-noise, the small Week 2 network retrained with noise. It is unchanged except for the same last-layer fix.

Settings were chosen on a separate 20-minute **validation** stream, allowing at most 2 false commands: energy gate -35 dBFS, wake threshold 0.5 on 1 hop, command window ending 1.0 s after the wake, command confidence at least 0.8.

**Test stream, 20 minutes, 50 commands:**

| System, each at its own settings | Correct | False | Wakes, correct / false |
|---|---|---|---|
| Final model, HOST | 15 | 2 | 46 / 174 |
| **Final model, EMULATED** | **15** | **1** | 45 / 174 |
| Backup DS-CNN64-noise, HOST | 9 | 3 | 40 / 130 |
| Backup DS-CNN64-noise, EMULATED | 10 | 3 | 40 / 132 |

- The final model gets more commands right with no more false ones. With only 50 commands, differences of 1-3 are not meaningful, and this stream was used in earlier comparisons too.
- 15 of 50 is still low. The stream is hard: real music and speech in the background. The board also stays silent when it is unsure.
- In quiet conditions it is much better: 81.7 % of clean command clips are accepted and correct, 0.5 % accepted and wrong. For noisy clips: 44.5 % and 1.2 % (EMULATED).
- The wake model fires falsely 174 times in 20 minutes. The command model rejects almost all of these, but the wake model is now the weakest part.

## 8. Cost on the Nano 33 BLE
| | Final model | Backup DS-CNN64-noise |
|---|---|---|
| Flash, USB version | **344,704 B (35 %)** Arduino IDE; 344,400 B our own compile | 276,320 B (28 %) our own compile |
| RAM, USB version | **173,656 B (66 %)**, the same in both | 173,608 B (66 %) |
| Flash / RAM with Bluetooth | **584,504 B (59 %) / 198,784 B (75 %)** Arduino IDE | 52 % / 75 % our own compile |
| Instructions per command (EMULATED) | 3.89 M | 19.17 M |
| **Time per command** (DEVICE) | **93-95 ms** (USB), 98-183 ms (Bluetooth on) | 445-446 ms (USB) |
| Features per 250 ms (DEVICE, USB) | about 27 ms | about 27 ms |
| Wake model per run (DEVICE, USB) | about 63 ms | about 63 ms (before the last-layer fix) |

Before the board run we had estimated 90-94 ms from the instruction count and about 116 ms from earlier timings. The measured value agrees with the first. Section 11 has the full board results.

## 9. Checks
- **No leakage found:** no shared clips, speakers or feature maps between training, validation and test.
- **Board code against host:** same top class on 99.9 % (clean) and 99.4 % (noisy) of all test clips.
- **Boot self-test (EMULATED):** features identical (1960 of 1960 values), wake model difference 0, command model difference 1 (in INT8 steps).
- **20 minutes of audio through the sketch (EMULATED):** no audio lost, no errors. The emulator does not model real timing; the board run in section 11 covers that for about three minutes.

## 10. Limits
1. The board run measured time, not accuracy: no list of the spoken words was kept. Live accuracy is still open.
2. Noisy accuracy is 74.9 %; "off", "go" and "up" are below 60 % recall in noise.
3. The noise files are cut separately for training, validation and test, but come from the same recordings, and the music in the clip sets is synthetic. Real rooms can be harder.
4. The stream test has only 50 commands.
5. The paper's published accuracy for TC-ResNet (about 96 %) uses another dataset version and split, so it is not comparable.

## 11. Board run (DEVICE)
The final sketch ran on the Nano 33 BLE in December 2026, once over USB and once with Bluetooth switched on. A third run was recorded on 22 December at 22:15. Logs: `final_model_usb.txt`, `final_model_bluetooth.txt` and `final_model_run_20261222_2215.txt` in `logs/device/`.

**Build and upload** (Arduino IDE, `final_model_build_and_upload.txt`): both versions were built and written to the board. With Bluetooth the IDE prints "Low memory available" because 75 % of the RAM is used. 63,360 bytes stay free, and no audio was lost in the runs.

| Measurement (DEVICE) | USB run | Bluetooth on |
|---|---|---|
| Command model runs | 6 | 19 |
| **Time per command model run** | **93.3-94.8 ms**, median 93.7 | **98.3-182.5 ms**, median 148.0 |
| Wake model per run, 10 s averages | 62.7-62.9 ms | 71.7-90.8 ms |
| Features per 250 ms | 26.5-27.0 ms | 29.9-35.3 ms |
| End of the command window to the decision | 96-110 ms | 104-195 ms |
| Longest work in one 250 ms step | 121.4 ms | 230.5 ms |
| Processor load, 10 s averages | 10.7-17.2 % | 16.2-26.0 % |
| Audio lost (resyncs / overflows) | 0 / 0 | 0 / 0 |

**Third run, 22 December, 22:15** (DEVICE). The connection type was not noted, but the times match the Bluetooth build: 13 command runs, 102.1-182.5 ms, median 121.3 ms; end of the command window to the decision 104-200 ms; longest step 215.0 ms; processor load 14.6-22.5 %; no audio lost. The board sent 5 of 13 wakes as commands.

**Boot lines** (in the Bluetooth log, printed before the radio starts): command model 89.65 ms, `LATENCY_CHECK` **PASS**; wake model 59.50 ms. Self-test difference: wake 0, command 1, features 1960 of 1960 values exact, wake score 0.992 as on the computer. These are the same results as in the emulator.

**What this shows**
- The goal is met: every command run was below 250 ms. Over USB the model is about **4.8 times faster** than the previous one (93.8 against 445-446 ms).
- With Bluetooth on, every stage is slower and the times vary more. The radio software most likely interrupts the models; we did not test this separately. The longest step, 230.5 ms, still fits in 250 ms, but with little room.
- **For the demo, USB is the safer choice.**

**What it does not show**
- **Live accuracy.** The spoken words were not written down. The board sent 2 of 6 wakes as commands over USB and 8 of 19 with Bluetooth on. The other 15 were rejected: 5 as "unknown" and 10 as a command below the 0.8 confidence limit. In the third run it rejected 8 of 13: 3 as "unknown", 1 as "marvin" and 4 as a command below the limit. One likely reason is that the board checks a single 1-second window after the wake word, so a command spoken early or late is cut. We cannot say which of these decisions were right.
- **Bluetooth delivery.** The log shows what the board sent, not what the laptop received. `link_ms` is 0.0 for 7 of the 8 sent commands and 5.0 for one; it times only the send call, not the radio link.
- **Long runs.** The logs cover about 50 s (USB), 71 s (Bluetooth) and 80 s (third run).

## Files
In this submission: `final_demo/` (sketches, models, laptop tools), `src/week3_temporal/` (scripts), `logs/week3_temporal/`, `logs/final_package/` and `results/week3_temporal/`. Main scripts: `noise_train.py`, `fc_fix.py`, `package_final.py`, `emu_test.py`, `emu_full.py`. The notebook is `notebooks/B3_Week3.ipynb`, sections 3.17 to 3.22.
