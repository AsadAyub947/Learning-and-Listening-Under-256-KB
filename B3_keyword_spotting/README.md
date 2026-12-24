# B3 final submission: cascaded keyword spotting on the Arduino Nano 33 BLE

AI624 AI on Edge Devices, Track B, Project B3. December 2026.

Say "Marvin", then a command: left, right, up, down, go, stop, on or off. A small wake model listens all the time. A larger command model runs once after each wake word, and the result moves a robot in a 2D simulator.

## Result
| Command model, INT8 | Clean clips | Noisy clips | MACs | Time per command on the Nano |
|---|---|---|---|---|
| Week 1 baseline CNN | 87.55 %* | - | 13.86 M | 1,155 ms (Week 2 device figure) |
| Week 2, DS-CNN64 | 85.33 % | 51.32 % | 5.31 M | 443-446 ms DEVICE |
| Week 3, DS-CNN64-noise (retrained with noise) | 89.39 % | 64.62 % | 5.31 M | 445-446 ms DEVICE |
| **Final: pruned temporal network (TC-ResNet k5)** | **93.64 %** | **74.88 %** | **1.04 M** | **93-95 ms DEVICE** (USB) |

Accuracy is measured on the computer (HOST), on 5,645 test clips per set. The same sketch on an emulated Cortex-M4 gives 93.62 % and 74.88 %.

**Board run:** the final model ran on the Nano over USB and with Bluetooth on. With Bluetooth it needs 98-183 ms per command, still below the 250 ms limit. No audio was lost. On the board it uses 344,704 bytes of flash and 173,656 bytes of RAM (USB), or 584,504 and 198,784 bytes with Bluetooth. **Still open:** live accuracy, because the spoken words were not written down. See section 11 of the final report.

\* The baseline may have been trained before the final data split was fixed, so its accuracy may be too high.

## Model names
| Name here | What it is | Files |
|---|---|---|
| **DS-CNN64** (`model_b3`) | Week 2 command model, the first one deployed | `models/week2_dscnn_and_wake/` |
| **DS-CNN64-noise** | The same command network, retrained with noise in Week 3. Now the backup model | `models/week3_dscnn_noise/cmd_dscnn64_noise_*` |
| **TC-ResNet k5, pruned 75 %** (`sel_noise_kd#s3`) | **Final command model** | `final_demo/1_final_model/`, `models/week3_noise_training/` |
| **Wake DS-CNN16** (`model_b3_wake`) | Week 2 wake model for "Marvin", called "wake old" in some tables | `models/week2_dscnn_and_wake/` |
| **Wake DS-CNN16-noise** | The same wake network, retrained with noise in Week 3. Used with the final model and with the backup | `models/week3_dscnn_noise/wake_dscnn16_noise_*` |

`ds64_noise_kd` is a different model: DS-CNN64 trained later with noise **and** teacher models, only to compare it with the final network.

**Old names in scripts, logs and notebook outputs.** While we worked, the two retrained models were called "v2". Program code and recorded output are kept as they were:
- `cmd v2` or `cmd_v2` = **DS-CNN64-noise**
- `wake v2` or `wake_v2` = **Wake DS-CNN16-noise**
- `B3_Deploy_v2`, `b3_v2_recommended`, `2_backup_v2` = the sketch with these two models

The sketches in `final_demo/` now print the new names when they start. Only this text label changed after the board runs, so the logs in `logs/device/` still show "wake v2".

"V0" to "V5" in the stream analysis are numbers of detector settings, not models. "Speech Commands V2" is the name of the dataset.

## Folders
| Folder | Content |
|---|---|
| `notebooks/` | `B3_Week1_Week2.ipynb` and `B3_Week3.ipynb`, with their original outputs |
| `reports/` | **`B3_FINAL_MODEL_REPORT.md`** (start here), Week 3 experiments before the final model, report on the noise-retrained DS-CNN models, detailed analysis of the stream, cascade and compression |
| `final_demo/` | Sketch to flash (`1_final_model`), backup sketch (`2_backup_dscnn64_noise`), laptop simulator and logger, guide |
| `firmware_week2_models/` | The earlier sketch with the Week 2 models, which ran on the board on 20 December |
| `models/` | Models of every stage |
| `results/` | Tables, plots and run records of every stage |
| `logs/` | Training and test logs; `logs/device/` holds the real board logs |
| `src/` | Scripts of every Week 3 stage |
| `data/` | Class names and the training, validation and test lists |
| `MANIFEST.csv` | Size, checksum and original Drive path of every file |

## Run the demo
Follow `final_demo/README.md`. Short version: open `final_demo/1_final_model/b3_cascade/b3_cascade.ino` in the Arduino IDE (Mbed OS Nano Boards 4.6.0, library Harvard_TinyMLx 1.2.4-Alpha), upload, then run `python host/sim2d.py --serial COM5` inside `1_final_model`.

## Read the numbers correctly
- **HOST** = computer, **EMULATED** = board code on an emulated processor, **DEVICE** = measured on the Nano, **ESTIMATE** = calculated.
- **Withdrawn:** all results on the 20-minute stream from Weeks 1 and 2, and from the start of Week 3 (`results/week3_analysis/A1` to `A7`). That audio file did not match its labels. Valid stream results start at `A10`; see section 3.8 of the Week 3 notebook.
- **Corrected:** some timing values in Week 2 were printed in the wrong unit. See the note in section 2.9 of the first notebook.
- **Board against host:** models before the final package have a last layer that the Nano library reads wrongly, so the board did not give exactly their host accuracy. `final_demo/` is fixed. See section 6 of the final report.
- The stream test has only 50 commands, so differences of 1 to 3 are not meaningful.

## Run the code again
The notebooks and scripts ran on Google Colab (TensorFlow 2.22, Keras 3.15) with the project folder at `MyDrive/AI624_TrackB_B3`. The scripts use the original folder and model names there, not the ones in this submission. `MANIFEST.csv` gives the original path of each file. Run the setup cells first: they set the folder paths for the scripts and are in sections 3.8 (for `src/week3_analysis/`) and 3.14 (for `src/week3_dscnn_noise/`) of the Week 3 notebook.

Large data is not included. The dataset is [Speech Commands v0.02](http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz) (2.4 GB) and the test stream comes from the [MLPerf Tiny](https://github.com/mlcommons/tiny) repository. Sections 1.1 to 1.3 and 2.2 of the first notebook create the features.

## Left out on purpose
- Dataset, feature arrays and audio caches (3.4 GB): can be downloaded or created again.
- Exact copies of files, and older zip packages of the same content.
- C headers of older models (made from the `.tflite` files), and older sketches that never ran or are replaced by `final_demo/`.
- Training checkpoints of trial models. Their INT8 models, results and logs are included.
- A first training run that was replaced, the timing sketch that was never flashed, and personal viva and slide notes.
