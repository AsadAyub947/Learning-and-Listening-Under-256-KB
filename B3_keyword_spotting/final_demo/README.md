# B3 keyword spotting: final demo package (for Person A)

Say **"Marvin"**, then **left, right, up, down, go, stop, on** or **off**. The board recognises the word and moves the robot in the 2D simulator on the laptop.

| Folder | What | When |
|---|---|---|
| `1_final_model/` | Final model: pruned temporal network, 5 times less work per command | **Flash this one** |
| `2_backup_dscnn64_noise/` | Previous model (DS-CNN64-noise: DS-CNN64 retrained with noise, about 445 ms per command, measured on the board) | Only if folder 1 fails a check in step 3 |

**Folder 1 has run on the real board:** 93-95 ms per command over USB, 98-183 ms with Bluetooth on, all boot checks passed. Folder 2 in this exact form was tested only on the emulator.

## 1. Set up (once)
- Arduino IDE 2.3.x, with **Arduino Mbed OS Nano Boards 4.6.0** and the library **Harvard_TinyMLx 1.2.4-Alpha**.
- Board: **Arduino Nano 33 BLE**.
- On the laptop: `pip install pyserial matplotlib` (add `bleak` for Bluetooth).

## 2. Flash
1. Open `1_final_model/b3_cascade/b3_cascade.ino`. Keep the 5 files of that folder together.
2. Click Verify. Expected: about **344,700 bytes flash (35 %)** and **173,656 bytes RAM (66 %)**.
3. Click Upload, then open Serial Monitor at **115200**. Press reset if the boot lines are gone.

## 3. Check the boot lines
| Line | Good | If not |
|---|---|---|
| `LATENCY_CHECK,cmd_invoke_ms=...` | **PASS** (below 250; measured: 89.65) | Send us the number |
| `SELFTEST,wake_model` and `cmd_model` | `max_abs_diff_int8` 0 to 2 | Flash `2_backup_dscnn64_noise` and tell Person C |
| `SELFTEST,frontend` | 49/49 frames, `max_abs_diff` 0 to 2 | Same |
| `SELFTEST,end_to_end_wake` | device value close to 0.992 | Same |
| `# READY` | printed | Read the `HALT` line above it |

In the **backup** folder, `cmd_model` shows about **13**. That is normal there: the emulator gives the same value.

**Please send Person C** the `MODEL`, `TIMING`, `LATENCY_CHECK` and `SELFTEST` lines and the two build lines. They are needed for the final report.

## 4. Run the demo
Close Serial Monitor first: only one program can use the port. Replace COM5 with your port, and run these inside `1_final_model`:

```
python host/sim2d.py --serial COM5
```

To record a run instead (Ctrl+C stops it and writes `demo1_summary.txt`):

```
python host/b3_serial_logger.py COM5 demo1
```

How to speak:
1. Say "Marvin", then the command **straight after it**. The board listens to the 1 second that follows the wake word.
2. Wait about 2 seconds before the next "Marvin".
3. Use a quiet room, close to the board. **Left, right and stop** are the safest words; **go** is the weakest. In noise, **up** and **off** are weak too.

Suggested order: Marvin right, Marvin go, Marvin left, Marvin stop, Marvin off, Marvin on.

If a word is not accepted, nothing moves and the log shows `LAT,rejected,...`. Just repeat it. The board is set to stay silent when unsure.

## 5. Settings you may change (`b3_config.h`)
| Problem | Change |
|---|---|
| Too many correct commands rejected | `B3_THR_CMD` 0.80 to 0.70 (more false commands: 7 instead of 2 in our 20-minute test) |
| Wrong commands sent | `B3_THR_CMD` to 0.90 |
| No reaction to quiet speech | `B3_GATE_DB` to -200 (gate off; accuracy about the same, more CPU) |
| Bluetooth instead of USB | Install **ArduinoBLE**, set `B3_USE_BLE` to 1, run `python host/sim2d.py --ble`. It runs on the board but is slower and less steady (98-183 ms per command). Check that the simulator receives the commands before the demo; USB is the safer choice |

`1_final_model/MODEL_CARD.json` holds all settings and results. `../reports/B3_FINAL_MODEL_REPORT.md` is the full report.
