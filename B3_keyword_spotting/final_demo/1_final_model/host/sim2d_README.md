# Objective G: B3 → 2D simulator bridge (BLE, with USB-serial fallback)

**Status.**
- Host tool written and smoke-tested locally in **replay** and **headless** modes.
- **BLE and serial modes have not been tested against a board.**
- The Arduino snippet has **not been compiled or flashed** by Person C.

## Message protocol (device → host)

One ASCII line per accepted command:

```
CMD,<label>,<conf 0..255>,<device millis>\n      e.g.  CMD,left,231,184022
```

- `label` ∈ {up, down, left, right, go, stop, on, off}. `marvin` may also be sent to signal a wake.
- `conf` is the command model's INT8 output for that class, shifted to 0..255 (q + 128).
- The device prints every line to **USB serial** (115200 baud). When a BLE central is connected, it also sends the line by **BLE notify** on the Nordic UART Service TX characteristic (`6E400003-B5A3-F393-E0A9-E50E24DCCA9E`), in 20-byte chunks. The host reassembles on `\n`.

## Host: `sim2d.py`

| Mode | Command | Needs |
|---|---|---|
| BLE | `python sim2d.py --ble` (scans for `B3-KWS`) | `pip install bleak matplotlib` |
| USB-serial fallback | `python sim2d.py --serial COM5` | `pip install pyserial matplotlib` |
| Replay, no hardware | `python sim2d.py --replay ../../results/B2_operating_point_events.csv --speed 10` | matplotlib |
| Manual | `python sim2d.py --stdin` | matplotlib |

Agent semantics:
- up/down/left/right set the heading;
- go starts continuous motion; stop halts it;
- on/off toggle the agent's light;
- the trail and the last commands are shown in the title.

If BLE is not found within 15 s, the tool prints a message; re-run with `--serial`. The serial path is the fallback because it needs no pairing and is what the firmware always writes.

## Device side: `b3_ble_uart_snippet.ino.txt`

- `b3_link_begin()` goes in `setup()`.
- `b3_link_poll()` is called between hops.
- `b3_link_send(label, conf)` is called once per accepted command, at the end of the cascade's command stage (see `reports/C_firmware_pseudocode.md`).
- BLE must never be serviced from the audio ISR.

## Local verification performed (host only)

`python sim2d.py --replay <6-line csv> --speed 5 --headless 2.5` applied the sequence marvin, up, go, right, off, stop. Final state: position (13, 11), heading +x, stopped, light off, which is the expected trajectory. `parse()` accepted `CMD,left,201,123` and `go`, and rejected garbage input.
