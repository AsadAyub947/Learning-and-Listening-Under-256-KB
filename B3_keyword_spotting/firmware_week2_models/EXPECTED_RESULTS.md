# Expected results (model_b3 DS-CNN64 PTQ (deployed))

All numbers below are **host** results unless marked device. Nothing here was measured on the board by Person C.

| What | Value | Source |
|---|---|---|
| Clip test accuracy (5645 clips, INT8) | 85.33 % | host |
| Command model invoke on the Nano | 440 ms invoke, 38.9 KB arena (measured on device, user-reported) | device |
| Wake model invoke on the Nano | about 30 ms | ESTIMATE (0.36 M MAC) |
| Features per 250 ms hop | 28.9 ms | device (user-reported) |
| Host invoke time (Colab CPU, NOT the board) | wake DS-CNN16: 0.09 ms, model_b3 (deployed DS-CNN64 PTQ): 0.54 ms | host |

## Full pipeline replay on the 1200 s cascade stream (50 x "Marvin" + one command each)

Operating point: gate -35 dBFS, wake threshold 0.7, refractory 2.5 s, command window 1.0 s after the wake, command threshold 0.5.

| Metric | Value |
|---|---|
| Marvins woken (of 50) | 16 |
| False wakes | 29 (87 per hour) |
| Correct commands sent (of 50) | 7 (14 %) |
| Wrong / false commands sent | 3 (9 per hour) |
| Precision of sent commands | 0.70 |
| Average duty cycle | 21.2 % (ESTIMATE from 28.9 / 30 / 440 ms) |

The stream has music and babble at about 5 dB SNR; a quiet room should do better. 50 events only: +-1-2 commands is noise.

## What the board should print

- `MODEL,wake,...` and `MODEL,cmd,...` with `arena_used_bytes` (send these to C).
- `TIMING,wake_invoke_ms=...,cmd_invoke_ms=...` (send these to C; they replace the estimates).
- `SELFTEST,wake_model,max_abs_diff_int8=0..2` and `SELFTEST,cmd_model,...=0..2`: the board runs the model like the laptop.
- `SELFTEST,frontend,...,max_abs_diff=` small (0-2): the board computes the same features as training.
- `SELFTEST,end_to_end_wake,p_marvin_device=... ,p_marvin_host=0.969`: should be close.
- While running: `WAKE,...`, `CMD,<word>,<conf>,<ms>`, `LAT,...` per decision and `STAT,...` every 10 s (duty_pct, worst_hop_ms).
