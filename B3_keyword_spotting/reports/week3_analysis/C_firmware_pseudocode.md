# B3 cascade firmware pseudocode for Person A (Objective C)

Status: **design + host simulation only.** Nothing here has been compiled or flashed by Person C.
The timing costs used in the simulation are:

| Cost | Value | Source |
|---|---|---|
| Features per 250 ms hop | 28.9 ms | device-measured, reported by the team |
| Command model (DS-CNN64 s(2,4)) per invoke | 440 ms | device-measured, reported by the team |
| Wake model (DS-CNN16) per invoke | 29.8 ms | **estimate**: 0.360 M MAC ÷ 12.07 M MAC/s (the rate implied by the 440 ms measurement) |
| Energy gate (RMS of 4000 samples) | ≈0 | not measured |

## Why a ring buffer is mandatory

One command invoke (440 ms) is longer than a hop (250 ms). While it runs, about 1.8 hops of audio arrive and cannot be featurised. Without buffering, that audio is lost. The feature frontend must also be fed contiguously, or its noise-reduction and PCAN state is corrupted.

So keep two rings:

1. **Audio ring (int16 PCM).** Written only by the PDM DMA/ISR and read by the feature task. Its capacity must cover the worst-case backlog in `results/C2_ringbuffer_summary.csv` (`audio_ring_needed_s`) plus a margin.
   - *once-per-wake*: one invoke of backlog, about 0.44 s + 0.25 s. Use **≥ 1.0 s = 32 KB**.
   - *repeated (all hops)*: the backlog grows with every invoke. See the C2 table; this policy needs several seconds of buffer, which is the reason it is rejected.
2. **Feature ring (int8).** 49 frames × 40 channels = 1960 B for the current window. The 49-frame window for the command model is read from here, so command and wake see identical features. Keep ≥ 49 + 25 frames (2960 B) so the window ending D s after the wake is still present when the CPU gets to it.

## Main loop (single thread, no RTOS)

```text
constants: HOP = 4000 samples (250 ms), FRAME = 320 samples (20 ms), WIN = 49 frames
           GATE_DB, THR_WAKE, REFRACTORY_S, D_S (once delay), THR_CMD   <- from results/B2_operating_point.json

state:     mode = IDLE | WAIT_CMD ; next_wake_ok_t ; cmd_target_frame

ISR(pdm_dma_half_complete):  audio_ring.push(block)            // never call TFLM from the ISR

loop():
  while audio_ring.available() >= FRAME:                        // 1. featurise everything that has arrived
      frame = audio_ring.pop(FRAME)
      feat_ring.push(frontend.process(frame))                   //    continuous frontend state, never reset
      frames_since_hop += 1
      if frames_since_hop alternates 12/13 (12.5 frames per hop):
          hop_ready = true ; frames_since_hop = 0 ; hop_rms_db = rms_db(last 4000 samples)

  if not hop_ready: ble_poll(); return
  hop_ready = false ; t = now_audio_time()

  switch mode:
    IDLE:
      if t < next_wake_ok_t:       break                         // refractory
      if hop_rms_db < GATE_DB:     break                         // 2. energy gate: skip wake invoke
      p = wake.invoke(feat_ring.last(WIN))                       // 3. wake (~30 ms est.)
      if p[MARVIN] >= THR_WAKE:
          mode = WAIT_CMD ; cmd_target_frame = feat_ring.frame_index() + round(D_S / 0.020)
          next_wake_ok_t = t + REFRACTORY_S
    WAIT_CMD:
      if feat_ring.frame_index() < cmd_target_frame: break       // features for t_wake + D not there yet
      q = cmd.invoke(feat_ring.window_ending_at(cmd_target_frame))   // 4. ONE command invoke (440 ms)
      c = argmax(q)
      if c in {left,right,up,down,go,stop,on,off} and q[c] >= THR_CMD:
          b3_link_send(name[c], q[c])                            // BLE NUS + USB serial (Objective G)
      mode = IDLE                                                // backlog (~0.7 s audio) is drained by step 1
  ble_poll()
```

## Rules for Person A

- **Never reset the frontend per window.** The host analysis (s03, V1 vs V0) shows that continuous-frontend features change wake behaviour. The deployed cascade must use the same frontend mode as the evaluated operating point (`frontend` in B2_operating_point.json).
- **Do not run the command model on every hop.** At (28.9 + 440) / 250 = 188% duty it cannot keep real time. Run it once per wake; the C2 table compares the policies.
- After a command invoke the loop must drain the backlog. The C2 column `max_back_to_realtime_s` gives the expected time to get back to real time. Wake detection is paused during that time; that is acceptable because it falls inside the refractory period.
- Arena: the command model was measured at 38.9 KB. The wake model is small (peak activation pair 7.8 KB). Both can share one arena if they are invoked sequentially: allocate the larger arena and two interpreters, or re-`AllocateTensors` (slower).
- **Measure on the device**, then replace the estimates in this table:
  - wake invoke time;
  - gate cost;
  - actual worst-case backlog (log `audio_ring.available()` maximum);
  - BLE send time.
