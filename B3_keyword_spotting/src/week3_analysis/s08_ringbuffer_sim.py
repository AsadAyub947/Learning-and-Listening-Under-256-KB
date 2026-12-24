# s08 - Objective C: discrete-event simulation of the device scheduler (single core, non-preemptive
# TFLM invokes, audio captured by DMA/ISR into a ring buffer at no CPU cost).
# Compares command-stage policies after each wake detected at the s07 operating point:
#   once      : one command invoke on the window ending D s after the wake window
#   rep_all   : invoke on EVERY 250 ms hop window in (t_w, t_w + W]  (queue all; nothing dropped)
#   rep_latest: when the CPU is free, invoke on the NEWEST featurised window; older pending windows dropped
# Costs: T_FEAT 28.9 ms/hop (device-measured, user-reported), T_CMD 440 ms (device-measured),
#        T_WAKE 29.8 ms (ESTIMATE from MACs). Decisions use the same host INT8 posteriors as s07.
import json
import numpy as np, pandas as pd

assert op is not None, 'run s07 first'
fe = op['frontend']; pc = PC[(SEL, fe)]; thr_c = op['thr_cmd']; D = op['delay_s'] or 1.0
W = 1.5; nW = int(round(W / HOP_S)); nD = int(round(D / HOP_S))
_, evlog = simulate(PW[fe], pc, op['gate_db'], op['thr_wake'], op['refractory_s'], op['policy'], thr_c, D=D, keep=True)
hop_t = t_end  # audio time at which hop k's last sample arrives (= window end)


def run_episode(kw, policy):
    """Simulate CPU from the wake hop kw. Returns per-episode metrics."""
    tw = hop_t[kw]
    cpu = tw + T_FEAT / 1000 + T_WAKE / 1000         # wake decision time (features + wake of hop kw)
    det_time = cpu
    feat_done = kw                                    # last hop whose features are computed
    max_backlog = 0.0; inv = []; emitted = None; dropped = 0
    if policy == 'once':
        targets = [kw + nD]
    else:
        targets = list(range(kw + 1, kw + nW + 1))
    targets = [k for k in targets if k < len(hop_t)]
    pending = list(targets)
    horizon = kw + nW + 40
    while pending and feat_done < horizon:
        # 1. featurise every hop whose audio has arrived (features have priority between invokes)
        while feat_done + 1 < len(hop_t) and hop_t[feat_done + 1] <= cpu:
            feat_done += 1; cpu = max(cpu, hop_t[feat_done]) + T_FEAT / 1000
        ready = [k for k in pending if k <= feat_done]
        if not ready:
            if feat_done + 1 >= len(hop_t): break
            nxt = feat_done + 1                         # idle until the next hop arrives, then featurise it
            cpu = max(cpu, hop_t[nxt]) + T_FEAT / 1000; feat_done = nxt
            continue
        if policy == 'rep_latest':
            k = max(ready); dropped += len([r for r in ready if r < k]); pending = [p for p in pending if p > k]
        else:
            k = min(ready); pending.remove(k)
        start = cpu; cpu = start + T_CMD / 1000
        backlog = cpu - hop_t[feat_done]               # audio received but not yet featurised at invoke end
        max_backlog = max(max_backlog, backlog)
        p = pc[k]; c = int(p.argmax()); inv.append((k, start, cpu))
        if c in CMDS and p[c] >= thr_c and policy != 'once':
            emitted = (k, c, cpu); pending = []
        if policy == 'once':
            emitted = (k, c, cpu) if (c in CMDS and p[c] >= thr_c) else None
    # catch-up: time until the scheduler is back to real time (no unfeaturised complete hop)
    t = cpu; f = feat_done
    while f + 1 < len(hop_t) and hop_t[f + 1] <= t:
        f += 1; t = max(t, hop_t[f]) + T_FEAT / 1000
    cov_lo = min(hop_t[k] - 1.0 for k, _, _ in inv) if inv else np.nan
    covered = np.zeros(int(W * 100) + 1, bool)       # 10 ms grid over the listen period (t_w, t_w + W]
    grid = tw + np.arange(len(covered)) / 100
    for k, _, _ in inv:
        covered |= (grid > hop_t[k] - 1.0) & (grid <= hop_t[k])
    return dict(invocations=len(inv), dropped_windows=dropped,
                audio_coverage=float(covered.mean()), decision_time=None if emitted is None else emitted[2],
                cmd_window_end=None if emitted is None else hop_t[emitted[0]], cmd=None if emitted is None else NAMES[emitted[1]],
                det_time=det_time, max_backlog_s=max_backlog, back_to_realtime_s=t - tw,
                busy_s=len(inv) * T_CMD / 1000)


rows = []
for _, r in evlog.iterrows():
    kw = int(np.argmin(np.abs(t_end - r.t_wake)))
    for pol in ['once', 'rep_all', 'rep_latest']:
        m = run_episode(kw, pol)
        j = r.event if r.kind == 'wake_ok' else None
        ok = (j is not None and not pd.isna(j) and int(j) in EV and m['cmd'] == NAMES[cmd_lab[int(j)]]
              and m['cmd_window_end'] is not None and overlaps(m['cmd_window_end'], cmd_iv[int(j)]))
        rows.append(dict(t_wake=r.t_wake, wake_kind=r.kind, event=j, policy=pol, correct=ok,
                         det_latency_s=(m['det_time'] - iv_m[int(j), 1]) if j is not None and not pd.isna(j) else np.nan,
                         decision_latency_s=(m['decision_time'] - cmd_iv[int(j), 1]) if (ok and m['decision_time']) else np.nan, **m))
R = pd.DataFrame(rows); R.to_csv(f'{RES}/C1_ringbuffer_episodes.csv', index=False)
ok_ev = R[R.wake_kind == 'wake_ok']
S = R.groupby('policy').agg(episodes=('t_wake', 'size'), correct_cmds=('correct', 'sum'),
                            mean_invocations=('invocations', 'mean'), max_invocations=('invocations', 'max'),
                            dropped_windows_total=('dropped_windows', 'sum'), mean_audio_coverage=('audio_coverage', 'mean'),
                            max_backlog_s=('max_backlog_s', 'max'), max_back_to_realtime_s=('back_to_realtime_s', 'max'),
                            mean_busy_s=('busy_s', 'mean')).reset_index()
lat = ok_ev.groupby('policy').agg(det_latency_median_s=('det_latency_s', 'median'),
                                  decision_latency_median_s=('decision_latency_s', 'median'),
                                  decision_latency_max_s=('decision_latency_s', 'max')).reset_index()
S = S.merge(lat, on='policy', how='left')
S['worst_hop_ms'] = T_FEAT + T_CMD          # one hop that contains a command invoke
S['idle_hop_ms'] = T_FEAT + T_WAKE
S['audio_ring_needed_s'] = S.max_backlog_s + HOP_S          # + the hop currently being captured
S['audio_ring_needed_KB_int16'] = S.audio_ring_needed_s * SR * 2 / 1024
S.to_csv(f'{RES}/C2_ringbuffer_summary.csv', index=False)
print('operating point:', {k: op[k] for k in ['frontend', 'gate_db', 'thr_wake', 'policy', 'delay_s', 'thr_cmd']})
print(S.round(3).T.to_string())
json.dump(dict(t_feat_ms=T_FEAT, t_wake_ms_est=T_WAKE, t_cmd_ms=T_CMD, listen_window_s=W, once_delay_s=D,
               note='host posteriors + device-cost discrete-event model; not a device measurement'),
          open(f'{RES}/C0_sim_config.json', 'w'), indent=2)
