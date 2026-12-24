# Names: 'cmd v2' / cmd_v2 = DS-CNN64-noise, 'wake v2' / wake_v2 = wake DS-CNN16-noise (the Week 2 models retrained with noise).
# i04 - Old vs v2 models in the full firmware-faithful pipeline (continuous frontend, gate -> wake -> once-per-wake command).
# Operating point of every (wake, command) pair is chosen on the VALIDATION stream (i03) only, then reported on the
# MLPerf cascade TEST stream. The best point tuned directly on the test stream is reported separately as an
# optimistic upper bound. New free rule: wake must fire on 'consec' consecutive gated hops (1 = old behaviour).
import json, time, itertools
import numpy as np, pandas as pd, soundfile as sf, tensorflow as tf
from tensorflow.lite.experimental.microfrontend.python.ops import audio_microfrontend_op as fe_op

SR, WIN, HOP = 16000, 16000, 4000
NAMES = ['silence', 'unknown', 'marvin', 'left', 'right', 'up', 'down', 'go', 'stop', 'on', 'off']
t0 = time.time()


def load_stream(wav, gt_csv):
    x16, sr = sf.read(wav, dtype='int16'); assert sr == SR
    ins = pd.read_csv(gt_csv).sort_values('event').reset_index(drop=True)
    starts = np.arange(0, len(x16) - WIN + 1, HOP); t_end = (starts + WIN) / SR
    raw = fe_op.audio_microfrontend(tf.constant(x16), sample_rate=SR, window_size=30, window_step=20, num_channels=40,
                                    out_scale=1, out_type=tf.float32).numpy()
    F = np.clip(raw * (10.0 / 256.0), 0, 26).astype(np.float32); jj = np.floor(starts / 320.0 + 0.5).astype(int)
    W = np.stack([F[j:j + 49] for j in jj])
    cs = np.concatenate([[0.0], np.cumsum((x16.astype(np.float64) / 32768.0) ** 2)])
    hop_db = 10 * np.log10(np.maximum((cs[starts + WIN] - cs[starts + WIN - HOP]) / HOP, 1e-14))
    iv = ins[['marvin_start', 'marvin_end']].to_numpy(float); civ = ins[['cmd_start', 'cmd_end']].to_numpy(float)
    lab = np.array([NAMES.index(v) if isinstance(v, str) else int(v) for v in ins.label])
    OV = [[j for j in range(len(iv)) if t - 1.0 <= iv[j, 1] and t >= iv[j, 0]] for t in t_end]
    return dict(W=W, t_end=t_end, hop_db=hop_db, iv=iv, civ=civ, lab=lab, EV=set(ins.event[ins.inserted.astype(bool)]), OV=OV,
                n=len(t_end), NE=len(iv), hours=len(x16) / SR / 3600)


def probs(path, W):
    itp = tf.lite.Interpreter(model_path=path); itp.allocate_tensors()
    i, o = itp.get_input_details()[0], itp.get_output_details()[0]; s, z = i['quantization']; os_, oz = o['quantization']
    Q = np.clip(np.round(W / s) + z, -128, 127).astype(np.int8); out = np.empty((len(W), o['shape'][-1]), np.float32)
    for k in range(len(W)):
        itp.set_tensor(i['index'], Q[k].reshape(i['shape'])); itp.invoke(); out[k] = (itp.get_tensor(o['index'])[0].astype(np.float32) - oz) * os_
    return out


def simulate(S, pw, pc, gate, thr_w, consec, refr, D, thr_c, t_cmd, keep=False):
    t_end, hop_db, OV, iv, civ, lab, EV, n = S['t_end'], S['hop_db'], S['OV'], S['iv'], S['civ'], S['lab'], S['EV'], S['n']
    dk = int(round(D / 0.25)); k = 0; nxt = -1e9; hits = 0; wake_runs = cmd_runs = 0
    matched, rows = set(), []; correct = false = fw = dup = 0
    while k < n:
        t = t_end[k]
        if t < nxt or (gate is not None and hop_db[k] < gate):
            hits = 0; k += 1; continue
        wake_runs += 1
        if pw[k, 0] < thr_w:
            hits = 0; k += 1; continue
        hits += 1
        if hits < consec:
            k += 1; continue
        hits = 0; nxt = t + refr
        new = [j for j in OV[k] if j not in matched]
        if new: j = new[0]; matched.add(j); kind = 'wake_ok'
        elif OV[k]: j = OV[k][0]; kind = 'wake_dup'; dup += 1
        else: j = None; kind = 'wake_false'; fw += 1
        kc = k + dk
        if kc >= n: break
        cmd_runs += 1
        c = int(np.argmax(pc[kc])); conf = float(pc[kc, c]); tc = t_end[kc]
        emit = c >= 3 and conf >= thr_c
        ok = bool(emit and kind == 'wake_ok' and j in EV and c == lab[j] and tc - 1.0 <= civ[j, 1] and tc >= civ[j, 0])
        correct += ok; false += int(emit and not ok)
        if keep:
            rows.append(dict(t_wake=t, p_wake=float(pw[k, 0]), kind=kind, event=j, t_cmd_window_end=tc, cmd=NAMES[c], conf=conf,
                             emitted=emit, true_cmd=None if j is None else NAMES[lab[j]], correct=ok))
        k = kc + 1
    duty = (n * 28.9 + wake_runs * 29.8 + cmd_runs * t_cmd) / (n * 250.0)
    m = dict(wake_correct=len(matched), wake_false=fw, wake_dup=dup, cmd_correct=correct, false_cmds=false,
             e2e_recall=correct / S['NE'], precision=correct / (correct + false) if correct + false else np.nan,
             false_per_h=false / S['hours'], false_wake_per_h=(fw + dup) / S['hours'], duty_est=duty, wake_runs=wake_runs, cmd_runs=cmd_runs)
    return (m, pd.DataFrame(rows)) if keep else m


STREAMS = {'val': load_stream(f'{UPD}/cache/I3_val_stream.wav', f'{UPD}/results/I3_val_stream_events.csv'),
           'test': load_stream(f'{PCF}/results/cache/B_cascade_stream.wav', f'{PCF}/results/B0_inserted_commands.csv')}
print(f'streams loaded: ' + ', '.join(f"{k} {v['n']} hops / {v['NE']} events" for k, v in STREAMS.items()), f'({time.time()-t0:.0f}s)')
WAKES = {'wake old': f'{ROOT}/deployment/week2_person_c/model_b3_wake.tflite', 'wake v2': f'{UPD}/models/wake_v2_int8.tflite'}
CMDS = {'model_b3': f'{ROOT}/deployment/model_b3.tflite', 'candidate_qat': f'{PCF}/deployment/candidate_b3_5/model_b3_candidate.tflite',
        'cmd v2': f'{UPD}/models/cmd_v2_int8.tflite'}
P = {(s, m): probs(p, S['W']) for s, S in STREAMS.items() for m, p in {**WAKES, **CMDS}.items()}
print(f'model passes done ({time.time()-t0:.0f}s)')

GRID = list(itertools.product([None, -45.0, -40.0, -35.0], [0.5, 0.6, 0.7, 0.8, 0.9, 0.95], [1, 2], [1.5, 2.0, 2.5],
                              [0.75, 1.0, 1.25, 1.5], [0.5, 0.6, 0.7, 0.8, 0.9]))
KEYS = ['gate', 'thr_w', 'consec', 'refr', 'D', 'thr_c']


def sweep(s, w, c):
    S = STREAMS[s]; lim = 8 * S['hours'] / (1200 / 3600); out = []
    for g in GRID:
        m = simulate(S, P[(s, w)], P[(s, c)], *g, t_cmd=440.0); out.append(dict(zip(KEYS, g), **m))
    D_ = pd.DataFrame(out); ok = D_[(D_.false_cmds <= lim) & (D_.duty_est <= 1.0)]
    best = ok.sort_values(['cmd_correct', 'false_cmds', 'duty_est'], ascending=[False, True, True]).iloc[0]
    return D_, best


rows, BEST = [], {}
for w in WAKES:
    for c in CMDS:
        Dv, bv = sweep('val', w, c)
        par = {k: (None if k == 'gate' and pd.isna(bv[k]) else (int(bv[k]) if k == 'consec' else float(bv[k]))) for k in KEYS}
        mt = simulate(STREAMS['test'], P[('test', w)], P[('test', c)], **par, t_cmd=440.0)
        Dt, bt = sweep('test', w, c)
        BEST[(w, c)] = par
        rows.append(dict(wake=w, cmd=c, **{f'op_{k}': v for k, v in par.items()},
                         val_correct=int(bv.cmd_correct), val_false=int(bv.false_cmds), val_wake_ok=int(bv.wake_correct), val_wake_false=int(bv.wake_false),
                         test_correct=mt['cmd_correct'], test_false=mt['false_cmds'], test_wake_ok=mt['wake_correct'], test_wake_false=mt['wake_false'],
                         test_precision=mt['precision'], test_duty=mt['duty_est'],
                         test_oracle_correct=int(bt.cmd_correct), test_oracle_false=int(bt.false_cmds)))
        Dv.assign(wake=w, cmd=c).to_csv(f'{UPD}/results/I4_val_sweep_{w.replace(" ", "_")}__{c.replace(" ", "_")}.csv', index=False)
        print(f'  {w:9s} + {c:14s}: VAL {int(bv.cmd_correct)}/{STREAMS["val"]["NE"]} ok, {int(bv.false_cmds)} false | '
              f'TEST {mt["cmd_correct"]}/{STREAMS["test"]["NE"]} ok, {mt["false_cmds"]} false, wake {mt["wake_correct"]} ok / {mt["wake_false"]} false '
              f'| test-oracle {int(bt.cmd_correct)} ok / {int(bt.false_cmds)} false | op {par}  ({time.time()-t0:.0f}s)')
R = pd.DataFrame(rows); R.to_csv(f'{UPD}/results/I4_streams_summary.csv', index=False)
json.dump({f'{w}|{c}': v for (w, c), v in BEST.items()}, open(f'{UPD}/results/I4_best_ops.json', 'w'), indent=1)
# same operating point for everything = the one chosen for the old pair, to isolate the model effect
ref = BEST[('wake old', 'model_b3')]
fixed = []
for w in WAKES:
    for c in CMDS:
        for s in STREAMS:
            m = simulate(STREAMS[s], P[(s, w)], P[(s, c)], **ref, t_cmd=440.0); fixed.append(dict(stream=s, wake=w, cmd=c, **m))
FX = pd.DataFrame(fixed); FX.to_csv(f'{UPD}/results/I4_fixed_op_comparison.csv', index=False)
print('\nall pairs at the operating point chosen (on val) for the OLD pair:', ref)
print(FX[['stream', 'wake', 'cmd', 'wake_correct', 'wake_false', 'cmd_correct', 'false_cmds', 'duty_est']].round(3).to_string(index=False))
print(f'done ({time.time()-t0:.0f}s)')
