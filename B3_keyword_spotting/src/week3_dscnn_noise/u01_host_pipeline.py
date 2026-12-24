# u01 - Host replay of the FULL B3 pipeline as the firmware would run it:
#   PDM int16 -> micro frontend (CONTINUOUS state, never reset) -> energy gate per 250 ms hop
#   -> wake DS-CNN16 (INT8 tflite) -> once per wake: command model (INT8 tflite) on the window ending D s later.
# Stream: PersonC_Final/results/cache/B_cascade_stream.wav (matched MLPerf stream + one test-split command
# inserted after each Marvin, built by s07). Scoring identical to s07 (S1 overlaps, inclusive).
# Reads PersonC_Final only; writes PersonC_Update only.
import os, json, time, inspect
import numpy as np, pandas as pd, soundfile as sf, tensorflow as tf
from tensorflow.lite.experimental.microfrontend.python.ops import audio_microfrontend_op as fe_op

SR, WIN, HOP = 16000, 16000, 4000
RES, DEP = f'{UPD}/results', f'{UPD}/deployment/b3_pipeline'
os.makedirs(DEP, exist_ok=True)
NAMES = ['silence', 'unknown', 'marvin', 'left', 'right', 'up', 'down', 'go', 'stop', 'on', 'off']
WAKE_TFL = f'{ROOT}/deployment/week2_person_c/model_b3_wake.tflite'
CMDS = {'model_b3 (deployed DS-CNN64 PTQ)': (f'{ROOT}/deployment/model_b3.tflite', 440.0, 'measured on device'),
        'candidate_b3_5 (DS-CNN64 QAT)': (f'{PCF}/deployment/candidate_b3_5/model_b3_candidate.tflite', 440.0, 'ESTIMATE: same graph and MACs'),
        'DS-CNN40 KD seed42': (f'{PCF}/models/ds40_s24_kd85_int8.tflite', 195.5, 'ESTIMATE: 2.36 M MAC / 12.07 M MAC/s')}
T_FEAT, T_WAKE = 28.9, 29.8   # ms; 28.9 device-measured (user-reported), 29.8 ESTIMATE

# ---------------- 0. frontend settings actually used in training -----------------------------------
sig = inspect.signature(fe_op.audio_microfrontend)
FE_DEFAULTS = {k: sig.parameters[k].default for k in ['upper_band_limit', 'lower_band_limit', 'smoothing_bits', 'even_smoothing',
               'odd_smoothing', 'min_signal_remaining', 'enable_pcan', 'pcan_strength', 'pcan_offset', 'gain_bits', 'enable_log', 'scale_shift']}
print('Training featurize() = audio_microfrontend(window 30 ms, step 20 ms, 40 ch, out_scale=1, float) with op defaults:')
print('  ', FE_DEFAULTS)

# ---------------- 1. stream, GT, frontend ------------------------------------------------------------
x16, sr = sf.read(f'{PCF}/results/cache/B_cascade_stream.wav', dtype='int16'); assert sr == SR
N = len(x16); starts = np.arange(0, N - WIN + 1, HOP); t_end = (starts + WIN) / SR; n = len(starts)
ins = pd.read_csv(f'{PCF}/results/B0_inserted_commands.csv').sort_values('event').reset_index(drop=True)
assert (ins.event.values == np.arange(len(ins))).all()
iv = ins[['marvin_start', 'marvin_end']].to_numpy(float); cmd_iv = ins[['cmd_start', 'cmd_end']].to_numpy(float)
cmd_lab = np.array([NAMES.index(v) if isinstance(v, str) else int(v) for v in ins.label])
EV = set(ins.event[ins.inserted.astype(bool)].tolist()); NE = len(iv)
print(f'stream {N/SR:.0f} s, {n} hops, {NE} Marvins, {len(EV)} with an inserted command')
xf = x16.astype(np.float64) / 32768.0
cs = np.concatenate([[0.0], np.cumsum(xf ** 2)])
hop_db = 10 * np.log10(np.maximum((cs[starts + WIN] - cs[starts + WIN - HOP]) / HOP, 1e-14))


def frontend_raw(x):   # exactly the training call: op defaults (enable_pcan=True), 30/20 ms, 40 ch
    return fe_op.audio_microfrontend(tf.constant(x), sample_rate=SR, window_size=30, window_step=20, num_channels=40,
                                     out_scale=1, out_type=tf.float32).numpy()


jj = np.floor(starts / 320.0 + 0.5).astype(int)
def windows(raw):
    F = np.clip(raw * (10.0 / 256.0), 0, 26).astype(np.float32)
    assert jj[-1] + 49 <= len(F)
    return np.stack([F[j:j + 49] for j in jj])


t0 = time.time()
RAW = {'cont': frontend_raw(x16)}
FEATS = {k: windows(v) for k, v in RAW.items()}
print(f'continuous frontend over the whole stream (training settings, PCAN on): {time.time()-t0:.1f}s')


class Runner:
    def __init__(s, path):
        s.itp = tf.lite.Interpreter(model_path=path, num_threads=1); s.itp.allocate_tensors()
        s.i, s.o = s.itp.get_input_details()[0], s.itp.get_output_details()[0]
        assert s.i['dtype'] == np.int8 and s.o['dtype'] == np.int8
        s.isc, s.izp = s.i['quantization']; s.osc, s.ozp = s.o['quantization']
    def q(s, F):
        return np.clip(np.round(F / s.isc) + s.izp, -128, 127).astype(np.int8)
    def run_q(s, Q):
        out = np.empty((len(Q), s.o['shape'][-1]), np.int8)
        for k in range(len(Q)):
            s.itp.set_tensor(s.i['index'], Q[k].reshape(s.i['shape'])); s.itp.invoke()
            out[k] = s.itp.get_tensor(s.o['index'])[0]
        return out
    def deq(s, o):
        return (o.astype(np.float32) - s.ozp) * s.osc
    def probs(s, F):
        return s.deq(s.run_q(s.q(F)))
    def host_ms(s, reps=300):
        x = np.zeros(s.i['shape'], np.int8); s.itp.set_tensor(s.i['index'], x)
        for _ in range(20): s.itp.invoke()
        ts = []
        for _ in range(reps):
            a = time.perf_counter(); s.itp.invoke(); ts.append((time.perf_counter() - a) * 1e3)
        return float(np.median(ts)), float(np.percentile(ts, 90))


wake = Runner(WAKE_TFL)
cmdr = {name: Runner(p) for name, (p, _, _) in CMDS.items()}
t0 = time.time()
PW = {fe: wake.probs(F) for fe, F in FEATS.items()}
PC = {(name, fe): r.probs(F) for name, r in cmdr.items() for fe, F in FEATS.items()}
print(f'INT8 tflite passes: {time.time()-t0:.1f}s')

# consistency with s07's cached outputs (same stream, same continuous frontend)
old = np.load(f'{PCF}/results/cache/B_cascade_outputs.npz')
d_w = float(np.abs(PW['cont'] - old['PW_cont']).max())
d_c = float(np.abs(PC[(list(CMDS)[0], 'cont')] - old['PC_B3-3_selected_DS-CNN64_PTQ_cont']).max())
print(f'consistency vs s07 cache (continuous): max|dP| wake {d_w:.4f}, model_b3 {d_c:.4f}')

# ---------------- 2. firmware-faithful simulator --------------------------------------------------------
OV = [[j for j in range(NE) if t - 1.0 <= iv[j, 1] and t >= iv[j, 0]] for t in t_end]


def simulate(pw, pc, gate, thr_w, refr, D, thr_c, t_cmd, keep=False):
    dk = int(round(D / 0.25)); k = 0; nxt = -1e9; wake_runs = cmd_runs = 0
    matched, rows = set(), []; correct = false = fw = dup = 0
    while k < n:
        t = t_end[k]
        if t < nxt or (gate is not None and hop_db[k] < gate):
            k += 1; continue
        wake_runs += 1
        if pw[k, 0] < thr_w:
            k += 1; continue
        nxt = t + refr
        new = [j for j in OV[k] if j not in matched]
        if new: j = new[0]; matched.add(j); kind = 'wake_ok'
        elif OV[k]: j = OV[k][0]; kind = 'wake_dup'; dup += 1
        else: j = None; kind = 'wake_false'; fw += 1
        kc = k + dk
        if kc >= n: break
        cmd_runs += 1
        c = int(np.argmax(pc[kc])); conf = float(pc[kc, c]); tc = t_end[kc]
        emit = c >= 3 and conf >= thr_c
        ok = bool(emit and kind == 'wake_ok' and j in EV and c == cmd_lab[j] and tc - 1.0 <= cmd_iv[j, 1] and tc >= cmd_iv[j, 0])
        correct += ok; false += int(emit and not ok)
        if keep:
            rows.append(dict(t_wake=t, p_wake=float(pw[k, 0]), kind=kind, event=j, t_cmd_window_end=tc, cmd=NAMES[c], conf=conf,
                             emitted=emit, true_cmd=None if j is None else NAMES[cmd_lab[j]], correct=ok))
        k = kc + 1                      # firmware is in WAIT_CMD until the command window; resumes after it
    duty = (n * T_FEAT + wake_runs * T_WAKE + cmd_runs * t_cmd) / (n * 250.0)
    m = dict(wake_runs=wake_runs, cmd_runs=cmd_runs, wake_correct=len(matched), wake_false=fw, wake_dup=dup,
             wake_recall=len(matched) / NE, cmd_correct=correct, false_cmds=false, e2e_recall=correct / NE,
             e2e_precision=correct / (correct + false) if correct + false else np.nan, false_cmd_per_h=false * 3.0,
             duty_est=duty, duty_inference_est=duty - T_FEAT / 250.0)
    return (m, pd.DataFrame(rows)) if keep else m


B2 = json.load(open(f'{PCF}/results/B2_operating_point.json'))['operating_point']
B2P = dict(gate=B2['gate_db'], thr_w=B2['thr_wake'], refr=B2['refractory_s'], D=B2['delay_s'], thr_c=B2['thr_cmd'])
# sanity: the chosen B2 point with the per-window-RESET frontend must reproduce s07 (11 correct / 7 false)
m_reset = simulate(old['PW_reset'], old['PC_B3-3_selected_DS-CNN64_PTQ_reset'], t_cmd=440.0, **B2P)
print('re-simulated B2 point on s07 reset-frontend outputs (expect 11 correct / 7 false):', m_reset['cmd_correct'], '/', m_reset['false_cmds'])

grid = []
for name, (p, t_cmd, src) in CMDS.items():
    pw, pc = PW['cont'], PC[(name, 'cont')]
    for gate in [None, -45.0, -40.0, -35.0, -30.0]:
        for thr_w in [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]:
            for refr in [1.5, 2.0, 2.5]:
                for D in [0.75, 1.0, 1.25, 1.5]:
                    for thr_c in [0.5, 0.7, 0.8, 0.9]:
                        m = simulate(pw, pc, gate, thr_w, refr, D, thr_c, t_cmd)
                        grid.append(dict(model=name, frontend='cont', gate_db=gate, thr_wake=thr_w, refractory_s=refr, delay_s=D, thr_cmd=thr_c, **m))
G = pd.DataFrame(grid); G.to_csv(f'{RES}/U1_pipeline_sweep_continuous.csv', index=False)
RULE = 'max correct commands s.t. false commands <= 8 per 1200 s and est. duty <= 100%; ties -> fewer false, lower duty'
best = {}
for name in CMDS:
    g = G[(G.model == name) & (G.false_cmds <= 8) & (G.duty_est <= 1.0)]
    best[name] = g.sort_values(['cmd_correct', 'false_cmds', 'duty_est'], ascending=[False, True, True]).iloc[0]
# one COMMON operating point for the firmware: the model_b3 optimum (so models are compared at identical settings)
OPK = ['gate_db', 'thr_wake', 'refractory_s', 'delay_s', 'thr_cmd']
OP = {k: (None if pd.isna(best[list(CMDS)[0]][k]) else float(best[list(CMDS)[0]][k])) for k in OPK}
OPS = dict(gate=OP['gate_db'], thr_w=OP['thr_wake'], refr=OP['refractory_s'], D=OP['delay_s'], thr_c=OP['thr_cmd'])

rows, events = [], {}
for name, (p, t_cmd, src) in CMDS.items():
    for label, fe, params in [('B2 point (tuned on RESET frontend)', 'cont', B2P), ('firmware point (tuned on CONTINUOUS, common)', 'cont', OPS),
                              ('own best on CONTINUOUS', 'cont', dict(gate=None if pd.isna(best[name].gate_db) else best[name].gate_db,
                               thr_w=best[name].thr_wake, refr=best[name].refractory_s, D=best[name].delay_s, thr_c=best[name].thr_cmd))]:
        m, ev = simulate(PW[fe], PC[(name, fe)], t_cmd=t_cmd, keep=True, **params)
        rows.append(dict(model=name, setting=label, frontend=fe, **{k: params[k] for k in params}, t_cmd_ms=t_cmd, t_cmd_source=src, **m))
        if label.startswith('firmware point (') :
            events[name] = ev
            ev.to_csv(f'{RES}/U1_events_{name.split(" ")[0]}.csv', index=False)
S = pd.DataFrame(rows); S.to_csv(f'{RES}/U1_pipeline_summary.csv', index=False)
show = ['model', 'setting', 'wake_correct', 'wake_false', 'cmd_correct', 'false_cmds', 'e2e_recall', 'e2e_precision', 'duty_est']
pd.set_option('display.width', 250)
print('\nFirmware operating point (continuous frontend, chosen on model_b3):', OP, '\nrule:', RULE)
print(S[show].round(3).to_string(index=False))

# ---------------- 3. feature quantisation: host mapping vs old micro_speech integer mapping ----------
raw_w = np.stack([RAW['cont'][j:j + 49] for j in jj[::4]])                    # every 4th window
q_host = wake.q(np.clip(raw_w * (10.0 / 256.0), 0, 26))
q_ms = np.clip(((raw_w.astype(np.int64) * 256) + 333) // 666 - 128, -128, 127).astype(np.int8)   # micro_speech feature_provider formula
diff = float(np.mean(q_host != q_ms))
pa = wake.deq(wake.run_q(q_host))[:, 0]; pb = wake.deq(wake.run_q(q_ms))[:, 0]
quant = dict(input_scale=float(wake.isc), input_zero_point=int(wake.izp), frac_int8_values_differing=diff,
             max_abs_wake_prob_diff=float(np.abs(pa - pb).max()), windows_compared=int(len(q_host)),
             wake_decisions_flipped_at_0p8=int(np.sum((pa >= 0.8) != (pb >= 0.8))))
print('\nint8 feature mapping: host (training) q = round(min(raw*10/256,26)/scale)+zp  vs  micro_speech ((raw*256+333)/666)-128:', quant)

# ---------------- 4. host latency (Colab CPU, 1 thread) - NOT device latency ------------------------
lat = [dict(model='wake DS-CNN16', path=WAKE_TFL, **dict(zip(['host_median_ms', 'host_p90_ms'], wake.host_ms())))]
for name, r in cmdr.items():
    lat.append(dict(model=name, path=CMDS[name][0], **dict(zip(['host_median_ms', 'host_p90_ms'], r.host_ms())),
                    device_ms=CMDS[name][1], device_source=CMDS[name][2]))
fe_t = []
for _ in range(5):
    a = time.perf_counter(); frontend_raw(x16[:SR * 10]); fe_t.append((time.perf_counter() - a) * 1e3 / 40)
lat.append(dict(model='micro frontend per 250 ms hop (TF op)', host_median_ms=float(np.median(fe_t)), device_ms=28.9, device_source='measured on device'))
L = pd.DataFrame(lat); L['note'] = 'host = Colab CPU, tflite Interpreter num_threads=1; NOT Arduino latency'
L.to_csv(f'{RES}/U1_host_latency.csv', index=False)
print('\n', L.drop(columns=['path']).round(3).to_string(index=False))

# ---------------- 5. golden vectors for an on-device frontend + model check ---------------------------
ev0 = events[list(CMDS)[0]]
ok = ev0[ev0.correct] if ev0.correct.any() else ev0[ev0.kind == 'wake_ok']
r0 = ok.iloc[0]
s_w = int(round(r0.t_wake * SR)) - WIN; s_c = int(round(r0.t_cmd_window_end * SR)) - WIN
gold = {}
for tag, s0, runner in [('wake', s_w, wake), ('cmd', s_c, cmdr[list(CMDS)[0]])]:
    a = x16[s0:s0 + WIN].copy()
    raw = frontend_raw(a).astype(np.uint16); assert raw.shape == (49, 40)
    qin = runner.q(np.clip(raw.astype(np.float32) * (10.0 / 256.0), 0, 26))
    out = runner.run_q(qin[None])[0]
    gold[tag] = dict(audio=a, raw=raw, qin=qin, out=out, prob=runner.deq(out))
np.savez_compressed(f'{DEP}/golden_vectors.npz', **{f'{t}_{k}': v for t, d in gold.items() for k, v in d.items()})


def carr(ctype, name, arr, per=16):
    v = np.asarray(arr).ravel(); s = [f'const {ctype} {name}[{len(v)}] = {{']
    for i in range(0, len(v), per):
        s.append('  ' + ', '.join(str(int(x)) for x in v[i:i + per]) + ',')
    return '\n'.join(s + ['};'])


with open(f'{DEP}/golden_vectors.h', 'w') as f:
    f.write('// Host reference vectors (generated by PersonC_Update/scripts/u01_host_pipeline.py).\n'
            '// Fresh frontend state (new FrontendState before the 16000 samples), training settings (PCAN on), 30/20 ms, 40 ch.\n'
            f'// wake window ends at t={r0.t_wake:.2f} s of B_cascade_stream.wav; command window ends at t={r0.t_cmd_window_end:.2f} s.\n'
            '// Device check: feed g_gold_*_audio through the frontend from a fresh state, compare raw frames\n'
            '// (expect exact or +-1), then int8 input and model output.\n#pragma once\n#include <stdint.h>\n')
    for t, d in gold.items():
        f.write(carr('int16_t', f'g_gold_{t}_audio', d['audio']) + '\n')
        f.write(carr('uint16_t', f'g_gold_{t}_frames', d['raw']) + '\n')
        f.write(carr('int8_t', f'g_gold_{t}_input', d['qin']) + '\n')
        f.write(carr('int8_t', f'g_gold_{t}_output', d['out']) + '\n')
print('\ngolden vectors: wake p(marvin)=%.3f, command %s p=%.3f (host, fresh frontend)' % (
    gold['wake']['prob'][0], NAMES[int(np.argmax(gold['cmd']['prob']))], float(gold['cmd']['prob'].max())))

json.dump(dict(frontend_defaults_used_in_training=FE_DEFAULTS, consistency_vs_s07=dict(max_dP_wake=d_w, max_dP_model_b3=d_c,
               b2_reset_reproduced=[m_reset['cmd_correct'], m_reset['false_cmds']]), firmware_operating_point=OP, rule=RULE,
               quantisation_check=quant, golden_event=r0.to_dict()),
          open(f'{RES}/U1_pipeline_config.json', 'w'), indent=2, default=str)
for f in ['U1_pipeline_summary.csv', 'U1_host_latency.csv', 'U1_pipeline_config.json', 'U1_pipeline_sweep_continuous.csv']:
    assert os.path.getsize(f'{RES}/{f}') > 0
print('saved + reopened OK:', sorted(os.listdir(RES)))
