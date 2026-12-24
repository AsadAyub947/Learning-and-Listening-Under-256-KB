# s07 - Objective B: host simulation of the cascade  Energy gate -> Wake (DS-CNN16) -> Command (DS-CNN64)
# on the MATCHED MLPerf stream (sd_card/long_wav.wav ch0 + sww_long_test.json), with one test-split
# command word inserted after each Marvin.
# Protocol is fixed BEFORE looking at results (see CONFIG); operating point chosen by a pre-declared rule.
import os, json, time
import numpy as np, pandas as pd, soundfile as sf
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

ROOT = '/content/drive/MyDrive/AI624_TrackB_B3'
RES, PLT, CACHE = f'{PCF}/results', f'{PCF}/plots', f'{PCF}/results/cache'
SC = '/content/speech_commands'
SR, WIN, HOP, HOP_S = 16000, 16000, 4000, 0.25
NAMES = ['silence', 'unknown', 'marvin', 'left', 'right', 'up', 'down', 'go', 'stop', 'on', 'off']
CMDS = list(range(3, 11))
assert os.path.exists(f'{SC}/.done'), 'speech_commands extraction not finished'
CONFIG = dict(seed=2026, gap_s=[0.2, 0.6], word_trim='10 ms frames, energy > 0.1*max, +50 ms pad',
              level='command RMS = Marvin RMS (background-power-subtracted, 1 s pre-roll estimate)',
              clips='test split only, 8 commands balanced, sampled without replacement',
              scoring='S1: window [t-1,t] overlaps GT interval; one TP per event; later hits = duplicates',
              op_rule='max end-to-end recall s.t. false commands <= 8 per 1200 s stream (24/h) and est. duty <= 100%; tie -> lower duty',
              t_feat_ms='28.9 (device-measured, user-reported)', t_cmd_ms='440 (device-measured, selected model)',
              t_wake_ms='29.8 ESTIMATE = 0.360 M MAC / 12.07 M MAC/s (rate implied by 5.313 M MAC in 440 ms)',
              t_gate_ms='0 (RMS of 4000 samples; not measured, assumed negligible)')
T_FEAT, T_CMD, MAC_RATE = 28.9, 440.0, 5.313e6 / 0.440
T_WAKE = 0.360e6 / MAC_RATE * 1000

# ---------------- 1. build the cascade stream -------------------------------------------------
rng = np.random.default_rng(CONFIG['seed'])
man = pd.read_csv(f'{ROOT}/dataset/test_manifest.csv')
if 'split' in man: man = man[man.split == 'test']
pool = man[man.label.isin(NAMES[3:])].reset_index(drop=True)
print('test-split command clips available:', pool.label.value_counts().to_dict())


def word_bounds(w, frame=160, rel=0.1):
    e = np.sqrt(np.mean(w[:len(w) // frame * frame].reshape(-1, frame) ** 2, axis=1))
    on = np.where(e > rel * e.max())[0]
    return (0, len(w)) if len(on) == 0 else (on[0] * frame, (on[-1] + 1) * frame)


labels = rng.permutation(np.resize(np.arange(3, 11), len(iv_m)))
used, ins_rows = set(), []
stream_c = stream_audio_m.astype(np.float32).copy()
P = lambda a, b: float(np.mean(stream_audio_m[max(0, int(a * SR)):int(b * SR)].astype(np.float64) ** 2))
for j, (a, b) in enumerate(iv_m):
    lab = int(labels[j]); cand = pool[(pool.label == NAMES[lab]) & ~pool.path.isin(used)]
    row = cand.iloc[int(rng.integers(len(cand)))]; used.add(row.path)
    w, sr = sf.read(os.path.join(SC, row.path), dtype='float32'); assert sr == SR
    w = w if w.ndim == 1 else w.mean(1)
    s0 = int(row.get('start_sample', 0)); w = w[s0:s0 + SR]
    lo, hi = word_bounds(w); lo, hi = max(0, lo - 800), min(len(w), hi + 800); w = w[lo:hi]
    gap = float(rng.uniform(*CONFIG['gap_s'])); ins = b + gap; L = len(w) / SR
    nxt = iv_m[j + 1, 0] if j + 1 < len(iv_m) else 1e9
    ok = ins + L + 0.5 < nxt
    tgt = np.sqrt(max(P(a, b) - P(a - 1.0, a - 0.05), 1e-10)); g = tgt / max(np.sqrt(np.mean(w.astype(np.float64) ** 2)), 1e-9)
    if ok:
        i0 = int(round(ins * SR)); stream_c[i0:i0 + len(w)] += g * w
    ins_rows.append(dict(event=j, marvin_start=a, marvin_end=b, cmd=NAMES[lab], label=lab, clip=row.path, gap_s=gap,
                         cmd_start=ins, cmd_end=ins + L, gain=g, inserted=ok))
ins_df = pd.DataFrame(ins_rows); ins_df.to_csv(f'{RES}/B0_inserted_commands.csv', index=False)
stream_c = np.clip(stream_c, -1, 1)
sf.write(f'{CACHE}/B_cascade_stream.wav', stream_c, SR, subtype='PCM_16')
EV = ins_df[ins_df.inserted].event.tolist()
cmd_iv = ins_df[['cmd_start', 'cmd_end']].to_numpy(); cmd_lab = ins_df.label.to_numpy()
print(f'inserted {len(EV)}/{len(iv_m)} commands (skipped when the next Marvin was too close)')

# ---------------- 2. features + model outputs ----------------------------------------------------
from tensorflow.lite.experimental.microfrontend.python.ops import audio_microfrontend_op
starts = np.arange(0, len(stream_c) - WIN + 1, HOP); t_end = (starts + WIN) / SR
t0 = time.time()
FEATS = {'reset': np.stack([extract_features(stream_c[s:s + WIN])[..., 0] for s in starts]).astype(np.float32)}
a16 = tf.cast(stream_c * 32767, tf.int16)
fr = np.clip(audio_microfrontend_op.audio_microfrontend(a16, sample_rate=16000, window_size=30, window_step=20,
             num_channels=40, out_scale=1, out_type=tf.float32).numpy() * (10.0 / 256.0), 0, 26).astype(np.float32)
FEATS['cont'] = np.stack([fr[j:j + 49] for j in np.floor(starts / 320.0 + 0.5).astype(int)])
WAKE_TFL = f'{ROOT}/deployment/week2_person_c/model_b3_wake.tflite'
CMD_CANDIDATES = globals().get('CMD_CANDIDATES', {'B3-3 selected DS-CNN64 PTQ': (f'{ROOT}/deployment/model_b3.tflite', 5.313e6)})
PW = {fe: tflite_probs(WAKE_TFL, F) for fe, F in FEATS.items()}
PC = {(c, fe): tflite_probs(p, F) for c, (p, _) in CMD_CANDIDATES.items() for fe, F in FEATS.items()}
cs = np.concatenate([[0.0], np.cumsum(stream_c.astype(np.float64) ** 2)])
hop_db = 10 * np.log10(np.maximum((cs[starts + WIN] - cs[starts + WIN - HOP]) / HOP, 1e-14))
print(f'features + model passes {time.time()-t0:.1f}s')
np.savez_compressed(f'{CACHE}/B_cascade_outputs.npz', t_end=t_end, hop_db=hop_db,
                    **{f'PW_{k}': v for k, v in PW.items()}, **{f'PC_{c}_{fe}'.replace(' ', '_'): v for (c, fe), v in PC.items()})


# ---------------- 3. cascade simulator ------------------------------------------------------------
def overlaps(t, iv):
    return (t - 1.0 <= iv[1]) and (t >= iv[0])   # identical to score_s1 (inclusive)


def simulate(pw, pc, gate_db, thr_w, refr, policy, thr_c, D=1.0, Wl=1.5, t_cmd=T_CMD, keep=False):
    n = len(pw); k = 0; nxt_wake_ok = 0.0; wake_runs = cmd_runs = 0; log = []
    nD, nW = int(round(D / HOP_S)), int(round(Wl / HOP_S))
    while k < n:
        if (gate_db is not None and hop_db[k] < gate_db) or t_end[k] < nxt_wake_ok:
            k += 1; continue
        wake_runs += 1
        if pw[k, 0] < thr_w:
            k += 1; continue
        kw = k; emit = None
        if policy == 'once':
            kc = min(kw + nD, n - 1); cmd_runs += 1
            p = pc[kc]; c = int(p.argmax())
            if c in CMDS and p[c] >= thr_c: emit = (kc, c, float(p[c]))
            k_next = kc + 1
        else:
            k_next = min(kw + nW, n - 1) + 1
            for kc in range(kw + 1, k_next):
                cmd_runs += 1; p = pc[kc]; c = int(p.argmax())
                if c in CMDS and p[c] >= thr_c: emit = (kc, c, float(p[c])); k_next = kc + 1; break
        log.append((kw, emit)); nxt_wake_ok = t_end[kw] + refr; k = k_next
    # ---- scoring
    w_match = {}; c_ok = set(); fw = dup = fc = wrong = nc = 0; fc_bg = 0; rows = []
    for kw, emit in log:
        tw = t_end[kw]; hit = [j for j in range(len(iv_m)) if overlaps(tw, iv_m[j])]
        new = [j for j in hit if j not in w_match]
        if new: j = new[0]; w_match[j] = kw; kind = 'wake_ok'
        elif hit: j = hit[0]; dup += 1; kind = 'wake_dup'
        else: j = None; fw += 1; kind = 'wake_false'
        if emit is not None:
            nc += 1; kc, c, conf = emit; tc = t_end[kc]
            good = (kind == 'wake_ok' and j in EV and c == cmd_lab[j] and overlaps(tc, cmd_iv[j]))
            if good: c_ok.add(j)
            else:
                fc += 1; wrong += int(kind == 'wake_ok'); fc_bg += int(tc > 575)
        if keep: rows.append(dict(t_wake=tw, kind=kind, event=j, cmd_t=None if emit is None else t_end[emit[0]],
                                  cmd=None if emit is None else NAMES[emit[1]], conf=None if emit is None else emit[2],
                                  true_cmd=None if j is None else NAMES[cmd_lab[j]], correct=bool(j in c_ok and emit is not None and kind == 'wake_ok')))
    H = 1200 / 3600
    duty = (n * T_FEAT + wake_runs * T_WAKE + cmd_runs * t_cmd) / (n * HOP_S * 1000)
    duty_inf = (wake_runs * T_WAKE + cmd_runs * t_cmd) / (n * HOP_S * 1000)
    m = dict(wake_runs=wake_runs, cmd_runs=cmd_runs, wakes=len(log), wake_correct=len(w_match), wake_false=fw, wake_dup=dup,
             wake_recall=len(w_match) / len(iv_m), cmds=nc, cmd_correct=len(c_ok), false_cmds=fc, wrong_label_after_true_wake=wrong,
             false_cmds_after_575s=fc_bg, missed=len(EV) - len(c_ok), e2e_recall=len(c_ok) / len(EV),
             e2e_precision=len(c_ok) / nc if nc else np.nan, false_cmd_per_h=fc / H, false_wake_per_h=(fw + dup) / H,
             gate_open_frac=float(np.mean(hop_db >= gate_db)) if gate_db is not None else 1.0,
             duty_est=duty, duty_inference_est=duty_inf)
    return (m, pd.DataFrame(rows)) if keep else m


SEL = list(CMD_CANDIDATES)[0]
grid = []
t0 = time.time()
for fe in ['reset', 'cont']:
    for gate in [None, -60, -50, -45, -40, -35]:
        for thr_w in [0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99]:
            for refr in [1.5, 2.5]:
                for pol, D in [('once', 0.75), ('once', 1.0), ('once', 1.25), ('repeated', None)]:
                    for thr_c in [0.0, 0.5, 0.7, 0.9]:
                        m = simulate(PW[fe], PC[(SEL, fe)], gate, thr_w, refr, pol, thr_c, D=D or 1.0)
                        grid.append(dict(frontend=fe, gate_db=gate, thr_wake=thr_w, refractory_s=refr, policy=pol,
                                         delay_s=D, thr_cmd=thr_c, **m))
G = pd.DataFrame(grid); G.to_csv(f'{RES}/B1_cascade_sweep.csv', index=False)
print(f'{len(G)} cascade configurations in {time.time()-t0:.0f}s')

# ---------------- 4. operating point (pre-declared rule) ------------------------------------------
feas = G[(G.false_cmds <= 8) & (G.duty_est <= 1.0)]
pick = feas.sort_values(['e2e_recall', 'duty_est', 'false_cmds'], ascending=[False, True, True]).iloc[0] if len(feas) else None
cols = ['frontend', 'gate_db', 'thr_wake', 'refractory_s', 'policy', 'delay_s', 'thr_cmd', 'wake_recall', 'e2e_recall',
        'e2e_precision', 'cmd_correct', 'false_cmds', 'false_cmd_per_h', 'wake_false', 'wake_dup', 'missed', 'cmd_runs', 'duty_est']
print('\nBest end-to-end recall per (frontend, policy) with <= 8 false commands and est. duty <= 100%:')
best = feas.sort_values('e2e_recall', ascending=False).groupby(['frontend', 'policy'], as_index=False).head(1)
print(best[cols].round(3).to_string(index=False))
print('\nUnconstrained best recall per frontend/policy (any FP):')
print(G.sort_values('e2e_recall', ascending=False).groupby(['frontend', 'policy'], as_index=False).head(1)[cols].round(3).to_string(index=False))
op = None
if pick is not None:
    op = {k: (None if (isinstance(v, float) and np.isnan(v)) else (v.item() if hasattr(v, 'item') else v)) for k, v in pick.items()}
    m, ev = simulate(PW[op['frontend']], PC[(SEL, op['frontend'])], op['gate_db'], op['thr_wake'], op['refractory_s'],
                     op['policy'], op['thr_cmd'], D=op['delay_s'] or 1.0, keep=True)
    ev.to_csv(f'{RES}/B2_operating_point_events.csv', index=False)
    json.dump(dict(rule=CONFIG['op_rule'], operating_point=op, config=CONFIG), open(f'{RES}/B2_operating_point.json', 'w'), indent=2, default=str)
    print('\nCHOSEN OPERATING POINT:', json.dumps({k: op[k] for k in cols}, default=str))

# ---------------- 5. plots ----------------------------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(13, 5))
for ax, fe in zip(axs, ['reset', 'cont']):
    for pol, mk in [('once', 'o'), ('repeated', '^')]:
        s = G[(G.frontend == fe) & (G.policy == pol)]
        sc = ax.scatter(s.false_cmd_per_h, s.e2e_recall * 100, c=np.minimum(s.duty_est * 100, 200), cmap='viridis', marker=mk, s=10, alpha=0.6, label=pol)
    ax.axvline(24, ls='--', c='r', lw=0.8); ax.set_xscale('symlog', linthresh=10)
    ax.set_xlabel('false commands per hour'); ax.set_ylabel('end-to-end recall (%)'); ax.set_title(f'cascade, {fe} frontend'); ax.legend()
fig.colorbar(sc, ax=axs, label='estimated duty (%) [capped at 200]')
plt.savefig(f'{PLT}/B1_cascade_operating_curve.png', dpi=130, bbox_inches='tight'); plt.close()
s = G[(G.policy == 'once') & (G.delay_s == 1.0) & (G.refractory_s == 1.5) & (G.thr_cmd == 0.5) & (G.thr_wake == 0.9)]
fig, ax = plt.subplots(figsize=(6.5, 4))
for fe in ['reset', 'cont']:
    q = s[s.frontend == fe].copy(); q['g'] = q.gate_db.fillna(-90)
    ax.plot(q.g, q.duty_est * 100, 'o-', label=f'duty ({fe})'); ax.plot(q.g, q.e2e_recall * 100, 's--', label=f'recall ({fe})')
ax.set_xlabel('energy gate threshold, dBFS (-90 = gate off)'); ax.set_ylabel('%'); ax.legend(); ax.set_title('Energy gate: duty vs recall (thr_wake 0.9, once, D=1 s)')
plt.savefig(f'{PLT}/B3_gate_duty_recall.png', dpi=130, bbox_inches='tight'); plt.close()
print('reopen check:', len(pd.read_csv(f'{RES}/B1_cascade_sweep.csv')), 'rows')
