# s03 - Re-evaluate on the MATCHED stream: benchmark/runner/sd_card/long_wav.wav (channel 0,
# exactly as MLPerf evaluate.py does), whose audio agrees with sww_long_test.json (s02c).
# Original runtime variables (stream_audio etc.) are NOT modified; new ones get suffix _m.
import os, json, time, hashlib
import numpy as np, pandas as pd, soundfile as sf
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.lite.experimental.microfrontend.python.ops import audio_microfrontend_op

ROOT = '/content/drive/MyDrive/AI624_TrackB_B3'
RES, PLT, CACHE = f'{PCF}/results', f'{PCF}/plots', f'{PCF}/results/cache'
P_SD = '/content/mlperf_tiny/benchmark/runner/sd_card/long_wav.wav'
SR, WIN, HOP = 16000, 16000, 4000
x2ch, sr = sf.read(P_SD, dtype='float32')
assert sr == SR and x2ch.shape[1] == 2
print('L == R channel:', bool(np.array_equal(x2ch[:, 0], x2ch[:, 1])))
stream_audio_m = np.ascontiguousarray(x2ch[:, 0]); del x2ch
iv_m = np.asarray(json.load(open('/content/mlperf_tiny/benchmark/runner/sww_data_dir/sww_long_test.json'))[0]['detection_windows'])
sha_sd = hashlib.sha256(open(P_SD, 'rb').read()).hexdigest()[:16]

# background condition per time (from build_long_wav_def.py bg_file_configs; fixed list, not random)
SEGMENTS = [(0, 100, 'none (words only)'), (100, 300, 'speech babble x8 @0.05'), (300, 450, 'classical music @0.5'),
            (450, 600, 'jamendo music @0.5'), (600, 750, 'speech @0.75'), (750, 900, 'speech @0.75 + music @0.5'),
            (900, 1200, 'speech babble x7 @0.2')]
def segment_of(t):
    for a, b, name in SEGMENTS:
        if a <= t < b: return name
    return SEGMENTS[-1][2]

# ---- features + predictions ---------------------------------------------------------------
starts = np.arange(0, len(stream_audio_m) - WIN + 1, HOP); t_end_m = (starts + WIN) / SR
t0 = time.time()
F_m = np.stack([extract_features(stream_audio_m[s:s + WIN])[..., 0] for s in starts]).astype(np.float32)
a16 = tf.cast(tf.clip_by_value(stream_audio_m, -1.0, 1.0) * 32767, tf.int16)
fr = np.clip(audio_microfrontend_op.audio_microfrontend(a16, sample_rate=16000, window_size=30, window_step=20,
             num_channels=40, out_scale=1, out_type=tf.float32).numpy() * (10.0 / 256.0), 0, 26).astype(np.float32)
Fc_m = np.stack([fr[j:j + 49] for j in np.floor(starts / 320.0 + 0.5).astype(int)])
WAKE_TFL = f'{ROOT}/deployment/week2_person_c/model_b3_wake.tflite'; CMD_TFL = f'{ROOT}/deployment/model_b3.tflite'
Pw_m = tflite_probs(WAKE_TFL, F_m); Pwc_m = tflite_probs(WAKE_TFL, Fc_m); Pc_m = tflite_probs(CMD_TFL, F_m)
cs = np.concatenate([[0.0], np.cumsum(stream_audio_m.astype(np.float64) ** 2)])
rms_win_m = np.sqrt((cs[starts + WIN] - cs[starts]) / WIN); rms_hop_m = np.sqrt((cs[starts + WIN] - cs[starts + WIN - HOP]) / HOP)
print(f'features + 3 model passes: {time.time()-t0:.1f}s')

def seg_pow(a, b):
    a, b = int(max(0, a * SR)), int(min(len(stream_audio_m), b * SR))
    return float(np.mean(stream_audio_m[a:b] ** 2)) if b > a else 0.0
silent_m = [j for j, (a, b) in enumerate(iv_m) if np.abs(stream_audio_m[int(a * SR):int(b * SR)]).max() < 1e-3]
AUD_m = [j for j in range(len(iv_m)) if j not in silent_m]
print(f'GT intervals with digital silence in the matched stream: {len(silent_m)} -> all {len(AUD_m)} events usable')
np.savez_compressed(f'{CACHE}/stream_cache_matched.npz', F_reset=F_m.astype(np.float16), F_cont=Fc_m.astype(np.float16),
                    wake_probs_reset=Pw_m, wake_probs_cont=Pwc_m, cmd_probs=Pc_m, window_end_s=t_end_m,
                    window_start_sample=starts, rms_win=rms_win_m, rms_hop=rms_hop_m, wake_intervals=iv_m,
                    audible_ids=np.array(AUD_m))
json.dump(dict(stream=P_SD, channel=0, sha256_16=sha_sd, segments=SEGMENTS, n_windows=len(starts)),
          open(f'{CACHE}/stream_cache_matched_meta.json', 'w'), indent=2)

# ---- B1: same curve as the old table, now on the matched stream ------------------------------
rows = []
for th in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
    m, *_ = score_s1(episodes_from_scores(t_end_m, Pw_m[:, 0], th), iv_m, AUD_m)
    rows.append(dict(threshold=th, **m))
curve_m = pd.DataFrame(rows); curve_m.to_csv(f'{RES}/A10_wake_curve_matched_S1.csv', index=False)
print('\nWake model (3-class), MATCHED stream, scoring S1, all 50 events:'); print(curve_m.round(3).to_string(index=False))

# ---- variants on the matched stream ----------------------------------------------------------
pm = Pc_m[:, 2]
variants = {
    'V0 wake model (reset frontend)': Pw_m[:, 0],
    'V1 wake model (continuous frontend)': Pwc_m[:, 0],
    'V2 11-class DS-CNN64 P(marvin)': pm,
    'V3 11-class P(marvin) & argmax==marvin': np.where(Pc_m.argmax(1) == 2, pm, 0.0),
    'V4 wake model, 3-window mean': smooth(Pw_m[:, 0], 3),
    'V5 11-class P(marvin), 2-window mean': smooth(pm, 2),
}
vr = []
for name, s in variants.items():
    for th in np.round(np.concatenate([np.arange(0.05, 0.951, 0.05), [0.97, 0.98, 0.99, 0.995]]), 3):
        m, *_ = score_s1(episodes_from_scores(t_end_m, s, th), iv_m, AUD_m)
        vr.append(dict(variant=name, threshold=th, **m))
vdf_m = pd.DataFrame(vr); vdf_m.to_csv(f'{RES}/A11_detector_variants_matched_S1.csv', index=False)
print('\nBest recall subject to FP/h cap (matched stream, S1):')
summ = []
for name in variants:
    d = vdf_m[vdf_m.variant == name]; line = {'variant': name}
    for cap in [1000, 300, 100, 30]:
        ok = d[d.FP_per_h <= cap]
        if ok.empty: line[f'<= {cap} FP/h'] = 'none'; continue
        r = ok.sort_values(['recall', 'FP_per_h'], ascending=[False, True]).iloc[0]
        line[f'<= {cap} FP/h'] = f"{r.recall*100:.0f}% @thr {r.threshold} ({r.FP_per_h:.0f}/h)"
    summ.append(line)
summ = pd.DataFrame(summ); print(summ.to_string(index=False)); summ.to_csv(f'{RES}/A11_best_points_matched.csv', index=False)

# ---- per-condition attribution (events + FPs) for the two main detectors at a fixed op point ----
def per_condition(score, thr, label):
    eps = episodes_from_scores(t_end_m, score, thr)
    m, lab, mo, matched = score_s1(eps, iv_m, AUD_m)
    out = []
    for a, b, name in SEGMENTS:
        ev = [j for j in AUD_m if a <= iv_m[j, 0] < b]
        fps = [t for t, l in zip(eps, lab) if l != 'tp' and a <= t - 0.5 < b]
        hrs = (b - a) / 3600
        out.append(dict(detector=label, thr=thr, segment=f'{a}-{b}s', background=name, events=len(ev),
                        TP=sum(j in matched for j in ev), FP=len(fps), FP_per_h_local=round(len(fps) / hrs, 1)))
    return pd.DataFrame(out), m
pc_wake, m_wake = per_condition(Pw_m[:, 0], 0.5, 'wake 3-class')
pc_cmd, m_cmd = per_condition(pm, 0.9, '11-class P(marvin)')
pcdf = pd.concat([pc_wake, pc_cmd]); pcdf.to_csv(f'{RES}/A12_per_condition_matched.csv', index=False)
print('\nPer background condition:'); print(pcdf.to_string(index=False))

# ---- per-event: SNR (local), best-offset oracle, detected? ------------------------------------
wake_itp = tf.lite.Interpreter(model_path=WAKE_TFL); wake_itp.allocate_tensors()
cmd_itp = tf.lite.Interpreter(model_path=CMD_TFL); cmd_itp.allocate_tensors()
def run_q(itp, feat):
    i, o = itp.get_input_details()[0], itp.get_output_details()[0]; si, zi = i['quantization']; so, zo = o['quantization']
    itp.set_tensor(i['index'], np.clip(np.round(feat[None, ..., None] / si + zi), -128, 127).astype(np.int8)); itp.invoke()
    return (itp.get_tensor(o['index'])[0].astype(np.float32) - zo) * so
_, _, _, matched_w = score_s1(episodes_from_scores(t_end_m, Pw_m[:, 0], 0.5), iv_m, AUD_m)
_, _, _, matched_c = score_s1(episodes_from_scores(t_end_m, pm, 0.9), iv_m, AUD_m)
er = []
for j, (a, b) in enumerate(iv_m):
    c = (a + b) / 2; pin = seg_pow(a, b)
    pbg = 0.5 * (seg_pow(a - 1.5, a - 0.25) + seg_pow(b + 0.25, b + 1.5))
    sw, sc = [], []
    for d in np.arange(-0.5, 0.501, 0.05):
        s0 = int(np.clip((c - 0.5 + d) * SR, 0, len(stream_audio_m) - SR))
        f = extract_features(stream_audio_m[s0:s0 + SR])[..., 0]
        sw.append(run_q(wake_itp, f)[0]); sc.append(run_q(cmd_itp, f)[2])
    er.append(dict(event=j + 1, start=a, end=b, background=segment_of(a),
                   snr_db=10 * np.log10(max(pin - pbg, 1e-12) / max(pbg, 1e-12)) if pbg > 1e-10 else np.inf,
                   p_wake_centre=sw[10], p_wake_best_offset=max(sw), p_cmd_marvin_centre=sc[10], p_cmd_marvin_best=max(sc),
                   detected_wake_thr05=j in matched_w, detected_cmd_thr09=j in matched_c))
evm = pd.DataFrame(er); evm.to_csv(f'{RES}/A13_event_table_matched.csv', index=False)
fin = evm[np.isfinite(evm.snr_db)]
print(f'\nEvent SNR (dB, events with background): median {fin.snr_db.median():.1f}, min {fin.snr_db.min():.1f}, max {fin.snr_db.max():.1f}')
for col in ['p_wake_centre', 'p_wake_best_offset', 'p_cmd_marvin_centre', 'p_cmd_marvin_best']:
    print(f'   {col:22s} >=0.5: {int((evm[col] >= .5).sum())}/50')
print('missed by 11-class @0.9 (event, background, snr):',
      evm[~evm.detected_cmd_thr09][['event', 'background', 'snr_db']].round(1).values.tolist())

# ---- plots -----------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.5, 4.8))
for name in variants:
    d = vdf_m[vdf_m.variant == name].sort_values('FP_per_h')
    ax.plot(d.FP_per_h, d.recall * 100, marker='o', ms=3, label=name)
old = pd.read_csv(f'{RES}/A1_wake_baseline_curve_S1.csv')
ax.plot(old.FP_per_h, old.recall * 100, 'k--', marker='x', label='OLD: wake model vs mismatched wav')
ax.set_xscale('symlog', linthresh=10); ax.set_xlabel('False positives per hour (S1)'); ax.set_ylabel('Recall, 50 events (%)')
ax.set_title('Wake detection on the MATCHED MLPerf stream (host, INT8)'); ax.grid(alpha=.3); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(f'{PLT}/A11_wake_curves_matched_vs_old.png', dpi=160); plt.close(fig)

json.dump(dict(stream_sha=sha_sd, silent_gt=len(silent_m), wake_thr05=m_wake, cmd_thr09=m_cmd,
               best_points=summ.to_dict('records')), open(f'{RES}/A_matched_summary.json', 'w'), indent=2, default=str)
print('saved A10-A13 + plot')
