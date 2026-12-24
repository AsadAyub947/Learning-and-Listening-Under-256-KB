# s02 - Objective A: streaming diagnosis (wake model, MLPerf Tiny 20-min stream).
# Uses cached features/predictions from s01 and scoring S1 from b3lib.
import json, time
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

CACHE = f'{PCF}/results/cache'
RES, PLT = f'{PCF}/results', f'{PCF}/plots'
ROOT = '/content/drive/MyDrive/AI624_TrackB_B3'
SR = 16000
z = np.load(f'{CACHE}/stream_cache.npz')
t_end = z['window_end_s']; starts = z['window_start_sample']
Pw, Pwc, Pc = z['wake_probs_reset'], z['wake_probs_cont'], z['cmd_probs']
rms_win, rms_hop = z['rms_win'], z['rms_hop']
iv = z['wake_intervals']; AUD = [int(i) for i in z['audible_ids']]
SIL_IDS = sorted(set(range(len(iv))) - set(AUD))
F = z['F_reset'].astype(np.float32)
dbfs = lambda r: 20 * np.log10(np.maximum(r, 1e-7))
summary = {}

# ---------------------------------------------------------------- A1 reproduce table
THR = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
rows = []
for th in THR:
    m, *_ = score_s1(episodes_from_scores(t_end, Pw[:, 0], th), iv, AUD)
    rows.append(dict(threshold=th, **m))
base_df = pd.DataFrame(rows)
expected_tp = [21, 20, 17, 16, 16, 17, 17, 16, 12]
expected_fph = [1269, 1149, 1071, 1017, 975, 876, 807, 729, 615]
repro = (base_df.TP.tolist() == expected_tp) and np.allclose(base_df.FP_per_h.round(0), expected_fph)
print('A1 baseline wake curve (S1, 43 audible):'); print(base_df.to_string(index=False))
print('A1 reproduces the previously reported table exactly:', repro)
summary['A1_reproduced_previous_table'] = bool(repro)
base_df.to_csv(f'{RES}/A1_wake_baseline_curve_S1.csv', index=False)

# ---------------------------------------------------------------- A2 digital silence structure
blk = 4000
peak_blk = np.abs(stream_audio[:len(stream_audio) // blk * blk].reshape(-1, blk)).max(1)
sil_blk = peak_blk < 1e-3
runs, cur = [], None
for k, s in enumerate(sil_blk):
    if s and cur is None: cur = k
    if not s and cur is not None: runs.append((cur, k)); cur = None
if cur is not None: runs.append((cur, len(sil_blk)))
long_runs = [(a * 0.25, b * 0.25) for a, b in runs if (b - a) * 0.25 >= 1.0]
exact_zero = float(np.mean(stream_audio == 0))
print(f'\nA2 silent 250ms blocks (peak<1e-3): {sil_blk.mean()*100:.1f}% | exact-zero samples: {exact_zero*100:.1f}%')
print(f'   silent runs >=1 s: {len(long_runs)}, total {sum(b-a for a,b in long_runs):.1f} s;'
      f' longest {max((b-a for a,b in long_runs), default=0):.1f} s')
first_half_active = 1 - sil_blk[:len(sil_blk)//2].mean(); second_half_active = 1 - sil_blk[len(sil_blk)//2:].mean()
print(f'   active fraction 0-600 s: {first_half_active*100:.1f}%, 600-1200 s: {second_half_active*100:.1f}%')
print('   GT intervals span', iv[:, 0].min().round(2), '-', iv[:, 1].max().round(2), 's (no wake words after that)')
summary['A2'] = dict(silent_block_pct=float(sil_blk.mean() * 100), exact_zero_pct=exact_zero * 100,
                     n_silent_runs_ge1s=len(long_runs), gt_last_end_s=float(iv[:, 1].max()))
pd.DataFrame(long_runs, columns=['start_s', 'end_s']).to_csv(f'{RES}/A2_silent_runs.csv', index=False)

# ---------------------------------------------------------------- A3 per-event table
wake_itp = tf.lite.Interpreter(model_path=f'{ROOT}/deployment/week2_person_c/model_b3_wake.tflite'); wake_itp.allocate_tensors()
cmd_itp = tf.lite.Interpreter(model_path=f'{ROOT}/deployment/model_b3.tflite'); cmd_itp.allocate_tensors()
def run_q(itp, feat):
    i, o = itp.get_input_details()[0], itp.get_output_details()[0]
    si, zi = i['quantization']; so, zo = o['quantization']
    itp.set_tensor(i['index'], np.clip(np.round(feat[None, ..., None] / si + zi), -128, 127).astype(np.int8)); itp.invoke()
    return (itp.get_tensor(o['index'])[0].astype(np.float32) - zo) * so
def feat_at(start_sample):
    s = int(max(0, min(len(stream_audio) - SR, start_sample)))
    return extract_features(stream_audio[s:s + SR])[..., 0]
def seg_rms(a, b):
    a, b = int(max(0, a * SR)), int(min(len(stream_audio), b * SR))
    return float(np.sqrt(np.mean(stream_audio[a:b] ** 2))) if b > a else 0.0

m05, lab05, match05, matched05 = score_s1(episodes_from_scores(t_end, Pw[:, 0], 0.5), iv, AUD)
m01, _, _, matched01 = score_s1(episodes_from_scores(t_end, Pw[:, 0], 0.1), iv, AUD)
offs = np.round(np.arange(-0.5, 0.5001, 0.05), 3)
ev_rows = []
for j, (a, b) in enumerate(iv):
    c = 0.5 * (a + b)
    p_in, p_bg = seg_rms(a, b) ** 2, (seg_rms(a - 1.5, a - 0.25) ** 2 + seg_rms(b + 0.25, b + 1.5) ** 2) / 2
    snr = 10 * np.log10(max(p_in - p_bg, 1e-12) / max(p_bg, 1e-12))
    ov = (t_end - 1.0 <= b) & (t_end >= a)
    sweep = [run_q(wake_itp, feat_at((c - 0.5 + d) * SR))[0] for d in offs]
    k = int(np.argmax(sweep))
    f_or = feat_at((c - 0.5) * SR)
    pc_or = run_q(cmd_itp, f_or)
    win = (t_end >= a - 0.5) & (t_end <= b + 2.0)
    t_pk = t_end[win][np.argmax(Pw[win, 0])] if win.any() else np.nan
    ev_rows.append(dict(event=j + 1, start=a, end=b, dur=b - a, audible=j in AUD,
                        rms_dbfs=dbfs(np.sqrt(p_in)), bg_dbfs=dbfs(np.sqrt(p_bg)), snr_db=snr,
                        p_wake_max_scored_windows=float(Pw[ov, 0].max()) if ov.any() else 0.0,
                        p_wake_oracle_centre=float(sweep[len(offs) // 2]),
                        p_wake_best_offset=float(sweep[k]), best_offset_s=float(offs[k]),
                        p_cmdmodel_marvin_oracle=float(pc_or[2]), cmdmodel_argmax_oracle=int(np.argmax(pc_or)),
                        peak_time_minus_end_s=float(t_pk - b), feat_mean_oracle=float(f_or.mean()),
                        detected_thr05=j in matched05, detected_thr01=j in matched01))
ev = pd.DataFrame(ev_rows)
ev.to_csv(f'{RES}/A3_event_table.csv', index=False)
A = ev[ev.audible]
print('\nA3 per-event (43 audible):')
print(f'   SNR dB median {A.snr_db.median():.1f} (IQR {A.snr_db.quantile(.25):.1f}..{A.snr_db.quantile(.75):.1f})')
for col in ['p_wake_max_scored_windows', 'p_wake_oracle_centre', 'p_wake_best_offset', 'p_cmdmodel_marvin_oracle']:
    print(f'   {col:28s}: >=0.5 for {int((A[col] >= 0.5).sum())}/43 | median {A[col].median():.3f}')
det, miss = A[A.detected_thr05], A[~A.detected_thr05]
print(f'   SNR detected(thr .5) median {det.snr_db.median():.1f} dB vs missed {miss.snr_db.median():.1f} dB')
print(f'   missed events whose BEST offset window still < 0.5: {int((miss.p_wake_best_offset < 0.5).sum())}/{len(miss)}')
print(f'   peak time - interval end (s): median {A.peak_time_minus_end_s.median():.2f}')
print('   silent events:', ev[~ev.audible][['event', 'start', 'end', 'rms_dbfs']].round(2).to_dict('records'))
summary['A3'] = dict(snr_median=float(A.snr_db.median()),
                     n_ge05={c: int((A[c] >= 0.5).sum()) for c in ['p_wake_max_scored_windows', 'p_wake_oracle_centre', 'p_wake_best_offset', 'p_cmdmodel_marvin_oracle']},
                     missed_thr05=int(len(miss)), missed_even_best_offset_lt05=int((miss.p_wake_best_offset < 0.5).sum()),
                     snr_detected=float(det.snr_db.median()), snr_missed=float(miss.snr_db.median()))

# ---------------------------------------------------------------- A4 annotation-shift test
shift_rows = []
for d in np.round(np.arange(-2.0, 2.001, 0.125), 3):
    for th in [0.1, 0.5]:
        m, *_ = score_s1(episodes_from_scores(t_end, Pw[:, 0], th), iv + d, AUD)
        shift_rows.append(dict(shift_s=d, threshold=th, TP=m['TP']))
shift_df = pd.DataFrame(shift_rows); shift_df.to_csv(f'{RES}/A4_annotation_shift.csv', index=False)
best = shift_df[shift_df.threshold == 0.5].sort_values('TP', ascending=False).iloc[0]
print(f"\nA4 annotation shift: TP@thr.5 at shift 0 = {int(shift_df[(shift_df.shift_s==0)&(shift_df.threshold==0.5)].TP.iloc[0])}, "
      f"best {int(best.TP)} at shift {best.shift_s:+.3f} s")
summary['A4'] = dict(tp_at_0=int(shift_df[(shift_df.shift_s == 0) & (shift_df.threshold == 0.5)].TP.iloc[0]),
                     best_tp=int(best.TP), best_shift=float(best.shift_s))

# ---------------------------------------------------------------- A5 domain shift (feature statistics)
active = dbfs(rms_win) > -60
fm_stream = F[active].mean(axis=(1, 2))
fm_test = X_test[..., 0].mean(axis=(1, 2))
groups = {'stream_active_windows': fm_stream, 'stream_event_oracle': A.feat_mean_oracle.values,
          'test_marvin': fm_test[y_test == 2], 'test_unknown': fm_test[y_test == 1],
          'test_commands': fm_test[y_test >= 3], 'test_silence': fm_test[y_test == 0]}
dom = pd.DataFrame([dict(group=k, n=len(v), mean=float(np.mean(v)), p10=float(np.percentile(v, 10)),
                         p50=float(np.median(v)), p90=float(np.percentile(v, 90))) for k, v in groups.items()])
print('\nA5 mean feature value per window (proxy for loudness/noise floor in frontend units):'); print(dom.round(2).to_string(index=False))
ch_stream = F[active].mean(axis=(0, 1)); ch_marvin = X_test[y_test == 2, ..., 0].mean(axis=(0, 1))
ch_unknown = X_test[y_test == 1, ..., 0].mean(axis=(0, 1))
dom.to_csv(f'{RES}/A5_feature_domain_stats.csv', index=False)
summary['A5'] = dom.set_index('group')['p50'].round(3).to_dict()

# ---------------------------------------------------------------- A6 false-positive anatomy (thr .5, S1)
eps05 = episodes_from_scores(t_end, Pw[:, 0], 0.5)
idx = np.searchsorted(t_end, eps05)
fp_rows = []
for t, k, lab, mo in zip(eps05, idx, lab05, match05):
    dist = float(np.min(np.minimum(np.abs(iv[:, 0] - t), np.abs(iv[:, 1] - (t - 1)))))
    fp_rows.append(dict(t_end=t, label=lab, dbfs=float(dbfs(rms_win[k])), p_wake=float(Pw[k, 0]),
                        cmd_argmax=int(Pc[k].argmax()), cmd_p_marvin=float(Pc[k, 2]),
                        dist_to_nearest_gt_s=dist, after_last_gt=bool(t > iv[:, 1].max() + 1)))
fpd = pd.DataFrame(fp_rows); fpd.to_csv(f'{RES}/A6_episodes_thr05.csv', index=False)
FPs = fpd[fpd.label != 'tp']
CLS = ['silence', 'unknown', 'marvin', 'left', 'right', 'up', 'down', 'go', 'stop', 'on', 'off']
print(f'\nA6 thr .5: {len(FPs)} FP episodes ({(FPs.label=="dup").sum()} duplicates on matched events)')
print(f'   FP after last GT event (>{iv[:,1].max():.0f} s, no wake words exist there): {int(FPs.after_last_gt.sum())}')
print(f'   FP within 2 s of a GT interval: {int((FPs.dist_to_nearest_gt_s < 2).sum())}')
print('   FP window loudness dBFS p10/p50/p90:', np.round(np.percentile(FPs.dbfs, [10, 50, 90]), 1))
print('   11-class model argmax on FP windows:', {CLS[k]: int(v) for k, v in FPs.cmd_argmax.value_counts().items()})
print(f'   FP windows where the 11-class model ALSO says marvin (argmax): {int((FPs.cmd_argmax == 2).sum())}')
summary['A6'] = dict(n_fp=int(len(FPs)), n_dup=int((FPs.label == 'dup').sum()), fp_after_last_gt=int(FPs.after_last_gt.sum()),
                     cmd_argmax={CLS[k]: int(v) for k, v in FPs.cmd_argmax.value_counts().items()})

# ---------------------------------------------------------------- A7 detector variants (same S1)
pc_m = Pc[:, 2]
variants = {
    'V0 wake (reset frontend) [baseline]': Pw[:, 0],
    'V1 wake (continuous frontend)': Pwc[:, 0],
    'V2 11-class DS-CNN64 P(marvin)': pc_m,
    'V3 11-class P(marvin), argmax==marvin': np.where(Pc.argmax(1) == 2, pc_m, 0.0),
    'V4 wake, 3-window moving average': smooth(Pw[:, 0], 3),
    'V5 wake x 11-class agreement (geo-mean)': np.sqrt(Pw[:, 0] * pc_m),
}
vrows = []
for name, s in variants.items():
    for th in np.round(np.arange(0.05, 0.951, 0.05), 2):
        m, *_ = score_s1(episodes_from_scores(t_end, s, th), iv, AUD)
        vrows.append(dict(variant=name, threshold=th, **m))
vdf = pd.DataFrame(vrows); vdf.to_csv(f'{RES}/A7_detector_variants_S1.csv', index=False)
print('\nA7 detector variants (S1). Best recall at FP/h <= 300 and <= 100:')
for name in variants:
    d = vdf[vdf.variant == name]
    out = []
    for cap in [300, 100]:
        ok = d[d.FP_per_h <= cap]
        out.append('none' if ok.empty else
                   f"R={ok.recall.max()*100:.1f}% (thr {ok.loc[ok.recall.idxmax(),'threshold']}, {ok.loc[ok.recall.idxmax(),'FP_per_h']:.0f} FP/h)")
    print(f'   {name:44s} | <=300 FP/h: {out[0]:34s} | <=100 FP/h: {out[1]}')
summary['A7'] = {name: dict(max_recall=float(vdf[vdf.variant == name].recall.max()),
                            min_fph=float(vdf[vdf.variant == name].FP_per_h.min())) for name in variants}

# ---------------------------------------------------------------- plots
fig, ax = plt.subplots(figsize=(7, 4.5))
for name in variants:
    d = vdf[vdf.variant == name].sort_values('FP_per_h')
    ax.plot(d.FP_per_h, d.recall * 100, marker='o', ms=3, label=name)
ax.set_xlabel('False positives per hour (S1 scoring)'); ax.set_ylabel('Recall on 43 audible events (%)')
ax.set_title('Wake detector operating curves - MLPerf Tiny 20-min stream (host)'); ax.grid(alpha=.3); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(f'{PLT}/A7_wake_variants_curve.png', dpi=160); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].scatter(A.snr_db, A.p_wake_best_offset, c=A.detected_thr05.map({True: 'tab:green', False: 'tab:red'}))
ax[0].axhline(0.5, ls='--', c='k', lw=.8); ax[0].set_xlabel('Event SNR (dB, local background)'); ax[0].set_ylabel('max P(marvin), best window offset')
ax[0].set_title('Per-event: green = detected at thr 0.5')
sd = shift_df[shift_df.threshold == 0.5]; ax[1].plot(sd.shift_s, sd.TP, marker='o')
ax[1].set_xlabel('Shift applied to GT intervals (s)'); ax[1].set_ylabel('TP @ thr 0.5'); ax[1].set_title('Annotation-shift test'); ax[1].grid(alpha=.3)
fig.tight_layout(); fig.savefig(f'{PLT}/A3_A4_event_snr_and_shift.png', dpi=160); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for k in ['stream_active_windows', 'test_marvin', 'test_unknown', 'test_silence']:
    ax[0].hist(groups[k], bins=60, density=True, histtype='step', label=k)
ax[0].set_xlabel('mean feature value per window'); ax[0].legend(fontsize=7); ax[0].set_title('Feature-level domain shift')
ax[1].plot(ch_stream, label='stream (active)'); ax[1].plot(ch_marvin, label='test marvin'); ax[1].plot(ch_unknown, label='test unknown')
ax[1].set_xlabel('mel channel'); ax[1].set_ylabel('mean value'); ax[1].legend(fontsize=7); ax[1].set_title('Per-channel mean')
fig.tight_layout(); fig.savefig(f'{PLT}/A5_feature_domain_shift.png', dpi=160); plt.close(fig)

fig, ax = plt.subplots(2, 1, figsize=(11, 5), sharex=True)
sel = (t_end >= 0) & (t_end <= 120)
ax[0].plot(t_end[sel], dbfs(rms_hop[sel]), lw=.8); ax[0].set_ylabel('dBFS (hop)')
ax[1].plot(t_end[sel], Pw[sel, 0], lw=.8, label='wake P(marvin)'); ax[1].plot(t_end[sel], pc_m[sel], lw=.8, alpha=.7, label='11-class P(marvin)')
for j, (a, b) in enumerate(iv):
    if b < 120:
        for x in ax: x.axvspan(a, b, color='green' if j in AUD else 'grey', alpha=.25)
for t in FPs.t_end[FPs.t_end < 120]: ax[1].axvline(t, color='red', lw=.6)
ax[1].axhline(0.5, ls='--', c='k', lw=.6); ax[1].legend(fontsize=7); ax[1].set_xlabel('window end time (s)')
ax[0].set_title('First 120 s: green = audible GT, grey = silent GT, red = FP episodes (thr .5)')
fig.tight_layout(); fig.savefig(f'{PLT}/A0_timeline_first120s.png', dpi=160); plt.close(fig)

json.dump(summary, open(f'{RES}/A_summary.json', 'w'), indent=2, default=str)
print('\nsaved:', [f for f in sorted(os.listdir(RES)) if f.startswith('A')], [f for f in sorted(os.listdir(PLT))])
