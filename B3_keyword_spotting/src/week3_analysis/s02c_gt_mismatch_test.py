# s02c - Do sww_long_test.json and long_wav.wav describe the same generator run?
# Facts from the official generator (benchmark/training/streaming_wakeword):
#   * build_long_wav_def.py: insertion times drawn with np.random.default_rng() (NO seed);
#     wake words only in the first 0.475*1200 = 570 s; background list starts at 100 s.
#   * build_long_wav.py: long_wav = zeros; backgrounds added in [t_start,t_stop];
#     wake word (test-split marvin, trimmed, RMS-normalised, ampl 0.5-0.75) added at insertion time;
#     detection_windows = (insertion_s, insertion_s + len(trimmed word)/16000)  == exact word extent.
# => In 0-100 s the ONLY non-zero audio is wake words. Every burst there is a wake word,
#    and every GT interval there must contain a burst. We test that, for both repo copies of the wav.
import os, subprocess, json, hashlib
import numpy as np, pandas as pd, soundfile as sf
import matplotlib.pyplot as plt

RES, PLT, CACHE = f'{PCF}/results', f'{PCF}/plots', f'{PCF}/results/cache'
REPO = '/content/mlperf_tiny'
subprocess.run(['git', '-C', REPO, 'sparse-checkout', 'add', 'benchmark/runner/sd_card'], capture_output=True, timeout=300)
print('sd_card files:', sorted(os.listdir(f'{REPO}/benchmark/runner/sd_card'))[:20])
gt = np.asarray(json.load(open(f'{REPO}/benchmark/runner/sww_data_dir/sww_long_test.json'))[0]['detection_windows'])


def bursts(x, t0=0.0, t1=100.0, thr=1e-3, merge_gap=0.15, min_len=0.05):
    a, b = int(t0 * 16000), int(t1 * 16000)
    env = np.abs(x[a:b]).reshape(-1, 160).max(1) > thr          # 10 ms frames
    out, cur, last = [], None, None
    for k, on in enumerate(env):
        t = t0 + k * 0.01
        if on:
            if cur is None: cur = t
            last = t + 0.01
        elif cur is not None and t - last > merge_gap:
            out.append((cur, last)); cur = None
    if cur is not None: out.append((cur, last))
    return [(s, e) for s, e in out if e - s >= min_len]


rows, wavs = [], {}
for tag, p in [('sww_data_dir', f'{REPO}/benchmark/runner/sww_data_dir/long_wav.wav'),
               ('sd_card', f'{REPO}/benchmark/runner/sd_card/long_wav.wav')]:
    if not os.path.exists(p):
        print('missing', p); continue
    x, sr = sf.read(p, dtype='float32')
    ch = 1 if x.ndim == 1 else x.shape[1]
    if x.ndim > 1: x = x[:, 0]
    wavs[tag] = x
    sha = hashlib.sha256(open(p, 'rb').read()).hexdigest()[:16]
    B = bursts(x)
    gt100 = gt[gt[:, 1] <= 100]
    hit = [any(s <= be and e >= bs for bs, be in B) for s, e in gt100]
    bur_hit = [any(s <= be and e >= bs for s, e in gt100) for bs, be in B]
    print(f'\n[{tag}] sr={sr} ch={ch} len={len(x)/sr:.1f}s sha={sha}')
    print(f'   bursts in 0-100 s (by design = wake words): {len(B)} ->', [(round(s, 2), round(e, 2)) for s, e in B])
    print(f'   GT intervals in 0-100 s: {len(gt100)} ->', [(round(s, 2), round(e, 2)) for s, e in gt100])
    print(f'   GT intervals containing a burst: {sum(hit)}/{len(gt100)} | bursts inside a GT interval: {sum(bur_hit)}/{len(B)}')
    rows.append(dict(file=tag, sha16=sha, channels=ch, bursts_0_100=len(B), gt_0_100=len(gt100),
                     gt_with_burst=int(sum(hit)), bursts_in_gt=int(sum(bur_hit)),
                     burst_durations=[round(e - s, 2) for s, e in B]))
    if tag == 'sww_data_dir':
        burst_list = B
if len(wavs) == 2:
    n = min(len(wavs['sww_data_dir']), len(wavs['sd_card']))
    same = np.array_equal(wavs['sww_data_dir'][:n], wavs['sd_card'][:n])
    print('\nsww_data_dir and sd_card audio identical:', same)

# GT word durations vs burst durations: trimmed Speech-Commands marvins are ~0.4-1.0 s
print('GT interval durations 0-100 s:', np.round(np.diff(gt[gt[:, 1] <= 100], axis=1).ravel(), 2))

# ---- what do the models say on the clean-region bursts? (independent of the JSON) ----------
z = np.load(f'{CACHE}/stream_cache.npz'); t_end = z['window_end_s']; Pw = z['wake_probs_reset'][:, 0]; Pm = z['cmd_probs'][:, 2]
br = []
for s, e in burst_list:
    ov = (t_end - 1.0 <= e) & (t_end >= s)
    br.append(dict(start=s, end=e, dur=e - s, p_wake_max=float(Pw[ov].max()), p_cmd_marvin_max=float(Pm[ov].max()),
                   cmd_argmax_at_best=int(z['cmd_probs'][ov][np.argmax(Pm[ov])].argmax())))
brd = pd.DataFrame(br); brd.to_csv(f'{RES}/A9_clean_region_bursts.csv', index=False)
print('\nClean region (0-100 s, no background by construction): model response on every burst')
print(brd.round(3).to_string(index=False))
print(f'bursts detected by wake model at thr .5: {(brd.p_wake_max >= .5).sum()}/{len(brd)};'
      f' by 11-class P(marvin)>=.5: {(brd.p_cmd_marvin_max >= .5).sum()}/{len(brd)}')
json.dump(dict(files=rows, n_bursts=len(brd), wake_hits=int((brd.p_wake_max >= .5).sum()),
               cmd_hits=int((brd.p_cmd_marvin_max >= .5).sum())), open(f'{RES}/A9_gt_mismatch_summary.json', 'w'), indent=2, default=str)

fig, ax = plt.subplots(figsize=(11, 3))
xs = stream_audio[:100 * 16000]
ax.plot(np.arange(len(xs))[::40] / 16000, xs[::40], lw=.4, color='k')
for s, e in gt[gt[:, 1] <= 100]: ax.axvspan(s, e, color='tab:red', alpha=.3)
for s, e in burst_list: ax.axvspan(s, e, ymin=0, ymax=.08, color='tab:blue')
ax.set_title('0-100 s (generator adds NO background here): red = JSON detection_windows, blue = actual audio bursts')
ax.set_xlabel('time (s)'); fig.tight_layout(); fig.savefig(f'{PLT}/A9_gt_vs_audio_first100s.png', dpi=160); plt.close(fig)
