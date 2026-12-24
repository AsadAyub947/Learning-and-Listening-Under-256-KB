# s02b - Is the MLPerf ground truth aligned with THIS long_wav.wav?
# Hypothesis test: GT intervals are related to the audio by an unknown affine map t' = a*t + b.
# Two independent detectors (3-class wake model and 11-class DS-CNN64) are scored for every (a, b);
# a genuine misalignment shows up as the SAME sharp optimum for both models.
import os, subprocess, hashlib, json, glob
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import soundfile as sf

CACHE = f'{PCF}/results/cache'; RES = f'{PCF}/results'; PLT = f'{PCF}/plots'
z = np.load(f'{CACHE}/stream_cache.npz')
t_end = z['window_end_s']; Pw = z['wake_probs_reset'][:, 0]; Pm = z['cmd_probs'][:, 2]
iv = z['wake_intervals']; rms_hop = z['rms_hop']
out = {}

# ---- 1. which files / what does the official generator say? -----------------
REPO = '/content/mlperf_tiny'
for p in [f'{REPO}/benchmark/runner/sww_data_dir/long_wav.wav', f'{REPO}/benchmark/runner/sd_card/long_wav.wav']:
    if os.path.exists(p):
        info = sf.info(p)
        h = hashlib.sha256(open(p, 'rb').read()).hexdigest()[:16]
        print(f'{p.split("runner/")[1]:30s} sr={info.samplerate} ch={info.channels} dur={info.duration:.2f}s sha={h}')
        out[p.split('runner/')[1]] = dict(sr=info.samplerate, ch=info.channels, dur=info.duration, sha16=h)
try:
    subprocess.run(['git', '-C', REPO, 'sparse-checkout', 'add', 'benchmark/training/streaming_wakeword'],
                   check=True, capture_output=True, timeout=180)
    hits = subprocess.run(['grep', '-rn', '--include=*.py', '-E', 'detection_windows|long_wav|sww_long',
                           f'{REPO}/benchmark/training/streaming_wakeword'], capture_output=True, text=True).stdout
    print('\nOfficial training/streaming_wakeword code mentioning the GT (first 40 lines):')
    print('\n'.join(hits.splitlines()[:40]))
    open(f'{RES}/A8_mlperf_code_grep.txt', 'w').write(hits)
except Exception as e:
    print('could not fetch MLPerf generator code:', repr(e))

# ---- 2. silent-gap structure vs GT --------------------------------------------
sil = pd.read_csv(f'{RES}/A2_silent_runs.csv')
print('\nsilent runs >=1 s (start-end s):', [(round(a, 1), round(b, 1)) for a, b in sil.values][:30])


# ---- 3. affine grid search -------------------------------------------------------
def hits_matrix(score, a, bs, thr=0.5):
    """#events whose transformed interval [a*s+b, a*e+b] is overlapped by a window with score>=thr."""
    res = np.zeros(len(bs), int)
    fire = t_end[score >= thr]
    for j, (s, e) in enumerate(iv):
        lo = a * s + bs; hi = a * e + bs                     # (nb,)
        # window [t-1, t] overlaps [lo, hi] <=> lo <= t <= hi + 1
        i0 = np.searchsorted(fire, lo, 'left'); i1 = np.searchsorted(fire, hi + 1.0, 'right')
        res += (i1 > i0)
    return res


A_GRID = np.round(np.arange(0.50, 2.2001, 0.005), 4)
B_GRID = np.round(np.arange(-60, 60.001, 0.25), 3)
best = []
for name, sc in [('wake', Pw), ('cmd11_marvin', Pm)]:
    M = np.stack([hits_matrix(sc, a, B_GRID) for a in A_GRID])        # (na, nb)
    k = np.unravel_index(np.argmax(M), M.shape)
    best.append(dict(model=name, a=float(A_GRID[k[0]]), b=float(B_GRID[k[1]]), hits=int(M[k]),
                     hits_identity=int(hits_matrix(sc, 1.0, np.array([0.0]))[0])))
    # null distribution: how many hits does a RANDOM transform give?
    out[f'{name}_hits_null_p50_p99'] = [float(np.percentile(M, 50)), float(np.percentile(M, 99))]
    np.save(f'{CACHE}/affine_hits_{name}.npy', M)
    fig, ax = plt.subplots(figsize=(7, 4))
    im = ax.imshow(M, aspect='auto', origin='lower', extent=[B_GRID[0], B_GRID[-1], A_GRID[0], A_GRID[-1]], cmap='viridis')
    ax.set_xlabel('offset b (s)'); ax.set_ylabel('scale a'); ax.set_title(f'{name}: #GT events hit (thr .5) under t\'=a*t+b')
    plt.colorbar(im); fig.tight_layout(); fig.savefig(f'{PLT}/A8_affine_search_{name}.png', dpi=150); plt.close(fig)
bdf = pd.DataFrame(best); print('\nAffine search (50 events, thr .5):'); print(bdf.to_string(index=False))
print('null (all transforms) hits p50/p99:', {k: v for k, v in out.items() if 'null' in k})
bdf.to_csv(f'{RES}/A8_affine_search_best.csv', index=False)

# ---- 4. fine search around wake optimum + agreement check ---------------------
a0, b0 = best[0]['a'], best[0]['b']
fa = np.round(np.arange(a0 - 0.01, a0 + 0.01001, 0.0005), 5); fb = np.round(np.arange(b0 - 2, b0 + 2.001, 0.05), 3)
Mf = np.stack([hits_matrix(Pw, a, fb) for a in fa]); kf = np.unravel_index(np.argmax(Mf), Mf.shape)
af, bf = float(fa[kf[0]]), float(fb[kf[1]])
cmd_at_wake_opt = int(hits_matrix(Pm, af, np.array([bf]))[0])
print(f'\nfine wake optimum a={af} b={bf} hits={int(Mf[kf])}; 11-class hits at the SAME transform: {cmd_at_wake_opt}')

# energy check under the transform: are transformed intervals louder than their surroundings?
x = stream_audio
def pw(a, b):
    a, b = int(max(0, a * 16000)), int(min(len(x), b * 16000))
    return float(np.mean(x[a:b] ** 2)) if b > a else 0.0
def snr_list(A_, B_):
    r = []
    for s, e in iv:
        s2, e2 = A_ * s + B_, A_ * e + B_
        pin, pbg = pw(s2, e2), 0.5 * (pw(s2 - 1.5, s2 - 0.25) + pw(e2 + 0.25, e2 + 1.5))
        r.append(10 * np.log10(max(pin, 1e-12) / max(pbg, 1e-12)))
    return np.array(r)
snr_id, snr_opt = snr_list(1.0, 0.0), snr_list(af, bf)
silent_id = int(np.sum([pw(s, e) < 1e-7 for s, e in iv]))
silent_opt = int(np.sum([pw(af * s + bf, af * e + bf) < 1e-7 for s, e in iv]))
print(f'interval-vs-neighbourhood power ratio (dB) median: identity {np.median(snr_id):.1f} | transform {np.median(snr_opt):.1f}')
print(f'digitally silent GT intervals: identity {silent_id}/50 | transform {silent_opt}/50')
print(f'last GT end mapped to: {af*iv[:,1].max()+bf:.1f} s (stream length 1200 s)')
out.update(dict(fine_a=af, fine_b=bf, fine_hits_wake=int(Mf[kf]), hits_cmd_same_transform=cmd_at_wake_opt,
                power_ratio_db_identity=float(np.median(snr_id)), power_ratio_db_transform=float(np.median(snr_opt)),
                silent_identity=silent_id, silent_transform=silent_opt))
json.dump(out, open(f'{RES}/A8_alignment_summary.json', 'w'), indent=2)
