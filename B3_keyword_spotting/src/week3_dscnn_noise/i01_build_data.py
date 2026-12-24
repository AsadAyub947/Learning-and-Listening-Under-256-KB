# i01 - Leakage-free noisy training data for the B3 improvement round.
#   Noise banks are built PER SPLIT so train / validation / test never share noise audio:
#     * background-noise files (speech_commands/_background_noise_) cut by time: 70 % train, 15 % val, 15 % test
#     * speech babble made from 'unknown' words of the SAME split (3.5 words/s, random gains)
#     * synthetic music (chords + melody + bass + optional drums), different random seed per split
#   The MLPerf test-stream audio is NOT used anywhere in training or validation.
#   Each example: random time shift, noise mix at a random SNR, and a CONTINUOUS-frontend context
#   (the frontend runs over 0.6-1.6 s of the same background before the 1 s clip, as on the board).
#   Features are stored as uint8 q = round(f * 255/26)  (exactly the INT8 input grid of the models).
import os, time, glob
import numpy as np, pandas as pd, soundfile as sf, tensorflow as tf
from tensorflow.lite.experimental.microfrontend.python.ops import audio_microfrontend_op as fe_op

SC, SR = '/content/speech_commands', 16000
WORK = '/content/b3_improve'; os.makedirs(WORK, exist_ok=True)
NAMES = ['silence', 'unknown', 'marvin', 'left', 'right', 'up', 'down', 'go', 'stop', 'on', 'off']
t0 = time.time()
while not os.path.exists(f'{SC}/.done'):
    time.sleep(10)
    assert time.time() - t0 < 2400, 'dataset extraction did not finish'
print(f'dataset ready (waited {time.time()-t0:.0f}s)')
MAN = {s: pd.read_csv(f'{ROOT}/dataset/{s}_manifest.csv') for s in ['train', 'validation', 'test']}
SPLIT_FRAC = {'train': (0.0, 0.7), 'validation': (0.7, 0.85), 'test': (0.85, 1.0)}


def read_full(p):
    x, sr = sf.read(p, dtype='float32'); assert sr == SR, (p, sr)
    return x[:, 0] if x.ndim > 1 else x


def load_clip(path, start=0):
    x = read_full(f'{SC}/{path}')[int(start):int(start) + SR]
    return np.pad(x, (0, SR - len(x))) if len(x) < SR else x


def rms_active(x):
    f = x[:len(x) // 320 * 320].reshape(-1, 320); e = (f ** 2).mean(1)
    act = f[e > 0.05 * e.max()] if e.max() > 0 else f
    return float(np.sqrt((act ** 2).mean()) + 1e-7)


def synth_music(seconds, rng):
    L = int(seconds * SR); out = np.zeros(L + 4 * SR, np.float32); t = 0
    while t < L:
        seg = int(rng.uniform(6, 16) * SR); bpm = rng.uniform(60, 150); beat = int(60 / bpm * SR)
        root = rng.uniform(43, 55); minor = rng.random() < 0.5; nh = rng.integers(3, 10); hp = rng.uniform(0.8, 2.0)
        decay = rng.uniform(0.15, 1.2); drums = rng.random() < 0.5
        scale = np.array([0, 2, 3, 5, 7, 8, 10] if minor else [0, 2, 4, 5, 7, 9, 11])
        prog = rng.choice(7, 4)
        for b in range(0, seg, beat):
            deg = prog[(b // beat // 4) % 4]
            chord = [scale[(deg + k) % 7] + 12 * ((deg + k) // 7) for k in (0, 2, 4)]
            notes = [root + 12 + c for c in chord] + [root + chord[0]]
            if rng.random() < 0.6: notes.append(root + 24 + scale[rng.integers(0, 7)])
            n = int(beat * rng.uniform(1.0, 2.5)); tt = np.arange(n) / SR
            env = np.minimum(1, tt / 0.01) * np.exp(-tt / decay)
            seg_sig = np.zeros(n, np.float32)
            for m in notes:
                f = 440 * 2 ** ((m - 69) / 12)
                for k in range(1, nh + 1):
                    if k * f < 7000: seg_sig += (k ** -hp) * np.sin(2 * np.pi * k * f * tt + rng.uniform(0, 6.28))
            seg_sig *= env * rng.uniform(0.5, 1.0)
            if drums and (b // beat) % 2 == 0:
                kn = min(n, 2400); kt = np.arange(kn) / SR
                seg_sig[:kn] += 2.0 * np.sin(2 * np.pi * (60 + 80 * np.exp(-kt * 30)) * kt) * np.exp(-kt * 20)
            if drums:
                hn = min(n, 800); seg_sig[:hn] += 0.3 * rng.standard_normal(hn) * np.exp(-np.arange(hn) / 150)
            s = t + b
            if s >= L: break
            e = min(len(out), s + n); out[s:e] += seg_sig[:e - s]
        t += seg
    out = out[:L]
    return (out / (np.sqrt((out ** 2).mean()) + 1e-7) * 0.1).astype(np.float32)


def babble(split, seconds, rng):
    pool = MAN[split][MAN[split].label == 'unknown'].path.values
    L = int(seconds * SR); out = np.zeros(L + SR, np.float32)
    for _ in range(int(seconds * 3.5)):
        w = load_clip(rng.choice(pool)); w = w / rms_active(w) * 0.05 * 10 ** (rng.uniform(-6, 6) / 20)
        o = rng.integers(0, L); out[o:o + SR] += w
    out = out[:L]
    return (out / (np.sqrt((out ** 2).mean()) + 1e-7) * 0.1).astype(np.float32)


BG_FILES = sorted(glob.glob(f'{SC}/_background_noise_/*.wav'))
BANK = {}
for i, s in enumerate(['train', 'validation', 'test']):
    rng = np.random.default_rng(100 + i)
    bg = []
    for p in BG_FILES:
        x = read_full(p); a, b = SPLIT_FRAC[s]; seg = x[int(a * len(x)):int(b * len(x))]
        bg.append((seg / (np.sqrt((seg ** 2).mean()) + 1e-7) * 0.1).astype(np.float32))
    secs = 600 if s == 'train' else 150
    BANK[s] = dict(bg=bg, babble=[babble(s, secs, rng)], music=[synth_music(secs, rng)])
    print(f'noise bank {s}: bg {[round(len(b)/SR) for b in bg]} s, babble {secs} s, music {secs} s  ({time.time()-t0:.0f}s)')
    for k in ['babble', 'music']:
        sf.write(f'{WORK}/bank_{s}_{k}.wav', BANK[s][k][0], SR, subtype='PCM_16')


def take(src_list, n, rng):
    x = src_list[rng.integers(0, len(src_list))]
    if len(x) <= n: x = np.tile(x, n // len(x) + 2)
    o = rng.integers(0, len(x) - n); return x[o:o + n]


def noise(split, kind, n, rng):
    if kind == 'babble+music':
        return 0.7 * take(BANK[split]['babble'], n, rng) + 0.7 * take(BANK[split]['music'], n, rng)
    return take(BANK[split][kind], n, rng)


def frontend_window(full, P):
    raw = fe_op.audio_microfrontend(tf.constant((np.clip(full, -1, 1) * 32767).astype(np.int16)), sample_rate=SR,
                                    window_size=30, window_step=20, num_channels=40, out_scale=1, out_type=tf.float32).numpy()
    k0 = P // 320
    f = np.clip(raw[k0:k0 + 49] * (10.0 / 256.0), 0, 26)
    assert f.shape == (49, 40), f.shape
    return np.clip(np.round(f * 255.0 / 26.0), 0, 255).astype(np.uint8)


KINDS, KIND_P = ['bg', 'babble', 'music', 'babble+music'], [0.3, 0.3, 0.25, 0.15]


def make_example(x, lab, split, rng, p_noise, snr_lo, snr_hi, shift_ms, speech=True):
    if shift_ms and speech:
        s = int(rng.uniform(-shift_ms, shift_ms) * 16)
        x = np.roll(x, s)
        if s > 0: x[:s] = 0
        elif s < 0: x[s:] = 0
    P = 320 * int(rng.choice([0, 32, 48, 64, 80], p=[0.15, 0.25, 0.2, 0.2, 0.2]))
    if rng.random() < p_noise:
        n = noise(split, KINDS[rng.choice(4, p=KIND_P)], P + SR, rng)
        if speech:
            n = n * (rms_active(x) / (np.sqrt((n ** 2).mean()) + 1e-7)) / 10 ** (rng.uniform(snr_lo, snr_hi) / 20)
        else:
            n = n * 10 ** (rng.uniform(-30, 0) / 20)
    else:
        n = (1e-4 * rng.standard_normal(P + SR)).astype(np.float32)
    full = np.concatenate([n[:P], x + n[P:]]) * 10 ** (rng.uniform(-10, 6) / 20)
    return frontend_window(full, P)


def build(split, p_noise, snr, shift_ms, extras, seed):
    rng = np.random.default_rng(seed); m = MAN[split]
    X, Y, T = [], [], []
    for r in m.itertuples():
        x = load_clip(r.path, r.start_sample)
        X.append(make_example(x, r.label_id, split, rng, p_noise, *snr, shift_ms, speech=r.label != 'silence'))
        Y.append(r.label_id); T.append('orig')
    if extras:
        mv = m[m.label == 'marvin']
        for _ in range(2):
            for r in mv.itertuples():
                X.append(make_example(load_clip(r.path), 2, split, rng, 0.9, *snr, 200)); Y.append(2); T.append('marvin_extra')
        for i in range(3000):                       # music / noise only -> silence ; babble only -> unknown
            kind = KINDS[rng.choice(4, p=KIND_P)]; P = 320 * int(rng.choice([32, 48, 64, 80]))
            full = noise(split, kind, P + SR, rng) * 10 ** (rng.uniform(-35, 0) / 20)
            X.append(frontend_window(full, P)); lab = 1 if 'babble' in kind else 0; Y.append(lab); T.append('bg_' + kind)
        kw = m[m.label.isin(NAMES[2:])]
        for i in rng.choice(len(kw), 2000, replace=False):    # partial keywords -> unknown
            r = kw.iloc[i]; x = load_clip(r.path); k = int(rng.uniform(0.2, 0.5) * SR)
            x = np.concatenate([x[:k], np.zeros(SR - k, np.float32)]) if rng.random() < 0.5 else np.concatenate([np.zeros(SR - k, np.float32), x[-k:]])
            X.append(make_example(x, 1, split, rng, 0.8, *snr, 0)); Y.append(1); T.append('partial')
    X, Y, T = np.stack(X), np.array(Y, np.int8), np.array(T)
    print(f'{split}: {X.shape}, labels {np.bincount(Y, minlength=11).tolist()}  ({time.time()-t0:.0f}s)')
    return X, Y, T


DATA = {}
DATA['train'] = build('train', 0.8, (-3, 20), 250, True, 2027)
DATA['val_noisy'] = build('validation', 1.0, (0, 15), 200, False, 2028)
DATA['test_noisy'] = build('test', 1.0, (0, 15), 200, False, 2029)
for k, (X, Y, T) in DATA.items():
    np.savez(f'{WORK}/feat_{k}.npz', X=X, Y=Y, T=T)
    np.savez_compressed(f'{UPD}/cache/improve_feat_{k}.npz', X=X, Y=Y, T=T)
    chk = np.load(f'{UPD}/cache/improve_feat_{k}.npz'); assert chk['X'].shape == X.shape
print('saved to /content/b3_improve and PersonC_Update/cache (reopened OK)', f'({time.time()-t0:.0f}s)')
