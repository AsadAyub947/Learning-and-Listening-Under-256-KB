# i03 - A 1200 s VALIDATION stream for choosing operating points (the MLPerf test stream is only used to report).
# Built only from validation-split clips and validation noise banks (from i01). 60 x "Marvin + command" events,
# 80 distractor words, backgrounds rotating through quiet / babble / music / noise / babble+music every 150 s,
# word SNR 0-15 dB against the local background. Same GT format as PersonC_Final/results/B0_inserted_commands.csv.
import numpy as np, pandas as pd, soundfile as sf

SR, L = 16000, 1200 * 16000
rng = np.random.default_rng(2030)
VB = BANK['validation']; mv = MAN['validation']
SEGS = ['quiet', 'babble', 'music', 'bg', 'babble+music', 'music', 'babble', 'bg']


def tile_take(x, n):
    if len(x) <= n: x = np.tile(x, n // len(x) + 2)
    o = rng.integers(0, len(x) - n); return x[o:o + n].copy()


bgs = np.zeros(L, np.float32); seg_level = []
for i, kind in enumerate(SEGS):
    a, b = i * 150 * SR, (i + 1) * 150 * SR
    if kind == 'quiet':
        seg = 1e-3 * rng.standard_normal(b - a).astype(np.float32); lvl = 1e-3
    else:
        if kind == 'bg':
            seg = np.concatenate([tile_take(VB['bg'][rng.integers(0, len(VB['bg']))], 15 * SR) for _ in range(10)])
        elif kind == 'babble+music':
            seg = 0.7 * tile_take(VB['babble'][0], b - a) + 0.7 * tile_take(VB['music'][0], b - a)
        else:
            seg = tile_take(VB[kind][0], b - a)
        lvl = rng.uniform(0.02, 0.06); seg = seg / (np.sqrt((seg ** 2).mean()) + 1e-7) * lvl
    bgs[a:b] = seg[:b - a]; seg_level.append((kind, lvl))


def trim(x):
    f = x[:len(x) // 160 * 160].reshape(-1, 160); e = (f ** 2).sum(1); act = np.where(e > 0.1 * e.max())[0]
    s, t = max(0, act[0] * 160 - 800), min(len(x), (act[-1] + 1) * 160 + 800)
    return x[s:t]


def place(stream, w, t0, snr):
    seg = int(t0 * SR) // (150 * SR); lvl = seg_level[min(seg, 7)][1]
    w = w / (rms_active(w) + 1e-7) * lvl * 10 ** (snr / 20) if lvl > 1e-3 else w / (rms_active(w) + 1e-7) * rng.uniform(0.03, 0.1)
    a = int(t0 * SR); stream[a:a + len(w)] += w[:len(stream) - a]
    return len(w) / SR


stream = bgs.copy(); rows = []
MARV = mv[mv.label == 'marvin'].path.values; CMDS = mv[mv.label.isin(NAMES[3:])]
times = np.sort(rng.choice(np.arange(3, 1195, 19.5), 60, replace=False) + rng.uniform(0, 4, 60))
for j, t in enumerate(times):
    snr = rng.uniform(0, 15)
    wm = trim(load_clip(rng.choice(MARV))); dm = place(stream, wm, t, snr)
    gap = rng.uniform(0.2, 0.6); c = CMDS.iloc[rng.integers(0, len(CMDS))]
    wc = trim(load_clip(c.path)); tc = t + dm + gap; dc = place(stream, wc, tc, snr + rng.uniform(-3, 3))
    rows.append(dict(event=j, marvin_start=t, marvin_end=t + dm, cmd=c.label, label=int(c.label_id), clip=c.path,
                     gap_s=gap, cmd_start=tc, cmd_end=tc + dc, gain=float(snr), inserted=True, background=seg_level[int(t // 150)][0]))
UNK = mv[mv.label == 'unknown'].path.values; n_d = 0
while n_d < 80:
    t = rng.uniform(1, 1197)
    if np.min(np.abs(times - t)) < 4.0: continue
    place(stream, trim(load_clip(rng.choice(UNK))), t, rng.uniform(0, 15)); n_d += 1
stream = np.clip(stream, -1, 1)
sf.write(f'{UPD}/cache/I3_val_stream.wav', stream, SR, subtype='PCM_16')
V = pd.DataFrame(rows); V.to_csv(f'{UPD}/results/I3_val_stream_events.csv', index=False)
chk, sr = sf.read(f'{UPD}/cache/I3_val_stream.wav', dtype='int16'); assert sr == SR and len(chk) == L
print(f'validation stream: {L/SR:.0f} s, {len(V)} events, {n_d} distractor words; backgrounds {[k for k, _ in seg_level]}')
print(V.groupby('background').size().to_dict())
