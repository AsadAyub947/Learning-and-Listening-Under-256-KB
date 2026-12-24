# Names: 'cmd v2' / cmd_v2 = DS-CNN64-noise, 'wake v2' / wake_v2 = wake DS-CNN16-noise (the Week 2 models retrained with noise).
# leak_check - is any clip or feature map shared between the noisy training set and the val/test sets? Also accuracy per noise-free nearest-duplicate-removed test.
import os, sys, json, hashlib, glob; sys.path.insert(0, '/content/drive/MyDrive/AI624_TrackB_B3/PersonC_TNN/scripts')
from tnn_lib import *
import pandas as pd
ROOT = '/content/drive/MyDrive/AI624_TrackB_B3'; UPD, OUT = f'{ROOT}/PersonC_Update', f'{ROOT}/PersonC_TNN/noise'
h = lambda X: np.array([hashlib.md5(x.tobytes()).hexdigest() for x in X])
F = {k: np.load(f'{UPD}/cache/improve_feat_{k}.npz') for k in ['train', 'val_noisy', 'test_noisy']}
q = lambda n: np.clip(np.round(np.load(f'{ROOT}/features/X_{n}.npy')[..., 0] * 255 / 26), 0, 255).astype('uint8')
C = {'train': q('train_augmented'), 'validation': q('validation'), 'test': q('test')}
tr = set(h(F['train']['X'])) | set(h(C['train'])); y = np.load(f'{ROOT}/features/y_test.npy')
nz = F['test_noisy']['Y'] != 0
for n, X, Y in [('val clean', C['validation'], F['val_noisy']['Y']), ('test clean', C['test'], F['test_noisy']['Y']), ('val noisy', F['val_noisy']['X'], F['val_noisy']['Y']), ('test noisy', F['test_noisy']['X'], F['test_noisy']['Y'])]:
    d = np.isin(h(X), list(tr)); print(f'{n}: {d.sum()} exact feature maps also in training, of which non-silence {int((d & (Y != 0)).sum())}')
for f in sorted(glob.glob(f'{ROOT}/**/*manifest*.csv', recursive=True))[:12]:
    try:
        m = pd.read_csv(f, nrows=200000); print(os.path.relpath(f, ROOT), len(m), list(m.columns)[:9])
        if {'path', 'split'} <= set(m.columns):
            m = m[~m.label.astype(str).eq('silence')] if 'label' in m else m; b = m.path.map(lambda p: '/'.join(str(p).split('/')[-2:])); g = {s: set(b[m.split == s]) for s in m.split.unique()}
            sp = {s: {x.split('/')[-1].split('_nohash')[0] for x in v} for s, v in g.items()}; K = list(g)
            for i in range(len(K)):
                for j in range(i): print('   ', K[i], '&', K[j], 'shared clips', len(g[K[i]] & g[K[j]]), '| shared speakers', len(sp[K[i]] & sp[K[j]]))
    except Exception as e: print(f, 'skipped', type(e).__name__, e)
X = F['test_noisy']['X'].astype('float32') * (26 / 255); Y = F['test_noisy']['Y'].astype(int); N = ['silence', 'unknown', 'marvin', 'left', 'right', 'up', 'down', 'go', 'stop', 'on', 'off']
P = {'cmd_v2': f'{UPD}/models/cmd_v2_int8.tflite', 'new#s3': f'{OUT}/models/sel_noise_kd#s3_int8.tflite'}; A = {k: int8_predict(p, X).argmax(1) for k, p in P.items()}
print(pd.DataFrame({k: [100 * (a[Y == c] == c).mean() for c in range(11)] for k, a in A.items()}, index=N).assign(n=np.bincount(Y, minlength=11)).round(1).to_string())
print({k: round(100 * (a == Y)[nz].mean(), 2) for k, a in A.items()}, 'noisy test without silence'); print('LEAKDONE')
