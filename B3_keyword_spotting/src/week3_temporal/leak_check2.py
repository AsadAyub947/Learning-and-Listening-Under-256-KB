# leak_check2 - clips and speakers shared BETWEEN the split manifests, and near-copies of test clips in the training features. Then saves the selected noisy model.
import os, sys, json, shutil, hashlib; os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import numpy as np, pandas as pd, tensorflow as tf
ROOT = '/content/drive/MyDrive/AI624_TrackB_B3'; UPD, OUT = f'{ROOT}/PersonC_Update', f'{ROOT}/PersonC_TNN/noise'
M = {s: pd.read_csv(f'{ROOT}/dataset/{s}_manifest.csv') for s in ['train', 'validation', 'test']}; M = {s: m[m.label != 'silence'] for s, m in M.items()}
spk = lambda m: set(m.path.str.split('/').str[-1].str.split('_nohash').str[0])
for a, b in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]: print(f'{a} & {b}: shared clips {len(set(M[a].path) & set(M[b].path))}, shared speakers {len(spk(M[a]) & spk(M[b]))} (of {len(spk(M[b]))})')
def unit(X): X = X.reshape(len(X), -1).astype('float32'); X = X - X.mean(1, keepdims=True); return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-6)
z = {k: np.load(f'{UPD}/cache/improve_feat_{k}.npz') for k in ['train', 'test_noisy']}
Tr = tf.constant(np.concatenate([unit(np.load(f'{ROOT}/features/X_train_augmented.npy')), unit(z['train']['X'])])); y = z['test_noisy']['Y']
for n, X in [('test clean', np.load(f'{ROOT}/features/X_test.npy')), ('test noisy', z['test_noisy']['X'])]:
    U = unit(X); mx = np.concatenate([tf.reduce_max(tf.matmul(U[i:i + 256], Tr, transpose_b=True), 1).numpy() for i in range(0, len(U), 256)])[y != 0]
    print(f'{n}: closest training clip, similarity median {np.median(mx):.3f}, 99th pct {np.quantile(mx, .99):.3f}, max {mx.max():.3f}; above 0.99: {(mx > .99).sum()} of {len(mx)}')
B = 'sel_noise_kd#s3'; D = f'{OUT}/selected'; os.makedirs(D, exist_ok=True)
for f in [f'models/{B}_int8.tflite', f'models/{B}.weights.h5', f'runs/{B}.json']: shutil.copy(f'{OUT}/{f}', D)
r = json.load(open(f'{OUT}/runs/{B}.json')); print('selected', B, hashlib.sha256(open(f'{D}/{B}_int8.tflite', 'rb').read()).hexdigest()[:12], '| ops', r.get('ops'), '| epochs with best val', int(np.argmax([h['val'] for h in r['history']])) + 1, 'of', len(r['history']))
print('LEAK2DONE')
