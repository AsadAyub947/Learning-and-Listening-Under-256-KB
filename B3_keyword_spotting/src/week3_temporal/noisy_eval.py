# Names: 'cmd v2' / cmd_v2 = DS-CNN64-noise, 'wake v2' / wake_v2 = wake DS-CNN16-noise (the Week 2 models retrained with noise).
# noisy_eval - finalists on the held-out noisy clips (same words, unseen noise, 0-15 dB) cached by PersonC_Update i01. INT8, HOST.
import sys; sys.path.insert(0, '/content/drive/MyDrive/AI624_TrackB_B3/PersonC_TNN/scripts')
from tnn_lib import *
import pandas as pd
ROOT = '/content/drive/MyDrive/AI624_TrackB_B3'; UPD, OUT = f'{ROOT}/PersonC_Update', f'{ROOT}/PersonC_TNN'; K = 'tcres8_x2.0_k5'
NEW = [f'{K}+KD', f'{K}_keep75_struct_taylor_long', f'{K}_keep75_struct_taylor_long#s2', f'{K}_keep75_struct_taylor_long#s3', f'{K}_keep75_scratch', 'dscnn64_control+KD']
C = {'model_b3': f'{ROOT}/deployment/model_b3.tflite', 'cmd_v2': f'{UPD}/models/cmd_v2_int8.tflite', **{n: f'{OUT}/models/{n}_int8.tflite' for n in NEW}}
S = {}
for k in ['val_noisy', 'test_noisy']:
    z = np.load(f'{UPD}/cache/improve_feat_{k}.npz'); S[k] = (z['X'].astype('float32') * (26.0 / 255.0), z['Y'].astype(int))
for k in ['validation', 'test']: S[k + '_clean'] = (np.load(f'{ROOT}/features/X_{k}.npy').astype('float32')[..., 0], np.load(f'{ROOT}/features/y_{k}.npy').astype(int))
print({k: v[0].shape for k, v in S.items()}); ok = {(k, n): int8_predict(p, X).argmax(1) == y for k, (X, y) in S.items() for n, p in C.items()}
T = pd.DataFrame([dict(cmd=n, **{k: 100 * ok[(k, n)].mean() for k in S}, p_clean_vs_v2=mcnemar(ok[('test_clean', n)], ok[('test_clean', 'cmd_v2')]), p_noisy_vs_v2=mcnemar(ok[('test_noisy', n)], ok[('test_noisy', 'cmd_v2')])) for n in C])
T.to_csv(f'{OUT}/results/noisy_eval.csv', index=False); print(T.round(4).to_string(index=False)); print('NOISYDONE')
