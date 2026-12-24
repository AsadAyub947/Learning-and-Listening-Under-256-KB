# Names: 'cmd v2' / cmd_v2 = DS-CNN64-noise, 'wake v2' / wake_v2 = wake DS-CNN16-noise (the Week 2 models retrained with noise).
# fc_check - for every B3 model: accuracy on the host, as the board's library computes it, and after the fix
import os, sys; H = '/content/drive/MyDrive/AI624_TrackB_B3/PersonC_TNN/scripts'; sys.path.insert(0, H)
import numpy as np, pandas as pd, tensorflow as tf; from fc_fix import *; from concurrent.futures import ProcessPoolExecutor
ROOT = '/content/drive/MyDrive/AI624_TrackB_B3'; UPD, PCF, TNN = f'{ROOT}/PersonC_Update', f'{ROOT}/PersonC_Final', f'{ROOT}/PersonC_TNN'
src = open(f'{UPD}/scripts/i04_eval_streams.py').read(); exec(src[:src.index('STREAMS = ')], globals())
M = {'wake old': f'{ROOT}/deployment/week2_person_c/model_b3_wake.tflite', 'wake v2': f'{UPD}/models/wake_v2_int8.tflite', 'model_b3': f'{ROOT}/deployment/model_b3.tflite', 'cmd_v2': f'{UPD}/models/cmd_v2_int8.tflite', 'final': f'{TNN}/noise/selected/sel_noise_kd#s3_int8.tflite'}
os.makedirs('/content/fc', exist_ok=True); z = np.load(f'{UPD}/cache/improve_feat_test_noisy.npz')
S = {'clean': (np.load(f'{ROOT}/features/X_test.npy')[..., 0].astype('float32'), np.load(f'{ROOT}/features/y_test.npy').astype(int)), 'noisy': (z['X'].astype('float32') * (26 / 255), z['Y'].astype(int))}; M3 = np.array([2, 1, 0] + [1] * 8)
V = {}; rows = []
for n, p in M.items():
    k = as_on_board(p, f'/content/fc/{n}_board.tflite'); fix(p, f'/content/fc/{n}_fixed.tflite'); V |= {(n, 'host'): p, (n, 'board'): f'/content/fc/{n}_board.tflite', (n, 'fixed'): f'/content/fc/{n}_fixed.tflite'}; print(n, 'final-layer scales:', k or 1)
def ev(a):
    (n, v), p = a; r = dict(model=n, version=v)
    for k, (X, y) in S.items(): P = probs(p, X); r[k] = round(100 * float((P.argmax(1) == (M3[y] if n.startswith('wake') else y)).mean()), 2)
    return r
with ProcessPoolExecutor(2) as ex: T = pd.DataFrame(ex.map(ev, V.items()))
print(T.pivot(index='model', columns='version', values=['clean', 'noisy']).to_string())
ST = load_stream(f'{PCF}/results/cache/B_cascade_stream.wav', f'{PCF}/results/B0_inserted_commands.csv'); Q = {k: probs(p, ST['W']) for k, p in V.items()}
for w, c, op in [('wake old', 'model_b3', (-35., .7, 1, 2.5, 1., .5)), ('wake v2', 'cmd_v2', (None, .5, 2, 1.5, 1., .7)), ('wake v2', 'final', (None, .5, 2, 1.5, 1., .7)), ('wake v2', 'final', (-35., .5, 1, 1.5, 1., .8))]:
    o = [];
    for v in ('host', 'board', 'fixed'): m = simulate(ST, Q[(w, v)], Q[(c, v)], *op, t_cmd=440.); o.append(f"{v} {m['cmd_correct']}/{m['false_cmds']} (wakes {m['wake_correct']} ok, {m['wake_false']} false)")
    print(f'test stream {w} + {c} {op}: ' + ' | '.join(o))
print('FCDONE')
