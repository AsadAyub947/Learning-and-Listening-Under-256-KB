# Names: 'cmd v2' / cmd_v2 = DS-CNN64-noise, 'wake v2' / wake_v2 = wake DS-CNN16-noise (the Week 2 models retrained with noise).
# i02 - Fine-tune the wake (DS-CNN16, 2 blocks) and command (DS-CNN64 s(2,4)) models at IDENTICAL
# architecture (same params, MACs, arena) on the noisy / shifted / continuous-frontend data from i01
# plus 15k original clean features, then INT8 PTQ. Selection uses VALIDATION data only.
import os, time, json
import numpy as np, pandas as pd, tensorflow as tf, keras
from scipy.stats import binomtest

exec(open(f'{PCF}/scripts/dsq_build.py').read(), globals())          # build_folded / tflite_float_weights / load_folded (read only)
W = '/content/b3_improve'; MODD = f'{UPD}/models'; RES = f'{UPD}/results'
os.makedirs(MODD, exist_ok=True)
t0 = time.time()
G = 26.0 / 255.0
d = {k: np.load(f'{W}/feat_{k}.npz') for k in ['train', 'val_noisy', 'test_noisy']}
Xn, yn = d['train']['X'], d['train']['Y'].astype(np.int64)
rng = np.random.default_rng(7)
Xo_all = np.load(f'{ROOT}/features/X_train_augmented.npy', mmap_mode='r'); yo_all = np.load(f'{ROOT}/features/y_train_augmented.npy')
pick = np.sort(rng.choice(len(yo_all), 15000, replace=False))
Xo = np.clip(np.round(np.asarray(Xo_all[pick])[..., 0] * 255.0 / 26.0), 0, 255).astype(np.uint8); yo = yo_all[pick].astype(np.int64)
XTR = np.concatenate([Xn, Xo]); YTR = np.concatenate([yn, yo])
q8 = lambda X: np.clip(np.round(np.asarray(X)[..., 0] * 255.0 / 26.0), 0, 255).astype(np.uint8)
SETS = {'val_clean': (q8(np.load(f'{ROOT}/features/X_validation.npy')), np.load(f'{ROOT}/features/y_validation.npy')),
        'val_noisy': (d['val_noisy']['X'], d['val_noisy']['Y'].astype(np.int64)),
        'test_clean': (q8(np.load(f'{ROOT}/features/X_test.npy')), np.load(f'{ROOT}/features/y_test.npy')),
        'test_noisy': (d['test_noisy']['X'], d['test_noisy']['Y'].astype(np.int64))}
print(f'train {XTR.shape} (new {len(yn)} + original {len(yo)}) | ' + ', '.join(f'{k} {v[0].shape[0]}' for k, v in SETS.items()), f'({time.time()-t0:.0f}s)')
M3 = np.array([2, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1])                       # 11-class -> wake [marvin, other, silence]
fx = lambda X: (X.astype(np.float32) * G)[..., None]


def tfl_run(path, X):
    itp = tf.lite.Interpreter(model_path=path); itp.allocate_tensors()
    i, o = itp.get_input_details()[0], itp.get_output_details()[0]; s, z = i['quantization']; os_, oz = o['quantization']
    Q = np.clip(np.round((X.astype(np.float32) * G) / s) + z, -128, 127).astype(np.int8)
    out = np.empty((len(X), o['shape'][-1]), np.float32)
    for k in range(len(X)):
        itp.set_tensor(i['index'], Q[k].reshape(i['shape'])); itp.invoke(); out[k] = (itp.get_tensor(o['index'])[0].astype(np.float32) - oz) * os_
    return out


def ptq(model, path):
    def rep():
        for k in np.random.default_rng(1).choice(len(XTR), 500, replace=False):
            yield [fx(XTR[k:k + 1])]
    c = tf.lite.TFLiteConverter.from_keras_model(model)
    c.optimizations = [tf.lite.Optimize.DEFAULT]; c.representative_dataset = rep
    c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    c.inference_input_type = tf.int8; c.inference_output_type = tf.int8
    open(path, 'wb').write(c.convert()); return os.path.getsize(path)


def wake_metrics(P, y11):
    """marvin recall at the score threshold giving 1 % / 0.3 % false accepts on non-marvin windows"""
    m = y11 == 2; s = P[:, 0]; neg = np.sort(s[~m])[::-1]; r = {}
    for far in [0.01, 0.003]:
        thr = neg[max(0, int(far * len(neg)) - 1)]; r[f'recall@FA{far}'] = float(np.mean(s[m] > thr))
    r['acc3'] = float(np.mean(P.argmax(1) == M3[y11])); return r


def train(model, y_map, epochs, lr0, bs, score_fn, tag, class_w=None):
    ytr = y_map[YTR] if y_map is not None else YTR
    ds = tf.data.Dataset.from_tensor_slices((XTR, ytr)).shuffle(len(ytr), seed=3).batch(bs).map(lambda x, y: (tf.cast(x, tf.float32)[..., None] * G, y)).prefetch(2)
    steps = epochs * int(np.ceil(len(ytr) / bs))
    model.compile(optimizer=keras.optimizers.Adam(keras.optimizers.schedules.CosineDecay(lr0, steps, alpha=0.05)),
                  loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    best, best_w, hist = -1, None, []
    for e in range(epochs):
        te = time.time()
        model.fit(ds, epochs=1, verbose=0, class_weight=class_w)
        sc = score_fn(model); hist.append(sc)
        print(f'  [{tag}] epoch {e+1}/{epochs}: ' + ', '.join(f'{k}={v:.4f}' for k, v in sc.items()) + f'  ({time.time()-te:.0f}s)')
        if sc['select'] > best: best, best_w = sc['select'], model.get_weights()
    model.set_weights(best_w); return hist


report = {}
# ============================== WAKE (DS-CNN16, 2 blocks, 3 classes) ===================================
WAKE_OLD = f'{ROOT}/deployment/week2_person_c/model_b3_wake.tflite'
wake = load_folded(build_folded(keras, 16, (2, 4), 2, 3), tflite_float_weights(WAKE_OLD, tf))
def wake_score(m):
    r = {}
    for k in ['val_clean', 'val_noisy']:
        X, y = SETS[k]; P = m.predict(fx(X), batch_size=1024, verbose=0); w = wake_metrics(P, y)
        r[f'{k}_R1'] = w['recall@FA0.01']; r[f'{k}_R03'] = w['recall@FA0.003']
    r['select'] = 0.5 * (r['val_clean_R1'] + r['val_noisy_R1']); return r
print('wake (deployed weights, FP32):', wake_score(wake))
cnt = np.bincount(M3[YTR], minlength=3); cw = {i: float(min(4.0, len(YTR) / (3 * cnt[i]))) for i in range(3)}
print('wake class weights', cw)
wake_hist = train(wake, M3, 12, 1e-3, 256, wake_score, 'wake', cw)
WAKE_NEW = f'{MODD}/wake_v2_int8.tflite'; sz_w = ptq(wake, WAKE_NEW)
wake.save(f'{MODD}/wake_v2_fp32.keras')
rows = []
for name, p in [('wake deployed', WAKE_OLD), ('wake v2', WAKE_NEW)]:
    for k, (X, y) in SETS.items():
        rows.append(dict(model=name, set=k, **wake_metrics(tfl_run(p, X), y)))
WR = pd.DataFrame(rows); WR.to_csv(f'{RES}/I2_wake_clip_metrics.csv', index=False)
print(WR.round(4).to_string(index=False), f'\nwake v2 tflite {sz_w} B ({time.time()-t0:.0f}s)')

# ============================== COMMAND (DS-CNN64 s(2,4), 11 classes) ==================================
CMD_START = f'{PCF}/models/ds64_s24_ft_ptq_int8_seed1.tflite'
cmd = load_folded(build_folded(keras, 64, (2, 4), 4, 11), tflite_float_weights(CMD_START, tf))
def cmd_score(m):
    r = {k: float(np.mean(m.predict(fx(SETS[k][0]), batch_size=512, verbose=0).argmax(1) == SETS[k][1])) for k in ['val_clean', 'val_noisy']}
    r['select'] = 0.5 * (r['val_clean'] + r['val_noisy']); return r
print('command start point (FP32 of FT+PTQ seed1):', cmd_score(cmd))
cmd_hist = train(cmd, None, 6, 2e-4, 128, cmd_score, 'cmd')
CMD_NEW = f'{MODD}/cmd_v2_int8.tflite'; sz_c = ptq(cmd, CMD_NEW)
cmd.save(f'{MODD}/cmd_v2_fp32.keras')
CMDS = [('model_b3 (deployed)', f'{ROOT}/deployment/model_b3.tflite'), ('candidate_b3_5 (QAT)', f'{PCF}/deployment/candidate_b3_5/model_b3_candidate.tflite'),
        ('cmd v2', CMD_NEW)]
rows, PRED = [], {}
for name, p in CMDS:
    for k, (X, y) in SETS.items():
        P = tfl_run(p, X); PRED[(name, k)] = P.argmax(1) == y
        rows.append(dict(model=name, set=k, acc=float(PRED[(name, k)].mean()), flash_B=os.path.getsize(p)))
CR = pd.DataFrame(rows)
for k in SETS:                                                           # paired McNemar: v2 vs each reference
    for ref in ['model_b3 (deployed)', 'candidate_b3_5 (QAT)']:
        a, b = PRED[('cmd v2', k)], PRED[(ref, k)]; n01, n10 = int(np.sum(a & ~b)), int(np.sum(~a & b))
        CR.loc[(CR.model == 'cmd v2') & (CR.set == k), f'p_vs_{ref.split(" ")[0]}'] = binomtest(n01, n01 + n10).pvalue if n01 + n10 else 1.0
CR.to_csv(f'{RES}/I2_cmd_clip_metrics.csv', index=False)
print(CR.round(4).to_string(index=False), f'\ncmd v2 tflite {sz_c} B ({time.time()-t0:.0f}s)')
for p in [WAKE_NEW, CMD_NEW]:
    itp = tf.lite.Interpreter(model_path=p); itp.allocate_tensors()
    print(os.path.basename(p), os.path.getsize(p), 'B | ops:', sorted({o['op_name'] for o in itp._get_ops_details()} - {'DELEGATE'}))
json.dump(dict(wake_history=wake_hist, cmd_history=cmd_hist, wake_class_weights=cw, train_size=int(len(YTR)),
               cmd_start=CMD_START, note='selection on validation only; test sets reported once'), open(f'{RES}/I2_training.json', 'w'), indent=1, default=float)
print(f'done ({time.time()-t0:.0f}s)')
