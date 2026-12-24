# s05 - Objective D (part 1):
#  (1) Rebuild an FP32 copy of the SELECTED deployed model (model_b3.tflite, 85.33 %) from its INT8
#      weights (BN already folded) -> a teacher / QAT starting point that matches what is deployed.
#  (2) Verify: FP32 accuracy, and that re-running PTQ on it reproduces the deployed INT8 accuracy.
#  (3) Knowledge distillation into narrower DS-CNNs (width 40 and 32) + a no-KD control.
# The selected deployment model is never modified.
import os, json, time
import numpy as np, pandas as pd, tensorflow as tf, keras

ROOT = '/content/drive/MyDrive/AI624_TrackB_B3'
MOD, RES = f'{PCF}/models', f'{PCF}/results'
FEAT = f'{ROOT}/features'
for v in ['X_val', 'y_val', 'X_aug', 'y_aug']:
    if v not in globals():
        globals()[v] = np.load(f'{FEAT}/' + {'X_val': 'X_validation.npy', 'y_val': 'y_validation.npy',
                                            'X_aug': 'X_train_augmented.npy', 'y_aug': 'y_train_augmented.npy'}[v])
print('shapes', X_aug.shape, X_val.shape, X_test.shape)
SEL = f'{ROOT}/deployment/model_b3.tflite'


def ptq_export(model, path, n_cal=500, seed=1):
    def rep():
        for i in np.random.default_rng(seed).choice(len(X_aug), n_cal, replace=False):
            yield [X_aug[i:i + 1].astype(np.float32)]
    c = tf.lite.TFLiteConverter.from_keras_model(model)
    c.optimizations = [tf.lite.Optimize.DEFAULT]; c.representative_dataset = rep
    c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    c.inference_input_type = tf.int8; c.inference_output_type = tf.int8
    b = c.convert(); open(path, 'wb').write(b); return len(b)


def int8_acc(path, X, y):
    P = tflite_probs(path, X[..., 0]); return float(np.mean(P.argmax(1) == y)), P


rows = []
# ---------------- (1)+(2) reconstruction --------------------------------------------------------
wl = tflite_float_weights(SEL, tf)
teacher85 = load_folded(build_folded(keras, 64, (2, 4)), wl)
fp_val = float(np.mean(teacher85.predict(X_val, batch_size=512, verbose=0).argmax(1) == y_val))
fp_test = float(np.mean(teacher85.predict(X_test, batch_size=512, verbose=0).argmax(1) == y_test))
sel_acc, P_sel = int8_acc(SEL, X_test, y_test)
print(f'dequantised FP32 copy of selected model: val {fp_val*100:.2f}% test {fp_test*100:.2f}% | deployed INT8 test {sel_acc*100:.2f}%')
teacher85.save(f'{MOD}/ds64_s24_dequant_from_selected.keras')
np.savez(f'{MOD}/ds64_s24_dequant_from_selected_weights.npz', *[w for l in teacher85.layers for w in l.get_weights()])
re_path = f'{MOD}/ds64_s24_reptq_check.tflite'; re_sz = ptq_export(teacher85, re_path)
re_acc, P_re = int8_acc(re_path, X_test, y_test)
agree = float(np.mean(P_re.argmax(1) == P_sel.argmax(1)))
print(f're-PTQ of the dequantised copy: test {re_acc*100:.2f}% ({re_sz/1024:.1f} KB), argmax agreement with deployed {agree*100:.2f}%')
rows.append(dict(candidate='Selected DS-CNN64 s(2,4) INT8 PTQ (deployed, week 2)', width=64, method='PTQ',
                 params_keras=24267, fp32_test=fp_test, int8_test=sel_acc, flash_KB=os.path.getsize(SEL) / 1024, file=SEL))

# ---------------- (3) knowledge distillation -----------------------------------------------------
T_KD, ALPHA, EPOCHS, BS, PATIENCE = 4.0, 0.5, 30, 128, 6
ds_tr = tf.data.Dataset.from_tensor_slices((X_aug.astype('float32'), y_aug.astype('int32')))
Xv = tf.constant(X_val, tf.float32)


def train_student(width, use_kd, seed=42):
    keras.utils.set_random_seed(seed)
    st = ds_cnn(width=width, first_stride=(2, 4), n_blocks=4, n_cls=11)
    opt = keras.optimizers.Adam(1e-3); ce = keras.losses.SparseCategoricalCrossentropy()
    data = ds_tr.shuffle(20000, seed=seed).batch(BS).prefetch(tf.data.AUTOTUNE)

    @tf.function
    def step(x, y):
        with tf.GradientTape() as tape:
            ps = st(x, training=True)
            hard = ce(y, ps)
            if use_kd:
                pt = teacher85(x, training=False)
                soft_t = tf.nn.softmax(tf.math.log(pt + 1e-7) / T_KD)
                log_s = tf.nn.log_softmax(tf.math.log(ps + 1e-7) / T_KD)
                kl = tf.reduce_mean(tf.reduce_sum(soft_t * (tf.math.log(soft_t + 1e-7) - log_s), 1))
                loss = ALPHA * hard + (1 - ALPHA) * kl * T_KD ** 2
            else:
                loss = hard
        g = tape.gradient(loss, st.trainable_variables); opt.apply_gradients(zip(g, st.trainable_variables))
        return loss
    best, best_w, bad, hist = -1, None, 0, []
    for ep in range(EPOCHS):
        if ep == 15: opt.learning_rate.assign(3e-4)
        if ep == 24: opt.learning_rate.assign(1e-4)
        for xb, yb in data: step(xb, yb)
        va = float(np.mean(st.predict(Xv, batch_size=1024, verbose=0).argmax(1) == y_val)); hist.append(va)
        if va > best: best, best_w, bad = va, st.get_weights(), 0
        else: bad += 1
        if bad >= PATIENCE: break
    st.set_weights(best_w)
    return st, best, hist


for width, kd in [(40, True), (32, True), (40, False)]:
    t0 = time.time()
    st, bv, hist = train_student(width, kd)
    tag = f'ds{width}_s24_{"kd85" if kd else "nokd"}'
    st.save(f'{MOD}/{tag}.keras')
    fpt = float(np.mean(st.predict(X_test, batch_size=1024, verbose=0).argmax(1) == y_test))
    p = f'{MOD}/{tag}_int8.tflite'; sz = ptq_export(st, p); ia, _ = int8_acc(p, X_test, y_test)
    print(f'{tag}: epochs {len(hist)} best val {bv*100:.2f}% | FP32 test {fpt*100:.2f}% | INT8 PTQ test {ia*100:.2f}% | {sz/1024:.1f} KB | {time.time()-t0:.0f}s')
    rows.append(dict(candidate=f'DS-CNN{width} s(2,4) {"KD from selected (T=4, a=0.5)" if kd else "no KD (control)"} + INT8 PTQ',
                     width=width, method='KD+PTQ' if kd else 'PTQ', params_keras=int(st.count_params()), fp32_test=fpt,
                     int8_test=ia, flash_KB=sz / 1024, file=p, val_best=bv, epochs=len(hist)))
# previous week-3 student for reference
old = f'{ROOT}/week3/models/ds32_s24_distilled_int8.tflite'
oa, _ = int8_acc(old, X_test, y_test)
rows.append(dict(candidate='Week-3 DS-CNN32 KD from 82% teacher (T=3) + INT8 PTQ', width=32, method='KD+PTQ', params_keras=8043,
                 int8_test=oa, flash_KB=os.path.getsize(old) / 1024, file=old))
df = pd.DataFrame(rows); df.to_csv(f'{RES}/D1_compression_kd.csv', index=False)
print(df[['candidate', 'params_keras', 'fp32_test', 'int8_test', 'flash_KB']].round(4).to_string(index=False))
json.dump(dict(dequant_fp32_test=fp_test, reptq_test=re_acc, reptq_agreement=agree), open(f'{RES}/D0_reconstruction_check.json', 'w'), indent=2)
