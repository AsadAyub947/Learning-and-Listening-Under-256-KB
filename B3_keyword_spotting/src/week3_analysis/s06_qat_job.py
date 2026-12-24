# s06_qat_job - GENUINE quantization-aware training (TF-MOT fake-quant nodes in the training graph).
# Runs as a separate process with TF_USE_LEGACY_KERAS=1 because TF-MOT supports only tf_keras (Keras 2).
# Start point: the FP32 model dequantised from the deployed INT8 model_b3.tflite (BN folded).
# Two arms with IDENTICAL data, epochs, LR schedule and seed:
#   QAT : quantize_model(model) -> fine-tune -> INT8 export
#   FT  : same fine-tune without fake-quant -> standard PTQ export  (control: isolates the QAT effect
#         from the effect of simply training longer)
# Usage: python s06_qat_job.py <PCF> <ROOT> <epochs>
import os, sys, json, time
os.environ['TF_USE_LEGACY_KERAS'] = '1'
import numpy as np, tensorflow as tf
import tf_keras as K
import tensorflow_model_optimization as tfmot

PCF, ROOT, EPOCHS = sys.argv[1], sys.argv[2], int(sys.argv[3])
SEED_ARG = int(sys.argv[4]) if len(sys.argv) > 4 else 42
SFX = '' if SEED_ARG == 42 else f'_seed{SEED_ARG}'
sys.path.insert(0, f'{PCF}/scripts')
from dsq_build import tflite_float_weights
MOD, RES = f'{PCF}/models', f'{PCF}/results'
FEAT = f'{ROOT}/features'
SEL = f'{ROOT}/deployment/model_b3.tflite'
SEED, BS, LR0 = SEED_ARG, 128, 1e-4
print('TF', tf.__version__, '| tf_keras', K.__version__, '| tfmot', tfmot.__version__, flush=True)

X_aug = np.load(f'{FEAT}/X_train_augmented.npy'); y_aug = np.load(f'{FEAT}/y_train_augmented.npy')
X_val = np.load(f'{FEAT}/X_validation.npy'); y_val = np.load(f'{FEAT}/y_validation.npy')
X_test = np.load(f'{FEAT}/X_test.npy'); y_test = np.load(f'{FEAT}/y_test.npy')
print('data', X_aug.shape, X_val.shape, X_test.shape, flush=True)


def build(width=64, stride=(2, 4), n_blocks=4, n_cls=11):
    L = K.layers
    x = K.Input((49, 40, 1))
    h = L.Conv2D(width, (10, 4), strides=stride, padding='same', activation='relu', name='conv0')(x)
    for i in range(n_blocks):
        h = L.DepthwiseConv2D((3, 3), padding='same', activation='relu', name=f'dw{i+1}')(h)
        h = L.Conv2D(width, 1, activation='relu', name=f'pw{i+1}')(h)
    h = L.AveragePooling2D((h.shape[1], h.shape[2]), name='avgpool')(h)
    h = L.Flatten(name='flatten')(h)
    h = L.Dense(n_cls, name='fc')(h)
    y = L.Softmax(name='softmax')(h)
    return K.Model(x, y)


def init_from_selected():
    m = build(); wl = tflite_float_weights(SEL, tf)
    ws = [l for l in m.layers if l.get_weights()]
    for l, (_, w, b) in zip(ws, wl): l.set_weights([w, b])
    return m


def int8_export(model, path, n_cal=500):
    def rep():
        for i in np.random.default_rng(1).choice(len(X_aug), n_cal, replace=False):
            yield [X_aug[i:i + 1].astype(np.float32)]
    c = tf.lite.TFLiteConverter.from_keras_model(model)
    c.optimizations = [tf.lite.Optimize.DEFAULT]; c.representative_dataset = rep
    c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    c.inference_input_type = tf.int8; c.inference_output_type = tf.int8
    b = c.convert(); open(path, 'wb').write(b); return len(b)


def int8_acc(path, X, y):
    itp = tf.lite.Interpreter(model_path=path); itp.allocate_tensors()
    i, o = itp.get_input_details()[0], itp.get_output_details()[0]
    si, zi = i['quantization']; pred = np.empty(len(X), int)
    for k in range(len(X)):
        q = np.clip(np.round(X[k:k + 1] / si + zi), -128, 127).astype(np.int8)
        itp.set_tensor(i['index'], q); itp.invoke(); pred[k] = itp.get_tensor(o['index'])[0].argmax()
    return float(np.mean(pred == y))


def finetune(model, tag):
    K.utils.set_random_seed(SEED)
    model.compile(K.optimizers.Adam(LR0), 'sparse_categorical_crossentropy', metrics=['accuracy'])
    va0 = model.evaluate(X_val, y_val, batch_size=1024, verbose=0)[1]
    print(f'[{tag}] val acc before fine-tune: {va0:.4f}', flush=True)
    ck = f'{MOD}/_{tag}{SFX}_best.weights.h5'
    cbs = [K.callbacks.ModelCheckpoint(ck, monitor='val_accuracy', save_best_only=True, save_weights_only=True),
           K.callbacks.LearningRateScheduler(lambda e, lr: LR0 * (0.5 ** (e // 3)))]
    t0 = time.time()
    h = model.fit(X_aug, y_aug, batch_size=BS, epochs=EPOCHS, validation_data=(X_val, y_val),
                  callbacks=cbs, verbose=2, shuffle=True)
    model.load_weights(ck)
    return dict(val_before=float(va0), val_best=float(max(h.history['val_accuracy'])),
                val_curve=[float(v) for v in h.history['val_accuracy']], train_s=round(time.time() - t0, 1))


out = {}
# ---------------- QAT arm ----------------
base = init_from_selected()
qat = tfmot.quantization.keras.quantize_model(base)
n_fq = sum('quantize' in l.__class__.__name__.lower() for l in qat.layers)
print('QAT model layers:', [l.__class__.__name__ + ':' + l.name for l in qat.layers], flush=True)
r = finetune(qat, 'qat')
fp_test_qat = float(qat.evaluate(X_test, y_test, batch_size=1024, verbose=0)[1])
p = f'{MOD}/ds64_s24_qat_int8{SFX}.tflite'; sz = int8_export(qat, p); a = int8_acc(p, X_test, y_test)
out['QAT'] = dict(r, fakequant_test=fp_test_qat, int8_test=a, flash_bytes=sz, file=p, n_quant_wrapped_layers=n_fq)
print(f'[QAT] fake-quant test {fp_test_qat:.4f} | INT8 tflite test {a:.4f} | {sz} B', flush=True)
qat.save(f'{MOD}/ds64_s24_qat_tfkeras{SFX}.h5')

# ---------------- control arm: same fine-tune, no fake-quant, then PTQ ----------------
ft = init_from_selected()
r = finetune(ft, 'ft')
fp_test_ft = float(ft.evaluate(X_test, y_test, batch_size=1024, verbose=0)[1])
p = f'{MOD}/ds64_s24_ft_ptq_int8{SFX}.tflite'; sz = int8_export(ft, p); a = int8_acc(p, X_test, y_test)
out['FT+PTQ control'] = dict(r, fp32_test=fp_test_ft, int8_test=a, flash_bytes=sz, file=p)
print(f'[FT+PTQ] FP32 test {fp_test_ft:.4f} | INT8 tflite test {a:.4f} | {sz} B', flush=True)
ft.save(f'{MOD}/ds64_s24_ft_tfkeras{SFX}.h5')

out['config'] = dict(start='dequantised FP32 copy of deployment/model_b3.tflite (BN folded)', epochs=EPOCHS,
                     batch=BS, lr0=LR0, lr_schedule='x0.5 every 3 epochs', seed=SEED, train='X_train_augmented',
                     select='best val_accuracy checkpoint', test='X_test (5645 clips)', calib='500 random X_aug clips seed 1',
                     tf=tf.__version__, tf_keras=K.__version__, tfmot=tfmot.__version__)
json.dump(out, open(f'{RES}/D2_qat_vs_ptq{SFX}.json', 'w'), indent=2)
print('DONE', json.dumps({k: v.get('int8_test') for k, v in out.items() if isinstance(v, dict)}), flush=True)
