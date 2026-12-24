# Names: 'cmd v2' / cmd_v2 = DS-CNN64-noise, 'wake v2' / wake_v2 = wake DS-CNN16-noise (the Week 2 models retrained with noise).
# i02b - Re-export the v2 models with a STATIC batch of 1. The first export (dynamic batch) produced SHAPE /
# STRIDED_SLICE / PACK ops for the flatten step, which the firmware op resolver does not register. Same weights,
# same calibration data -> outputs must be identical; checked on the clean and noisy test sets.
import os, shutil
import numpy as np, tensorflow as tf, keras

MODD = f'{UPD}/models'
OK_OPS = {'CONV_2D', 'DEPTHWISE_CONV_2D', 'AVERAGE_POOL_2D', 'MAX_POOL_2D', 'RESHAPE', 'FULLY_CONNECTED', 'SOFTMAX', 'QUANTIZE', 'DEQUANTIZE'}
for tag, trained, width, nb, ncls in [('wake', wake, 16, 2, 3), ('cmd', cmd, 64, 4, 11)]:
    m1 = build_folded(keras, width, (2, 4), nb, ncls, batch=1); m1.set_weights(trained.get_weights())
    cur, dyn = f'{MODD}/{tag}_v2_int8.tflite', f'{MODD}/{tag}_v2_int8_dynshape.tflite'
    if not os.path.exists(dyn):
        shutil.copyfile(cur, dyn)
    ptq(m1, cur)
    itp = tf.lite.Interpreter(model_path=cur); itp.allocate_tensors()
    ops = sorted({o['op_name'] for o in itp._get_ops_details()} - {'DELEGATE'})
    assert set(ops) <= OK_OPS, ops
    for k in ['test_clean', 'test_noisy']:
        X, y = SETS[k]; a, b = tfl_run(dyn, X), tfl_run(cur, X)
        print(f'{tag} {k}: argmax agreement {np.mean(a.argmax(1) == b.argmax(1)) * 100:.2f} %, max |dP| {np.abs(a - b).max():.4f}')
    print(f'{tag}_v2_int8.tflite re-exported: {os.path.getsize(cur)} B, ops {ops}')
