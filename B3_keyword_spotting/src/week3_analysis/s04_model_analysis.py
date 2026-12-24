# s04 - Objective F: per-layer parameters / MACs / activation sizes computed from the EXPORTED
# TFLite graphs (what actually runs on the Nano), cross-checked against Keras summaries.
import os, json
import numpy as np, pandas as pd, tensorflow as tf

ROOT = '/content/drive/MyDrive/AI624_TrackB_B3'
RES = f'{PCF}/results'
MODELS = {
    'B3-0 plain CNN (INT8)': f'{ROOT}/models/b3_baseline_int8_fixed.tflite',
    'B3-3 selected DS-CNN64 s(2,4) (INT8 PTQ)': f'{ROOT}/deployment/model_b3.tflite',
    'Wake DS-CNN16 2-block (INT8)': f'{ROOT}/deployment/week2_person_c/model_b3_wake.tflite',
    'KD student DS-CNN32 s(2,4) (INT8 PTQ)': f'{ROOT}/week3/models/ds32_s24_distilled_int8.tflite',
}
MODELS.update(globals().get('EXTRA_TFLITE', {}))


def tflite_layer_table(path):
    itp = tf.lite.Interpreter(model_path=path); itp.allocate_tensors()
    T = {t['index']: t for t in itp.get_tensor_details()}
    rows = []
    for op in itp._get_ops_details():
        name = op['op_name']; ins = [i for i in op['inputs'] if i >= 0]; outs = op['outputs']
        a_in = T[ins[0]]['shape'].tolist(); a_out = T[outs[0]]['shape'].tolist()
        w = T[ins[1]]['shape'].tolist() if len(ins) > 1 else None
        b = T[ins[2]]['shape'].tolist() if len(ins) > 2 else None
        has_w = name in ('CONV_2D', 'DEPTHWISE_CONV_2D', 'FULLY_CONNECTED')
        params = ((int(np.prod(w)) if w else 0) + (int(np.prod(b)) if b else 0)) if has_w else 0
        if name == 'CONV_2D':          # w: [Cout, kh, kw, Cin]
            macs = int(np.prod(a_out[1:])) * w[1] * w[2] * w[3]; kern = f'{w[1]}x{w[2]}'
        elif name == 'DEPTHWISE_CONV_2D':  # w: [1, kh, kw, C]
            macs = int(np.prod(a_out[1:])) * w[1] * w[2]; kern = f'{w[1]}x{w[2]} dw'
        elif name == 'FULLY_CONNECTED':    # w: [out, in]
            macs = w[0] * w[1]; kern = 'fc'
        else:
            macs = 0; kern = ''
        bpe = np.dtype(T[ins[0]]['dtype']).itemsize
        rows.append(dict(op=name, kernel=kern, input_shape=tuple(a_in[1:]), output_shape=tuple(a_out[1:]),
                         params=params, MACs=macs,
                         act_in_bytes=int(np.prod(a_in[1:])) * bpe, act_out_bytes=int(np.prod(a_out[1:])) * bpe))
    df = pd.DataFrame(rows)
    df['act_pair_bytes'] = df.act_in_bytes + df.act_out_bytes
    return df


summary = []
os.makedirs(f'{RES}/per_layer', exist_ok=True)
for name, path in MODELS.items():
    if not os.path.exists(path):
        print('missing', path); continue
    df = tflite_layer_table(path)
    tag = name.split(' (')[0].replace(' ', '_').replace('/', '-')
    df.to_csv(f'{RES}/per_layer/{tag}.csv', index=False)
    conv = df[df.op.isin(['CONV_2D', 'DEPTHWISE_CONV_2D'])].MACs.sum(); fc = df[df.op == 'FULLY_CONNECTED'].MACs.sum()
    s = dict(model=name, file=os.path.basename(path), flash_KB=round(os.path.getsize(path) / 1024, 2),
             tflite_params=int(df.params.sum()), MACs_M=round(df.MACs.sum() / 1e6, 3),
             conv_MAC_share_pct=round(100 * conv / max(df.MACs.sum(), 1), 1),
             fc_param_share_pct=round(100 * df[df.op == 'FULLY_CONNECTED'].params.sum() / max(df.params.sum(), 1), 1),
             peak_act_pair_KB=round(df.act_pair_bytes.max() / 1024, 2), n_ops=len(df),
             ops=sorted(set(df.op)))
    summary.append(s)
    print(f'\n===== {name} | {s["flash_KB"]} KB | params {s["tflite_params"]:,} | MACs {s["MACs_M"]} M | peak act pair {s["peak_act_pair_KB"]} KB')
    print(df[['op', 'kernel', 'input_shape', 'output_shape', 'params', 'MACs', 'act_pair_bytes']].to_string(index=False))
sdf = pd.DataFrame(summary); sdf.to_csv(f'{RES}/F_model_summary.csv', index=False)

# Keras cross-check (BatchNorm is folded into conv bias in TFLite, so counts differ by design)
try:
    k = teacher.count_params(); kt = sum(int(np.prod(v.shape)) for v in teacher.trainable_weights)
    print(f'\nKeras DS-CNN64 s(2,4): total {k:,} (trainable {kt:,}; BN moving stats {k-kt:,})')
    bn = sum(int(np.prod(l.gamma.shape)) * 4 for l in teacher.layers if l.__class__.__name__ == 'BatchNormalization')
    print(f'  Keras total - all BN params ({bn:,}) + folded biases = TFLite params:'
          f' {k - bn:,} + biases -> compare with TFLite count above')
except Exception as e:
    print('keras cross-check skipped:', e)
print('\nsaved per-layer CSVs to', f'{RES}/per_layer')
