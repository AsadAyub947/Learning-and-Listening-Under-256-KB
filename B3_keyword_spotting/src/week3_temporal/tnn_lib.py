# tnn_lib - models, training, pruning, INT8 export and evaluation for the B3 temporal-network study.
#
# A model is described by a plain dict ("spec"), so pruning = "build a narrower spec + copy the kept weights".
#   tcres : TC-ResNet style (Choi et al. 2019, arXiv 1904.03814), adapted to 49 frames x 40 mel channels
#           {'kind':'tcres','c0':16,'k0':3,'k':9,'blocks':[[mid,out,stride],...]}
#   dstcn : depthwise-separable temporal chain  {'kind':'dstcn','c0':64,'k0':5,'s0':2,'k':9,'blocks':[[out,stride],...]}
#   dscnn : the existing 2-D DS-CNN chain       {'kind':'dscnn','c0':64,'blocks':[[64,1]]*4}   (first conv 10x4, stride 2x4)
#           a block may carry its own kernel, [out, stride, [k_time, k_freq]]: 2-D blocks first, then time-only blocks = hybrid
# In the temporal kinds the 40 mel bins are the CHANNELS and convolution runs over time only. Time is put on the
# width axis (1 x 49 x 40), so the int8 input bytes are in the same order as the deployed 49 x 40 x 1 input.
#
# LABELS: every latency from host_latency() is HOST. est_nano_ms() is an ESTIMATE. Neither is a device measurement.
import copy, gzip, json, os, time
import numpy as np
import tensorflow as tf
import keras
from scipy.stats import binomtest

L = keras.layers
N_CLS = 11
JIT = True         # XLA-compile the training step
BN_MOM = 0.97      # moving-average momentum; 0.99 needs several hundred steps to settle


# ------------------------------------------------------------------ build
def _cbr(x, c, k, s, name, act=True):
    x = L.Conv2D(c, k, strides=s, padding='same', use_bias=False, name=f'{name}_conv')(x)
    x = L.BatchNormalization(momentum=BN_MOM, name=f'{name}_bn')(x)
    return L.ReLU(name=f'{name}_relu')(x) if act else x


def _dbr(x, k, s, name):
    x = L.DepthwiseConv2D(k, strides=s, padding='same', use_bias=False, name=f'{name}_conv')(x)
    x = L.BatchNormalization(momentum=BN_MOM, name=f'{name}_bn')(x)
    return L.ReLU(name=f'{name}_relu')(x)


def build(spec, batch=None, dropout=0.0, softmax=True):
    inp = keras.Input((49, 40, 1), batch_size=batch)
    kind = spec['kind']
    if kind == 'dscnn':
        x = _cbr(inp, spec['c0'], (10, 4), (2, 4), 'c0')
    else:
        x = L.Reshape((1, 49, 40), name='time_on_width')(inp)
        x = _cbr(x, spec['c0'], (1, spec['k0']), (1, spec.get('s0', 1)), 'c0')
    for i, b in enumerate(spec['blocks']):
        if kind == 'tcres':
            mid, out, s = b
            y = _cbr(x, mid, (1, spec['k']), (1, s), f'b{i}_a')
            y = _cbr(y, out, (1, spec['k']), (1, 1), f'b{i}_b', act=False)
            z = _cbr(x, out, (1, 1), (1, s), f'b{i}_s')
            x = L.ReLU(name=f'b{i}_out')(L.Add(name=f'b{i}_add')([y, z]))
        else:
            out, s = b[:2]
            k = tuple(b[2]) if len(b) > 2 else (3, 3) if kind == 'dscnn' else (1, spec['k'])
            x = _dbr(x, k, (s, s), f'b{i}_dw')                 # height is 1 in dstcn, so stride (s,s) acts on time only
            x = _cbr(x, out, (1, 1), (1, 1), f'b{i}_pw')
    x = L.AveragePooling2D((x.shape[1], x.shape[2]), name='avgpool')(x)
    x = L.Reshape((x.shape[-1],), name='flatten')(x)
    if dropout: x = L.Dropout(dropout, name='drop')(x)
    x = L.Dense(N_CLS, name='fc')(x)
    if softmax: x = L.Softmax(name='softmax')(x)
    return keras.Model(inp, x)


def copy_weights(src, dst):
    for l in dst.layers:
        if l.get_weights(): l.set_weights(src.get_layer(l.name).get_weights())
    return dst


# ------------------------------------------------------------------ training
def augment(x, shift=5, fmask=6, tmask=8):
    """per-example random time shift (edge repeated) + one mel mask + one time mask, on the feature map"""
    n = tf.shape(x)[0]
    d = tf.random.uniform([n, 1], -shift, shift + 1, tf.int32)
    x = tf.gather(x, tf.clip_by_value(tf.range(49)[None] + d, 0, 48), batch_dims=1)
    def keep(size, mx):
        w = tf.random.uniform([n, 1], 0, mx + 1, tf.int32); a = tf.random.uniform([n, 1], 0, size - mx, tf.int32)
        r = tf.range(size)[None]
        return tf.cast((r < a) | (r >= a + w), tf.float32)
    return x * keep(49, tmask)[:, :, None, None] * keep(40, fmask)[:, None, :, None]


def predict(model, X, bs=1024):
    f = getattr(model, '_pf', None)
    if f is None: f = model._pf = tf.function(lambda x: model(x, training=False), reduce_retracing=True)
    return np.concatenate([f(tf.constant(X[i:i + bs], tf.float32)).numpy() for i in range(0, len(X), bs)])


def acc(model, X, y): return float(np.mean(predict(model, X).argmax(1) == y))


def fit(spec, data, epochs, lr=2e-3, bs=128, seed=1, init=None, teacher_logits=None, alpha=0.5, T=3.0,
        wd=1e-4, smooth=0.05, dropout=0.1, masks=None, aug=True, verbose=False):
    """Train a logits model. The epoch is chosen on VALIDATION accuracy only. masks = {layer: 0/1 array} for
    unstructured pruning. teacher_logits(x) -> logits on the same augmented batch (distillation)."""
    keras.utils.set_random_seed(seed)
    m = build(spec, dropout=dropout, softmax=False)
    if init is not None: copy_weights(init, m)
    Xtr, ytr, Xv, yv = data['Xtr'], data['ytr'], data['Xv'], data['yv']
    n, steps = len(ytr), len(ytr) // bs
    sched = keras.optimizers.schedules.CosineDecay(lr * 0.05, steps * epochs, alpha=0.01, warmup_target=lr, warmup_steps=steps)
    opt = keras.optimizers.AdamW(sched, weight_decay=wd)
    opt.exclude_from_weight_decay(var_names=['gamma', 'beta', 'bias'])
    mv = [(m.get_layer(k).kernel, tf.constant(v, tf.float32)) for k, v in (masks or {}).items()]
    for v, k in mv: v.assign(v * k)
    X_t, y_t = tf.constant(Xtr, tf.float32), tf.constant(ytr, tf.int32)

    @tf.function(jit_compile=JIT)
    def step(idx):
        x, y = tf.gather(X_t, idx), tf.gather(y_t, idx)
        if aug: x = augment(x)
        with tf.GradientTape() as g:
            z = m(x, training=True)
            oh = tf.one_hot(y, N_CLS) * (1 - smooth) + smooth / N_CLS
            loss = tf.reduce_mean(tf.nn.softmax_cross_entropy_with_logits(oh, z))
            if teacher_logits is not None:
                p = tf.stop_gradient(tf.nn.softmax(teacher_logits(x) / T))
                kd = tf.reduce_mean(tf.nn.softmax_cross_entropy_with_logits(p, z / T)) * T * T
                loss = alpha * loss + (1 - alpha) * kd
        opt.apply_gradients(zip(g.gradient(loss, m.trainable_variables), m.trainable_variables))
        for v, k in mv: v.assign(v * k)
        return loss

    @tf.function
    def epoch(order):                               # whole epoch inside one graph: no Python per step
        tot = tf.constant(0.0)
        for i in tf.range(steps): tot += step(tf.reshape(order[i * bs:(i + 1) * bs], [bs]))
        return tot / steps

    opt.build(m.trainable_variables)
    rng = np.random.default_rng(seed); best, bw, hist = -1.0, None, []
    for e in range(epochs):
        t0 = time.time(); ls = epoch(tf.constant(rng.permutation(n), tf.int32))
        va = acc(m, Xv, yv); hist.append(dict(epoch=e + 1, loss=float(ls), val=va, s=round(time.time() - t0, 1)))
        if verbose: print('   ', hist[-1], flush=True)
        if va > best: best, bw = va, m.get_weights()
    m.set_weights(bw)
    return m, best, hist


# ------------------------------------------------------------------ pruning
# NOTE 'eff' turned out WORSE than random on DS-CNN64 (80.05 vs 83.91 % test at 50 %): 1/sigma rewards near-dead channels. Kept as a record.
def channel_scores(m, conv, how='eff', rng=None):
    """importance of each output channel. eff = |BN gamma|/sigma * L2(filter): norm of the folded (deployed) filter"""
    w = m.get_layer(f'{conv}_conv').get_weights()[0]; gam, _, _, var = m.get_layer(f'{conv}_bn').get_weights()
    l2 = np.sqrt((w ** 2).sum((0, 1, 2)))
    if how == 'eff': return np.abs(gam) / np.sqrt(var + 1e-3) * l2
    if how == 'l1': return np.abs(w).sum((0, 1, 2))
    if how == 'gamma': return np.abs(gam)
    if how == 'random': return rng.random(len(gam))
    raise ValueError(how)


def taylor_scores(m, X, y, batches=60, bs=128, seed=0):
    """Gate-Taylor importance (Molchanov et al. 2019) from TRAINING batches: (gamma*dL/dgamma + beta*dL/dbeta)^2 per channel,
    i.e. the first-order change in loss if the channel is removed."""
    bn = [l for l in m.layers if isinstance(l, L.BatchNormalization)]; idx = np.random.default_rng(seed).permutation(len(y)); tot = None
    @tf.function
    def g(x, t):
        with tf.GradientTape() as tape:
            loss = tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(t, m(x, training=False)))
        gr = tape.gradient(loss, [v for l in bn for v in (l.gamma, l.beta)])
        return [tf.square(l.gamma * gr[2 * i] + l.beta * gr[2 * i + 1]) for i, l in enumerate(bn)]
    for b in range(min(batches, len(y) // bs)):
        k = idx[b * bs:(b + 1) * bs]; r = [v.numpy() for v in g(tf.constant(X[k], tf.float32), tf.constant(y[k], tf.int32))]
        tot = r if tot is None else [p + q for p, q in zip(tot, r)]
    return {l.name[:-3]: t for l, t in zip(bn, tot)}


def prune_channels(m, spec, keep_ratio, how='eff', seed=0, mult=4, taylor=None):
    """Structured pruning: drop whole channels, return (narrower spec, logits model holding the kept weights)."""
    rng = np.random.default_rng(seed); kind = spec['kind']; new = copy.deepcopy(spec)
    q = lambda c: min(c, max(mult, int(round(c * keep_ratio / mult)) * mult))
    top = lambda s: np.sort(np.argsort(-s, kind='stable')[:q(len(s))])
    sc = lambda n: taylor[n] if how == 'taylor' else channel_scores(m, n, how, rng)
    nz = lambda s: s / (s.mean() + 1e-9)
    c0 = top(sc('c0')); new['c0'] = len(c0)
    cut = {'c0': (slice(None), c0)}; prev = c0                 # layer prefix -> (input index, output index)
    for i, b in enumerate(spec['blocks']):
        if kind == 'tcres':
            a = top(sc(f'b{i}_a')); o = top(nz(sc(f'b{i}_b')) + nz(sc(f'b{i}_s')))   # the two branches are added: one shared mask
            cut[f'b{i}_a'], cut[f'b{i}_b'], cut[f'b{i}_s'] = (prev, a), (a, o), (prev, o)
            new['blocks'][i][0], new['blocks'][i][1] = len(a), len(o)
        else:
            o = top(sc(f'b{i}_pw')); cut[f'b{i}_dw'], cut[f'b{i}_pw'] = (prev, None), (prev, o)
            new['blocks'][i][0] = len(o)
        prev = o
    nm = build(new, softmax=False)
    for name, (ci, co) in cut.items():
        w = m.get_layer(f'{name}_conv').get_weights()[0]
        w = w[:, :, ci, :] if co is None else w[:, :, ci, :][:, :, :, co]
        nm.get_layer(f'{name}_conv').set_weights([w])
        nm.get_layer(f'{name}_bn').set_weights([v[ci if co is None else co] for v in m.get_layer(f'{name}_bn').get_weights()])
    w, b = m.get_layer('fc').get_weights(); nm.get_layer('fc').set_weights([w[prev], b])
    return new, nm


def magnitude_masks(m, sparsity):
    """Unstructured global magnitude pruning over conv + fc kernels (depthwise left dense)."""
    ks = {l.name: l.get_weights()[0] for l in m.layers if isinstance(l, (L.Conv2D, L.Dense)) and not isinstance(l, L.DepthwiseConv2D)}
    thr = np.quantile(np.concatenate([np.abs(k).ravel() / k.std() for k in ks.values()]), sparsity)
    return {n: (np.abs(k) / k.std() > thr).astype(np.float32) for n, k in ks.items()}


# ------------------------------------------------------------------ INT8 export + evaluation
def export_int8(m, spec, Xcal, path, n_cal=500, seed=1):
    e = copy_weights(m, build(spec, batch=1))
    idx = np.random.default_rng(seed).choice(len(Xcal), min(n_cal, len(Xcal)), replace=False)
    def rep():
        for i in idx: yield [np.asarray(Xcal[i:i + 1], np.float32)]
    c = tf.lite.TFLiteConverter.from_keras_model(e)
    c.optimizations = [tf.lite.Optimize.DEFAULT]; c.representative_dataset = rep
    c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    c.inference_input_type = c.inference_output_type = tf.int8
    b = c.convert(); open(path, 'wb').write(b); return b


def _interp(path):
    return tf.lite.Interpreter(model_path=path, num_threads=1)


def int8_predict(path, X):
    it = _interp(path); it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    s, z = i['quantization']; os_, oz = o['quantization']
    Q = np.clip(np.round(np.asarray(X, np.float32) / s) + z, -128, 127).astype(np.int8)
    out = np.empty((len(X), N_CLS), np.float32)
    for k in range(len(X)):
        it.set_tensor(i['index'], Q[k].reshape(i['shape'])); it.invoke()
        out[k] = (it.get_tensor(o['index'])[0].astype(np.float32) - oz) * os_
    return out


def cost(path):
    it = tf.lite.Interpreter(model_path=path, experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    it.allocate_tensors(); T = {t['index']: t for t in it.get_tensor_details()}; mac = par = peak = 0; ops = []
    for op in it._get_ops_details():
        n = op['op_name']; ops.append(n); ins = [k for k in op['inputs'] if k >= 0]
        o = T[op['outputs'][0]]['shape']
        if n in ('CONV_2D', 'DEPTHWISE_CONV_2D', 'FULLY_CONNECTED'):
            w = T[ins[1]]['shape']; par += int(np.prod(w)) + (int(np.prod(T[ins[2]]['shape'])) if len(ins) > 2 else 0)
            mac += int(np.prod(w)) if n == 'FULLY_CONNECTED' else int(np.prod(o)) * int(np.prod(w[1:3] if n[0] == 'D' else w[1:]))
            peak = max(peak, int(np.prod(T[ins[0]]['shape'])) + int(np.prod(o)))
    b = open(path, 'rb').read()
    return dict(params=par, MACs_M=mac / 1e6, flash_KB=len(b) / 1024, gzip_KB=len(gzip.compress(b)) / 1024, peak_act_KB=peak / 1024, ops=sorted(set(ops)))


# Device points of THIS project (Nano 33 BLE Sense): (M MACs, ms). Used only to interpolate an ESTIMATE.
DEVICE = [(0.36, 62.0), (5.313, 444.0), (13.86, 1155.0)]


def est_nano_ms(mm):
    """ESTIMATE. Straight line through this project's three measured models. Kernel shapes differ in the temporal
    models, so the true value can be well off: only the benchmark sketch on the board settles it."""
    a, b = np.polyfit([d[0] for d in DEVICE], [d[1] for d in DEVICE], 1, w=[1 / d[1] for d in DEVICE]); return float(a * mm + b)


def host_latency(path, n=400):
    it = _interp(path); it.allocate_tensors(); i = it.get_input_details()[0]
    x = np.random.default_rng(0).integers(-128, 128, i['shape'], dtype=np.int8); t = []
    for k in range(n + 50):
        it.set_tensor(i['index'], x); a = time.perf_counter(); it.invoke(); t.append(time.perf_counter() - a)
    return float(np.median(t[50:]) * 1e3)


def mcnemar(ok_a, ok_b):
    a, b = int(np.sum(ok_a & ~ok_b)), int(np.sum(~ok_a & ok_b)); return float(binomtest(a, a + b).pvalue) if a + b else 1.0
