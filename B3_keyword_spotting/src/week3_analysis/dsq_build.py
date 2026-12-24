# dsq_build - rebuild an FP32 Keras model from an INT8 DS-CNN TFLite file.
# BatchNorm is already folded into each conv's bias in the TFLite graph, so the rebuilt model is
# Conv(+bias)+ReLU blocks. Weights are dequantised exactly: w = (q - zp) * scale (per channel),
# b = q_b * scale_b. Works with keras (v3) or tf_keras (v2, for TF-MOT QAT): pass the module as K.
import numpy as np


def build_folded(K, width=64, stride=(2, 4), n_blocks=4, n_cls=11, batch=None):
    L = K.layers
    x = K.Input((49, 40, 1), batch_size=batch)
    h = L.Conv2D(width, (10, 4), strides=stride, padding='same', use_bias=True, activation='relu', name='conv0')(x)
    for i in range(n_blocks):
        h = L.DepthwiseConv2D((3, 3), padding='same', use_bias=True, activation='relu', name=f'dw{i+1}')(h)
        h = L.Conv2D(width, 1, use_bias=True, activation='relu', name=f'pw{i+1}')(h)
    h = L.AveragePooling2D((h.shape[1], h.shape[2]), name='avgpool')(h)
    h = L.Reshape((width,), name='flatten')(h)
    y = L.Dense(n_cls, activation='softmax', name='fc')(h)
    return K.Model(x, y)


def tflite_float_weights(path, tf):
    itp = tf.lite.Interpreter(model_path=path); itp.allocate_tensors()
    T = {t['index']: t for t in itp.get_tensor_details()}
    def deq(i):
        t = T[i]; q = itp.get_tensor(i).astype(np.float32)
        qp = t['quantization_parameters']; s, z = qp['scales'], qp['zero_points']
        if len(s) == 0:
            return q
        ax = qp['quantized_dimension']
        shp = [1] * q.ndim
        if len(s) > 1: shp[ax] = -1
        return (q - z.reshape(shp).astype(np.float32)) * s.reshape(shp).astype(np.float32)
    out = []
    for op in itp._get_ops_details():
        n = op['op_name']; ins = op['inputs']
        if n == 'CONV_2D':
            w = deq(ins[1]).transpose(1, 2, 3, 0)          # [O,kh,kw,I] -> [kh,kw,I,O]
            out.append(('conv', w, deq(ins[2])))
        elif n == 'DEPTHWISE_CONV_2D':
            w = deq(ins[1]).transpose(1, 2, 3, 0)          # [1,kh,kw,C] -> [kh,kw,C,1]
            out.append(('dw', w, deq(ins[2])))
        elif n == 'FULLY_CONNECTED':
            out.append(('fc', deq(ins[1]).T, deq(ins[2])))  # [O,I] -> [I,O]
    return out


def load_folded(model, wlist):
    layers = [l for l in model.layers if l.get_weights()]
    assert len(layers) == len(wlist), (len(layers), len(wlist))
    for l, (_, w, b) in zip(layers, wlist):
        assert l.get_weights()[0].shape == w.shape, (l.name, l.get_weights()[0].shape, w.shape)
        l.set_weights([w, b])
    return model
