# fc_fix - the TFLite Micro in Harvard_TinyMLx 1.2.4-Alpha supports ONE weight scale per FULLY_CONNECTED layer. It reads scale[0] (micro_allocator.cpp:514)
# and ignores the others, while the newer TFLite converter writes one scale per output class. Host and board then compute different class scores.
#   fix(src, dst)          : same model, final layer re-quantised to one shared scale (all other layers byte-identical)
#   as_on_board(src, dst)  : what the old library really computes, as a TFLite file, so the damage can be measured on the host
import numpy as np
from tensorflow.lite.tools import flatbuffer_utils as fu
from tensorflow.lite.python import schema_py_generated as schema


def _edit(src, dst, shared):
    m = fu.read_model(src); g = m.subgraphs[0]; n = 0
    for op in g.operators:
        c = m.operatorCodes[op.opcodeIndex]
        if max(c.builtinCode, c.deprecatedBuiltinCode) != schema.BuiltinOperator.FULLY_CONNECTED: continue
        w, b = g.tensors[op.inputs[1]], g.tensors[op.inputs[2]]; s = np.array(w.quantization.scale, np.float64)
        if len(s) == 1: continue
        n = len(s); assert w.quantization.quantizedDimension == 0 and w.shape[0] == n and not np.any(w.quantization.zeroPoint)
        t = s.max() if shared else s[0]; sin = g.tensors[op.inputs[0]].quantization.scale[0]
        if shared:
            W = np.frombuffer(bytes(bytearray(m.buffers[w.buffer].data)), np.int8).reshape(n, -1); B = np.frombuffer(bytes(bytearray(m.buffers[b.buffer].data)), np.int32)
            m.buffers[w.buffer].data = np.frombuffer(np.clip(np.round(W * (s / t)[:, None]), -127, 127).astype(np.int8).tobytes(), np.uint8)
            m.buffers[b.buffer].data = np.frombuffer(np.round(B * (s / t)).astype(np.int32).tobytes(), np.uint8)
        for q, v in ((w.quantization, t), (b.quantization, t * sin)): q.scale = np.array([v], np.float32); q.zeroPoint = np.array([0], np.int64); q.quantizedDimension = 0
    fu.write_model(m, dst); return n
fix = lambda s, d: _edit(s, d, True)
as_on_board = lambda s, d: _edit(s, d, False)
