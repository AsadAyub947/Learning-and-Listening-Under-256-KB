# Names: 'cmd v2' / cmd_v2 = DS-CNN64-noise, 'wake v2' / wake_v2 = wake DS-CNN16-noise (the Week 2 models retrained with noise).
# package_final - builds AI624_TrackB_B3/B3_Final_Demo (new folder) from the final noise-trained pruned model + wake v2. Everything else is only READ.
# Operating point: full grid of i04, the exact final rule of i04c (validation false <= 2; within 1 correct of the best prefer 2 hops, higher thr_cmd, higher thr_wake).
import os, sys, json, time, hashlib, shutil, zipfile, itertools
sys.path.insert(0, '/content/drive/MyDrive/AI624_TrackB_B3/PersonC_TNN/scripts')
import numpy as np, pandas as pd, tensorflow as tf
from fc_fix import fix, fu                                              # the board's library supports one scale in the final layer
from concurrent.futures import ProcessPoolExecutor
ROOT = '/content/drive/MyDrive/AI624_TrackB_B3'; UPD, PCF, TNN = f'{ROOT}/PersonC_Update', f'{ROOT}/PersonC_Final', f'{ROOT}/PersonC_TNN'
OUT = f'{ROOT}/B3_Final_Demo'; SRC = f'{ROOT}/B3_Deploy_v2/b3_v2_recommended'; NAME = 'sel_noise_kd#s3'; LABEL = 'TC-ResNet k5 pruned 75% noise-trained'
ORIG = {'wake_v2': f'{UPD}/models/wake_v2_int8.tflite', 'final': f'{TNN}/noise/selected/{NAME}_int8.tflite', 'cmd_v2': f'{UPD}/models/cmd_v2_int8.tflite'}
WAKE, CMD, CMD2 = [f'/content/fixed/{k}_int8_fixed.tflite' for k in ('wake_v2', 'final', 'cmd_v2')]
src = open(f'{UPD}/scripts/i04_eval_streams.py').read(); exec(src[:src.index('STREAMS = ')], globals())
KEYS = ['gate', 'thr_w', 'consec', 'refr', 'D', 'thr_c']
GRID = list(itertools.product([None, -45.0, -40.0, -35.0], [0.5, 0.6, 0.7, 0.8, 0.9, 0.95], [1, 2], [1.5, 2.0, 2.5], [0.75, 1.0, 1.25, 1.5], [0.5, 0.6, 0.7, 0.8, 0.9]))
def part(a): S, w, c, g = a; return [dict(zip(KEYS, x), **simulate(S, w, c, *x, t_cmd=116.0)) for x in g]


class Runner:
    def __init__(s, path):
        s.itp = tf.lite.Interpreter(model_path=path); s.itp.allocate_tensors(); s.i, s.o = s.itp.get_input_details()[0], s.itp.get_output_details()[0]
        s.isc, s.izp = s.i['quantization']; s.osc, s.ozp = s.o['quantization']; s.ops = sorted({d['op_name'] for d in s.itp._get_ops_details()} - {'DELEGATE'})
        g = fu.read_model(path).subgraphs[0]; s.fc_scales = [len(g.tensors[o.inputs[1]].quantization.scale) for o in g.operators if len(o.inputs) == 3][-1]
    def q(s, raw): return np.clip(np.round(np.minimum(raw.astype(np.float32) * (10.0 / 256.0), 26.0) / s.isc) + s.izp, -128, 127).astype(np.int8)
    def run(s, q): s.itp.set_tensor(s.i['index'], q.reshape(s.i['shape'])); s.itp.invoke(); return s.itp.get_tensor(s.o['index'])[0].copy()


def c_array(path, sym, r):
    b = open(path, 'rb').read(); h = hashlib.sha256(b).hexdigest()
    out = [f'// {os.path.basename(path)} | {len(b)} bytes | sha256 {h}', f'// INT8 input scale {r.isc:.8f} zero point {r.izp} | output scale {r.osc:.8f} zero point {r.ozp}', f'// TFLite ops: {", ".join(r.ops)}',
           '#pragma once', '#include <stdint.h>', f'alignas(16) const unsigned char {sym}[] = {{'] + ['  ' + ', '.join(f'0x{x:02x}' for x in b[i:i + 12]) + ',' for i in range(0, len(b), 12)]
    return '\n'.join(out + ['};', f'const unsigned int {sym}_len = {len(b)};', '']), h, len(b)
def carr(ct, n, a): v = np.asarray(a).ravel(); return '\n'.join([f'const {ct} {n}[{len(v)}] = {{'] + ['  ' + ', '.join(str(int(x)) for x in v[i:i + 20]) + ',' for i in range(0, len(v), 20)] + ['};', ''])


if __name__ == '__main__':
    t0 = time.time(); os.makedirs('/content/fixed', exist_ok=True); [fix(ORIG[k], p) for k, p in zip(('wake_v2', 'final', 'cmd_v2'), (WAKE, CMD, CMD2))]
    if os.path.exists(OUT):                                        # only a folder made by this script may be rebuilt
        assert set(os.listdir(OUT)) <= {'1_final_model', '2_backup_v2', 'README.md', 'B3_FINAL_MODEL_REPORT.md'} and json.load(open(f'{OUT}/1_final_model/MODEL_CARD.json'))['name'] == LABEL; shutil.rmtree(OUT)
    wr, cr, c2 = Runner(WAKE), Runner(CMD), Runner(CMD2); print('ops wake', wr.ops, '| cmd', cr.ops, '| FC weight scales: wake', wr.fc_scales, 'new cmd', cr.fc_scales, 'cmd v2', c2.fc_scales)
    ST = {'val': load_stream(f'{UPD}/cache/I3_val_stream.wav', f'{UPD}/results/I3_val_stream_events.csv'), 'test': load_stream(f'{PCF}/results/cache/B_cascade_stream.wav', f'{PCF}/results/B0_inserted_commands.csv')}
    P = {(s, k): probs(p, S['W']) for s, S in ST.items() for k, p in dict(w=WAKE, c=CMD).items()}; [S.pop('W') for S in ST.values()]; print(f'streams ready {time.time()-t0:.0f}s')
    n = len(GRID) // 8 + 1
    with ProcessPoolExecutor(2) as ex: D = pd.DataFrame([r for o in ex.map(part, [(ST['val'], P[('val', 'w')], P[('val', 'c')], GRID[i:i + n]) for i in range(0, len(GRID), n)]) for r in o])
    ok = D[(D.false_cmds <= 2) & (D.duty_est <= 1)]; top = ok.cmd_correct.max()
    b = ok[ok.cmd_correct >= top - 1].sort_values(['consec', 'thr_c', 'thr_w', 'cmd_correct', 'false_cmds'], ascending=[False, False, False, False, True]).iloc[0]
    op = dict(gate=None if pd.isna(b.gate) else float(b.gate), thr_w=float(b.thr_w), consec=int(b.consec), refr=float(b.refr), D=float(b.D), thr_c=float(b.thr_c))
    R = {s: simulate(ST[s], P[(s, 'w')], P[(s, 'c')], **op, t_cmd=116.0, keep=True) for s in ST}
    print('OPERATING POINT', op, '| best validation correct with <= 2 false:', int(top))
    for s in R: m = R[s][0]; print(f"  {s}: {m['cmd_correct']}/{ST[s]['NE']} correct, {m['false_cmds']} false, wakes {m['wake_correct']} ok / {m['wake_false']} false, duty {100*m['duty_est']:.1f} % (ESTIMATE)")
    for nm, x in {'gate off': dict(op, gate=None), 'gate -45': dict(op, gate=-45.0), 'thr 0.7': dict(op, thr_c=0.7), 'thr 0.9': dict(op, thr_c=0.9)}.items():
        q = {s: simulate(ST[s], P[(s, 'w')], P[(s, 'c')], **x, t_cmd=116.0) for s in ST}; print(f'  variant {nm}: ' + ' | '.join(f"{s} {m['cmd_correct']}/{m['false_cmds']} wakes {m['wake_correct']}/{m['wake_false']} duty {100*m['duty_est']:.0f}%" for s, m in q.items()))
    v2 = simulate(ST['test'], P[('test', 'w')], P[('test', 'c')], None, .5, 2, 1.5, 1.0, .7, t_cmd=116.0); print('  test at the unchanged v2 setting (0.7):', v2['cmd_correct'], '/', v2['false_cmds'])

    N = ['silence', 'unknown', 'marvin', 'left', 'right', 'up', 'down', 'go', 'stop', 'on', 'off']; z = np.load(f'{UPD}/cache/improve_feat_test_noisy.npz')
    sets = {'clean': (np.load(f'{ROOT}/features/X_test.npy')[..., 0].astype('float32'), np.load(f'{ROOT}/features/y_test.npy').astype(int)), 'noisy': (z['X'].astype('float32') * (26 / 255), z['Y'].astype(int))}; clip = {}
    for k, (X, y) in sets.items():
        p = probs(CMD, X); a = p.argmax(1); cf = p.max(1); kw = y >= 3; em = (a >= 3) & (cf >= op['thr_c']); C = np.zeros((11, 11), int); np.add.at(C, (y, a), 1)
        pr = np.diag(C) / np.maximum(C.sum(0), 1); rc = np.diag(C) / C.sum(1); clip[k] = dict(acc=float((a == y).mean()), macro_f1=float(np.mean(2 * pr * rc / np.maximum(pr + rc, 1e-9))), recall={n_: float(v) for n_, v in zip(N, rc)}, precision={n_: float(v) for n_, v in zip(N, pr)},
            command_words_sent_correct=float((em & (a == y))[kw].mean()), command_words_sent_wrong=float((em & (a != y))[kw].mean()), other_sent_wrong=float(em[~kw].mean()), confusion=C.tolist())
        print(f"{k}: acc {100*clip[k]['acc']:.2f} macro-F1 {clip[k]['macro_f1']:.4f} | at conf {op['thr_c']}: command words sent correctly {100*clip[k]['command_words_sent_correct']:.1f} %, wrongly {100*clip[k]['command_words_sent_wrong']:.1f} %; other sounds sent {100*clip[k]['other_sent_wrong']:.2f} %")
        print('   recall', {n_: round(100 * v, 1) for n_, v in clip[k]['recall'].items()})

    ino = open(f'{SRC}/b3_cascade/b3_cascade.ino').read(); assert hashlib.sha256(ino.encode()).hexdigest().startswith('840be440'), 'unexpected v2 sketch'
    HEAD = '// ----------------------------------- constants ---------------------------------------'; assert ino.count(HEAD) == 1
    ino = ino2 = ino.replace(HEAD, 'struct Net;                           // needed first: the Arduino builder puts function prototypes above the struct\n\n' + HEAD)
    for x, y_, cnt in [('MicroMutableOpResolver<9>', 'MicroMutableOpResolver<10>', 2), ('  g_resolver.AddDequantize();', '  g_resolver.AddDequantize();\n  g_resolver.AddAdd();                                              // residual connections of the temporal command model', 1),
        ('  Serial.print(",cmd_model="); Serial.println(B3_MODEL_NAME);', '  Serial.print(",cmd_model="); Serial.println(B3_MODEL_NAME);\n  Serial.print("LATENCY_CHECK,cmd_invoke_ms="); Serial.print(tc / 1000.0f, 2);\n  Serial.println(tc < 250000UL ? ",limit_ms=250,PASS" : ",limit_ms=250,FAIL");', 1),
        ('    const float since_window_end_ms = (g_written - e) / 16.0f + (micros() - g_last_cb_us) / 1000.0f;', '    noInterrupts(); const uint32_t w_now = g_written, cb_us = g_last_cb_us; interrupts();      // consistent copy (fixes rare 4294967 ms values)\n    const float since_window_end_ms = (w_now - e) / 16.0f + (int32_t)(micros() - cb_us) / 1000.0f;', 1),
        ('-> after a wake: ONE command-model invoke', '-> after a wake: ONE command-model invoke (pruned temporal TC-ResNet, 1.04 M MACs)', 1),
        ('// Written by Person C. NOT compiled or flashed by Person C - see README for the checklist.', '// Written by Person C. Compiled and run in a Cortex-M4 emulator by Person C, NOT flashed - see README.', 1)]:
        assert ino.count(x) == cnt, x[:60]; ino = ino.replace(x, y_)
    G = np.load(f'{UPD}/deployment/b3_pipeline/golden_vectors.npz'); wi, ci = wr.q(G['wake_raw']), cr.q(G['cmd_raw']); wo, co = wr.run(wi), cr.run(ci)
    def golden(wi, wo, ci, co): return '// Host reference vectors for the on-board self-test. Frontend from a FRESH state, training settings.\n#pragma once\n#include <stdint.h>\n' + carr('int16_t', 'g_gold_wake_audio', G['wake_audio']) + carr('uint16_t', 'g_gold_wake_frames', G['wake_raw']) + carr('int8_t', 'g_gold_wake_input', wi) + carr('int8_t', 'g_gold_wake_output', wo) + carr('int8_t', 'g_gold_cmd_input', ci) + carr('int8_t', 'g_gold_cmd_output', co)
    gold = golden(wi, wo, ci, co)
    gate = -200.0 if op['gate'] is None else op['gate']; dk = int(round(op['D'] / .25))
    cfg = f'''#pragma once
// b3_config.h - generated {time.strftime("%Y-%m-%d %H:%M")} by B3_TNN/scripts/package_final.py
#define B3_MODEL_NAME "wake v2 + {LABEL}"
// Operating point chosen on the VALIDATION stream only (at most 2 false commands in 20 min).
#define B3_GATE_DB ({gate:.1f}f)        // hop RMS in dBFS below which the wake model is skipped (-200 = gate off)
#define B3_THR_WAKE ({op['thr_w']:.2f}f)       // p(marvin) from the wake model
#define B3_WAKE_CONSEC ({op['consec']})            // consecutive hops with p >= threshold before a wake
#define B3_REFRACTORY_S ({op['refr']:.2f}f)   // no new wake for this long after a wake
#define B3_DELAY_HOPS ({dk})             // command window ends {dk} x 250 ms = {op['D']:.2f} s after the wake window
#define B3_THR_CMD ({op['thr_c']:.2f}f)        // minimum command probability to send. Lower = more commands sent, more false ones
#define B3_WAKE_ARENA (16 * 1024)
#define B3_CMD_ARENA (60 * 1024)
#define B3_PDM_GAIN 20
#define B3_USE_BLE 1                  // set 0 if the ArduinoBLE library is not installed (USB serial only)
#define B3_SELFTEST 1
#define B3_STAT_PERIOD_S 10
#define B3_TFLM_NEW_API 0             // 0 = Harvard_TinyMLx 1.2.4-Alpha; 1 = newer Arduino_TensorFlowLite
'''
    wh, ws, wl = c_array(WAKE, 'g_wake_model', wr); ch, cs, cl = c_array(CMD, 'g_cmd_model', cr)
    A = f'{OUT}/1_final_model'; [os.makedirs(f'{A}/{d}') for d in ('b3_cascade', 'host', 'models')]
    for f, t in {'b3_cascade.ino': ino, 'b3_config.h': cfg, 'model_wake.h': wh, 'model_cmd.h': ch, 'golden_vectors.h': gold}.items(): open(f'{A}/b3_cascade/{f}', 'w').write(t)
    for f in os.listdir(f'{SRC}/host'): shutil.copyfile(f'{SRC}/host/{f}', f'{A}/host/{f}')
    shutil.copyfile(WAKE, f'{A}/models/wake_v2_int8.tflite'); shutil.copyfile(CMD, f'{A}/models/command_final_int8.tflite'); shutil.copytree(SRC, f'{OUT}/2_backup_v2')
    B2 = f'{OUT}/2_backup_v2'; ci2 = c2.q(G['cmd_raw'])                # backup = v2 with the same final-layer fix; one-line compile fix in the sketch, settings unchanged
    for f, t in {'b3_cascade.ino': ino2, 'model_wake.h': wh, 'model_cmd.h': c_array(CMD2, 'g_cmd_model', c2)[0], 'golden_vectors.h': golden(wi, wo, ci2, c2.run(ci2))}.items(): open(f'{B2}/b3_cascade/{f}', 'w').write(t)
    os.remove(f'{B2}/README.md'); os.remove(f'{B2}/MODEL_CARD.json'); os.remove(f'{B2}/EXPECTED_RESULTS.md')
    card = dict(name=LABEL, wake_sha256=ws, wake_bytes=wl, cmd_sha256=cs, cmd_bytes=cl, cmd_ops=cr.ops, final_layer='re-quantised to one scale (fc_fix.py)', trained_model=f'{NAME} (sha256 {hashlib.sha256(open(ORIG["final"], "rb").read()).hexdigest()[:12]})', operating_point=op, stream={s: {k: float(v) for k, v in R[s][0].items()} for s in R}, clips=clip, built=time.strftime('%Y-%m-%d %H:%M'), status='HOST results; Nano latency NOT measured')
    json.dump(card, open(f'{A}/MODEL_CARD.json', 'w'), indent=1)
    V = '/content/verify'; os.makedirs(V, exist_ok=True); X, y = sets['noisy']; idx = np.random.default_rng(0).choice(len(y), 200, replace=False)      # material for the emulator test, not part of the package
    qi = np.stack([np.clip(np.round(X[i] / cr.isc) + cr.izp, -128, 127).astype(np.int8) for i in idx]); aud, _ = sf.read(f'{PCF}/results/cache/B_cascade_stream.wav', dtype='int16')
    qi2 = np.stack([np.clip(np.round(X[i] / c2.isc) + c2.izp, -128, 127).astype(np.int8) for i in idx])
    np.savez(f'{V}/verify.npz', qi=qi, qo=np.stack([cr.run(q) for q in qi]), qi2=qi2, qo2=np.stack([c2.run(q) for q in qi2]), y=y[idx], audio=aud); R['test'][1].to_csv(f'{V}/host_events.csv', index=False)
    print('PACKAGED', cl, 'B command,', wl, f'B wake | {time.time()-t0:.0f}s'); print(sorted(os.listdir(SRC)), sorted(os.listdir(f'{SRC}/host')))
