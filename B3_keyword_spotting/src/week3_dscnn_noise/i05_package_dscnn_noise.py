# Names: 'cmd v2' / cmd_v2 = DS-CNN64-noise, 'wake v2' / wake_v2 = wake DS-CNN16-noise (the Week 2 models retrained with noise).
# i05 - Package v2 deploy folders into AI624_TrackB_B3/B3_Deploy_v2 (new folder; B3_Deploy and PersonC_Final are only READ).
#   b3_v2_recommended : best (wake, command) pair on the VALIDATION stream (i04), its validation-chosen operating point
#   b3_v2_safe        : the original measured models (old wake + model_b3) with the validation-chosen point + new wake rule
# The sketch is B3_Deploy's sketch plus the B3_WAKE_CONSEC rule; the result is checked against the local file hash.
import os, json, time, hashlib, shutil, zipfile
import numpy as np, pandas as pd, tensorflow as tf

SRC = f'{ROOT}/B3_Deploy/b3_candidate_qat'                       # read only
OUT = f'{ROOT}/B3_Deploy_v2'
assert not os.path.exists(OUT) or not os.listdir(OUT), 'B3_Deploy_v2 exists and is not empty - refusing to overwrite'
os.makedirs(OUT, exist_ok=True)
ino = open(f'{SRC}/b3_cascade/b3_cascade.ino').read()
EDITS = [
    ('#include "b3_config.h"\n#include "model_wake.h"',
     '#include "b3_config.h"\n#ifndef B3_WAKE_CONSEC\n#define B3_WAKE_CONSEC 1              // wake fires after this many consecutive hops with p(marvin) >= threshold\n#endif\n#include "model_wake.h"'),
    ('      const float p = prob(g_wake, kWakeMarvin);\n      if (p >= B3_THR_WAKE) {\n        g_mode = WAIT_CMD; s_wakes++;',
     '      const float p = prob(g_wake, kWakeMarvin);\n      g_wake_hits = (p >= B3_THR_WAKE) ? g_wake_hits + 1 : 0;\n      if (g_wake_hits >= B3_WAKE_CONSEC) {\n        g_wake_hits = 0;\n        g_mode = WAIT_CMD; s_wakes++;'),
    ('    } else if (hop_db >= B3_GATE_DB) {\n      s_gate_open++;\n    }',
     '    } else {\n      g_wake_hits = 0;                                             // gate closed or refractory: start counting again\n      if (hop_db >= B3_GATE_DB) s_gate_open++;\n    }'),
    ('static float g_wake_p = 0.0f;', 'static float g_wake_p = 0.0f;\nstatic int g_wake_hits = 0;'),
    ('  Serial.print(" thr_cmd="); Serial.println(B3_THR_CMD, 2);',
     '  Serial.print(" thr_cmd="); Serial.print(B3_THR_CMD, 2);\n  Serial.print(" wake_consec="); Serial.println(B3_WAKE_CONSEC);'),
]
for a, b in EDITS:
    assert ino.count(a) == 1, a[:50]; ino = ino.replace(a, b)
ino_sha = hashlib.sha256(ino.encode()).hexdigest()
assert ino_sha == '840be440d80abcbc15c9a2a06cabbc03d48d2c02247cb8bb53fb729aefd74ca3', ino_sha
print('sketch v2 built, sha256 matches the reviewed local copy')

S = pd.read_csv(f'{UPD}/results/I4_streams_summary.csv'); OPS = json.load(open(f'{UPD}/results/I4_best_ops.json'))
CLIP = pd.read_csv(f'{UPD}/results/I2_cmd_clip_metrics.csv'); WCLIP = pd.read_csv(f'{UPD}/results/I2_wake_clip_metrics.csv')
WAKES = {'wake old': f'{ROOT}/deployment/week2_person_c/model_b3_wake.tflite', 'wake v2': f'{UPD}/models/wake_v2_int8.tflite'}
CMDS = {'model_b3': f'{ROOT}/deployment/model_b3.tflite', 'candidate_qat': f'{PCF}/deployment/candidate_b3_5/model_b3_candidate.tflite',
        'cmd v2': f'{UPD}/models/cmd_v2_int8.tflite'}
CLIPNAME = {'model_b3': 'model_b3 (deployed)', 'candidate_qat': 'candidate_b3_5 (QAT)', 'cmd v2': 'cmd v2'}
WNAME = {'wake old': 'wake deployed', 'wake v2': 'wake v2'}
best = S.sort_values(['val_correct', 'val_false'], ascending=[False, True]).iloc[0]
PICK = {'b3_v2_recommended': (best.wake, best.cmd)}     # fallback = the existing B3_Deploy folders (unchanged)
print('picked on the VALIDATION stream:', PICK)
G = np.load(f'{UPD}/deployment/b3_pipeline/golden_vectors.npz')


class Runner:
    def __init__(s, path):
        s.itp = tf.lite.Interpreter(model_path=path); s.itp.allocate_tensors()
        s.i, s.o = s.itp.get_input_details()[0], s.itp.get_output_details()[0]
        s.isc, s.izp = s.i['quantization']; s.osc, s.ozp = s.o['quantization']
        s.ops = sorted({d['op_name'] for d in s.itp._get_ops_details()} - {'DELEGATE'})
    def q(s, raw):
        return np.clip(np.round(np.minimum(raw.astype(np.float32) * (10.0 / 256.0), 26.0) / s.isc) + s.izp, -128, 127).astype(np.int8)
    def run(s, qin):
        s.itp.set_tensor(s.i['index'], qin.reshape(s.i['shape'])); s.itp.invoke(); return s.itp.get_tensor(s.o['index'])[0].copy()


def c_array(path, sym, r):
    b = open(path, 'rb').read(); sha = hashlib.sha256(b).hexdigest()
    out = [f'// {os.path.basename(path)} | {len(b)} bytes | sha256 {sha}',
           f'// INT8 input scale {r.isc:.8f} zero point {r.izp} | output scale {r.osc:.8f} zero point {r.ozp}',
           f'// TFLite ops: {", ".join(r.ops)}', '#pragma once', '#include <stdint.h>', f'alignas(16) const unsigned char {sym}[] = {{']
    for i in range(0, len(b), 12):
        out.append('  ' + ', '.join(f'0x{x:02x}' for x in b[i:i + 12]) + ',')
    return '\n'.join(out + ['};', f'const unsigned int {sym}_len = {len(b)};', '']), sha, len(b)


def carr(ctype, name, arr, per=20):
    v = np.asarray(arr).ravel(); s = [f'const {ctype} {name}[{len(v)}] = {{']
    for i in range(0, len(v), per):
        s.append('  ' + ', '.join(str(int(x)) for x in v[i:i + per]) + ',')
    return '\n'.join(s + ['};', ''])


RESOLVER = {'CONV_2D', 'DEPTHWISE_CONV_2D', 'AVERAGE_POOL_2D', 'MAX_POOL_2D', 'RESHAPE', 'FULLY_CONNECTED', 'SOFTMAX', 'QUANTIZE', 'DEQUANTIZE'}
manifest = {}
for folder, (wk, ck) in PICK.items():
    D = f'{OUT}/{folder}'; SK = f'{D}/b3_cascade'; HO = f'{D}/host'; os.makedirs(SK); os.makedirs(HO)
    wr, cr = Runner(WAKES[wk]), Runner(CMDS[ck])
    assert not (set(wr.ops + cr.ops) - RESOLVER), set(wr.ops + cr.ops) - RESOLVER
    wake_h, wsha, wlen = c_array(WAKES[wk], 'g_wake_model', wr); cmd_h, csha, clen = c_array(CMDS[ck], 'g_cmd_model', cr)
    w_in = wr.q(G['wake_raw']); w_out = wr.run(w_in); c_in = cr.q(G['cmd_raw']); c_out = cr.run(c_in)
    gold = ('// Host reference vectors for the on-board self-test (i05). Frontend from a FRESH state, training settings.\n#pragma once\n#include <stdint.h>\n'
            + carr('int16_t', 'g_gold_wake_audio', G['wake_audio']) + carr('uint16_t', 'g_gold_wake_frames', G['wake_raw'])
            + carr('int8_t', 'g_gold_wake_input', w_in) + carr('int8_t', 'g_gold_wake_output', w_out)
            + carr('int8_t', 'g_gold_cmd_input', c_in) + carr('int8_t', 'g_gold_cmd_output', c_out))
    op = OPS[f'{wk}|{ck}']; gate = -200.0 if op['gate'] is None else op['gate']; dk = int(round(op['D'] / 0.25))
    name = f'{wk} + {ck}'
    config = f'''#pragma once
// b3_config.h - generated {time.strftime("%Y-%m-%d %H:%M")} by PersonC_Update/scripts/i05_package_v2.py
#define B3_MODEL_NAME "{name}"
// Operating point chosen on the VALIDATION stream (PersonC_Update i03/i04), continuous frontend.
#define B3_GATE_DB ({gate:.1f}f)        // hop RMS in dBFS below which the wake model is skipped (-200 = gate off)
#define B3_THR_WAKE ({op['thr_w']:.2f}f)       // p(marvin) from the wake model
#define B3_WAKE_CONSEC ({op['consec']})            // NEW: consecutive hops with p >= threshold before a wake (1 = old rule)
#define B3_REFRACTORY_S ({op['refr']:.2f}f)   // no new wake for this long after a wake
#define B3_DELAY_HOPS ({dk})             // command window ends {dk} x 250 ms = {op['D']:.2f} s after the wake window
#define B3_THR_CMD ({op['thr_c']:.2f}f)        // minimum command probability to send
// Memory: same model architectures as before (model_b3 used 38.9 KB of arena on the device).
#define B3_WAKE_ARENA (16 * 1024)
#define B3_CMD_ARENA (60 * 1024)
#define B3_PDM_GAIN 20
#define B3_USE_BLE 1                  // set 0 if the ArduinoBLE library is not installed (USB serial only)
#define B3_SELFTEST 1
#define B3_STAT_PERIOD_S 10
#define B3_TFLM_NEW_API 0             // 0 = Harvard_TinyMLx 1.2.4-Alpha; 1 = newer Arduino_TensorFlowLite
'''
    r = S[(S.wake == wk) & (S.cmd == ck)].iloc[0]
    c_clip = CLIP[CLIP.model == CLIPNAME[ck]].set_index('set').acc; w_clip = WCLIP[WCLIP.model == WNAME[wk]].set_index('set')
    exp = f'''# Expected results: {name}

Host results only (Colab, INT8 TFLite). Nothing here was measured on the board.

| Clip-level (INT8) | Value |
|---|---|
| Command accuracy, clean test (5645 clips) | {100 * c_clip['test_clean']:.2f} % |
| Command accuracy, noisy test (same clips + held-out noise, 0-15 dB) | {100 * c_clip['test_noisy']:.2f} % |
| Wake: marvin recall at 1 % false accepts, clean / noisy test | {100 * w_clip.loc['test_clean', 'recall@FA0.01']:.1f} % / {100 * w_clip.loc['test_noisy', 'recall@FA0.01']:.1f} % |

| Full pipeline (operating point chosen on the validation stream) | Validation stream (60 events) | MLPerf test stream (50 events) |
|---|---|---|
| Correct commands | {int(r.val_correct)} | {int(r.test_correct)} |
| Wrong / false commands | {int(r.val_false)} | {int(r.test_false)} |
| Marvins woken | {int(r.val_wake_ok)} | {int(r.test_wake_ok)} |
| False wakes | {int(r.val_wake_false)} | {int(r.test_wake_false)} |
| Average duty (ESTIMATE) | - | {100 * r.test_duty:.1f} % |

Operating point: gate {gate:.0f} dBFS, wake threshold {op['thr_w']}, {op['consec']} consecutive hop(s), refractory {op['refr']} s,
command window {op['D']} s after the wake, command threshold {op['thr_c']}.
Self-test host p(marvin) on the golden window: {(float(w_out[0]) - float(wr.ozp)) * float(wr.osc):.3f}.
'''
    files = {f'{SK}/b3_cascade.ino': ino, f'{SK}/b3_config.h': config, f'{SK}/model_wake.h': wake_h, f'{SK}/model_cmd.h': cmd_h,
             f'{SK}/golden_vectors.h': gold, f'{D}/EXPECTED_RESULTS.md': exp}
    for p, txt in files.items():
        open(p, 'w').write(txt)
    for fn in ['README.md']:
        shutil.copyfile(f'{SRC}/{fn}', f'{D}/{fn}')
    for fn in ['b3_serial_logger.py', 'sim2d.py', 'sim2d_README.md']:
        shutil.copyfile(f'{SRC}/host/{fn}', f'{HO}/{fn}')
    card = dict(folder=folder, wake=wk, cmd=ck, wake_tflite=WAKES[wk].replace(ROOT + '/', ''), wake_sha256=wsha, wake_bytes=wlen, wake_ops=wr.ops,
                cmd_tflite=CMDS[ck].replace(ROOT + '/', ''), cmd_sha256=csha, cmd_bytes=clen, cmd_ops=cr.ops, operating_point=op,
                status='host-validated; NOT compiled or flashed by Person C', built=time.strftime('%Y-%m-%d %H:%M'))
    json.dump(card, open(f'{D}/MODEL_CARD.json', 'w'), indent=2); manifest[folder] = card
    for p, txt in files.items():
        assert open(p).read() == txt
    zp = f'{OUT}/{folder}.zip'
    with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as z:
        for r_, _, fs in os.walk(D):
            for f_ in fs:
                full = os.path.join(r_, f_); z.write(full, os.path.relpath(full, OUT))
    with zipfile.ZipFile(zp) as z:
        assert z.testzip() is None
    print(f'{folder}: {name} | wake {wlen} B, cmd {clen} B | ops {sorted(set(wr.ops + cr.ops))} | {zp.split("/")[-1]} OK')
json.dump(manifest, open(f'{OUT}/MANIFEST.json', 'w'), indent=2)
print(sorted(os.listdir(OUT)))
