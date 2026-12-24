# s09 - Objectives E + H: lineage B3-0..B3-7 on ONE protocol, and duty-cycle table with explicit units.
# Every model is re-evaluated here on (a) the same 5645-clip test set, (b) the MATCHED stream (s03 features
# F_m, S1 scoring) using 11-class P(marvin) as a stand-alone detector (the Week-1/2 protocol).
# Latency sources are labelled: measured (device, user-reported) vs ESTIMATE (MACs / 12.07 M MAC/s).
import os, json
import numpy as np, pandas as pd

MAC_RATE = 5.313e6 / 0.440
T_FEAT = 28.9
MEAS = {'deployment/model_b3.tflite': 440.0}            # device-measured command latency (user-reported)
MODELS = [
    ('B3-0', 'plain CNN, original', 'models/b3_baseline_int8.tflite'),
    ('B3-0*', 'plain CNN, re-export ("fixed")', 'models/b3_baseline_int8_fixed.tflite'),
    ('B3-1', 'plain CNN + Week-2 data fixes', 'models/b3_baseline_int8_w2.tflite'),
    ('B3-3', 'DS-CNN64 s(2,4) PTQ - SELECTED', 'deployment/model_b3.tflite'),
    ('B3-3 alt', 'DS-CNN64 s(2,2) PTQ', 'deployment/week2_person_c/model_b3_ds64_s22.tflite'),
    ('B3-3 alt', 'DS-CNN32 s(2,2) PTQ', 'deployment/week2_person_c/model_b3_ds32_s22.tflite'),
    ('B3-6 (wk3)', 'DS-CNN32 KD from 82% teacher', 'week3/models/ds32_s24_distilled_int8.tflite'),
]
for tag, desc, p in globals().get('EXTRA_LINEAGE', []):
    MODELS.append((tag, desc, p))

rows = []
for tag, desc, rel in MODELS:
    path = rel if rel.startswith('/') else f'{ROOT}/{rel}'
    if not os.path.exists(path): print('missing', path); continue
    lt = tflite_layer_table(path); macs = int(lt.MACs.sum())
    acc = float(np.mean(tflite_probs(path, X_test[..., 0]).argmax(1) == y_test))
    pm = tflite_probs(path, F_m)[:, 2]
    st = {}
    for name, thr, avg, refr in [('thr0.5_avg1_ref1', 0.5, 1, 1.0), ('thr0.95_avg3_ref1', 0.95, 3, 1.0)]:
        m, *_ = score_s1(episodes_from_scores(t_end_m, smooth(pm, avg), thr, refr), iv_m, AUD_m)
        st[name] = m
    lat_src = 'measured' if rel in MEAS else 'ESTIMATE'
    lat = MEAS.get(rel, macs / MAC_RATE * 1000)
    rows.append(dict(step=tag, model=desc, file=rel, flash_KB=round(os.path.getsize(path) / 1024, 2),
                     params=int(lt.params.sum()), MACs_M=round(macs / 1e6, 3), test_acc=round(acc * 100, 2),
                     stream_TP_thr05=st['thr0.5_avg1_ref1']['TP'], stream_FP_thr05=st['thr0.5_avg1_ref1']['FP'],
                     stream_TP_thr095avg3=st['thr0.95_avg3_ref1']['TP'], stream_FP_thr095avg3=st['thr0.95_avg3_ref1']['FP'],
                     cmd_latency_ms=round(lat, 1), latency_source=lat_src,
                     duty_every_hop_pct=round((T_FEAT + lat) / 250 * 100, 1),
                     duty_every_hop_inference_only_pct=round(lat / 250 * 100, 1)))
L = pd.DataFrame(rows); L.to_csv(f'{RES}/H1_lineage_models.csv', index=False)
print(L.drop(columns=['file']).to_string(index=False))

# ---------------- E: duty table -------------------------------------------------------------------
T_WAKE = 0.360e6 / MAC_RATE * 1000
E = [
    dict(config='Old Week-2 notebook value', quantity='T_CMD = 5.31/12', value='0.4425', unit='SECONDS (was labelled ms)',
         source='bug: 5.31 M MAC / 12 M MAC/s = 0.4425 s = 442.5 ms, matches device 440 ms'),
    dict(config='B3-0 command model every hop (user-reported)', quantity='duty incl. features', value='474', unit='% of 250 ms hop', source='reported baseline'),
    dict(config='B3-0 command model every hop (user-reported)', quantity='duty inference only', value='462', unit='% of 250 ms hop', source='reported -> 1155 ms/invoke'),
    dict(config='B3-0 every hop, MAC model', quantity='duty incl. features', value=f'{(T_FEAT + 13.857e6 / MAC_RATE * 1000) / 2.5:.0f}', unit='% of hop', source='ESTIMATE (13.857 M MAC) - cross-checks 474%'),
    dict(config='B3-3 selected every hop', quantity='duty incl. features', value=f'{(T_FEAT + 440) / 2.5:.1f}', unit='% of hop', source='measured inputs (28.9 + 440 ms)'),
    dict(config='B3-3 selected every hop', quantity='duty inference only', value=f'{440 / 2.5:.1f}', unit='% of hop', source='measured input'),
    dict(config='Wake-only idle (features + DS-CNN16 every hop)', quantity='duty', value=f'{(T_FEAT + T_WAKE) / 2.5:.1f}', unit='% of hop', source='28.9 measured + 29.8 ESTIMATE'),
    dict(config='Gated idle (gate closed: features only)', quantity='duty', value=f'{T_FEAT / 2.5:.1f}', unit='% of hop', source='measured input'),
    dict(config='Hop containing one command invoke', quantity='busy time', value=f'{T_FEAT + 440:.1f}', unit='ms per 250 ms hop', source='>250 ms: needs ring buffer (s08)'),
]
if 'op' in globals() and op is not None:
    E.append(dict(config=f"Cascade at chosen operating point ({op['frontend']}, gate {op['gate_db']}, thr_w {op['thr_wake']}, {op['policy']})",
                  quantity='average duty over 1200 s stream', value=f"{op['duty_est'] * 100:.1f}", unit='% of real time', source='host sim, measured+estimated costs'))
    E.append(dict(config='same', quantity='average inference-only duty', value=f"{op['duty_inference_est'] * 100:.1f}", unit='% of real time', source='host sim'))
E = pd.DataFrame(E); E.to_csv(f'{RES}/E1_duty_table.csv', index=False)
print('\n' + E.to_string(index=False))
