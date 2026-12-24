# s10 - Objective D (part 2): bring the QAT job results into the common protocol.
#  - reopen D2_qat_vs_ptq.json; paired exact McNemar vs the deployed model on the same 5645 test clips
#  - stream/cascade: same cascade operating point as s07 for QAT / FT+PTQ models
#  - per-layer tables (Objective F) for the compressed candidates
import json, os
import numpy as np, pandas as pd
from scipy.stats import binomtest

q = json.load(open(f'{RES}/D2_qat_vs_ptq.json'))
print('QAT config:', q['config'])
for k in ['QAT', 'FT+PTQ control']:
    v = q[k]; print(f"{k}: val before {v['val_before']:.4f} -> best {v['val_best']:.4f} | curve {np.round(v['val_curve'], 4).tolist()} | "
                    f"INT8 test {v['int8_test']:.4f} | {v['flash_bytes']} B | train {v['train_s']} s" + (f" | quant-wrapped layers {v.get('n_quant_wrapped_layers')}" if k == 'QAT' else ''))

NEW = {'DS-CNN64 QAT (from deployed weights)': f'{MOD}/ds64_s24_qat_int8.tflite',
       'DS-CNN64 FT+PTQ control': f'{MOD}/ds64_s24_ft_ptq_int8.tflite',
       'DS-CNN64 re-PTQ of dequantised copy': f'{MOD}/ds64_s24_reptq_check.tflite'}
sel_ok = P_sel.argmax(1) == y_test
rows = []
for name, p in NEW.items():
    ok = tflite_probs(p, X_test[..., 0]).argmax(1) == y_test
    b, c = int(np.sum(ok & ~sel_ok)), int(np.sum(~ok & sel_ok))
    lt = tflite_layer_table(p)
    rows.append(dict(model=name, int8_test=ok.mean(), flash_KB=os.path.getsize(p) / 1024, params=int(lt.params.sum()),
                     MACs_M=lt.MACs.sum() / 1e6, ops=sorted(set(lt.op) - {'DELEGATE'}), right_where_sel_wrong=b, wrong_where_sel_right=c,
                     mcnemar_exact_p=binomtest(b, b + c, 0.5).pvalue if b + c else 1.0))
M = pd.DataFrame(rows); M.to_csv(f'{RES}/D5_qat_mcnemar.csv', index=False)
print(M.round(4).to_string(index=False))

# cascade at the s07 operating point (same wake stage, same rule)
fe = op['frontend']; cr = []
for name, p in NEW.items():
    if name.startswith('DS-CNN64 re-PTQ'): continue
    for f2 in ['reset', 'cont']:
        PC[(name, f2)] = tflite_probs(p, FEATS[f2])
    m = simulate(PW[fe], PC[(name, fe)], op['gate_db'], op['thr_wake'], op['refractory_s'], op['policy'], op['thr_cmd'],
                 D=op['delay_s'] or 1.0, t_cmd=5.313e6 / MAC_RATE * 1000)
    cr.append(dict(candidate=name, at='selected-model operating point', t_cmd_ms=440.0, t_cmd_source='same graph as selected (MACs identical)', **m))
CR2 = pd.DataFrame(cr); CR2.to_csv(f'{RES}/D6_qat_in_cascade.csv', index=False)
print(CR2[['candidate', 'e2e_recall', 'e2e_precision', 'cmd_correct', 'false_cmds', 'duty_est']].round(3).to_string(index=False))

# Objective F: per-layer tables of the compressed candidates
os.makedirs(f'{RES}/per_layer', exist_ok=True)
for tag, p in [('DS-CNN40_KD_seed42', f'{MOD}/ds40_s24_kd85_int8.tflite'), ('DS-CNN64_QAT', f'{MOD}/ds64_s24_qat_int8.tflite')]:
    lt = tflite_layer_table(p); lt = lt[lt.op != 'DELEGATE']; lt.to_csv(f'{RES}/per_layer/{tag}.csv', index=False)
    print(f'\n== {tag}: params {int(lt.params.sum()):,} | MACs {lt.MACs.sum()/1e6:.3f} M | peak act pair {lt.act_pair_bytes.max()/1024:.2f} KB')
    print(lt[['op', 'kernel', 'input_shape', 'output_shape', 'params', 'MACs', 'act_pair_bytes']].to_string(index=False))
