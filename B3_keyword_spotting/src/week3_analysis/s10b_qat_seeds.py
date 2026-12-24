# s10b - QAT vs same-fine-tune+PTQ control over 3 seeds (42, 1, 2), paired McNemar against the deployed model
# and QAT vs control (same seed). Same 5645-clip test set, same PTQ calibration.
import json, os
import numpy as np, pandas as pd
from scipy.stats import binomtest

sel_ok = P_sel.argmax(1) == y_test
rows = []
for seed in [42, 1, 2]:
    sfx = '' if seed == 42 else f'_seed{seed}'
    js = f'{RES}/D2_qat_vs_ptq{sfx}.json'
    if not os.path.exists(js): print('missing', js); continue
    q = json.load(open(js))
    ok = {}
    for arm, f in [('QAT', f'{MOD}/ds64_s24_qat_int8{sfx}.tflite'), ('FT+PTQ', f'{MOD}/ds64_s24_ft_ptq_int8{sfx}.tflite')]:
        ok[arm] = tflite_probs(f, X_test[..., 0]).argmax(1) == y_test
        b, c = int(np.sum(ok[arm] & ~sel_ok)), int(np.sum(~ok[arm] & sel_ok))
        rows.append(dict(seed=seed, arm=arm, int8_test=ok[arm].mean(), val_best=q['QAT' if arm == 'QAT' else 'FT+PTQ control']['val_best'],
                         better_than_sel=b, worse_than_sel=c, p_vs_selected=binomtest(b, b + c, 0.5).pvalue,
                         flash_B=os.path.getsize(f)))
    b, c = int(np.sum(ok['QAT'] & ~ok['FT+PTQ'])), int(np.sum(~ok['QAT'] & ok['FT+PTQ']))
    rows.append(dict(seed=seed, arm='QAT vs FT+PTQ (paired)', better_than_sel=b, worse_than_sel=c, p_vs_selected=binomtest(b, b + c, 0.5).pvalue))
S = pd.DataFrame(rows); S.to_csv(f'{RES}/D7_qat_seed_repeats.csv', index=False)
print(S.round(4).to_string(index=False))
agg = S[S.arm.isin(['QAT', 'FT+PTQ'])].groupby('arm').int8_test.agg(['mean', 'std', 'min', 'max', 'count'])
print('\nINT8 test accuracy over seeds (%):\n', (agg[['mean', 'std', 'min', 'max']] * 100).round(2).assign(n=agg['count']).to_string())
print(f'deployed selected: {sel_ok.mean()*100:.2f}%')
