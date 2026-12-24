# s05b - Is the KD gain real? Repeat DS-CNN40 KD and DS-CNN40 no-KD with two more seeds (same data,
# epochs, schedule), report mean +- sd, and an exact McNemar test of each INT8 student vs the deployed
# INT8 model on the identical 5645-clip test set.
import os, json, time
import numpy as np, pandas as pd
from scipy.stats import binomtest

rows = []
for seed in [1, 2]:
    for width, kd in [(40, True), (40, False)]:
        t0 = time.time()
        st, bv, hist = train_student(width, kd, seed=seed)
        tag = f'ds{width}_s24_{"kd85" if kd else "nokd"}_seed{seed}'
        st.save(f'{MOD}/{tag}.keras')
        p = f'{MOD}/{tag}_int8.tflite'; sz = ptq_export(st, p); ia, _ = int8_acc(p, X_test, y_test)
        print(f'{tag}: best val {bv*100:.2f}% | INT8 test {ia*100:.2f}% | {sz/1024:.1f} KB | {time.time()-t0:.0f}s', flush=True)
        rows.append(dict(tag=tag, width=width, kd=kd, seed=seed, val_best=bv, int8_test=ia, flash_KB=sz / 1024, file=p))
for width, kd in [(40, True), (40, False)]:          # seed 42 runs from s05
    tag = f'ds{width}_s24_{"kd85" if kd else "nokd"}'; p = f'{MOD}/{tag}_int8.tflite'
    rows.append(dict(tag=tag, width=width, kd=kd, seed=42, int8_test=int8_acc(p, X_test, y_test)[0],
                     flash_KB=os.path.getsize(p) / 1024, file=p))
S = pd.DataFrame(rows)

sel_pred = P_sel.argmax(1); sel_ok = sel_pred == y_test
mc = []
for _, r in S.iterrows():
    ok = tflite_probs(r.file, X_test[..., 0]).argmax(1) == y_test
    b, c = int(np.sum(ok & ~sel_ok)), int(np.sum(~ok & sel_ok))
    mc.append(dict(tag=r.tag, student_right_sel_wrong=b, student_wrong_sel_right=c,
                   mcnemar_exact_p=binomtest(b, b + c, 0.5).pvalue if b + c else 1.0))
S = S.merge(pd.DataFrame(mc), on='tag'); S.to_csv(f'{RES}/D3_seed_repeats_mcnemar.csv', index=False)
agg = S.groupby('kd').int8_test.agg(['mean', 'std', 'min', 'max', 'count'])
print(S[['tag', 'seed', 'int8_test', 'flash_KB', 'student_right_sel_wrong', 'student_wrong_sel_right', 'mcnemar_exact_p']].round(4).to_string(index=False))
print('\nDS-CNN40 INT8 test accuracy by KD (3 seeds):\n', (agg[['mean', 'std', 'min', 'max']] * 100).round(2).assign(n=agg['count']).to_string())
print(f'deployed selected INT8: {sel_ok.mean()*100:.2f}%')
json.dump({str(k): v for k, v in (agg.to_dict(orient='index')).items()}, open(f'{RES}/D3_seed_summary.json', 'w'), indent=2)
