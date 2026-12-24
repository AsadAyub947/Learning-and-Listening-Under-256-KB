# Names: 'cmd v2' / cmd_v2 = DS-CNN64-noise, 'wake v2' / wake_v2 = wake DS-CNN16-noise (the Week 2 models retrained with noise).
# i04b - Sensitivity of the validation-chosen operating point to the false-command cap (validation stream is milder
# than the real test stream: its synthetic music causes far fewer false wakes). For each pair and each cap on the
# VALIDATION stream, pick max validation-correct (ties: fewer false, lower duty) and report the TEST result.
import pandas as pd

rows = []
for w, c in [('wake old', 'model_b3'), ('wake old', 'cmd v2'), ('wake v2', 'model_b3'), ('wake v2', 'cmd v2')]:
    Dv = pd.read_csv(f'{UPD}/results/I4_val_sweep_{w.replace(" ", "_")}__{c.replace(" ", "_")}.csv')
    for cap in [0, 1, 2, 3, 5, 8]:
        ok = Dv[Dv.false_cmds <= cap]
        if not len(ok): continue
        b = ok.sort_values(['cmd_correct', 'false_cmds', 'duty_est'], ascending=[False, True, True]).iloc[0]
        par = dict(gate=None if pd.isna(b.gate) else float(b.gate), thr_w=float(b.thr_w), consec=int(b.consec), refr=float(b.refr), D=float(b.D), thr_c=float(b.thr_c))
        mt = simulate(STREAMS['test'], P[('test', w)], P[('test', c)], **par, t_cmd=440.0)
        rows.append(dict(pair=f'{w}+{c}', val_cap=cap, val_ok=int(b.cmd_correct), val_false=int(b.false_cmds), test_ok=mt['cmd_correct'],
                         test_false=mt['false_cmds'], test_wakes=mt['wake_correct'], test_false_wakes=mt['wake_false'], **par))
T = pd.DataFrame(rows); T.to_csv(f'{UPD}/results/I4b_false_cap_sensitivity.csv', index=False)
print(T[['pair', 'val_cap', 'val_ok', 'val_false', 'test_ok', 'test_false', 'test_wakes', 'test_false_wakes', 'thr_w', 'consec', 'thr_c', 'gate', 'D', 'refr']].to_string(index=False))
