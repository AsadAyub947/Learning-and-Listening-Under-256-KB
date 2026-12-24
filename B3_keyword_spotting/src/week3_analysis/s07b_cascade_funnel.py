# s07b - Where are events lost in the cascade? Per-event funnel for each command-model candidate:
#   F0 clean clip accuracy      : the inserted test clip alone (1 s, word centred, no background)
#   F1 in-stream oracle window  : best single 250 ms-hop window overlapping the command (max p[true])
#   F2 in-stream centred window : window whose centre is nearest the command centre
#   F3 once-policy windows      : window ending at t_wake + D, with the wake time taken from the MARVIN end
#                                 (oracle wake) for D in 0.75/1.0/1.25/1.5 s
#   F4 wake stage               : wake model at the operating point (gate + threshold) detects the Marvin
#   F5 full cascade             : s07 operating point
# Same stream, same features, same scoring as s07.
import numpy as np, pandas as pd, soundfile as sf, os, json

fe = op['frontend']
rows = []
_, ev_op = simulate(PW[fe], PC[(SEL, fe)], op['gate_db'], op['thr_wake'], op['refractory_s'], op['policy'], op['thr_cmd'],
                    D=op['delay_s'] or 1.0, keep=True)
wake_ok_events = set(int(e) for e in ev_op[ev_op.kind == 'wake_ok'].event)


def clean_window(path, s0):
    w, sr = sf.read(os.path.join(SC, path), dtype='float32'); w = w if w.ndim == 1 else w.mean(1)
    w = w[s0:s0 + SR]; w = np.pad(w, (0, SR - len(w)))
    return extract_features(w)[..., 0]


clean_F = np.stack([clean_window(r.clip, 0) for r in ins_df.itertuples()])
for cand, (path, macs) in CMD_CANDIDATES.items():
    pcl = tflite_probs(path, clean_F)
    pc = PC[(cand, fe)]
    for r in ins_df.itertuples():
        j = r.event; lab = r.label
        ov = [k for k in range(len(t_end)) if overlaps(t_end[k], cmd_iv[j])]
        best_k = max(ov, key=lambda k: pc[k, lab]) if ov else None
        cen = (cmd_iv[j, 0] + cmd_iv[j, 1]) / 2
        k_c = int(np.argmin(np.abs((t_end - 0.5) - cen)))
        row = dict(candidate=cand, event=j, cmd=r.cmd, segment=segment_of(r.marvin_start),
                   F0_clean=bool(pcl[j].argmax() == lab), F1_oracle_any=bool(best_k is not None and pc[best_k].argmax() == lab),
                   F2_centred=bool(pc[k_c].argmax() == lab), F4_wake_detected=bool(j in wake_ok_events))
        k_m = int(np.argmin(np.abs(t_end - r.marvin_end)))    # oracle wake: hop at Marvin end
        for D in [0.75, 1.0, 1.25, 1.5]:
            k = min(k_m + int(round(D / HOP_S)), len(t_end) - 1)
            row[f'F3_onceD{D}'] = bool(pc[k].argmax() == lab and overlaps(t_end[k], cmd_iv[j]))
        rows.append(row)
FN = pd.DataFrame(rows); FN.to_csv(f'{RES}/B4_cascade_funnel_events.csv', index=False)
cols = ['F0_clean', 'F1_oracle_any', 'F2_centred', 'F3_onceD0.75', 'F3_onceD1.0', 'F3_onceD1.25', 'F3_onceD1.5', 'F4_wake_detected']
summ = (FN.groupby('candidate')[cols].mean() * 100).round(1)
print(f'Funnel (% of 50 events), frontend={fe}:'); print(summ.to_string())
print('\nby background segment (selected model):')
print((FN[FN.candidate == SEL].groupby('segment')[['F0_clean', 'F1_oracle_any', 'F2_centred', 'F4_wake_detected']].mean() * 100).round(0).to_string())
summ.to_csv(f'{RES}/B4_cascade_funnel_summary.csv')

# ---- each candidate inside the SAME cascade at the SAME operating point, and its best point under the same rule
cr = []
for cand, (path, macs) in CMD_CANDIDATES.items():
    t_c = 440.0 if cand == SEL else macs / MAC_RATE * 1000
    m = simulate(PW[fe], PC[(cand, fe)], op['gate_db'], op['thr_wake'], op['refractory_s'], op['policy'], op['thr_cmd'],
                 D=op['delay_s'] or 1.0, t_cmd=t_c)
    cr.append(dict(candidate=cand, at='selected-model operating point', t_cmd_ms=round(t_c, 1),
                   t_cmd_source='measured' if cand == SEL else 'ESTIMATE (MACs)', **m))
    best = None
    for f2 in ['reset', 'cont']:
        for gate in [None, -45, -40, -35]:
            for thr_w in [0.3, 0.5, 0.8, 0.9]:
                for D in [1.0, 1.25]:
                    for thr_c in [0.5, 0.7, 0.9]:
                        mm = simulate(PW[f2], PC[(cand, f2)], gate, thr_w, 2.5, 'once', thr_c, D=D, t_cmd=t_c)
                        if mm['false_cmds'] <= 8 and mm['duty_est'] <= 1.0 and (best is None or mm['e2e_recall'] > best[1]['e2e_recall']):
                            best = (dict(frontend=f2, gate_db=gate, thr_wake=thr_w, delay_s=D, thr_cmd=thr_c), mm)
    if best:
        cr.append(dict(candidate=cand, at='own best under same rule (once, refr 2.5)', t_cmd_ms=round(t_c, 1),
                       t_cmd_source='measured' if cand == SEL else 'ESTIMATE (MACs)', **best[0], **best[1]))
CR = pd.DataFrame(cr); CR.to_csv(f'{RES}/D4_candidates_in_cascade.csv', index=False)
print('\n' + CR[['candidate', 'at', 'e2e_recall', 'e2e_precision', 'cmd_correct', 'false_cmds', 'wake_correct', 'duty_est', 't_cmd_ms', 't_cmd_source']].round(3).to_string(index=False))
