# Names: 'cmd v2' / cmd_v2 = DS-CNN64-noise, 'wake v2' / wake_v2 = wake DS-CNN16-noise (the Week 2 models retrained with noise).
# emu_compare - the 20 min test stream through the real sketch on an emulated Cortex-M4 (emu_test.py) against the host replay, event by event.
import re, sys, json
import numpy as np, pandas as pd, tensorflow as tf
ROOT = '/content/drive/MyDrive/AI624_TrackB_B3'; UPD, PCF = f'{ROOT}/PersonC_Update', f'{ROOT}/PersonC_Final'
src = open(f'{UPD}/scripts/i04_eval_streams.py').read(); exec(src[:src.index('STREAMS = ')], globals())
S = load_stream(f'{PCF}/results/cache/B_cascade_stream.wav', f'{PCF}/results/B0_inserted_commands.csv'); F = '/content/fixed'
for k, cmd, op in [('1', 'final', (-35., .5, 1, 1.5, 1., .8)), ('2', 'cmd_v2', (None, .5, 2, 1.5, 1., .7))]:
    m, H = simulate(S, probs(f'{F}/wake_v2_int8_fixed.tflite', S['W']), probs(f'{F}/{cmd}_int8_fixed.tflite', S['W']), *op, t_cmd=116. if k == '1' else 440., keep=True)
    t = open(f'/content/emu/out{k}.txt', errors='ignore').read(); t = t[t.index('# READY'):]
    E, w = [], None
    for l in t.split('\n'):
        if l.startswith('WAKE,'): w = dict(x.split('=') for x in l.split(',')[1:])
        if l.startswith('LAT,') and w: p = l.split(','); E.append(dict(t_wake=float(w['t_s']), p_wake=float(w['p']), cmd=p[2], conf=float(p[3].split('=')[1]), emitted=p[1] == 'sent')); w = None
    E = pd.DataFrame(E); sent = len(re.findall(r'^CMD,', t, re.M)); matched = set(); r = dict(correct=0, false=0, wake_ok=0, wake_false=0)
    for _, e in E.iterrows():
        i = int(np.argmin(np.abs(S['t_end'] - e.t_wake))); new = [j for j in S['OV'][i] if j not in matched]; j = new[0] if new else None
        if new: matched.add(j); r['wake_ok'] += 1
        elif not S['OV'][i]: r['wake_false'] += 1
        tc = e.t_wake + op[4]; good = bool(e.emitted and j is not None and j in S['EV'] and e.cmd == NAMES[S['lab'][j]] and tc - 1.0 <= S['civ'][j, 1] and tc >= S['civ'][j, 0]); r['correct'] += good; r['false'] += int(e.emitted and not good)
    a, b = {round(x, 2): i for i, x in enumerate(E.t_wake)}, {round(x, 2): i for i, x in enumerate(H.t_wake)}; both = sorted(set(a) & set(b)); A, B = E.iloc[[a[x] for x in both]], H.iloc[[b[x] for x in both]]
    print(f"{k} {cmd}: EMULATED BOARD {r['correct']}/{S['NE']} correct, {r['false']} false, wakes {r['wake_ok']} ok / {r['wake_false']} false | HOST {m['cmd_correct']}/{S['NE']} correct, {m['false_cmds']} false, wakes {m['wake_correct']} ok / {m['wake_false']} false")
    print(f"   wakes: board {len(E)}, host {len(H)}, at the same time {len(both)} | of those same word {np.mean(A.cmd.values == B.cmd.values)*100:.1f} %, same send decision {np.mean(A.emitted.values == B.emitted.values)*100:.1f} %, largest confidence difference {np.abs(A.conf.values - B.conf.values).max():.3f} | CMD lines {sent}")
    print('   resyncs / overruns:', re.findall(r'resyncs=(\d+),isr_overflows=(\d+)', t)[-1:], '| warnings:', t.count('WARNING'), '| finished:', 'EMU DONE' in t)
print('COMPARE OK')
