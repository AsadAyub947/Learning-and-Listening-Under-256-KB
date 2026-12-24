# Names: 'cmd v2' / cmd_v2 = DS-CNN64-noise, 'wake v2' / wake_v2 = wake DS-CNN16-noise (the Week 2 models retrained with noise).
# stream_fixed_op - every command model behind the SAME wake model and the SAME settings (the v2 operating point, fixed earlier
# in I4c_final_op.json, before these models existed). Isolates the command model. Only the confidence threshold is swept, as a curve.
# HOST replay. Writes PersonC_TNN/results/stream_fixed_op.csv, experiments.csv and selected/.
import sys, os, json, glob, shutil, hashlib, itertools; sys.path.insert(0, '/content/drive/MyDrive/AI624_TrackB_B3/PersonC_TNN/scripts')
import numpy as np, pandas as pd
ROOT = '/content/drive/MyDrive/AI624_TrackB_B3'; PCF, UPD, OUT = f'{ROOT}/PersonC_Final', f'{ROOT}/PersonC_Update', f'{ROOT}/PersonC_TNN'
src = open(f'{UPD}/scripts/i04_eval_streams.py').read(); exec(src[:src.index('STREAMS = ')], globals())
ST = {'val': load_stream(f'{UPD}/cache/I3_val_stream.wav', f'{UPD}/results/I3_val_stream_events.csv'),
      'test': load_stream(f'{PCF}/results/cache/B_cascade_stream.wav', f'{PCF}/results/B0_inserted_commands.csv')}
K = 'tcres8_x2.0_k5'; NEW = [f'{K}+KD', f'{K}_keep75_struct_taylor_long', f'{K}_keep75_struct_taylor_long#s2', f'{K}_keep75_struct_taylor_long#s3', f'{K}_keep75_scratch', 'dscnn64_control+KD']
C = {'model_b3': f'{ROOT}/deployment/model_b3.tflite', 'cmd_v2': f'{UPD}/models/cmd_v2_int8.tflite', **{n: f'{OUT}/models/{n}_int8.tflite' for n in NEW}}
OP = dict(gate=None, thr_w=0.5, consec=2, refr=1.5, D=1.0); print('v2 op file:', json.dumps(json.load(open(f'{UPD}/results/I4c_final_op.json')))[:700])
rows = []
for s, S in ST.items():
    pw = probs(f'{UPD}/models/wake_v2_int8.tflite', S['W'])
    for n, p in C.items():
        pc = probs(p, S['W'])
        for th in [.5, .6, .7, .8, .9, .95]:
            m = simulate(S, pw, pc, **OP, thr_c=th, t_cmd=440.0)
            rows.append(dict(stream=s, cmd=n, thr_c=th, correct=m['cmd_correct'], false=m['false_cmds'], wake_ok=m['wake_correct'], wake_false=m['wake_false'], hours=S['hours'], events=S['NE']))
T = pd.DataFrame(rows); T.to_csv(f'{OUT}/results/stream_fixed_op.csv', index=False)
print(T.groupby('stream')[['wake_ok', 'wake_false', 'hours', 'events']].agg(['min', 'max']).to_string())
T['cf'] = T.correct.astype(str) + '/' + T.false.astype(str)
for s in ST: print(f'\n{s} stream, correct/false by confidence threshold'); print(T[T.stream == s].pivot(index='cmd', columns='thr_c', values='cf').loc[list(C)].to_string())
print('\nSETTINGS'); [print(r.wake, '|', r.cmd, '|', r.val_false_cap, '|', r.op) for r in pd.read_csv(f'{OUT}/results/stream_replay.csv').itertuples() if r.wake == 'wake v2']
R = pd.DataFrame([json.load(open(f)) for f in glob.glob(f'{OUT}/runs/*.json')]); R['epochs'] = R.cfg.map(lambda c: c.get('epochs') if isinstance(c, dict) else None)
cols = ['name', 'stage', 'parent', 'distilled', 'epochs', 'train_acc', 'val_int8', 'test_int8', 'MACs_M', 'params', 'flash_KB', 'nano_ms_ESTIMATE', 'p_vs_model_b3', 'sha256']
R = R.sort_values('val_int8', ascending=False)[cols].round(5); R.to_csv(f'{OUT}/results/experiments.csv', index=False)
B = f'{K}_keep75_struct_taylor_long#s3'; os.makedirs(f'{OUT}/selected', exist_ok=True)   # highest validation accuracy of the three seeds
for f in [f'models/{B}_int8.tflite', f'models/{B}.weights.h5', f'runs/{B}.json']: shutil.copy(f'{OUT}/{f}', f'{OUT}/selected/')
print('\nselected', B, os.listdir(f'{OUT}/selected'), hashlib.sha256(open(f'{OUT}/selected/{B}_int8.tflite', 'rb').read()).hexdigest()[:12])
print('CSVSTART'); print(R.to_csv(index=False)); print('CSVEND')
