# Names: 'cmd v2' / cmd_v2 = DS-CNN64-noise, 'wake v2' / wake_v2 = wake DS-CNN16-noise (the Week 2 models retrained with noise).
# final_eval - finalists on an idle machine: (1) HOST latency, repeated; (2) HOST preprocessing time; (3) full-pipeline stream replay.
# usage: python final_eval.py <experiment name> [...]      model_b3 is always included. Writes only to PersonC_TNN/results.
# The replay functions come unchanged from PersonC_Update/scripts/i04_eval_streams.py. Operating points are chosen on the
# validation stream only, once with the original cap (<= 8 false) and once with the later, stricter cap (<= 2 false).
import os, sys, subprocess, platform; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tnn_lib import *
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
ROOT = '/content/drive/MyDrive/AI624_TrackB_B3'; PCF, UPD, OUT = f'{ROOT}/PersonC_Final', f'{ROOT}/PersonC_Update', f'{ROOT}/PersonC_TNN'
assert subprocess.run(['pgrep', '-f', 'colab_main.py']).returncode != 0, 'training still running: host timing would be wrong'
NM = ['model_b3_deployed'] + sys.argv[1:]
PATH = {n: f'{ROOT}/deployment/model_b3.tflite' if n == NM[0] else f'{OUT}/models/{n}_int8.tflite' for n in NM}
R = {n: json.load(open(f'{OUT}/runs/{n}.json')) for n in NM}

src = open(f'{UPD}/scripts/i04_eval_streams.py').read(); exec(src[:src.index('STREAMS = ')], globals())
KEYS = ['gate', 'thr_w', 'consec', 'refr', 'D', 'thr_c']
GRID = list(itertools.product([None, -45.0, -40.0, -35.0], [0.5, 0.6, 0.7, 0.8, 0.9, 0.95], [1, 2], [1.5, 2.0, 2.5], [0.75, 1.0, 1.25, 1.5], [0.5, 0.6, 0.7, 0.8, 0.9]))


def pair(a):                                                       # one (wake, command) pair, all settings, validation then test
    w, c, Sv, St, wv, wt, cv, ct, ms = a; out = []
    D = pd.DataFrame([dict(zip(KEYS, g), i=i, **simulate(Sv, wv, cv, *g, t_cmd=ms)) for i, g in enumerate(GRID)])
    for cap in (8, 2):
        b = D[(D.false_cmds <= cap) & (D.duty_est <= 1)].sort_values(['cmd_correct', 'false_cmds', 'duty_est'], ascending=[False, True, True]).iloc[0]
        t = simulate(St, wt, ct, *GRID[int(b.i)], t_cmd=ms)
        out.append(dict(wake=w, cmd=c, val_false_cap=cap, op=str(dict(zip(KEYS, GRID[int(b.i)]))), val_correct=b.cmd_correct, val_false=b.false_cmds,
                        test_correct=t['cmd_correct'], test_false=t['false_cmds'], test_wake_ok=t['wake_correct'], test_wake_false=t['wake_false']))
    return out


if __name__ == '__main__':
    lat = []
    for rep in range(5):                                           # interleaved, so slow drift hits every model equally
        for n in NM: lat.append(dict(name=n, rep=rep, ms=host_latency(PATH[n], 300)))
    x = np.random.default_rng(0).integers(-3000, 3000, 16000).astype(np.int16); pre = []
    for _ in range(60):
        a = time.perf_counter(); fe_op.audio_microfrontend(tf.constant(x), sample_rate=SR, window_size=30, window_step=20, num_channels=40, out_scale=1, out_type=tf.float32).numpy(); pre.append(time.perf_counter() - a)
    L_ = pd.DataFrame(lat).groupby('name').ms.agg(['median', 'min', 'max']).loc[NM]; p = float(np.median(pre[10:]) * 1e3)
    L_['preprocess_1s_window'] = p; L_['total'] = L_['median'] + p; L_['MACs_M'] = [R[n]['MACs_M'] for n in NM]
    L_.to_csv(f'{OUT}/results/host_latency.csv'); print(f'HOST latency in ms, {platform.processor() or platform.machine()}, 1 thread. NOT the Nano.\n', L_.round(3).to_string())
    ST = {'val': load_stream(f'{UPD}/cache/I3_val_stream.wav', f'{UPD}/results/I3_val_stream_events.csv'),
          'test': load_stream(f'{PCF}/results/cache/B_cascade_stream.wav', f'{PCF}/results/B0_inserted_commands.csv')}
    WK = {'wake old': f'{ROOT}/deployment/week2_person_c/model_b3_wake.tflite', 'wake v2': f'{UPD}/models/wake_v2_int8.tflite'}
    PR = {(s, k): probs(f, S['W']) for s, S in ST.items() for k, f in {**WK, **PATH}.items()}
    for S in ST.values(): S.pop('W')
    jobs = [(w, c, ST['val'], ST['test'], PR[('val', w)], PR[('test', w)], PR[('val', c)], PR[('test', c)], R[c]['nano_ms_ESTIMATE']) for w in WK for c in NM]
    with ProcessPoolExecutor(2) as ex: rows = [r for o in ex.map(pair, jobs) for r in o]
    T = pd.DataFrame(rows); T.to_csv(f'{OUT}/results/stream_replay.csv', index=False)
    print(f"stream replay (HOST): test stream has {ST['test']['NE']} events\n", T.drop(columns='op').to_string(index=False)); print('DONE final_eval')
