# Names: 'cmd v2' / cmd_v2 = DS-CNN64-noise, 'wake v2' / wake_v2 = wake DS-CNN16-noise (the Week 2 models retrained with noise).
# noise_train - stage 7: fine-tune the selected pruned network on noisy clips (the Part D training set) + the original clean features.
#   python noise_train.py launch      start two detached workers; finished runs are skipped
# Data: PersonC_Update/cache/improve_feat_{train,val_noisy,test_noisy}.npz (READ only; 80 % of the train clips have noise, -3..20 dB; test noise is held out).
# Selection of epoch and model: mean of clean and noisy VALIDATION accuracy, the same rule as cmd v2. Writes only to PersonC_TNN/noise.
import os, sys, subprocess, shutil, traceback
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
ROOT = '/content/drive/MyDrive/AI624_TrackB_B3'; UPD, PCF = f'{ROOT}/PersonC_Update', f'{ROOT}/PersonC_Final'
BASE = os.environ.get('NOISE_BASE', f'{ROOT}/PersonC_TNN'); OUT = f'{BASE}/noise'; SMOKE = 'NOISE_SMOKE' in os.environ
if sys.argv[1:] == ['launch']:
    if subprocess.run(['pgrep', '-f', 'noise_train.py worker']).returncode == 0: sys.exit('workers already running')
    K = '/content/noise_locks'; shutil.rmtree(K, ignore_errors=True); os.makedirs(K); os.makedirs(f'{BASE}/logs', exist_ok=True)
    env = dict(os.environ, TNN_LOCKS=K, TF_FORCE_GPU_ALLOW_GROWTH='true', TF_CPP_MIN_LOG_LEVEL='3', PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1')
    for w in '01': subprocess.Popen([sys.executable, os.path.abspath(__file__), 'worker', w], env=env, stdout=open(f'{BASE}/logs/noise{w}.log', 'a'), stderr=subprocess.STDOUT, start_new_session=True)
    sys.exit(0)
from tnn_lib import *
import tnn_lib
exec(open(f'{H}/run_experiments.py').read())
E1, E2 = (1, 1) if SMOKE else (20, 40)
SEL = 'tcres8_x2.0_k5_keep75_struct_taylor_long'; TN = ['teacher_tcres_x4', 'teacher_dscnn128']


class NoiseStudy(Study):
    def get(s, n):
        for d in (s.out, BASE):
            if os.path.exists(f'{d}/runs/{n}.json'): return json.load(open(f'{d}/runs/{n}.json'))
    def load(s, n):
        d = s.out if os.path.exists(f'{s.out}/runs/{n}.json') else BASE
        m = build(s.get(n)['spec'], softmax=False); m.load_weights(f'{d}/models/{n}.weights.h5'); return m
    def start(s, parent, prune, sparsity): return (s.load(parent) if parent else None), None      # plain fine-tune from the parent
    def measure(s, p):
        c = cost(p); r = dict(**c, nano_ms_ESTIMATE=est_nano_ms(c['MACs_M']), host_ms_HOST=host_latency(p), sha256=hashlib.sha256(open(p, 'rb').read()).hexdigest()[:12], tflite=os.path.basename(p))
        for k in ('v', 'te'):                                      # first half of each set = clean, second half = noisy (same number of clips)
            ok = int8_predict(p, s.d[f'X{k}']).argmax(1) == s.d[f'y{k}']; h = len(ok) // 2; q = {'v': 'val', 'te': 'test'}[k]
            r |= {f'{q}_int8': float(ok.mean()), f'{q}_clean': float(ok[:h].mean()), f'{q}_noisy': float(ok[h:].mean())}
        if s.ok_ref is not None: r |= dict(p_clean_vs_v2=mcnemar(ok[:h], s.ok_ref[:h]), p_noisy_vs_v2=mcnemar(ok[h:], s.ok_ref[h:]))
        return r


def data():
    if SMOKE:
        rng = np.random.default_rng(0); P = np.repeat(rng.uniform(0, 26, (11, 4, 40, 1)), 13, 1)[:, :49]
        mk = lambda n: (lambda y: (np.clip(P[y] * .5 + rng.uniform(0, 13, (n, 49, 40, 1)), 0, 26).astype('float32'), y))(rng.integers(0, 11, n))
        return dict(zip(['Xtr', 'ytr', 'Xv', 'yv', 'Xte', 'yte'], mk(512) + mk(132) + mk(132)))
    c = lambda n: np.load(f'{ROOT}/features/{n}.npy'); D = {}
    for k, cn, nn in [('tr', 'train_augmented', 'train'), ('v', 'validation', 'val_noisy'), ('te', 'test', 'test_noisy')]:
        z = np.load(f'{UPD}/cache/improve_feat_{nn}.npz'); X = c(f'X_{cn}').astype('float32')
        if k != 'tr': assert len(X) == len(z['X']) and (c(f'y_{cn}') == z['Y']).all(), 'clean and noisy sets must hold the same clips'
        D[f'X{k}'] = np.concatenate([X, z['X'].astype('float32')[..., None] * np.float32(26 / 255)]); D[f'y{k}'] = np.concatenate([c(f'y_{cn}'), z['Y']]).astype('int32')
    assert len(D['yte']) == 2 * 5645; return D


def stream(names):
    """HOST replay behind wake v2 at the fixed v2 setting (chosen before these models existed)."""
    g = globals(); src = open(f'{UPD}/scripts/i04_eval_streams.py').read(); exec(src[:src.index('STREAMS = ')], g); rows = []
    ST = {'val': load_stream(f'{UPD}/cache/I3_val_stream.wav', f'{UPD}/results/I3_val_stream_events.csv'), 'test': load_stream(f'{PCF}/results/cache/B_cascade_stream.wav', f'{PCF}/results/B0_inserted_commands.csv')}
    C = {'model_b3': f'{ROOT}/deployment/model_b3.tflite', 'cmd_v2': f'{UPD}/models/cmd_v2_int8.tflite', **{n: f'{OUT}/models/{n}_int8.tflite' for n in names}}
    for q, S in ST.items():
        pw = probs(f'{UPD}/models/wake_v2_int8.tflite', S['W'])
        for n, p in C.items():
            pc = probs(p, S['W'])
            for th in [.5, .6, .7, .8, .9]:
                m = simulate(S, pw, pc, None, .5, 2, 1.5, 1.0, th, t_cmd=440.0); rows.append(dict(stream=q, cmd=n, thr_c=th, correct=m['cmd_correct'], false=m['false_cmds']))
    T = pd.DataFrame(rows); T.to_csv(f'{OUT}/results/stream_fixed_op.csv', index=False); T['cf'] = T.correct.astype(str) + '/' + T.false.astype(str)
    for q in ST: print(f'\nHOST {q} stream, correct/false by confidence threshold (0.7 = fixed setting)\n' + T[T.stream == q].pivot(index='cmd', columns='thr_c', values='cf').loc[list(C)].to_string())


def main(w):
    D = data(); ref = f'{UPD}/models/cmd_v2_int8.tflite' if not SMOKE else f'{BASE}/ref.tflite'; print('data', {k: v.shape for k, v in D.items()}, flush=True)
    S = NoiseStudy(D, OUT, ref, E1); S.ok_ref = int8_predict(ref, D['Xte']).argmax(1) == D['yte']
    if w == '0': S.write(dict(name='cmd_v2', stage=0, **S.measure(ref))); r = S.get('cmd_v2'); print('reference cmd_v2', {k: round(r[k], 4) for k in ('val_clean', 'val_noisy', 'test_clean', 'test_noisy')})
    # 1. noise-trained teachers (host only)
    for t in TN[::-1]: S.do(f'{t}_noise', 7, S.get(t)['spec'], 'teacher + noisy clips, host only', t, epochs=E1, lr=1e-3, dropout=.3)
    S.barrier(); T = [S.load(f'{t}_noise') for t in TN]; tl = lambda x: (T[0](x, training=False) + T[1](x, training=False)) / 2
    # 2. the selected pruned net, 3 seeds (each from its own pruned model), without distillation as control, plus two size controls
    for sd, p in [(3, SEL + '#s3'), (2, SEL + '#s2'), (1, SEL)]: S.do(f'sel_noise_kd#s{sd}', 7, S.get(p)['spec'], 'selected pruned net, noisy + clean, distilled', p, epochs=E2, lr=1e-3, seed=sd, teacher_logits=tl)
    S.do('sel_noise_plain#s3', 7, S.get(SEL + '#s3')['spec'], 'control: no distillation', SEL + '#s3', epochs=E2, lr=1e-3, seed=3)
    S.do('k5_unpruned_noise_kd', 7, S.get('tcres8_x2.0_k5+KD')['spec'], 'control: before pruning', 'tcres8_x2.0_k5+KD', epochs=E2, lr=1e-3, teacher_logits=tl)
    S.do('ds64_noise_kd', 7, S.get('dscnn64_control+KD')['spec'], 'control: old architecture, same training', 'dscnn64_control+KD', epochs=E2, lr=1e-3, teacher_logits=tl)
    S.barrier()
    if w == '0':
        R = S.table().sort_values('val_int8', ascending=False); print(R[['name', 'val_int8', 'val_clean', 'val_noisy', 'test_clean', 'test_noisy', 'MACs_M', 'flash_KB', 'p_clean_vs_v2', 'p_noisy_vs_v2', 'sha256']].round(5).to_string(index=False), flush=True)
        if not SMOKE: stream([n for n in R.name if n != 'cmd_v2' and 'teacher' not in n])
        print('NOISE ALL DONE', flush=True)


if __name__ == '__main__':
    try: main(sys.argv[2])
    except BaseException: traceback.print_exc(); LOCKS and open(f'{LOCKS}/FAILED', 'w').close(); sys.exit(1)
