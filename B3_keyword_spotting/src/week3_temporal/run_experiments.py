# run_experiments - staged, resumable study. Every experiment writes its own JSON (spec, config, history, results)
# plus .keras and .tflite files; a finished experiment is skipped on re-run.
#   usage: run(ROOT, OUT, stages='0123456', epochs=25)      (needs tnn_lib in scope)
# Choices are made on VALIDATION accuracy. Test accuracy is recorded for every row but never used to choose.
import glob, hashlib
LOCKS = os.environ.get('TNN_LOCKS')              # set when several workers share the job list; clear the folder before each launch
import pandas as pd

TC = lambda c, k=9, s0=1, mid=None: {'kind': 'tcres', 'c0': c[0], 'k0': 3, 's0': s0, 'k': k, 'blocks': [[a, a, 2] for a in c[1:]]}
DT = lambda w, k=9, n=4: {'kind': 'dstcn', 'c0': w, 'k0': 5, 's0': 2, 'k': k, 'blocks': [[w, 2 if i == 1 else 1] for i in range(n)]}
DS = lambda w: {'kind': 'dscnn', 'c0': w, 'blocks': [[w, 1]] * 4}
clone = lambda s: json.loads(json.dumps(s))

SCREEN = {                                  # stage 1: architecture, width, kernel (receptive field), time resolution
    'dscnn64_control': DS(64),              # the deployed architecture under the SAME new recipe
    'tcres8_x1.0': TC([16, 24, 32, 48]), 'tcres8_x1.5': TC([24, 36, 48, 72]), 'tcres8_x2.0': TC([32, 48, 64, 96]),
    'tcres8_x1.5_k5': TC([24, 36, 48, 72], 5), 'tcres8_x1.5_k13': TC([24, 36, 48, 72], 13),
    'tcres8_x1.5_half_time': TC([24, 36, 48, 72], 9, 2),
    'dstcn64_k9': DT(64), 'dstcn96_k9': DT(96), 'dstcn96_k15': DT(96, 15),
}


# stage 5, added after stage 1 showed that (a) short time kernels win and (b) nets that also see frequency structure win:
# a small 2-D front end, then time-only (5x1) depthwise layers. pyr48 is the control: same widths, 2-D everywhere.
_T = [5, 1]
EXTRA = {'hyb48': {'kind': 'dscnn', 'c0': 48, 'blocks': [[64, 2], [96, 1], [96, 1, _T], [128, 1, _T]]},
         'hyb48_t2': {'kind': 'dscnn', 'c0': 48, 'blocks': [[64, 2], [96, 2, _T], [128, 1, _T], [128, 1, _T]]},
         'hyb64_t2': {'kind': 'dscnn', 'c0': 64, 'blocks': [[96, 2], [128, 2, _T], [160, 1, _T], [160, 1, _T]]},
         'pyr48': {'kind': 'dscnn', 'c0': 48, 'blocks': [[64, 2], [96, 1], [96, 1], [128, 1]]},
         'tcres8_x2.0_k5': TC([32, 48, 64, 96], 5)}


class Study:
    def __init__(s, data, out, ref, epochs):
        s.d, s.out, s.ref, s.E = data, out, ref, epochs
        for k in ['models', 'runs', 'results']: os.makedirs(f'{out}/{k}', exist_ok=True)
        s.t0 = time.time(); s.ok_ref = None; s.names = []

    def rows(s): return [json.load(open(f)) for f in sorted(glob.glob(f'{s.out}/runs/*.json'))]
    def get(s, n): return next((r for r in s.rows() if r['name'] == n), None)

    def load(s, n):
        m = build(s.get(n)['spec'], softmax=False); m.load_weights(f'{s.out}/models/{n}.weights.h5'); return m

    def start(s, parent, prune, sparsity):
        if not parent: return None, None
        m = s.load(parent)
        if prune:
            ty = taylor_scores(m, s.d['Xtr'], s.d['ytr']) if prune.get('how') == 'taylor' else None
            return prune_channels(m, s.get(parent)['spec'], taylor=ty, **prune)[1], None
        return m, magnitude_masks(m, sparsity)

    def do(s, name, stage, spec, note='', parent=None, prune=None, sparsity=None, **kw):
        """train one configuration, export INT8, evaluate, save. prune = dict(keep, how): structured start from parent;
        sparsity: unstructured masks on parent"""
        s.names.append(name)
        if s.get(name): return
        if LOCKS:                                   # first worker to create the file owns this experiment
            try: os.close(os.open(f'{LOCKS}/{name}', os.O_CREAT | os.O_EXCL))
            except FileExistsError: return
        t = time.time(); init, masks = s.start(parent, prune, sparsity); before = acc(init, s.d['Xv'], s.d['yv']) if init is not None else None
        cfg = dict(epochs=s.E, lr=2e-3, seed=1); cfg.update(kw); tl = cfg.pop('teacher_logits', None)
        m, va, h = fit(spec, s.d, init=init, masks=masks, teacher_logits=tl, **cfg)
        m.save_weights(f'{s.out}/models/{name}.weights.h5'); p = f'{s.out}/models/{name}_int8.tflite'
        export_int8(m, spec, s.d['Xtr'], p); r = s.measure(p)
        r = dict(name=name, stage=stage, spec=spec, note=note, parent=parent, prune=prune, sparsity=sparsity, distilled=tl is not None, cfg=cfg, val_before_ft=before,
                 train_acc=acc(m, s.d['Xtr'][:8000], s.d['ytr'][:8000]), val_fp32=va, test_fp32=acc(m, s.d['Xte'], s.d['yte']), **r, history=h, minutes=(time.time() - t) / 60)
        s.write(r); print(f"[{(time.time()-s.t0)/60:5.1f} min] {name:28s} val {r['val_int8']*100:.2f} test {r['test_int8']*100:.2f} | {r['MACs_M']:.2f} M | "
              f"{r['flash_KB']:.0f} KB | Nano ~{r['nano_ms_ESTIMATE']:.0f} ms ESTIMATE | host {r['host_ms_HOST']:.2f} ms", flush=True)

    def write(s, r):
        f = f"{s.out}/runs/{r['name']}.json"; json.dump(r, open(f + '.tmp', 'w'), indent=1, default=float); os.replace(f + '.tmp', f)

    def barrier(s):
        """wait until every experiment of this stage is finished, by whichever worker"""
        while any(s.get(n) is None for n in s.names):
            if LOCKS and os.path.exists(f'{LOCKS}/FAILED'): raise RuntimeError('another worker failed')
            time.sleep(3)
        s.names = []

    def measure(s, p):
        Pv, Pt = int8_predict(p, s.d['Xv']), int8_predict(p, s.d['Xte']); ok = Pt.argmax(1) == s.d['yte']; c = cost(p)
        r = dict(val_int8=float(np.mean(Pv.argmax(1) == s.d['yv'])), test_int8=float(ok.mean()), **c, nano_ms_ESTIMATE=est_nano_ms(c['MACs_M']),
                 host_ms_HOST=host_latency(p), sha256=hashlib.sha256(open(p, 'rb').read()).hexdigest()[:12], tflite=os.path.basename(p))
        if s.ok_ref is not None: r['p_vs_model_b3'] = mcnemar(ok, s.ok_ref)
        return r

    def table(s):
        df = pd.DataFrame([{k: v for k, v in r.items() if k not in ('history', 'spec', 'cfg', 'ops')} | dict(spec=json.dumps(r.get('spec')), seed=r.get('cfg', {}).get('seed')) for r in s.rows()])
        df.to_csv(f'{s.out}/results/experiments.csv', index=False); return df


def run(data, out, ref, stages='01234', epochs=25, screen=None, seeds=(1, 2, 3), extra=None):
    S = Study(data, out, ref, epochs); screen = screen or SCREEN; E = epochs
    S.ok_ref = int8_predict(ref, data['Xte']).argmax(1) == data['yte']
    if not S.get('model_b3_deployed'):
        S.write(dict(name='model_b3_deployed', stage=0, note='Week-2 deployed DS-CNN64 s(2,4) PTQ; measured 443-446 ms on the Nano (DEVICE)', **S.measure(ref)))
    b = S.get('model_b3_deployed'); print(f"reference model_b3: val {b['val_int8']*100:.2f} test {b['test_int8']*100:.2f}")
    if '1' in stages:
        for n, sp in screen.items(): S.do(n, 1, clone(sp), 'architecture screen')
        S.barrier()
    tnames = ['teacher_tcres_x4', 'teacher_dscnn128']
    if '2' in stages:                                               # host-only teachers (far too big for the Nano)
        S.do(tnames[0], 2, TC([64, 96, 128, 192]), 'teacher, host only', dropout=.3); S.do(tnames[1], 2, DS(128), 'teacher, host only', dropout=.3)
        S.barrier()
    tl = None
    if any(c in stages for c in '2456') and all(S.get(n) for n in tnames):
        T = [S.load(n) for n in tnames]; tl = lambda x: (T[0](x, training=False) + T[1](x, training=False)) / 2
    best = lambda rs: max(rs, key=lambda r: r['val_int8'])
    r1 = [r for r in S.rows() if r['stage'] == 1]
    parents = {best([r for r in r1 if r['spec']['kind'] == k])['name'] for k in ['tcres', 'dstcn'] if any(r['spec']['kind'] == k for r in r1)} | {r['name'] for r in r1 if r['spec']['kind'] == 'dscnn'}
    if '2' in stages:
        for n in sorted(parents): S.do(f'{n}+KD', 2, S.get(n)['spec'], 'same net, distilled', teacher_logits=tl, epochs=int(E * 1.6))
        S.barrier()
    def shape(n, keep): return prune_channels(S.load(f'{n}+KD'), S.get(f'{n}+KD')['spec'], keep)[0]      # same widths for every criterion

    LONG = int(E * 1.6) + E                                         # parent epochs + fine-tune epochs = budget of the scratch controls
    def struct(n, keep, st, how, long=False):
        S.do(f"{n}_keep{int(keep*100)}_struct_{how}{'_long' if long else ''}", st, shape(n, keep), f"structured, keep {keep}, criterion {how}{', full schedule' if long else ''}",
             f'{n}+KD', prune=dict(keep_ratio=keep, how=how), teacher_logits=tl, **(dict(epochs=LONG) if long else dict(lr=1e-3)))
    def scratch(n, keep, st): S.do(f'{n}_keep{int(keep*100)}_scratch', st, shape(n, keep), 'control: same small net from random init, same budget', teacher_logits=tl, epochs=LONG)
    if '5' in stages:                                               # mixed 2-D / temporal nets, distilled, same budget as the +KD rows
        for n, sp in (extra or EXTRA).items(): S.do(f'{n}+KD', 5, clone(sp), 'mixed 2-D front end + temporal layers, distilled', teacher_logits=tl, epochs=int(E * 1.6))
        S.barrier()
    top5 = [r['name'][:-3] for r in sorted([r for r in S.rows() if r['stage'] == 5], key=lambda r: -r['val_int8'])[:2]]
    if '6' in stages:                                               # pruning with a proper criterion; controls: random channels and scratch
        for n in sorted([p for p in parents if 'dscnn' not in p]) + top5:
            for keep in [.75, .5]: struct(n, keep, 6, 'taylor'); scratch(n, keep, 6)
        for n in sorted(parents): struct(n, .5, 6, 'taylor'); struct(n, .5, 6, 'random')
        for n in sorted([p for p in parents if 'tcres' in p]) + top5[:1]: struct(n, .75, 6, 'taylor', True)
        for n in sorted([p for p in parents if 'tcres' in p]):
            for z in [.5, .8]: S.do(f'{n}_unstruct{int(z*100)}', 6, S.get(f'{n}+KD')['spec'], f'magnitude, {z:.0%} zeros; MACs and Nano time do not change', f'{n}+KD', sparsity=z, teacher_logits=tl, lr=1e-3)
        S.barrier()
    if '4' in stages:                                               # repeat the best validation candidates under 225 ms ESTIMATE with new seeds
        cand = [r for r in S.rows() if r['stage'] in (1, 2, 3, 5, 6) and r['nano_ms_ESTIMATE'] < 225 and not r.get('sparsity') and (r.get('prune') or {}).get('how') in (None, 'taylor')]
        for r in sorted(cand, key=lambda r: -r['val_int8'])[:3]:
            for sd in seeds[1:]:
                cfg = {k: v for k, v in r['cfg'].items() if k != 'seed'}
                S.do(f"{r['name']}#s{sd}", 4, r['spec'], f"seed repeat of {r['name']}", r['parent'], prune=r['prune'], seed=sd, teacher_logits=tl if r['distilled'] else None, **cfg)
        S.barrier()
    return S.table()
