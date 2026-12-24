# colab_main - real data. Reads the project's features and the deployed model; writes ONLY to AI624_TrackB_B3/PersonC_TNN.
# usage: python colab_main.py <stages> <epochs>   (start two of these with the same TNN_LOCKS folder to share the work)
import os, sys, traceback; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tnn_lib import *
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'run_experiments.py')).read()); STAGES, EPOCHS = sys.argv[1], int(sys.argv[2])
ROOT = '/content/drive/MyDrive/AI624_TrackB_B3'; OUT = f'{ROOT}/PersonC_TNN'
SHARED = [f'{ROOT}/PersonC_Final', f'{ROOT}/B3_Deploy', f'{ROOT}/deployment']
def snap():
    return {os.path.join(r, f): (os.stat(os.path.join(r, f)).st_size, int(os.stat(os.path.join(r, f)).st_mtime)) for d in SHARED for r, _, fs in os.walk(d) for f in fs}
before_ = snap(); REF = f'{ROOT}/deployment/model_b3.tflite'
print('TF', tf.__version__, '| GPU', tf.config.list_physical_devices('GPU'), '| shared files', len(before_), '| model_b3', hashlib.sha256(open(REF, 'rb').read()).hexdigest()[:8], '(expected 6682b12d)')
F = f'{ROOT}/features'; g = lambda n: np.load(f'{F}/{n}.npy')
DATA = dict(Xtr=g('X_train_augmented').astype('float32'), ytr=g('y_train_augmented').astype('int32'), Xv=g('X_validation').astype('float32'), yv=g('y_validation').astype('int32'), Xte=g('X_test').astype('float32'), yte=g('y_test').astype('int32'))
for k, v in DATA.items(): print(' ', k, v.shape, v.dtype, f'min {v.min():.2f} max {v.max():.2f}')
assert DATA['Xte'].shape == (5645, 49, 40, 1), 'not the project test split'
try: df = run(DATA, OUT, REF, STAGES, EPOCHS)
except BaseException:
    traceback.print_exc(); LOCKS and open(f'{LOCKS}/FAILED', 'w').close(); sys.exit(1)
print(df.sort_values('val_int8', ascending=False)[['name', 'stage', 'val_int8', 'test_int8', 'MACs_M', 'params', 'flash_KB', 'nano_ms_ESTIMATE', 'host_ms_HOST', 'p_vs_model_b3']].round(4).to_string(index=False))
print('[guard] shared folders unchanged:', snap() == before_)
