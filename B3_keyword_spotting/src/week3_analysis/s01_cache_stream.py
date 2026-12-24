# s01 - Inventory + cache of streaming inputs (run once, reused by every later script).
# Reuses runtime variables: stream_audio, wake_intervals, wake_probs_stream,
# window_times_s, audible_event_ids, extract_features, wake_predict.
import os, glob, json, time, hashlib, importlib.util
import numpy as np
import tensorflow as tf

ROOT = '/content/drive/MyDrive/AI624_TrackB_B3'
CACHE = f'{PCF}/results/cache'
SR, WIN, HOP = 16000, 16000, 4000

print('TF', tf.__version__, '| GPU', tf.config.list_physical_devices('GPU'))
for pkg in ['tensorflow_model_optimization', 'tf_keras', 'ai_edge_litert']:
    print(f'package {pkg}:', importlib.util.find_spec(pkg) is not None)
print('/content/speech_commands present:', os.path.isdir('/content/speech_commands'))
print('Keras models on Drive:')
for p in sorted(glob.glob(f'{ROOT}/**/*.keras', recursive=True)):
    print('  ', p.replace(ROOT + '/', ''), f'{os.path.getsize(p)/1024:.1f} KB')

# ---- 1. Runtime-variable sanity checks -------------------------------------
assert stream_audio.shape == (19200000,)
assert wake_probs_stream.shape == (4797, 3)
starts = np.arange(0, len(stream_audio) - WIN + 1, HOP)
assert len(starts) == 4797
assert np.allclose(window_times_s, (starts + WIN) / SR), 'window_times_s must be window END times'
print('window_times_s = window END time (first, last):', window_times_s[0], window_times_s[-1])

# ---- 2. Per-window features (frontend reset per window = training protocol) --
t0 = time.time()
F_reset = np.stack([extract_features(stream_audio[s:s + WIN])[..., 0] for s in starts]).astype(np.float32)
print('reset-frontend features', F_reset.shape, f'{time.time()-t0:.1f}s')

# Verify the cached features reproduce the existing wake predictions exactly
chk = np.array([wake_predict(F_reset[i][..., None]) for i in range(0, 4797, 50)])
max_diff = float(np.abs(chk - wake_probs_stream[::50]).max())
print('re-run wake model on cached features vs stored wake_probs_stream: max |diff| =', max_diff)
assert max_diff < 1e-6, 'feature cache does not reproduce stored predictions'

# ---- 3. Continuous (stateful) frontend over the whole stream -----------------
# On the Arduino the micro_speech frontend runs continuously: its noise-reduction
# and gain-control state is never reset per window. Training features reset per clip.
from tensorflow.lite.experimental.microfrontend.python.ops import audio_microfrontend_op
t0 = time.time()
a16 = tf.cast(tf.clip_by_value(stream_audio, -1.0, 1.0) * 32767, tf.int16)
frames = audio_microfrontend_op.audio_microfrontend(
    a16, sample_rate=16000, window_size=30, window_step=20, num_channels=40,
    out_scale=1, out_type=tf.float32).numpy()
frames = np.clip(frames * (10.0 / 256.0), 0, 26).astype(np.float32)
print('continuous frames', frames.shape, f'{time.time()-t0:.1f}s')
# 250 ms hop = 12.5 frames of 20 ms -> alternate 12/13 frame advances (round half up)
fidx = np.floor(starts / 320.0 + 0.5).astype(int)
F_cont = np.stack([frames[j:j + 49] for j in fidx])
assert F_cont.shape == F_reset.shape
print('mean |F_cont - F_reset| =', float(np.abs(F_cont - F_reset).mean()))


# ---- 4. Model predictions on the stream ------------------------------------
def tflite_probs(path, F):
    itp = tf.lite.Interpreter(model_path=path)
    itp.allocate_tensors()
    i, o = itp.get_input_details()[0], itp.get_output_details()[0]
    si, zi = i['quantization']; so, zo = o['quantization']
    out = np.empty((len(F), o['shape'][-1]), np.float32)
    for k, x in enumerate(F):
        q = np.clip(np.round(x[None, ..., None] / si + zi), -128, 127).astype(np.int8)
        itp.set_tensor(i['index'], q); itp.invoke()
        out[k] = (itp.get_tensor(o['index'])[0].astype(np.float32) - zo) * so
    return out


WAKE_TFL = f'{ROOT}/deployment/week2_person_c/model_b3_wake.tflite'
CMD_TFL = f'{ROOT}/deployment/model_b3.tflite'
t0 = time.time()
wake_probs_cont = tflite_probs(WAKE_TFL, F_cont)
cmd_probs_stream = tflite_probs(CMD_TFL, F_reset)
print(f'wake(cont) + command(reset) inference {time.time()-t0:.1f}s')
assert np.abs(tflite_probs(WAKE_TFL, F_reset[:200]) - wake_probs_stream[:200]).max() < 1e-6

# ---- 5. Energy per window ---------------------------------------------------
x2 = stream_audio.astype(np.float64) ** 2
cs = np.concatenate([[0.0], np.cumsum(x2)])
rms_win = np.sqrt((cs[starts + WIN] - cs[starts]) / WIN)          # whole 1 s window
rms_hop = np.sqrt((cs[starts + WIN] - cs[starts + WIN - HOP]) / HOP)  # newest 250 ms only
dbfs = lambda r: 20 * np.log10(np.maximum(r, 1e-7))

np.savez_compressed(
    f'{CACHE}/stream_cache.npz',
    F_reset=F_reset.astype(np.float16), F_cont=F_cont.astype(np.float16),
    wake_probs_reset=wake_probs_stream.astype(np.float32),
    wake_probs_cont=wake_probs_cont, cmd_probs=cmd_probs_stream,
    window_end_s=window_times_s, window_start_sample=starts,
    rms_win=rms_win, rms_hop=rms_hop,
    wake_intervals=wake_intervals, audible_ids=np.array(sorted(audible_event_ids)))
sha = {p: hashlib.sha256(open(p, 'rb').read()).hexdigest()[:16] for p in [WAKE_TFL, CMD_TFL]}
meta = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), n_windows=4797, hop_samples=HOP,
            win_samples=WIN, window_time='END of 1 s window', frontend='micro: 30ms/20ms/40ch, x10/256, clip[0,26]',
            continuous_frame_index='floor(start/320+0.5)', model_sha256_16=sha,
            wake_model=WAKE_TFL, command_model=CMD_TFL, n_events=50, n_audible=len(audible_event_ids))
json.dump(meta, open(f'{CACHE}/stream_cache_meta.json', 'w'), indent=2)

# reopen check
z = np.load(f'{CACHE}/stream_cache.npz')
print('cache reopened:', {k: z[k].shape for k in z.files})
print('dBFS (1 s window): min/median/max', np.round(np.percentile(dbfs(rms_win), [0, 50, 100]), 1))
print('cmd-model argmax distribution on stream:', np.bincount(cmd_probs_stream.argmax(1), minlength=11))
