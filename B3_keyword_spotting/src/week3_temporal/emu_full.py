# emu_full - the WHOLE clip test set through the final model as compiled for the Nano (emulated Cortex-M4). usage: python emu_full.py clean|noisy
import os, sys, shutil, subprocess, json
import numpy as np, tensorflow as tf
k = sys.argv[1]; ROOT = '/content/drive/MyDrive/AI624_TrackB_B3'; W = f'/content/emu/full_{k}'; shutil.rmtree(W, ignore_errors=True); os.makedirs(W)
if k == 'clean': X, y = np.load(f'{ROOT}/features/X_test.npy')[..., 0].astype('float32'), np.load(f'{ROOT}/features/y_test.npy').astype(int)
else: z = np.load(f'{ROOT}/PersonC_Update/cache/improve_feat_test_noisy.npz'); X, y = z['X'].astype('float32') * (26 / 255), z['Y'].astype(int)
itp = tf.lite.Interpreter(model_path='/content/fixed/final_int8_fixed.tflite'); itp.allocate_tensors(); i, o = itp.get_input_details()[0], itp.get_output_details()[0]; sc, zp = i['quantization']
q = np.clip(np.round(X / sc) + zp, -128, 127).astype(np.int8); q.reshape(len(q), -1).tofile(f'{W}/clips.bin'); open(f'{W}/audio.bin', 'wb'); shutil.copy('/content/emu/b1/emu/emu.elf', W)
H = []
for a in q: itp.set_tensor(i['index'], a.reshape(i['shape'])); itp.invoke(); H.append(itp.get_tensor(o['index'])[0].copy())
H = np.stack(H); r = subprocess.run(f'cd {W} && timeout 1500 qemu-system-arm -M mps2-an386 -cpu cortex-m4 -nographic -monitor none -serial none -semihosting-config enable=on,target=native -icount shift=0,sleep=off -kernel emu.elf', shell=True, capture_output=True, text=True)
B = np.fromfile(f'{W}/clips_out.bin', np.int8).reshape(-1, 11); assert r.returncode == 0 and len(B) == len(y), (r.returncode, len(B), len(y), r.stderr[-300:])
b, h = B.argmax(1), H.argmax(1); C = np.zeros((11, 11), int); np.add.at(C, (y, b), 1); rc, pr = np.diag(C) / C.sum(1), np.diag(C) / np.maximum(C.sum(0), 1); N = ['silence', 'unknown', 'marvin', 'left', 'right', 'up', 'down', 'go', 'stop', 'on', 'off']
os_, oz = o['quantization']; cf = (B.max(1).astype(int) - oz) * os_; kw = y >= 3; em = (b >= 3) & (cf >= 0.8)
R = dict(set=k, clips=len(y), board_code_acc=round(100 * float((b == y).mean()), 2), host_acc=round(100 * float((h == y).mean()), 2), same_top_class=round(100 * float((b == h).mean()), 2), macro_f1=round(float(np.mean(2 * pr * rc / (pr + rc))), 4), max_int8_diff=int(np.abs(B.astype(int) - H).max()),
         sent_correct=round(100 * float((em & (b == y))[kw].mean()), 1), sent_wrong=round(100 * float((em & (b != y))[kw].mean()), 1), other_sent=round(100 * float(em[~kw].mean()), 2), recall={n: round(100 * float(v), 1) for n, v in zip(N, rc)}, precision={n: round(100 * float(v), 1) for n, v in zip(N, pr)}, confusion=C.tolist())
json.dump(R, open(f'/content/emu/full_{k}.json', 'w')); print({a: v for a, v in R.items() if a != 'confusion'}); print('CONFUSION'); print(C)
