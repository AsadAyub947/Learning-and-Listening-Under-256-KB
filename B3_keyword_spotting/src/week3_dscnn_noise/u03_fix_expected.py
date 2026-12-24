# u03 - Fix the host p(marvin) value in EXPECTED_RESULTS.md (u02 computed it in int8 and it wrapped around),
# re-zip both folders, and print the key files for review. Writes only AI624_TrackB_B3/B3_Deploy.
import os, re, zipfile, json
import numpy as np, tensorflow as tf

DEPLOY = f'{ROOT}/B3_Deploy'
itp = tf.lite.Interpreter(model_path=f'{ROOT}/deployment/week2_person_c/model_b3_wake.tflite'); itp.allocate_tensors()
o = itp.get_output_details()[0]; osc, ozp = o['quantization']
G = np.load(f'{UPD}/deployment/b3_pipeline/golden_vectors.npz')
p_host = (float(G['wake_out'][0]) - float(ozp)) * float(osc)
print(f'host p(marvin) on the golden wake window (fresh frontend): {p_host:.3f}  (u01 printed {float(G["wake_prob"][0]):.3f})')
for folder in ['b3_candidate_qat', 'b3_backup_model_b3']:
    p = f'{DEPLOY}/{folder}/EXPECTED_RESULTS.md'
    s = open(p).read()
    s2, n = re.subn(r'p_marvin_host=[^`]*`', f'p_marvin_host={p_host:.3f}`', s)
    assert n == 1, n
    open(p, 'w').write(s2); assert open(p).read() == s2
    zp = f'{DEPLOY}/{folder}.zip'
    with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as z:
        for r_, _, fs in os.walk(f'{DEPLOY}/{folder}'):
            for f_ in fs:
                full = os.path.join(r_, f_); z.write(full, os.path.relpath(full, DEPLOY))
    with zipfile.ZipFile(zp) as z:
        assert z.testzip() is None
        assert z.read(f'{folder}/EXPECTED_RESULTS.md').decode() == s2
    print(f'{folder}: EXPECTED_RESULTS.md fixed, {zp.split("/")[-1]} rebuilt ({len(z.namelist())} files, zip test OK)')
print('\n===== b3_candidate_qat/b3_cascade/b3_config.h =====\n' + open(f'{DEPLOY}/b3_candidate_qat/b3_cascade/b3_config.h').read())
print('===== b3_candidate_qat/EXPECTED_RESULTS.md =====\n' + open(f'{DEPLOY}/b3_candidate_qat/EXPECTED_RESULTS.md').read())
print('===== b3_backup_model_b3/EXPECTED_RESULTS.md (table rows) =====')
print('\n'.join(l for l in open(f'{DEPLOY}/b3_backup_model_b3/EXPECTED_RESULTS.md').read().split('\n') if l.startswith('|')))
for folder in ['b3_candidate_qat', 'b3_backup_model_b3']:
    h = open(f'{DEPLOY}/{folder}/b3_cascade/model_cmd.h').read().split('\n')[:3]
    print(folder, '| model_cmd.h header:', ' / '.join(h))
print('model_wake.h header:', ' / '.join(open(f'{DEPLOY}/b3_candidate_qat/b3_cascade/model_wake.h').read().split('\n')[:3]))
