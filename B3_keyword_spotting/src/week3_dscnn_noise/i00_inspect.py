# i00 - inspect inputs for the improvement round (read-only) and start the dataset extraction in the background.
import os, subprocess, json
import numpy as np, pandas as pd, tensorflow as tf

SC = '/content/speech_commands'
if not os.path.exists(f'{SC}/.done') and 'EXTRACT_PROC' not in globals():
    os.makedirs(SC, exist_ok=True)
    EXTRACT_PROC = subprocess.Popen(['bash', '-c', f'cp {ROOT}/dataset/speech_commands_v0.02.tar.gz /content/sc.tgz && '
                                     f'tar -xzf /content/sc.tgz -C {SC} && rm /content/sc.tgz && touch {SC}/.done'],
                                    stdout=open('/content/extract.log', 'w'), stderr=subprocess.STDOUT)
    print('extraction started, pid', EXTRACT_PROC.pid)
else:
    print('dataset present:', os.path.exists(f'{SC}/.done'))

for name, p in [('wake', f'{ROOT}/deployment/week2_person_c/model_b3_wake.tflite'), ('cmd', f'{ROOT}/deployment/model_b3.tflite'),
                ('ft_ptq_seed1', f'{PCF}/models/ds64_s24_ft_ptq_int8_seed1.tflite')]:
    itp = tf.lite.Interpreter(model_path=p); itp.allocate_tensors()
    T = {t['index']: t for t in itp.get_tensor_details()}
    print(f'== {name}: {os.path.getsize(p)} B')
    for op in itp._get_ops_details():
        ins = [tuple(T[i]['shape']) for i in op['inputs'] if i >= 0]
        outs = [tuple(T[i]['shape']) for i in op['outputs']]
        print(f"   {op['op_name']:18s} in {ins} -> out {outs}")
for s in ['train', 'validation', 'test']:
    m = pd.read_csv(f'{ROOT}/dataset/{s}_manifest.csv')
    print(s, len(m), dict(m.label.value_counts()))
print(pd.read_csv(f'{ROOT}/dataset/train_manifest.csv').head(3).to_string())
print('features:', sorted(os.listdir(f'{ROOT}/features')))
print('label_mapping', json.load(open(f'{ROOT}/features/label_mapping.json')))
print('PCF models:', sorted(f for f in os.listdir(f'{PCF}/models') if 'ds64' in f))
print('nproc', os.cpu_count(), '| GPU', tf.config.list_physical_devices('GPU'))
