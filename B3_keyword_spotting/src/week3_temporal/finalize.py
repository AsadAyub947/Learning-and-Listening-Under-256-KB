# Names: 'cmd v2' / cmd_v2 = DS-CNN64-noise, 'wake v2' / wake_v2 = wake DS-CNN16-noise (the Week 2 models retrained with noise).
# finalize - finishes B3_Final_Demo: USB default, docs, emulator results, simulator test, manifest, zip, reopen check, compile of the zipped sketches, guard on the shared folders
import os, sys, json, glob, time, shutil, hashlib, zipfile, subprocess, re
ROOT = '/content/drive/MyDrive/AI624_TrackB_B3'; OUT = f'{ROOT}/B3_Final_Demo'; sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
def sub(p, a, b):
    s = open(p).read()
    if b in s: return
    assert s.count(a) == 1, (p, a, s.count(a)); open(p, 'w').write(s.replace(a, b))
for d in ('1_final_model', '2_backup_v2'):
    c = f'{OUT}/{d}/b3_cascade/b3_config.h'; s = open(c).read(); s, n = re.subn(r'#define B3_USE_BLE 1 .*', '#define B3_USE_BLE 0                  // 0 = USB serial (as in the earlier board runs). 1 = also Bluetooth, needs the ArduinoBLE library', s); assert n == 1 or 'B3_USE_BLE 0 ' in s; open(c, 'w').write(s)
    sub(f'{OUT}/{d}/host/b3_serial_logger.py', "'TIMING,', 'SELFTEST,'", "'TIMING,', 'LATENCY_CHECK,', 'SELFTEST,'")
for f in ('README.md', 'B3_FINAL_MODEL_REPORT.md'): shutil.copyfile(f'/content/{f}', f'{OUT}/{f}')
p = f'{OUT}/1_final_model/MODEL_CARD.json'; card = json.load(open(p)); card['emulated_board_code'] = {k: json.load(open(f'/content/emu/full_{k}.json')) for k in ('clean', 'noisy')}; card['status'] = 'HOST and EMULATED results; Nano latency NOT measured'; json.dump(card, open(p, 'w'), indent=1)
t = card['stream']['test']; n = 1200 * 4; print(f"duty with the board's stage times (27 / 62.7 / 116 ms, last one ESTIMATE): {100*(n*27 + t['wake_runs']*62.7 + t['cmd_runs']*116)/(n*250):.1f} %")
for d, k in (('1_final_model', '1'),):          # emulated board -> CMD lines -> 2D simulator
    cmds = [l for l in open(f'/content/emu/out{k}.txt', errors='ignore').read().split('\n') if l.startswith('CMD,')]; r = subprocess.run([sys.executable, f'{OUT}/{d}/host/sim2d.py', '--stdin', '--headless', '3'], input='\n'.join(cmds) + '\n', capture_output=True, text=True)
    print('SIMULATOR:', len(cmds), 'CMD lines in,', r.stdout.count('cmd='), 'accepted |', r.stdout.strip().split('\n')[-1], r.stderr[-300:])
for f in glob.glob(f'{OUT}/*/host/*.py'): compile(open(f).read(), f, 'exec')
files = sorted(os.path.relpath(f'{r}/{f}', OUT) for r, _, fs in os.walk(OUT) for f in fs if f != 'MANIFEST.json'); json.dump({f: sha(f'{OUT}/{f}') for f in files}, open(f'{OUT}/MANIFEST.json', 'w'), indent=1)
Z = f'{ROOT}/B3_Final_Demo.zip'
with zipfile.ZipFile(Z, 'w', zipfile.ZIP_DEFLATED) as zf: [zf.write(f'{OUT}/{f}', f'B3_Final_Demo/{f}') for f in files + ['MANIFEST.json']]
shutil.copyfile(Z, '/content/B3_Final_Demo.zip'); V = '/content/reopen'; shutil.rmtree(V, ignore_errors=True); zipfile.ZipFile(Z).extractall(V); M = json.load(open(f'{V}/B3_Final_Demo/MANIFEST.json'))
print('REOPEN:', len(M), 'files, all hashes match:', all(sha(f'{V}/B3_Final_Demo/{f}') == h for f, h in M.items()), '| zip', os.path.getsize(Z) // 1024, 'KB, sha256', sha(Z)[:16])
W = '/content/emu'; env = dict(os.environ, ARDUINO_DIRECTORIES_DATA=f'{W}/data', ARDUINO_DIRECTORIES_USER=f'{W}/user')
P = [(d, subprocess.Popen([f'{W}/arduino-cli', 'compile', '-b', 'arduino:mbed_nano:nano33ble', '--build-path', f'{W}/final_{d}', f'{V}/B3_Final_Demo/{d}/b3_cascade'], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)) for d in ('1_final_model', '2_backup_v2')]
for d, q in P: o = q.communicate()[0]; print('COMPILED FROM ZIP', d, q.returncode, ' | '.join(l.split('.')[0] for l in o.split('\n') if l.startswith(('Sketch uses', 'Global')))) if q.returncode == 0 else print('FAILED', d, o[-1500:])
for d in ('PersonC_Final', 'B3_Deploy', 'B3_Deploy_v2', 'deployment', 'PersonC_Update'):
    fs = [f'{r}/{f}' for r, _, x in os.walk(f'{ROOT}/{d}') for f in x]; print('GUARD', d, len(fs), 'files, newest', time.strftime('%Y-%m-%d %H:%M', time.gmtime(max(map(os.path.getmtime, fs)))), 'UTC')
print('model_b3 sha256', sha(f'{ROOT}/deployment/model_b3.tflite')[:16], '| FINALIZED', time.strftime('%Y-%m-%d %H:%M', time.gmtime()), 'UTC')
