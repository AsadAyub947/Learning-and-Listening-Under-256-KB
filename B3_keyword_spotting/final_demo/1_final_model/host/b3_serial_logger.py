#!/usr/bin/env python3
"""Log everything the B3 board prints, with laptop timestamps, and summarise it.

    pip install pyserial
    python b3_serial_logger.py COM5                 # Windows (your port)
    python b3_serial_logger.py /dev/ttyACM0 run1    # Linux/macOS, optional run name

Writes <run>_serial_log.csv (host_time_s, line) and, on Ctrl+C, <run>_summary.txt with:
the MODEL / TIMING / SELFTEST lines (paste them into the report), every WAKE / CMD / LAT line,
and the mean of every numeric field in the STAT lines (device duty cycle, worst hop, stage times).
Close the Arduino Serial Monitor first: only one program can hold the port.
"""
import csv, sys, time
from collections import defaultdict

try:
    import serial
except ImportError:
    sys.exit('pip install pyserial')

port = sys.argv[1] if len(sys.argv) > 1 else 'COM5'
run = sys.argv[2] if len(sys.argv) > 2 else time.strftime('b3_run_%Y%m%d_%H%M%S')
s = serial.Serial(port, 115200, timeout=1)
t0 = time.time()
lines, stats = [], defaultdict(list)
print(f'logging {port} -> {run}_serial_log.csv  (Ctrl+C to stop)')
with open(f'{run}_serial_log.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['host_time_s', 'line'])
    try:
        while True:
            raw = s.readline()
            if not raw:
                continue
            line = raw.decode(errors='ignore').strip()
            if not line:
                continue
            t = time.time() - t0
            w.writerow([f'{t:.3f}', line]); f.flush()
            lines.append((t, line))
            print(f'{t:8.2f}  {line}')
            if line.startswith('STAT,'):
                for kv in line.split(',')[1:]:
                    if '=' in kv:
                        k, v = kv.split('=', 1)
                        try:
                            stats[k].append(float(v))
                        except ValueError:
                            pass
    except KeyboardInterrupt:
        pass

with open(f'{run}_summary.txt', 'w') as f:
    def out(x=''):
        print(x); f.write(x + '\n')
    out(f'RUN: B3 cascade | port {port} | {time.strftime("%Y-%m-%d %H:%M")} | {len(lines)} lines')
    for tag in ['MODEL,', 'TIMING,', 'LATENCY_CHECK,', 'SELFTEST,', '# B3', '# gate', '# BLE', '# HALT', '# ERROR', '# WARNING']:
        for _, l in lines:
            if l.startswith(tag):
                out(l)
    out('\n--- events ---')
    for t, l in lines:
        if l.startswith(('WAKE,', 'CMD,', 'LAT,')):
            out(f'{t:8.2f}  {l}')
    out('\n--- STAT means over the run (device-measured) ---')
    for k, v in stats.items():
        if v:
            out(f'{k:18s} mean {sum(v)/len(v):10.2f}   max {max(v):10.2f}   n={len(v)}')
    out(f'\ncommands sent: {sum(l.startswith("CMD,") for _, l in lines)} | wakes: {sum(l.startswith("WAKE,") for _, l in lines)}')
print(f'saved {run}_serial_log.csv and {run}_summary.txt')
