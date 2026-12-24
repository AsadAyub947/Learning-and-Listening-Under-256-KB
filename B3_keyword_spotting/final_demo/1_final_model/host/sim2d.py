#!/usr/bin/env python3
"""B3 keyword-spotting -> 2D simulator bridge (Objective G).

The Nano 33 BLE Sense sends one line per accepted command:
    CMD,<label>,<confidence 0-255>,<device_ms>\n
over BLE (Nordic UART Service, TX characteristic notify) or, as a fallback, over USB serial at 115200 baud.

A 2D agent on a grid reacts:
    up/down/left/right -> set heading;  go -> move forward (continuous);  stop -> halt;
    on/off -> agent "light" on/off (colour);  marvin -> (wake) flash marker.

Usage:
    python sim2d.py --ble                       # scan for a device advertising the name below
    python sim2d.py --serial COM5               # USB fallback (Windows port name; /dev/ttyACM0 on Linux)
    python sim2d.py --replay events.csv         # no hardware: replay a CSV with columns t,cmd (e.g. s07 output)
    python sim2d.py --stdin                     # type commands by hand: 'left', 'go', ...
Dependencies: matplotlib; bleak (BLE only); pyserial (serial only).
"""
import argparse, asyncio, csv, queue, sys, threading, time

DEVICE_NAME = 'B3-KWS'
NUS_TX = '6e400003-b5a3-f393-e0a9-e50e24dcca9e'   # Nordic UART Service TX (device -> host, notify)
VALID = {'up', 'down', 'left', 'right', 'go', 'stop', 'on', 'off', 'marvin'}
HEAD = {'up': (0, 1), 'down': (0, -1), 'left': (-1, 0), 'right': (1, 0)}


def parse(line):
    """'CMD,left,201,123456' -> ('left', 0.788, 123456); bare 'left' also accepted. None if invalid."""
    s = line.strip().lower()
    if not s:
        return None
    parts = s.split(',')
    if parts[0] == 'cmd' and len(parts) >= 2:
        lab = parts[1]
        conf = int(parts[2]) / 255 if len(parts) > 2 and parts[2].isdigit() else None
        tms = int(parts[3]) if len(parts) > 3 and parts[3].isdigit() else None
    else:
        lab, conf, tms = parts[0], None, None
    return (lab, conf, tms) if lab in VALID else None


class Agent:
    def __init__(self, size=20):
        self.size, self.x, self.y, self.h = size, size // 2, size // 2, (0, 1)
        self.moving, self.light, self.trail, self.log = False, True, [(size // 2, size // 2)], []

    def apply(self, lab):
        if lab in HEAD: self.h = HEAD[lab]
        elif lab == 'go': self.moving = True
        elif lab == 'stop': self.moving = False
        elif lab == 'on': self.light = True
        elif lab == 'off': self.light = False
        self.log = (self.log + [lab])[-8:]

    def step(self):
        if self.moving:
            self.x = min(max(self.x + self.h[0], 0), self.size - 1)
            self.y = min(max(self.y + self.h[1], 0), self.size - 1)
            self.trail = (self.trail + [(self.x, self.y)])[-200:]


# ------------------------------------------------------------------ input sources (each pushes lines into q)
def src_serial(port, q):
    import serial
    with serial.Serial(port, 115200, timeout=1) as s:
        while True:
            q.put(s.readline().decode(errors='ignore'))


def src_ble(q):
    from bleak import BleakClient, BleakScanner

    async def run():
        dev = await BleakScanner.find_device_by_name(DEVICE_NAME, timeout=15)
        if dev is None:
            q.put('__ERR__ BLE device not found; use --serial fallback'); return
        buf = bytearray()

        def on_rx(_, data):
            buf.extend(data)
            while b'\n' in buf:
                i = buf.index(b'\n'); q.put(buf[:i].decode(errors='ignore')); del buf[:i + 1]
        async with BleakClient(dev) as c:
            await c.start_notify(NUS_TX, on_rx)
            while c.is_connected:
                await asyncio.sleep(0.5)
        q.put('__ERR__ BLE disconnected')
    asyncio.run(run())


def src_replay(path, q, speed=1.0):
    rows = list(csv.DictReader(open(path)))
    key_t = 't' if 't' in rows[0] else 'cmd_t'
    rows = [r for r in rows if r.get('cmd') not in (None, '', 'None', 'nan')]
    t0, w0 = time.time(), float(rows[0][key_t]) if rows else 0
    for r in rows:
        dt = (float(r[key_t]) - w0) / speed - (time.time() - t0)
        if dt > 0: time.sleep(dt)
        q.put(f"CMD,{r['cmd']},255,{int(float(r[key_t]) * 1000)}")


def src_stdin(q):
    for line in sys.stdin:
        q.put(line)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--ble', action='store_true'); g.add_argument('--serial'); g.add_argument('--replay'); g.add_argument('--stdin', action='store_true')
    ap.add_argument('--speed', type=float, default=10.0, help='replay speed-up')
    ap.add_argument('--headless', type=float, default=0, help='run N seconds without a window, print final state')
    a = ap.parse_args()
    q = queue.Queue()
    target = (lambda: src_ble(q)) if a.ble else (lambda: src_serial(a.serial, q)) if a.serial else \
             (lambda: src_replay(a.replay, q, a.speed)) if a.replay else (lambda: src_stdin(q))
    threading.Thread(target=target, daemon=True).start()
    ag = Agent()

    def pump():
        while not q.empty():
            line = q.get()
            if line.startswith('__ERR__'):
                print(line[8:]); continue
            p = parse(line)
            if p:
                ag.apply(p[0]); print(f'{time.strftime("%H:%M:%S")} cmd={p[0]} conf={p[1]} dev_ms={p[2]}')
        ag.step()

    if a.headless:
        t_end = time.time() + a.headless
        while time.time() < t_end:
            pump(); time.sleep(0.1)
        print(f'final: pos=({ag.x},{ag.y}) heading={ag.h} moving={ag.moving} light={ag.light} last={ag.log}')
        return
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    fig, ax = plt.subplots(figsize=(6, 6))

    def draw(_):
        pump(); ax.clear(); ax.set_xlim(-0.5, ag.size - 0.5); ax.set_ylim(-0.5, ag.size - 0.5); ax.set_aspect('equal')
        ax.grid(True, lw=0.3)
        if len(ag.trail) > 1:
            xs, ys = zip(*ag.trail); ax.plot(xs, ys, '-', c='0.7', lw=1)
        ax.plot(ag.x, ag.y, 'o', ms=16, c='gold' if ag.light else 'dimgray', mec='k')
        ax.arrow(ag.x, ag.y, 0.6 * ag.h[0], 0.6 * ag.h[1], head_width=0.3, color='k')
        ax.set_title('B3 KWS 2D sim | ' + ('MOVING' if ag.moving else 'stopped') + ' | last: ' + ' '.join(ag.log[-4:]))
    _anim = FuncAnimation(fig, draw, interval=100, cache_frame_data=False)
    plt.show()


if __name__ == '__main__':
    main()
