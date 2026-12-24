# Names: 'cmd v2' / cmd_v2 = DS-CNN64-noise, 'wake v2' / wake_v2 = wake DS-CNN16-noise (the Week 2 models retrained with noise).
# emu_test - (1) compiles both sketches for the Nano 33 BLE with the real toolchain; (2) links the SAME compiled library objects and the real sketch
# with a mock microphone/serial port and runs it on an emulated Cortex-M4 (QEMU mps2-an386): boot self-test, 200 noisy clips, the whole 20 min test stream.
# Instruction counts are NOT time. usage: python emu_test.py setup | build <1|2> | run <1|2>
import os, sys, subprocess, glob, re, json, shutil
W = '/content/emu'; CLI = f'{W}/arduino-cli'; ENV = dict(os.environ, ARDUINO_DIRECTORIES_DATA=f'{W}/data', ARDUINO_DIRECTORIES_USER=f'{W}/user', ARDUINO_LIBRARY_ENABLE_UNSAFE_INSTALL='false')
FOLD = {'1': '/content/drive/MyDrive/AI624_TrackB_B3/B3_Final_Demo/1_final_model', '2': '/content/drive/MyDrive/AI624_TrackB_B3/B3_Final_Demo/2_backup_v2'}
def sh(c, **k):
    r = subprocess.run(c, shell=isinstance(c, str), capture_output=True, text=True, env=ENV, **k)
    if r.returncode: print('FAILED', c if isinstance(c, str) else ' '.join(c)[:300], '\n', (r.stdout + r.stderr)[-3000:]); sys.exit(1)
    return r.stdout + r.stderr
MOCK = {'Arduino.h': r'''#pragma once
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
struct SerialMock { void begin(long) {} operator bool() const { return true; }
  size_t write(const char* s, size_t n); size_t write(const char* s) { return write(s, strlen(s)); }
  void print(const char* s) { write(s); } void print(char c) { write(&c, 1); }
  void print(long v) { char b[16]; snprintf(b, 16, "%ld", v); write(b); } void print(unsigned long v) { char b[16]; snprintf(b, 16, "%lu", v); write(b); }
  void print(int v) { print((long)v); } void print(unsigned v) { print((unsigned long)v); }
  void print(double x, int d = 2) { if (x != x) { write("nan"); return; } if (x < 0) { write("-"); x = -x; } double r = 0.5; for (int i = 0; i < d; i++) r /= 10; x += r; unsigned long w = (unsigned long)x; print(w); if (d) write("."); x -= w; while (d-- > 0) { x *= 10; int k = (int)x; print(k); x -= k; } }
  template <class T> void println(T v) { print(v); write("\n"); } void println(double v, int d) { print(v, d); write("\n"); } void println() { write("\n"); } };
extern SerialMock Serial;
uint32_t micros(); uint32_t millis(); void delay(unsigned long); inline void noInterrupts() {} inline void interrupts() {}
''', 'PDM.h': r'''#pragma once
struct PDMMock { void (*cb)(void); void onReceive(void (*f)(void)) { cb = f; } int begin(int, int) { return 1; } void setGain(int) {} int available(); int read(void* p, int n); };
extern PDMMock PDM;
''', 'emu.cpp': r'''
#include "Arduino.h"
#include "PDM.h"
SerialMock Serial; PDMMock PDM; void setup(); void loop(); int emu_clip(const int8_t* q, int8_t* out);
extern "C" { void* __dso_handle = 0; extern uint32_t _sidata, _sdata, _edata, _sbss, _ebss, _estack, end; extern void (*__preinit_array_start[])(void); extern void (*__init_array_start[])(void); extern void (*__init_array_end[])(void);
int main(void);
void Reset_Handler(void) { *(volatile uint32_t*)0xE000ED88 |= 0xF << 20; __asm volatile("dsb; isb"); uint32_t *s = &_sidata, *d = &_sdata; while (d < &_edata) *d++ = *s++; for (d = &_sbss; d < &_ebss;) *d++ = 0; for (void (**p)(void) = __init_array_start; p < __init_array_end; p++) (*p)(); main(); for (;;) {} }
static int semi(int op, void* a) { register int r0 __asm("r0") = op; register void* r1 __asm("r1") = a; __asm volatile("bkpt 0xAB" : "+r"(r0) : "r"(r1) : "memory", "cc"); return r0; }
void quit(int ok) { semi(0x18, (void*)(ok ? 0x20026 : 0x20023)); }
void Fault(void) { semi(4, (void*)"\nEMU FAULT\n"); quit(0); }
__attribute__((section(".vec"), used)) void* const vec[16] = {&_estack, (void*)Reset_Handler, (void*)Fault, (void*)Fault, (void*)Fault, (void*)Fault, (void*)Fault, 0, 0, 0, 0, (void*)Fault, (void*)Fault, 0, (void*)Fault, (void*)Fault};
void* _sbrk(int n) { static char* h = (char*)&end; char* p = h; h += n; if (h > (char*)&_estack - 16384) { semi(4, (void*)"EMU OUT OF HEAP\n"); quit(0); } return p; }
void DebugLog(const char* s) { semi(4, (void*)s); } }
static int f_out;
size_t SerialMock::write(const char* s, size_t n) { int a[3] = {f_out, (int)s, (int)n}; semi(5, a); return n; }
static int fopen_(const char* n, int mode) { int a[3] = {(int)n, mode, (int)strlen(n)}; return semi(1, a); }
static int fread_(int f, void* p, int n) { int a[3] = {f, (int)p, n}; return n - semi(6, a); }
static uint32_t g_samples = 0, g_acc = 0, g_last = 0xFFFFFF; static bool g_stream = false; static int16_t chunk[256]; static int g_have = 0;
// boot: SysTick runs on virtual time; with -icount shift=0 one instruction = 1 ns, so "1 ms" printed at boot = 1 million instructions
uint32_t micros() { if (g_stream) return (uint32_t)((uint64_t)g_samples * 1000000 / 16000); uint32_t v = *(volatile uint32_t*)0xE000E018; g_acc += (g_last - v) & 0xFFFFFF; g_last = v; return g_acc / 25; }
uint32_t millis() { return micros() / 1000; } void delay(unsigned long) { quit(0); }
int PDMMock::available() { return g_have; } int PDMMock::read(void* p, int n) { memcpy(p, chunk, n); return n; }
int main(void) {
  *(volatile uint32_t*)0xE000E014 = 0xFFFFFF; *(volatile uint32_t*)0xE000E018 = 0; *(volatile uint32_t*)0xE000E010 = 5; f_out = fopen_("out.txt", 5); setup();
  int f = fopen_("clips.bin", 1), o = fopen_("clips_out.bin", 5); static int8_t q[1960], r[16]; while (fread_(f, q, 1960) == 1960) { emu_clip(q, r); int a[3] = {o, (int)r, 11}; semi(5, a); }
  f = fopen_("audio.bin", 1); g_stream = true;
  while ((g_have = fread_(f, chunk, 512)) == 512) { PDM.cb(); g_samples += 256; loop(); loop(); }
  Serial.print("EMU DONE samples="); Serial.println((unsigned long)g_samples); quit(1); }
''', 'emu.ld': '''MEMORY { ROM (rx): ORIGIN = 0, LENGTH = 1M  RAM (rwx): ORIGIN = 0x20000000, LENGTH = 256K }
ENTRY(Reset_Handler) _estack = ORIGIN(RAM) + LENGTH(RAM);
SECTIONS { .text : { KEEP(*(.vec)) *(.text*) *(.rodata*) KEEP(*(.init)) KEEP(*(.fini)) . = ALIGN(4); __preinit_array_start = .; __preinit_array_end = .; __init_array_start = .; KEEP(*(SORT(.init_array.*))) KEEP(*(.init_array)) __init_array_end = .; __fini_array_start = .; __fini_array_end = .; } > ROM
.ARM.exidx : { __exidx_start = .; *(.ARM.exidx*) __exidx_end = .; } > ROM  .ARM.extab : { *(.ARM.extab*) } > ROM
_sidata = LOADADDR(.data); .data : { . = ALIGN(4); _sdata = .; *(.data*) . = ALIGN(4); _edata = .; } > RAM AT > ROM
.bss (NOLOAD) : { . = ALIGN(16); _sbss = .; __bss_start__ = .; *(.bss*) *(COMMON) . = ALIGN(8); _ebss = .; __bss_end__ = .; end = .; } > RAM }
'''}
cmd, k = sys.argv[1], (sys.argv + [''])[2]; B = f'{W}/b{k}'
if cmd == 'setup':
    os.makedirs(W, exist_ok=True)
    if not os.path.exists(CLI): sh(f'curl -fsSL https://downloads.arduino.cc/arduino-cli/arduino-cli_1.3.1_Linux_64bit.tar.gz | tar xz -C {W} arduino-cli')
    a = subprocess.Popen('apt-get install -y -q qemu-system-arm > /content/emu/apt.log 2>&1', shell=True)
    sh(f'{CLI} core update-index'); sh(f'{CLI} core install arduino:mbed_nano@4.6.0'); sh(f'{CLI} lib update-index'); sh(f'{CLI} lib install Harvard_TinyMLx@1.2.4-Alpha ArduinoBLE'); a.wait(); print(sh('qemu-system-arm --version').split('\n')[0]); print(sh(f'{CLI} lib list'))
if cmd == 'build':
    same = os.path.exists(f'{B}/build.txt') and all(open(x, 'rb').read() == open(f'{B}/src/b3_cascade/{os.path.basename(x)}', 'rb').read() for x in glob.glob(f'{FOLD[k]}/b3_cascade/*'))
    if not same:                                                  # compile again only if a source file changed
        shutil.rmtree(B, ignore_errors=True); os.makedirs(f'{B}/src'); shutil.copytree(f'{FOLD[k]}/b3_cascade', f'{B}/src/b3_cascade'); o = sh(f'{CLI} compile -b arduino:mbed_nano:nano33ble --build-path {B}/out {B}/src/b3_cascade'); open(f'{B}/build.txt', 'w').write(o)
    o = open(f'{B}/build.txt').read(); print(k, 'NANO BUILD (BLE on):', ' | '.join(l for l in o.split('\n') if l.startswith(('Sketch uses', 'Global variables')))); shutil.rmtree(f'{B}/emu', ignore_errors=True)
    E = f'{B}/emu'; os.makedirs(E); [open(f'{E}/{n}', 'w').write(t) for n, t in MOCK.items()]; [shutil.copy(h, E) for h in glob.glob(f'{B}/src/b3_cascade/*.h')]
    c = open(f'{E}/b3_config.h').read(); assert '#define B3_USE_BLE 1' in c; open(f'{E}/b3_config.h', 'w').write(c.replace('#define B3_USE_BLE 1', '#define B3_USE_BLE 0'))
    i = open(f'{B}/out/sketch/b3_cascade.ino.cpp').read(); open(f'{E}/sketch.cpp', 'w').write(i + '\nint emu_clip(const int8_t* q, int8_t* out) { memcpy(g_cmd.in->data.int8, q, NFR * NCH); g_cmd.itp->Invoke(); memcpy(out, g_cmd.out->data.int8, 11); return 0; }\n')
    G = glob.glob(f'{W}/data/packages/arduino/tools/arm-none-eabi-gcc/*/bin')[0]; F = '-mcpu=cortex-m4 -mthumb -mfloat-abi=softfp -mfpu=fpv4-sp-d16 -Os -ffunction-sections -fdata-sections -fno-exceptions -funsigned-char -fomit-frame-pointer -DARM_MATH_CM4 -D__FPU_PRESENT=1 -DARDUINO=10607 -w'
    L = f'{W}/user/libraries/Harvard_TinyMLx/src'; [sh(f'{G}/arm-none-eabi-g++ {F} -std=gnu++14 -fno-rtti -fno-threadsafe-statics -I{E} -I{L} {"-I" + L + "/third_party/flatbuffers/include -I" + L + "/third_party/gemmlowp -I" + L + "/third_party/ruy -I" + L + "/third_party/kissfft"} -c {E}/{x}.cpp -o {E}/{x}.o') for x in ('emu', 'sketch')]
    ob = [x for x in glob.glob(f'{B}/out/libraries/Harvard_TinyMLx/**/*.o', recursive=True) if not re.search(r'debug_log|OV767X|/utility/', x)]; sh([f'{G}/arm-none-eabi-ar', 'rcs', f'{E}/lib.a', *ob])
    sh(f'{G}/arm-none-eabi-g++ {F} -T {E}/emu.ld -nostartfiles --specs=nano.specs --specs=nosys.specs -Wl,--gc-sections -u _printf_float {E}/emu.o {E}/sketch.o {E}/lib.a -lm -lc -lgcc -o {E}/emu.elf')
    d = sh(f'{G}/arm-none-eabi-objdump -d {E}/emu.elf'); print(k, 'emulator build OK, library objects taken from the Nano build:', len(ob), '| DSP instructions (smlad*):', len(re.findall(r'\tsmlad', d)))
if cmd == 'noble':                                                 # USB-only build, to compare with the build lines reported from the board
    B = f'{W}/n{k}'; shutil.rmtree(B, ignore_errors=True); os.makedirs(f'{B}/src'); shutil.copytree(f'{FOLD[k]}/b3_cascade', f'{B}/src/b3_cascade'); q = f'{B}/src/b3_cascade/b3_config.h'; c = open(q).read(); assert '#define B3_USE_BLE 1' in c; open(q, 'w').write(c.replace('#define B3_USE_BLE 1', '#define B3_USE_BLE 0'))
    o = sh(f'{CLI} compile -b arduino:mbed_nano:nano33ble --build-path {B}/out {B}/src/b3_cascade'); print(k, 'NANO BUILD (BLE off):', ' | '.join(l for l in o.split('\n') if l.startswith(('Sketch uses', 'Global variables'))))
if cmd == 'run':
    import numpy as np; E = f'{B}/emu'; z = np.load('/content/verify/verify.npz'); (z['qi'] if k == '1' else z['qi2']).tofile(f'{E}/clips.bin'); z['audio'].astype('<i2').tofile(f'{E}/audio.bin')
    open(f'{E}/boot.bin', 'wb'); r = subprocess.run(f'cd {E} && timeout 3000 qemu-system-arm -M mps2-an386 -cpu cortex-m4 -nographic -monitor none -serial none -semihosting-config enable=on,target=native -icount shift=0,sleep=off -kernel emu.elf', shell=True, capture_output=True, text=True); print('qemu exit', r.returncode, (r.stdout + r.stderr)[-400:])
    t = open(f'{E}/out.txt', errors='ignore').read(); shutil.copy(f'{E}/out.txt', f'/content/emu/out{k}.txt'); print('\n'.join(l for l in t.split('\n') if re.match(r'# |MODEL|TIMING|LATENCY|SELFTEST|EMU', l)))
    Q = np.fromfile(f'{E}/clips_out.bin', np.int8).reshape(-1, 11); H = z['qo'] if k == '1' else z['qo2']; d = np.abs(Q.astype(int) - H.astype(int)); print(f'{k} CLIPS emulated Cortex-M4 vs host: {len(Q)} clips, same top class {np.mean(Q.argmax(1) == H.argmax(1))*100:.1f} %, max int8 difference {d.max()}, exact values {np.mean(d == 0)*100:.1f} %')
print('EMU', cmd, k, 'OK')
