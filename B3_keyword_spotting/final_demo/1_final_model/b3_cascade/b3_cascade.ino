// =====================================================================================
// b3_cascade.ino  -  B3 keyword spotting, end to end, on the Arduino Nano 33 BLE Sense
//
//   PDM mic 16 kHz -> 1 s audio ring (32 KB) -> micro frontend (CONTINUOUS state;
//   30 ms window, 20 ms step, 40 channels, PCAN on = same settings as training)
//   -> every 250 ms hop: energy gate -> wake model (DS-CNN16: marvin / other / silence)
//   -> after a wake: ONE command-model invoke (pruned temporal TC-ResNet, 1.04 M MACs) on the 1 s window that ends DELAY later
//   -> "CMD,<label>,<conf 0-255>,<millis>" on USB serial (always) and BLE NUS (optional)
//
// Toolchain it was written for (Person A's setup): Arduino IDE 2.3.x, board package
// "Arduino Mbed OS Nano Boards" 4.6.0, library Harvard_TinyMLx 1.2.4-Alpha (bundles TFLM
// and the micro frontend), optional library ArduinoBLE.
// Settings: b3_config.h | models: model_wake.h, model_cmd.h | self-test: golden_vectors.h
// Written by Person C. Compiled and run in a Cortex-M4 emulator by Person C, NOT flashed - see README.
// =====================================================================================
#include <TensorFlowLite.h>
#include <PDM.h>
#include <math.h>
#include <string.h>

#include "b3_config.h"
#ifndef B3_WAKE_CONSEC
#define B3_WAKE_CONSEC 1              // wake fires after this many consecutive hops with p(marvin) >= threshold
#endif
#include "model_wake.h"
#include "model_cmd.h"
#if B3_SELFTEST
#include "golden_vectors.h"
#endif

#if !B3_TFLM_NEW_API
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/version.h"
#endif
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/experimental/microfrontend/lib/frontend.h"
#include "tensorflow/lite/experimental/microfrontend/lib/frontend_util.h"
#if B3_USE_BLE
#include <ArduinoBLE.h>
#endif

struct Net;                           // needed first: the Arduino builder puts function prototypes above the struct

// ----------------------------------- constants ---------------------------------------
static const int SR = 16000;          // samples per second
static const int HOP = 4000;          // 250 ms
static const int WIN = 16000;         // 1 s analysis window
static const int NCH = 40;            // filterbank channels
static const int NFR = 49;            // frames per window
static const int FSTEP = 320;         // 20 ms frame step
static const char* kCmdNames[11] = {"silence", "unknown", "marvin", "left", "right", "up",
                                    "down", "go", "stop", "on", "off"};
static const int kWakeMarvin = 0;     // wake model classes: [marvin, other, silence]

// ----------------------------------- audio ring --------------------------------------
#define RING_N 16384                  // 1.024 s of int16 = 32 KB (simulation: >= 1.0 s needed)
static int16_t g_ring[RING_N];
static volatile uint32_t g_written = 0;     // total samples written by the PDM callback
static volatile uint32_t g_consumed = 0;    // total samples fed to the frontend
static volatile uint32_t g_last_cb_us = 0;
static volatile uint32_t g_isr_overflows = 0;
static int16_t g_pdm_tmp[512];

static void onPDMdata() {
  int bytes = PDM.available();
  if (bytes > (int)sizeof(g_pdm_tmp)) bytes = sizeof(g_pdm_tmp);
  PDM.read(g_pdm_tmp, bytes);
  const int n = bytes / 2;
  uint32_t w = g_written;
  for (int i = 0; i < n; i++) g_ring[(w + i) & (RING_N - 1)] = g_pdm_tmp[i];
  g_written = w + n;
  g_last_cb_us = micros();
  if (g_written - g_consumed > RING_N) g_isr_overflows++;
}

// ------------------------------ frontend + frame ring --------------------------------
#define FRING 128                      // raw frontend frames kept (49 needed per window)
static uint16_t g_frames[FRING][NCH];
static uint32_t g_nframes = 0;         // total frames produced since boot / last resync
static uint32_t g_nframes_at_reset = 0;
static FrontendState g_fe;
static float g_hop_sumsq = 0.0f;

static bool fe_init(FrontendState* st) {
  FrontendConfig c;                      // identical to TF audio_microfrontend defaults used in training
  c.window.size_ms = 30;
  c.window.step_size_ms = 20;
  c.filterbank.num_channels = NCH;
  c.filterbank.lower_band_limit = 125.0f;
  c.filterbank.upper_band_limit = 7500.0f;
  c.noise_reduction.smoothing_bits = 10;
  c.noise_reduction.even_smoothing = 0.025f;
  c.noise_reduction.odd_smoothing = 0.06f;
  c.noise_reduction.min_signal_remaining = 0.05f;
  c.pcan_gain_control.enable_pcan = 1;
  c.pcan_gain_control.strength = 0.95f;
  c.pcan_gain_control.offset = 80.0f;
  c.pcan_gain_control.gain_bits = 21;
  c.log_scale.enable_log = 1;
  c.log_scale.scale_shift = 6;
  return FrontendPopulateState(&c, st, SR) != 0;
}

// feed samples [g_consumed, upto) from the ring into the continuous frontend
static int16_t g_lin[FSTEP];
static void feed_until(uint32_t upto) {
  while (g_consumed < upto) {
    uint32_t n = upto - g_consumed;
    if (n > (uint32_t)FSTEP) n = FSTEP;
    const uint32_t c0 = g_consumed;
    for (uint32_t i = 0; i < n; i++) {
      const int16_t s = g_ring[(c0 + i) & (RING_N - 1)];
      g_lin[i] = s;
      g_hop_sumsq += (float)s * (float)s;
    }
    const int16_t* p = g_lin;
    size_t left = n;
    while (left > 0) {
      size_t nread = 0;
      FrontendOutput out = FrontendProcessSamples(&g_fe, p, left, &nread);
      if (out.size == (size_t)NCH) {
        memcpy(g_frames[g_nframes % FRING], out.values, NCH * sizeof(uint16_t));
        g_nframes++;
      }
      if (nread == 0) break;
      p += nread;
      left -= nread;
    }
    g_consumed = c0 + n;
  }
}

// ------------------------------------ TFLM -------------------------------------------
#if B3_TFLM_NEW_API
static tflite::MicroMutableOpResolver<10> g_resolver;
#else
static tflite::MicroErrorReporter g_err_impl;
static tflite::ErrorReporter* g_err = &g_err_impl;
static tflite::MicroMutableOpResolver<10> g_resolver(g_err);
#endif
alignas(16) static uint8_t g_wake_arena[B3_WAKE_ARENA];
alignas(16) static uint8_t g_cmd_arena[B3_CMD_ARENA];

struct Net {
  const char* name;
  tflite::MicroInterpreter* itp;
  TfLiteTensor* in;
  TfLiteTensor* out;
  float inv_in_scale;
  int in_zp;
  float out_scale;
  int out_zp;
  int n_out;
};
static Net g_wake = {"wake"}, g_cmd = {"cmd"};

static tflite::MicroInterpreter* make_itp(int which, const tflite::Model* m) {
#if B3_TFLM_NEW_API
  if (which == 0) { static tflite::MicroInterpreter i(m, g_resolver, g_wake_arena, B3_WAKE_ARENA); return &i; }
  static tflite::MicroInterpreter j(m, g_resolver, g_cmd_arena, B3_CMD_ARENA); return &j;
#else
  if (which == 0) { static tflite::MicroInterpreter i(m, g_resolver, g_wake_arena, B3_WAKE_ARENA, g_err); return &i; }
  static tflite::MicroInterpreter j(m, g_resolver, g_cmd_arena, B3_CMD_ARENA, g_err); return &j;
#endif
}

static bool net_init(Net& n, int which, const unsigned char* data) {
  const tflite::Model* m = tflite::GetModel(data);
#ifdef TFLITE_SCHEMA_VERSION
  if (m->version() != TFLITE_SCHEMA_VERSION) { Serial.print("# ERROR schema version, model "); Serial.println(n.name); return false; }
#endif
  n.itp = make_itp(which, m);
  if (n.itp->AllocateTensors() != kTfLiteOk) {
    Serial.print("# ERROR AllocateTensors failed for "); Serial.print(n.name);
    Serial.println(" -> raise its arena in b3_config.h or add the missing op to the resolver");
    return false;
  }
  n.in = n.itp->input(0);
  n.out = n.itp->output(0);
  if (n.in->type != kTfLiteInt8 || n.out->type != kTfLiteInt8 || n.in->bytes != (size_t)(NFR * NCH)) {
    Serial.print("# ERROR unexpected tensor type/shape in "); Serial.println(n.name); return false;
  }
  n.inv_in_scale = 1.0f / n.in->params.scale;
  n.in_zp = n.in->params.zero_point;
  n.out_scale = n.out->params.scale;
  n.out_zp = n.out->params.zero_point;
  n.n_out = n.out->dims->data[n.out->dims->size - 1];
  Serial.print("MODEL,"); Serial.print(n.name);
  Serial.print(",arena_used_bytes="); Serial.print((unsigned long)n.itp->arena_used_bytes());
  Serial.print(",in_scale="); Serial.print(n.in->params.scale, 6);
  Serial.print(",in_zp="); Serial.print(n.in_zp);
  Serial.print(",classes="); Serial.println(n.n_out);
  return true;
}

// training mapping: x = min(raw * 10/256, 26); q = round(x / scale) + zp   (NOT the micro_speech /666 formula)
static inline int8_t quant(const Net& n, uint16_t raw) {
  float v = raw * (10.0f / 256.0f);
  if (v > 26.0f) v = 26.0f;
  long q = lroundf(v * n.inv_in_scale) + n.in_zp;
  if (q < -128) q = -128;
  if (q > 127) q = 127;
  return (int8_t)q;
}

static void fill_input(const Net& n, uint32_t jlast) {
  int8_t* d = n.in->data.int8;
  for (int f = 0; f < NFR; f++) {
    const uint16_t* fr = g_frames[(jlast - (NFR - 1) + f) % FRING];
    for (int c = 0; c < NCH; c++) d[f * NCH + c] = quant(n, fr[c]);
  }
}

static inline float prob(const Net& n, int i) { return (n.out->data.int8[i] - n.out_zp) * n.out_scale; }

// ------------------------------------ link -------------------------------------------
#if B3_USE_BLE
static BLEService g_nus("6E400001-B5A3-F393-E0A9-E50E24DCCA9E");
static BLECharacteristic g_tx("6E400003-B5A3-F393-E0A9-E50E24DCCA9E", BLENotify, 64);
static BLECharacteristic g_rx("6E400002-B5A3-F393-E0A9-E50E24DCCA9E", BLEWrite | BLEWriteWithoutResponse, 64);
static bool g_ble_ok = false;
#endif

static void link_begin() {
#if B3_USE_BLE
  if (BLE.begin()) {
    BLE.setLocalName("B3-KWS");
    BLE.setAdvertisedService(g_nus);
    g_nus.addCharacteristic(g_tx);
    g_nus.addCharacteristic(g_rx);
    BLE.addService(g_nus);
    BLE.advertise();
    g_ble_ok = true;
    Serial.println("# BLE advertising as B3-KWS (Nordic UART Service)");
  } else {
    Serial.println("# BLE.begin() failed -> USB serial only");
  }
#else
  Serial.println("# BLE disabled (B3_USE_BLE 0) -> USB serial only");
#endif
}

static inline void link_poll() {
#if B3_USE_BLE
  if (g_ble_ok) BLE.poll();
#endif
}

static uint32_t link_send(const char* label, uint8_t conf) {   // returns BLE time in us
  char msg[48];
  int n = snprintf(msg, sizeof(msg), "CMD,%s,%u,%lu\n", label, (unsigned)conf, (unsigned long)millis());
  Serial.write(msg, n);
  uint32_t t0 = micros();
#if B3_USE_BLE
  if (g_ble_ok && BLE.connected()) {
    for (int i = 0; i < n; i += 20) g_tx.writeValue((const uint8_t*)msg + i, (n - i) < 20 ? (n - i) : 20);
  }
#endif
  return micros() - t0;
}

// ------------------------------------ self-test --------------------------------------
#if B3_SELFTEST
static uint16_t g_test_frames[NFR][NCH];
static int max_out_diff(const Net& n, const int8_t* expected) {
  int md = 0;
  for (int i = 0; i < n.n_out; i++) { int d = abs((int)n.out->data.int8[i] - (int)expected[i]); if (d > md) md = d; }
  return md;
}
static void selftest() {
  // 1) both models on the host-quantised golden inputs
  memcpy(g_wake.in->data.int8, g_gold_wake_input, NFR * NCH); g_wake.itp->Invoke();
  Serial.print("SELFTEST,wake_model,max_abs_diff_int8="); Serial.print(max_out_diff(g_wake, g_gold_wake_output));
  Serial.println(",expect 0..2");
  memcpy(g_cmd.in->data.int8, g_gold_cmd_input, NFR * NCH); g_cmd.itp->Invoke();
  Serial.print("SELFTEST,cmd_model,max_abs_diff_int8="); Serial.print(max_out_diff(g_cmd, g_gold_cmd_output));
  Serial.println(",expect 0..2");
  // 2) frontend on the golden audio from a FRESH state, compared with the host frames
  FrontendState st;
  if (!fe_init(&st)) { Serial.println("SELFTEST,frontend,init_failed"); return; }
  int nf = 0; const int16_t* p = g_gold_wake_audio; size_t left = WIN;
  while (left > 0 && nf < NFR) {
    size_t nread = 0;
    FrontendOutput o = FrontendProcessSamples(&st, p, left, &nread);
    if (o.size == (size_t)NCH) { memcpy(g_test_frames[nf], o.values, NCH * sizeof(uint16_t)); nf++; }
    if (nread == 0) break;
    p += nread; left -= nread;
  }
  FrontendFreeStateContents(&st);
  int exact = 0, maxd = 0;
  for (int f = 0; f < nf; f++) for (int c = 0; c < NCH; c++) {
    int d = abs((int)g_test_frames[f][c] - (int)g_gold_wake_frames[f * NCH + c]);
    if (d == 0) exact++;
    if (d > maxd) maxd = d;
  }
  Serial.print("SELFTEST,frontend,frames="); Serial.print(nf); Serial.print("/49,exact_values=");
  Serial.print(exact); Serial.print("/"); Serial.print(nf * NCH); Serial.print(",max_abs_diff="); Serial.println(maxd);
  // 3) wake model on the DEVICE frontend output vs the host probability
  int8_t* d = g_wake.in->data.int8;
  for (int f = 0; f < NFR; f++) for (int c = 0; c < NCH; c++) d[f * NCH + c] = quant(g_wake, g_test_frames[f][c]);
  g_wake.itp->Invoke();
  Serial.print("SELFTEST,end_to_end_wake,p_marvin_device="); Serial.print(prob(g_wake, kWakeMarvin), 3);
  Serial.print(",p_marvin_host="); Serial.println((g_gold_wake_output[kWakeMarvin] - g_wake.out_zp) * g_wake.out_scale, 3);
}
#endif

static void time_models() {
  memset(g_wake.in->data.int8, 0, NFR * NCH); memset(g_cmd.in->data.int8, 0, NFR * NCH);
  uint32_t t0 = micros(); for (int i = 0; i < 10; i++) g_wake.itp->Invoke(); uint32_t tw = (micros() - t0) / 10;
  t0 = micros(); for (int i = 0; i < 3; i++) g_cmd.itp->Invoke(); uint32_t tc = (micros() - t0) / 3;
  Serial.print("TIMING,wake_invoke_ms="); Serial.print(tw / 1000.0f, 2);
  Serial.print(",cmd_invoke_ms="); Serial.print(tc / 1000.0f, 2);
  Serial.print(",cmd_model="); Serial.println(B3_MODEL_NAME);
  Serial.print("LATENCY_CHECK,cmd_invoke_ms="); Serial.print(tc / 1000.0f, 2);
  Serial.println(tc < 250000UL ? ",limit_ms=250,PASS" : ",limit_ms=250,FAIL");
}

// ------------------------------------ state ------------------------------------------
enum Mode { IDLE, WAIT_CMD };
static Mode g_mode = IDLE;
static uint32_t g_next_hop = WIN, g_next_wake_ok = 0, g_cmd_target = 0, g_wake_sample = 0;
static float g_wake_p = 0.0f;
static int g_wake_hits = 0;
// statistics (reset every B3_STAT_PERIOD_S of audio)
static uint32_t s_hops = 0, s_gate_open = 0, s_wake_runs = 0, s_cmd_runs = 0, s_wakes = 0, s_cmds = 0;
static uint32_t s_fe_us = 0, s_wake_us = 0, s_wake_max = 0, s_cmd_us = 0, s_cmd_max = 0, s_busy_us = 0;
static uint32_t s_worst_hop_us = 0, s_max_backlog = 0, s_resyncs = 0, s_period_start = WIN;
static uint32_t g_fe_us_since_hop = 0;

static void print_stats(uint32_t e) {
  const float period_us = (e - s_period_start) * (1e6f / SR);
  Serial.print("STAT,t_s="); Serial.print(e / (float)SR, 1);
  Serial.print(",hops="); Serial.print(s_hops);
  Serial.print(",gate_open_pct="); Serial.print(s_hops ? 100.0f * s_gate_open / s_hops : 0.0f, 1);
  Serial.print(",wake_runs="); Serial.print(s_wake_runs);
  Serial.print(",wakes="); Serial.print(s_wakes);
  Serial.print(",cmd_runs="); Serial.print(s_cmd_runs);
  Serial.print(",cmds_sent="); Serial.print(s_cmds);
  Serial.print(",fe_ms_per_hop="); Serial.print(s_hops ? s_fe_us / 1000.0f / s_hops : 0.0f, 2);
  Serial.print(",wake_ms_avg="); Serial.print(s_wake_runs ? s_wake_us / 1000.0f / s_wake_runs : 0.0f, 2);
  Serial.print(",wake_ms_max="); Serial.print(s_wake_max / 1000.0f, 2);
  Serial.print(",cmd_ms_avg="); Serial.print(s_cmd_runs ? s_cmd_us / 1000.0f / s_cmd_runs : 0.0f, 1);
  Serial.print(",cmd_ms_max="); Serial.print(s_cmd_max / 1000.0f, 1);
  Serial.print(",worst_hop_ms="); Serial.print(s_worst_hop_us / 1000.0f, 1);
  Serial.print(",duty_pct="); Serial.print(period_us > 0 ? 100.0f * s_busy_us / period_us : 0.0f, 1);
  Serial.print(",max_backlog_ms="); Serial.print(s_max_backlog / 16.0f, 0);
  Serial.print(",resyncs="); Serial.print(s_resyncs);
  Serial.print(",isr_overflows="); Serial.println((unsigned long)g_isr_overflows);
  s_hops = s_gate_open = s_wake_runs = s_cmd_runs = s_wakes = s_cmds = 0;
  s_fe_us = s_wake_us = s_wake_max = s_cmd_us = s_cmd_max = s_busy_us = s_worst_hop_us = s_max_backlog = 0;
  s_period_start = e;
}

static void process_hop(uint32_t e) {
  const float hop_db = 10.0f * log10f(g_hop_sumsq / HOP / (32768.0f * 32768.0f) + 1e-14f);
  g_hop_sumsq = 0.0f;
  s_hops++;
  uint32_t hop_busy = g_fe_us_since_hop;
  s_fe_us += g_fe_us_since_hop; s_busy_us += g_fe_us_since_hop; g_fe_us_since_hop = 0;
  if (g_nframes - g_nframes_at_reset < (uint32_t)NFR) return;      // after a resync: wait for a full window
  const uint32_t jlast = g_nframes - 1;                            // newest frame ends at sample e

  if (g_mode == IDLE) {
    if (e >= g_next_wake_ok && hop_db >= B3_GATE_DB) {
      s_gate_open++;
      uint32_t t0 = micros();
      fill_input(g_wake, jlast);
      g_wake.itp->Invoke();
      const uint32_t dt = micros() - t0;
      s_wake_runs++; s_wake_us += dt; s_busy_us += dt; hop_busy += dt; if (dt > s_wake_max) s_wake_max = dt;
      const float p = prob(g_wake, kWakeMarvin);
      g_wake_hits = (p >= B3_THR_WAKE) ? g_wake_hits + 1 : 0;
      if (g_wake_hits >= B3_WAKE_CONSEC) {
        g_wake_hits = 0;
        g_mode = WAIT_CMD; s_wakes++;
        g_wake_sample = e; g_wake_p = p;
        g_cmd_target = e + (uint32_t)B3_DELAY_HOPS * HOP;
        g_next_wake_ok = e + (uint32_t)(B3_REFRACTORY_S * SR);
        Serial.print("WAKE,t_s="); Serial.print(e / (float)SR, 2); Serial.print(",p="); Serial.print(p, 3);
        Serial.print(",hop_db="); Serial.println(hop_db, 1);
      }
    } else {
      g_wake_hits = 0;                                             // gate closed or refractory: start counting again
      if (hop_db >= B3_GATE_DB) s_gate_open++;
    }
  } else if (e >= g_cmd_target) {                                   // WAIT_CMD and the window is complete
    uint32_t t0 = micros();
    fill_input(g_cmd, jlast);
    g_cmd.itp->Invoke();
    const uint32_t dt = micros() - t0;
    s_cmd_runs++; s_cmd_us += dt; s_busy_us += dt; hop_busy += dt; if (dt > s_cmd_max) s_cmd_max = dt;
    int best = 0;
    for (int i = 1; i < g_cmd.n_out; i++) if (g_cmd.out->data.int8[i] > g_cmd.out->data.int8[best]) best = i;
    const float conf = prob(g_cmd, best);
    const bool emit = best >= 3 && conf >= B3_THR_CMD;               // one of the 8 commands
    uint32_t ble_us = 0;
    if (emit) {
      ble_us = link_send(kCmdNames[best], (uint8_t)(conf * 255.0f + 0.5f));
      s_cmds++;
    }
    s_busy_us += ble_us; hop_busy += ble_us;
    // latency of this decision, measured from the end of the command's audio window
    noInterrupts(); const uint32_t w_now = g_written, cb_us = g_last_cb_us; interrupts();      // consistent copy (fixes rare 4294967 ms values)
    const float since_window_end_ms = (w_now - e) / 16.0f + (int32_t)(micros() - cb_us) / 1000.0f;
    Serial.print(emit ? "LAT,sent," : "LAT,rejected,"); Serial.print(kCmdNames[best]);
    Serial.print(",conf="); Serial.print(conf, 3);
    Serial.print(",wake_to_window_end_ms="); Serial.print((e - g_wake_sample) / 16.0f, 0);
    Serial.print(",cmd_invoke_ms="); Serial.print(dt / 1000.0f, 1);
    Serial.print(",link_ms="); Serial.print(ble_us / 1000.0f, 1);
    Serial.print(",window_end_to_send_ms="); Serial.println(since_window_end_ms, 0);
    g_mode = IDLE;
  }
  if (hop_busy > s_worst_hop_us) s_worst_hop_us = hop_busy;
  const uint32_t backlog = g_written - g_consumed;
  if (backlog > s_max_backlog) s_max_backlog = backlog;
  if (e - s_period_start >= (uint32_t)B3_STAT_PERIOD_S * SR) print_stats(e);
}

// ------------------------------------ Arduino ----------------------------------------
void setup() {
  Serial.begin(115200);
  const uint32_t t_wait = millis();
  while (!Serial && millis() - t_wait < 4000) {}                    // do not block forever without USB
  Serial.print("# B3 cascade | command model: "); Serial.println(B3_MODEL_NAME);
  Serial.print("# gate_db="); Serial.print(B3_GATE_DB, 1); Serial.print(" thr_wake="); Serial.print(B3_THR_WAKE, 2);
  Serial.print(" refractory_s="); Serial.print(B3_REFRACTORY_S, 2); Serial.print(" delay_s="); Serial.print(B3_DELAY_HOPS * 0.25f, 2);
  Serial.print(" thr_cmd="); Serial.print(B3_THR_CMD, 2);
  Serial.print(" wake_consec="); Serial.println(B3_WAKE_CONSEC);

  g_resolver.AddConv2D();
  g_resolver.AddDepthwiseConv2D();
  g_resolver.AddAveragePool2D();
  g_resolver.AddMaxPool2D();
  g_resolver.AddReshape();
  g_resolver.AddFullyConnected();
  g_resolver.AddSoftmax();
  g_resolver.AddQuantize();
  g_resolver.AddDequantize();
  g_resolver.AddAdd();                                              // residual connections of the temporal command model
  if (!net_init(g_wake, 0, g_wake_model) || !net_init(g_cmd, 1, g_cmd_model)) {
    Serial.println("# HALT: model setup failed");
    while (true) delay(1000);
  }
  time_models();
#if B3_SELFTEST
  selftest();
#endif
  if (!fe_init(&g_fe)) { Serial.println("# HALT: FrontendPopulateState failed"); while (true) delay(1000); }
  link_begin();

  PDM.onReceive(onPDMdata);
  if (!PDM.begin(1, SR)) { Serial.println("# HALT: PDM.begin failed"); while (true) delay(1000); }
  PDM.setGain(B3_PDM_GAIN);
  Serial.println("# READY - say \"Marvin\", then a command (left/right/up/down/go/stop/on/off)");
}

void loop() {
  link_poll();
  const uint32_t w = g_written;
  if (w - g_consumed > (uint32_t)(RING_N - 2 * FSTEP)) {           // fell a whole ring behind: audio lost
    s_resyncs++;
    g_consumed = w - HOP;
    g_next_hop = (g_consumed / HOP + 1) * HOP;
    FrontendReset(&g_fe);
    g_hop_sumsq = 0.0f;
    g_nframes_at_reset = g_nframes;
    g_mode = IDLE;
    Serial.println("# WARNING ring overrun -> resync (audio was lost)");
    return;
  }
  const uint32_t target = (w < g_next_hop) ? w : g_next_hop;
  if (target > g_consumed) {
    const uint32_t t0 = micros();
    feed_until(target);
    g_fe_us_since_hop += micros() - t0;
  }
  if (g_consumed == g_next_hop) {
    process_hop(g_next_hop);
    g_next_hop += HOP;
  }
}
