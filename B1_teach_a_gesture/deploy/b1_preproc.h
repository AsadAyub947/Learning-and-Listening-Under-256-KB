#pragma once
// B1 preprocessing constants (generated 2026-12-20)
// Channel order (6DMG): ax, ay, az [g], gyro yaw, pitch, roll [rad/s]
#define B1_T 64
#define B1_NCH 6
#define B1_NBASE 14
#define B1_NCLS 20
static const float B1_MEAN[6] = {0.162033691f, 0.916861267f, 0.273927542f, -0.111676496f, 0.126112877f, -0.0491565501f};
static const float B1_STD[6]  = {0.707097461f, 0.643140342f, 0.718825664f, 3.57400559f, 2.59688174f, 0.971493823f};
static const float B1_DEG2RAD = 0.017453292f;          // Nano gyro is deg/s
// input quantisation: q = round(((raw - mean) / std) / scale + zero_point), clip to [-128, 127]
static const float B1_IN_SCALE_WIDE = 0.0691696405f;   static const int B1_IN_ZP_WIDE = -18;
static const float B1_IN_SCALE_NARROW = 0.0691696405f; static const int B1_IN_ZP_NARROW = -18;
// motion-threshold segmentation (tune with section 9b): e = abs(|a|-1) + w*|gyro|, start when e > on, end after HOLD samples < off
static const float B1_SEG_TH_ON = 0.25f, B1_SEG_TH_OFF = 0.15f, B1_SEG_GYRO_W = 0.25f;
static const int B1_SEG_HOLD = 6, B1_SEG_MIN_LEN = 20, B1_SEG_MAX_LEN = 240;  // samples at 60 Hz
static const int B1_SEG_PRE_ROLL = 8, B1_SEG_POST_ROLL = 10;  // keep a ring buffer so the gesture start is not cut
static const char* const B1_NAMES[20] = {"SWIPE_RIGHT", "SWIPE_LEFT", "SWIPE_UP", "SWIPE_DOWN", "SWIPE_UPRIGHT", "SWIPE_UPLEFT", "SWIPE_DOWNRIGHT", "SWIPE_DOWNLEFT", "POKE_RIGHT", "POKE_LEFT", "POKE_UP", "POKE_DOWN", "V_SHAPE", "X_SHAPE", "CIR_HOR_CLK", "CIR_HOR_CCLK", "CIR_VER_CLK", "CIR_VER_CCLK", "TWIST_CLK", "TWIST_CCLK"};
// final configuration: narrow conv2-3 + head, split conv1, random, 8-bit, capacity 573
// update rule: 30 steps per gesture, 5 new + 15 replayed samples per step, SGD lr 0.01 momentum 0.9
