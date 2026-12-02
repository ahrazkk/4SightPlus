#include "tilt.h"

#include <math.h>

#define RAD2DEG 57.29577951308232f
#define DEG2RADF 0.017453292519943295f

void tilt_init(tilt_t *t, float alpha) {
    t->pitch_deg = 0.0f;
    t->roll_deg = 0.0f;
    t->alpha = alpha;
    t->initialised = 0;
}

void tilt_update(tilt_t *t, float ax, float ay, float az, float gx_dps, float gy_dps, float dt_s) {
    // Gravity seen from the head: looking up tilts the forward axis (y) away from down.
    float acc_pitch = atan2f(ay, sqrtf(ax * ax + az * az)) * RAD2DEG;
    float acc_roll = atan2f(-ax, az) * RAD2DEG;
    if (!t->initialised) {  // start from the accelerometer, not from zero
        t->pitch_deg = acc_pitch;
        t->roll_deg = acc_roll;
        t->initialised = 1;
        return;
    }
    t->pitch_deg = t->alpha * (t->pitch_deg + gx_dps * dt_s) + (1.0f - t->alpha) * acc_pitch;
    t->roll_deg = t->alpha * (t->roll_deg + gy_dps * dt_s) + (1.0f - t->alpha) * acc_roll;
}

void tilt_to_quat_q14(const tilt_t *t, int16_t q[4]) {
    float p = t->pitch_deg * DEG2RADF / 2.0f;
    float r = t->roll_deg * DEG2RADF / 2.0f;
    float w = cosf(r) * cosf(p), x = cosf(r) * sinf(p);
    float y = sinf(r) * cosf(p), z = -sinf(r) * sinf(p);
    q[0] = (int16_t)lroundf(w * 16384.0f);
    q[1] = (int16_t)lroundf(x * 16384.0f);
    q[2] = (int16_t)lroundf(y * 16384.0f);
    q[3] = (int16_t)lroundf(z * 16384.0f);
}
