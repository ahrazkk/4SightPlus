// Head pitch from a 6-axis IMU (accelerometer + gyro) with a complementary filter.
// Pure math, host-tested. The accelerometer knows where "down" is but is noisy and
// is fooled by walking bumps; the gyro is smooth but drifts. Blend them: trust the
// gyro over short times and the accelerometer over long times.
#ifndef FOURSIGHT_TILT_H
#define FOURSIGHT_TILT_H

#include <stdint.h>

typedef struct {
    float pitch_deg;  // + = looking up
    float roll_deg;
    float alpha;      // 0.98: time constant ~ alpha*dt/(1-alpha) ~ 0.5 s at 100 Hz
    int initialised;
} tilt_t;

void tilt_init(tilt_t *t, float alpha);
// Axes in the head frame: x = right, y = forward, z = up. ax..az in g, gx in deg/s
// (rotation about x = nodding). Map the IMU's chip axes to this frame in imu.c.
void tilt_update(tilt_t *t, float ax, float ay, float az, float gx_dps, float gy_dps, float dt_s);
// Pitch/roll -> Q14 quaternion for the IMU protocol message (same convention as the host).
void tilt_to_quat_q14(const tilt_t *t, int16_t q[4]);

#endif
