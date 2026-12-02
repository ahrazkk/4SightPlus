#ifndef FOURSIGHT_IMU_H
#define FOURSIGHT_IMU_H

#include <stdint.h>

int imu_init(void);  // 0 on success
// Reads one sample, updates the complementary filter, returns 0 on success.
int imu_poll(float dt_s, int16_t quat_q14[4], float *pitch_deg);

#endif
