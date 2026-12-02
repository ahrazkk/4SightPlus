#ifndef FOURSIGHT_TOF_H
#define FOURSIGHT_TOF_H

#include <stdbool.h>
#include <stdint.h>

int tof_init(void);        // 0 on success; negative = which step failed
bool tof_take_ready(void); // true once per INT edge (set by the ISR)
int tof_read(uint16_t dist_mm[64], uint8_t status[64]);

#endif
