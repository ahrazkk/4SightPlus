// Non-blocking haptic pattern player (twin of foursight/sim/haptics_model.py).
// haptics_output() is a pure function of time and the active patterns, so the main
// loop calls it every tick and writes the result to the PWM pins. Nothing sleeps.
#ifndef FOURSIGHT_HAPTICS_H
#define FOURSIGHT_HAPTICS_H

#include <stdbool.h>
#include <stdint.h>

enum {
    PAT_OFF = 0,
    PAT_PULSE_SLOW = 1,  // 80 ms on every 600 ms
    PAT_PULSE_FAST = 2,  // 80 ms on every 250 ms
    PAT_CONTINUOUS = 3,
    PAT_TAP = 4,         // one 60 ms tap
    PAT_FAULT_HOST_LOST = 0x20,  // 3 long pulses every 30 s
    PAT_FAULT_SENSOR = 0x21,     // 2 long pulses every 5 s
};

typedef struct {
    uint8_t pattern;
    uint32_t start_ms, until_ms;
} haptic_cmd_t;

typedef struct {
    uint8_t level[2];  // 0 = left motor, 1 = right motor
    haptic_cmd_t cmd[2];
    uint8_t fault;
    uint32_t fault_start_ms;
} haptics_t;

void haptics_init(haptics_t *h);
bool haptics_pattern_on(uint8_t pattern, int64_t elapsed_ms);
void haptics_set_threat(haptics_t *h, const uint8_t threat[3]);
void haptics_command(haptics_t *h, uint8_t mask, uint8_t pattern, uint16_t duration_ms,
                     uint32_t now_ms);
void haptics_set_fault(haptics_t *h, uint8_t pattern, uint32_t now_ms);
void haptics_output(const haptics_t *h, uint32_t now_ms, bool out[2]);

#endif
