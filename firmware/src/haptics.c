#include "haptics.h"

#include <string.h>

static const uint8_t LEVEL_PATTERN[4] = {PAT_OFF, PAT_PULSE_SLOW, PAT_PULSE_FAST, PAT_CONTINUOUS};

void haptics_init(haptics_t *h) { memset(h, 0, sizeof *h); }

bool haptics_pattern_on(uint8_t pattern, int64_t elapsed_ms) {
    if (pattern == PAT_OFF || elapsed_ms < 0) return false;
    switch (pattern) {
    case PAT_CONTINUOUS: return true;
    case PAT_PULSE_SLOW: return elapsed_ms % 600 < 80;
    case PAT_PULSE_FAST: return elapsed_ms % 250 < 80;
    case PAT_TAP: return elapsed_ms % 1000000 < 60;
    case PAT_FAULT_HOST_LOST: {
        int64_t ph = elapsed_ms % 30000;
        return ph < 3 * 500 && ph % 500 < 300;
    }
    case PAT_FAULT_SENSOR: {
        int64_t ph = elapsed_ms % 5000;
        return ph < 2 * 500 && ph % 500 < 300;
    }
    default: return false;
    }
}

void haptics_set_threat(haptics_t *h, const uint8_t threat[3]) {
    // side motor for the side sector, both motors for the centre sector
    h->level[0] = threat[0] > threat[1] ? threat[0] : threat[1];
    h->level[1] = threat[2] > threat[1] ? threat[2] : threat[1];
}

void haptics_command(haptics_t *h, uint8_t mask, uint8_t pattern, uint16_t duration_ms,
                     uint32_t now_ms) {
    for (int m = 0; m < 2; m++) {
        if (mask & (1u << m)) {
            h->cmd[m].pattern = pattern;
            h->cmd[m].start_ms = now_ms;
            h->cmd[m].until_ms = now_ms + duration_ms;
        }
    }
}

void haptics_set_fault(haptics_t *h, uint8_t pattern, uint32_t now_ms) {
    if (pattern != h->fault) {
        h->fault = pattern;
        h->fault_start_ms = now_ms;
    }
}

void haptics_output(const haptics_t *h, uint32_t now_ms, bool out[2]) {
    for (int m = 0; m < 2; m++) {
        uint8_t base = LEVEL_PATTERN[h->level[m] > 3 ? 3 : h->level[m]];
        bool on = haptics_pattern_on(base, now_ms);
        bool cmd_active = (int32_t)(h->cmd[m].until_ms - now_ms) > 0;
        if (cmd_active) {
            on = on || haptics_pattern_on(h->cmd[m].pattern,
                                          (int64_t)now_ms - (int64_t)h->cmd[m].start_ms);
        }
        if (base == PAT_OFF && !cmd_active) {
            on = on || haptics_pattern_on(h->fault, (int64_t)now_ms - (int64_t)h->fault_start_ms);
        }
        out[m] = on;
    }
}
