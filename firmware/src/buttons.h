// Button debounce + short/long/double press detection. Pure: feed the raw pin level
// and the time every ~10 ms; it returns an event when one completes.
#ifndef FOURSIGHT_BUTTONS_H
#define FOURSIGHT_BUTTONS_H

#include <stdbool.h>
#include <stdint.h>

enum { BTN_NONE = 0, BTN_SHORT = 1, BTN_LONG = 2, BTN_DOUBLE = 3 };

#define BTN_DEBOUNCE_MS 20   // level must be stable this long to count
#define BTN_LONG_MS 700
#define BTN_DOUBLE_GAP_MS 300

typedef struct {
    bool stable;         // debounced level, true = pressed
    bool last_raw;
    uint32_t raw_since;  // when last_raw last changed
    uint32_t down_at;
    uint32_t up_at;
    bool long_sent;
    bool pending_short;  // a short press waiting to see if a second one follows
} button_t;

void button_init(button_t *b);
// pressed = raw level after accounting for the pull-up (active low pin -> !gpio_get()).
int button_poll(button_t *b, bool pressed, uint32_t now_ms);

#endif
