#include "buttons.h"

#include <string.h>

void button_init(button_t *b) { memset(b, 0, sizeof *b); }

int button_poll(button_t *b, bool pressed, uint32_t now_ms) {
    if (pressed != b->last_raw) {
        b->last_raw = pressed;
        b->raw_since = now_ms;
    }
    int event = BTN_NONE;
    bool settled = now_ms - b->raw_since >= BTN_DEBOUNCE_MS;
    if (settled && pressed != b->stable) {
        b->stable = pressed;
        if (pressed) {
            b->down_at = now_ms;
            b->long_sent = false;
        } else if (!b->long_sent) {
            if (b->pending_short) {  // second release before the gap expired
                b->pending_short = false;
                event = BTN_DOUBLE;
            } else {
                b->pending_short = true;
            }
            b->up_at = now_ms;
        }
    }
    if (b->stable && !b->long_sent && now_ms - b->down_at >= BTN_LONG_MS) {
        b->long_sent = true;
        b->pending_short = false;
        event = BTN_LONG;  // fires while still held, so it feels responsive
    }
    if (b->pending_short && !b->stable && now_ms - b->up_at > BTN_DOUBLE_GAP_MS) {
        b->pending_short = false;
        event = BTN_SHORT;
    }
    return event;
}
