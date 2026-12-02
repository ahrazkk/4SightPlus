// USB CDC link to the host via TinyUSB, never blocking the safety loop.
//
// The rule: if the host is not reading (Pi crashed, cable half-plugged, app paused),
// the TX buffer fills. A blocking write would then freeze the safety loop and the
// motors with it. So we check free space first and DROP the frame instead; the host
// sees the gap in sequence numbers. Safety never waits for the host.
//
// STATUS: NOT yet compiled or run on hardware.
#include "link.h"

#include "tusb.h"

static uint32_t tx_dropped = 0;

void link_init(void) { tusb_init(); }

void link_task(void) { tud_task(); }  // call every loop iteration

bool link_send(const uint8_t *buf, size_t n) {
    if (!tud_cdc_connected() || tud_cdc_write_available() < n) {
        tx_dropped++;
        return false;
    }
    tud_cdc_write(buf, (uint32_t)n);
    tud_cdc_write_flush();
    return true;
}

size_t link_read(uint8_t *buf, size_t max) {
    if (!tud_cdc_available()) return 0;
    return tud_cdc_read(buf, (uint32_t)max);
}

uint32_t link_tx_dropped(void) { return tx_dropped; }
