// VL53L5CX wrapper over ST's ULD: init (firmware upload), start ranging, read on INT.
// STATUS: NOT yet compiled or run on hardware.
#include "tof.h"

#include "board.h"
#include "hardware/gpio.h"
#include "safety.h"
#include "vl53l5cx_api.h"  // ST ULD

static VL53L5CX_Configuration dev;
static VL53L5CX_ResultsData results;
static volatile bool data_ready_flag = false;

// The ISR only sets a flag. No I2C in interrupt context: an I2C read takes milliseconds
// and would block every other interrupt for that long.
static void tof_int_isr(uint gpio, uint32_t events) {
    (void)events;
    if (gpio == PIN_TOF_INT) data_ready_flag = true;
}

int tof_init(void) {
    gpio_init(PIN_TOF_LPN);
    gpio_set_dir(PIN_TOF_LPN, GPIO_OUT);
    gpio_put(PIN_TOF_LPN, 1);

    dev.platform.address = VL53L5CX_DEFAULT_I2C_ADDRESS;  // 0x52 (8-bit form)
    uint8_t alive = 0;
    if (vl53l5cx_is_alive(&dev, &alive) || !alive) return -1;
    if (vl53l5cx_init(&dev)) return -2;  // uploads ~84 KB: ~1.9 s at 400 kHz [computed]
    if (vl53l5cx_set_resolution(&dev, VL53L5CX_RESOLUTION_8X8)) return -3;
    if (vl53l5cx_set_ranging_frequency_hz(&dev, TOF_FREQ_HZ)) return -4;
    if (vl53l5cx_start_ranging(&dev)) return -5;

#if TOF_USE_INT
    gpio_init(PIN_TOF_INT);
    gpio_set_dir(PIN_TOF_INT, GPIO_IN);
    gpio_pull_up(PIN_TOF_INT);
    gpio_set_irq_enabled_with_callback(PIN_TOF_INT, GPIO_IRQ_EDGE_FALL, true, &tof_int_isr);
#else
    (void)tof_int_isr;
#endif
    return 0;
}

bool tof_take_ready(void) {
#if TOF_USE_INT
    if (!data_ready_flag) return false;
    data_ready_flag = false;
    return true;
#else
    // INT and LPn are not on the Qwiic cable. Polling data-ready over I2C costs one
    // short transaction per loop, which is fine until the INT wire is soldered.
    uint8_t ready = 0;
    return vl53l5cx_check_data_ready(&dev, &ready) == 0 && ready;
#endif
}

// Reads one frame and converts it to the protocol's orientation:
// row 0 = top, col 0 = the user's left, status 255 = no target in that zone.
int tof_read(uint16_t dist_mm[64], uint8_t status[64]) {
    if (vl53l5cx_get_ranging_data(&dev, &results)) return -1;
    for (int r = 0; r < 8; r++) {
        for (int c = 0; c < 8; c++) {
            int src_r = TOF_FLIP_Y ? 7 - r : r;
            int src_c = TOF_FLIP_X ? 7 - c : c;
            int z = src_r * 8 + src_c;
            int out = r * 8 + c;
            if (results.nb_target_detected[z] == 0) {
                dist_mm[out] = 0;
                status[out] = STATUS_NO_TARGET;
            } else {
                int16_t d = results.distance_mm[VL53L5CX_NB_TARGET_PER_ZONE * z];
                dist_mm[out] = d > 0 ? (uint16_t)d : 0;
                status[out] = results.target_status[VL53L5CX_NB_TARGET_PER_ZONE * z];
            }
        }
    }
    return 0;
}
