// ST VL53L5CX ULD platform layer for the RP2350 (Pico SDK).
//
// The ULD (ST's portable driver) calls these functions for all I2C traffic. ST's
// template platform.h declares them; copy it into firmware/third_party/vl53l5cx_uld/
// and add `uint8_t address;` (8-bit form, 0x52) to VL53L5CX_Platform as ST does.
//
// Address detail an interviewer will ask about: ST documents use the 8-bit address
// 0x52 (write) / 0x53 (read). The Pico SDK wants the 7-bit address: 0x52 >> 1 = 0x29.
//
// STATUS: NOT yet compiled against the ULD or run on hardware.
#include <string.h>

#include "board.h"
#include "hardware/i2c.h"
#include "pico/stdlib.h"
#include "platform.h"  // from the ST ULD package

#define I2C_PORT i2c0
#define CHUNK 0x8000  // the ULD uploads its ~84 KB firmware in 32 KB writes

static uint8_t tx_buf[2 + CHUNK];  // register address + payload in ONE transaction

static uint8_t addr7(const VL53L5CX_Platform *p) { return (uint8_t)(p->address >> 1); }

uint8_t RdMulti(VL53L5CX_Platform *p, uint16_t reg, uint8_t *data, uint32_t size) {
    uint8_t a[2] = {(uint8_t)(reg >> 8), (uint8_t)reg};
    // write the 16-bit register address, keep the bus (repeated START), then read
    if (i2c_write_blocking(I2C_PORT, addr7(p), a, 2, true) != 2) return 1;
    if (i2c_read_blocking(I2C_PORT, addr7(p), data, size, false) != (int)size) return 1;
    return 0;
}

uint8_t WrMulti(VL53L5CX_Platform *p, uint16_t reg, uint8_t *data, uint32_t size) {
    while (size > 0) {  // split anything bigger than our staging buffer
        uint32_t n = size > CHUNK ? CHUNK : size;
        tx_buf[0] = (uint8_t)(reg >> 8);
        tx_buf[1] = (uint8_t)reg;
        memcpy(&tx_buf[2], data, n);
        if (i2c_write_blocking(I2C_PORT, addr7(p), tx_buf, n + 2, false) != (int)(n + 2)) return 1;
        reg = (uint16_t)(reg + n);
        data += n;
        size -= n;
    }
    return 0;
}

uint8_t RdByte(VL53L5CX_Platform *p, uint16_t reg, uint8_t *value) {
    return RdMulti(p, reg, value, 1);
}

uint8_t WrByte(VL53L5CX_Platform *p, uint16_t reg, uint8_t value) {
    return WrMulti(p, reg, &value, 1);
}

uint8_t Reset_Sensor(VL53L5CX_Platform *p) {
    (void)p;
    gpio_put(PIN_TOF_LPN, 0);
    sleep_ms(10);  // boot-time only: the safety loop is not running yet
    gpio_put(PIN_TOF_LPN, 1);
    sleep_ms(10);
    return 0;
}

// The sensor sends 32-bit words big-endian; the RP2350 is little-endian.
void SwapBuffer(uint8_t *buffer, uint16_t size) {
    for (uint32_t i = 0; i + 3 < size; i += 4) {
        uint32_t tmp = ((uint32_t)buffer[i] << 24) | ((uint32_t)buffer[i + 1] << 16) |
                       ((uint32_t)buffer[i + 2] << 8) | buffer[i + 3];
        memcpy(&buffer[i], &tmp, 4);
    }
}

uint8_t WaitMs(VL53L5CX_Platform *p, uint32_t ms) {
    (void)p;
    sleep_ms(ms);  // only used by the ULD during init/config, never in the ranging loop
    return 0;
}
