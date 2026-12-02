// LSM6DSOX 6-axis IMU over I2C (Adafruit STEMMA QT board, address 0x6A).
// Chosen over the BNO085 because BNO08x clock stretching is unreliable on RP2xxx I2C
// (see docs/HARDWARE.md). Register values below follow ST's LSM6DSOX datasheet as I
// understand it. STATUS: NOT yet run on hardware: check each one against DS12814.
#include "imu.h"

#include "board.h"
#include "hardware/i2c.h"
#include "tilt.h"

#define IMU_ADDR 0x6A       // 0x6B if the SDO/SA0 jumper is set
#define REG_WHO_AM_I 0x0F   // expect 0x6C
#define REG_CTRL1_XL 0x10   // accel ODR + full scale
#define REG_CTRL2_G 0x11    // gyro ODR + full scale
#define REG_CTRL3_C 0x12    // BDU, auto-increment
#define REG_OUTX_L_G 0x22   // gyro X,Y,Z then accel X,Y,Z: 12 bytes, little-endian

#define ACC_G_PER_LSB 0.000061f   // +-2 g: 0.061 mg/LSB
#define GYRO_DPS_PER_LSB 0.00875f // 250 dps: 8.75 mdps/LSB

static tilt_t tilt;

static int wr(uint8_t reg, uint8_t val) {
    uint8_t b[2] = {reg, val};
    return i2c_write_blocking(i2c0, IMU_ADDR, b, 2, false) == 2 ? 0 : -1;
}

static int rd(uint8_t reg, uint8_t *buf, size_t n) {
    if (i2c_write_blocking(i2c0, IMU_ADDR, &reg, 1, true) != 1) return -1;
    return i2c_read_blocking(i2c0, IMU_ADDR, buf, n, false) == (int)n ? 0 : -1;
}

int imu_init(void) {
    uint8_t who = 0;
    if (rd(REG_WHO_AM_I, &who, 1) || who != 0x6C) return -1;
    if (wr(REG_CTRL3_C, 0x44)) return -2;   // BDU=1 (no torn reads), IF_INC=1
    if (wr(REG_CTRL1_XL, 0x40)) return -3;  // 104 Hz, +-2 g
    if (wr(REG_CTRL2_G, 0x40)) return -4;   // 104 Hz, 250 dps
    tilt_init(&tilt, 0.98f);
    return 0;
}

static float s16(const uint8_t *p) { return (float)(int16_t)(p[0] | (p[1] << 8)); }

int imu_poll(float dt_s, int16_t quat_q14[4], float *pitch_deg) {
    uint8_t b[12];
    if (rd(REG_OUTX_L_G, b, sizeof b)) return -1;
    // Chip axes -> head frame (x right, y forward, z up). This mapping depends on how
    // the board is glued to the frame: set it on the bench by nodding and reading values.
    float gx = s16(&b[0]) * GYRO_DPS_PER_LSB;
    float gy = s16(&b[2]) * GYRO_DPS_PER_LSB;
    float ax = s16(&b[6]) * ACC_G_PER_LSB;
    float ay = s16(&b[8]) * ACC_G_PER_LSB;
    float az = s16(&b[10]) * ACC_G_PER_LSB;
    tilt_update(&tilt, ax, ay, az, gx, gy, dt_s);
    tilt_to_quat_q14(&tilt, quat_q14);
    *pitch_deg = tilt.pitch_deg;
    return 0;
}
