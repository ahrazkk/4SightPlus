// Pin map and board constants: the single source of truth for wiring.
// Target: Raspberry Pi Pico 2 (RP2350). GPIO are 3.3 V. Never feed 5 V into them.
//
// STATUS: written against the Pico SDK docs, NOT yet compiled or run on hardware.
// Verify every pin against the board you actually buy before powering it.
#ifndef FOURSIGHT_BOARD_H
#define FOURSIGHT_BOARD_H

// I2C0: VL53L5CX + IMU. Short wires -> 1 MHz (Fast-mode Plus); long or messy -> 400 kHz.
#define PIN_I2C_SDA 4
#define PIN_I2C_SCL 5
#define I2C_BAUD_HZ 400000  // start at 400 kHz; raise to 1 MHz once edges look clean on a scope

#define TOF_USE_INT 0   // 0 = poll data-ready over I2C (INT is not on the Qwiic cable)
#define PIN_TOF_INT 6   // data-ready, active low, open drain -> internal pull-up
#define PIN_TOF_LPN 7   // low-power / I2C enable. High = enabled
#define PIN_IMU_RST 8

#define PIN_MOTOR_L 14  // PWM -> motor driver board signal pin (Adafruit #5648: MOSFET + diode)
#define PIN_MOTOR_R 15
#define MOTOR_PWM_HZ 20000  // above hearing, so the motors do not whine

#define PIN_BTN_A 16    // to GND, internal pull-up, active low
#define PIN_BTN_B 17

#define PIN_VBUS_ADC 26 // optional: VBUS through a divider for low-battery warning

// VL53L5CX zone order. ST's ULD returns the grid mirrored relative to the scene
// [unverified: SparkFun's example notes the data is "transposed"]. The protocol sends
// row 0 = top, col 0 = user's left. Set these after a hand-wave test on the bench.
#define TOF_FLIP_X 1
#define TOF_FLIP_Y 0

#define TOF_FREQ_HZ 15
#define HOST_TIMEOUT_MS 500
#define TOF_STALE_MS 200
#define WATCHDOG_MS 500

#endif
