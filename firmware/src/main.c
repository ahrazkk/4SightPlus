// 4Sight v2 safety MCU: timer-driven super-loop, no RTOS.
//
//   boot: watchdog -> I2C -> ToF init (84 KB firmware upload) -> IMU -> start ranging
//   loop: ToF frame ready? -> safety_update -> motors -> RANGE + SAFETY to host
//         every 10 ms: IMU, buttons, motor pattern tick
//         every 100 ms: HEARTBEAT; host heartbeat age -> standalone mode
//         USB RX: HOST_HB / HAPTIC_CMD / CONFIG
//         watchdog_update()
//
// Rules: the ISR only sets a flag; nothing in the loop blocks; motor patterns are a
// state machine evaluated from the clock; the host can never disable the hard floor.
//
// STATUS: written against the Pico SDK API, NOT yet compiled or run on hardware.
#include <string.h>

#include "board.h"
#include "buttons.h"
#include "hardware/clocks.h"
#include "hardware/gpio.h"
#include "hardware/i2c.h"
#include "hardware/pwm.h"
#include "hardware/watchdog.h"
#include "haptics.h"
#include "imu.h"
#include "link.h"
#include "pico/stdlib.h"
#include "proto.h"
#include "safety.h"
#include "tof.h"

static safety_config_t cfg;
static safety_state_t sstate;
static safety_output_t sout;
static haptics_t haptics;
static button_t btn_a, btn_b;
static proto_splitter_t rx_split;
static uint8_t tx[PROTO_MAX_ENCODED];
static uint8_t seq = 0;
static uint16_t faults = 0;
static uint32_t host_hb_ms = 0;
static bool host_seen = false;
static uint32_t last_tof_ms = 0;
static float pitch_deg = 0.0f;
static volatile bool debug_hang = false;

static uint32_t now_ms(void) { return to_ms_since_boot(get_absolute_time()); }
static uint32_t now_us(void) { return (uint32_t)time_us_64(); }

static void send(size_t n) {
    if (n) {
        link_send(tx, n);
        seq++;
    }
}

static void motors_init(void) {
    const uint pins[2] = {PIN_MOTOR_L, PIN_MOTOR_R};
    for (int i = 0; i < 2; i++) {
        gpio_set_function(pins[i], GPIO_FUNC_PWM);
        uint slice = pwm_gpio_to_slice_num(pins[i]);
        pwm_set_clkdiv(slice, 1.0f);
        pwm_set_wrap(slice, (uint16_t)(clock_get_hz(clk_sys) / MOTOR_PWM_HZ - 1));
        pwm_set_gpio_level(pins[i], 0);  // motors off at boot
        pwm_set_enabled(slice, true);
    }
}

static void motors_write(const bool on[2], uint8_t duty_pct) {
    uint16_t top = (uint16_t)(clock_get_hz(clk_sys) / MOTOR_PWM_HZ - 1);
    uint16_t level = (uint16_t)((uint32_t)top * duty_pct / 100);
    pwm_set_gpio_level(PIN_MOTOR_L, on[0] ? level : 0);
    pwm_set_gpio_level(PIN_MOTOR_R, on[1] ? level : 0);
}

static void handle_rx(const proto_rx_t *m) {
    uint32_t t = now_ms();
    switch (m->type) {
    case MSG_HOST_HB:
        host_hb_ms = t;
        host_seen = true;
        break;
    case MSG_HAPTIC_CMD:
        haptics_command(&haptics, m->u.haptic.motor_mask, m->u.haptic.pattern,
                        m->u.haptic.duration_ms, t);
        break;
    case MSG_CONFIG:
        // Range-checked. There is deliberately no key for hard_floor_mm (S2).
        if (m->u.config.key == CFG_WARN_MM && m->u.config.value >= 800 && m->u.config.value <= 4000)
            cfg.warn_mm = m->u.config.value;
        else if (m->u.config.key == CFG_SENSOR_HEIGHT_MM && m->u.config.value >= 800 &&
                 m->u.config.value <= 2200)
            cfg.sensor_height_mm = m->u.config.value;
        else if (m->u.config.key == CFG_MOUNT_TILT_CDEG && m->u.config.value >= -3000 &&
                 m->u.config.value <= 3000)
            cfg.mount_tilt_deg = (float)m->u.config.value / 100.0f;
        else if (m->u.config.key == CFG_DEBUG_HANG)
            debug_hang = true;  // watchdog test: the loop stops, the chip must reboot
        break;
    default:
        break;
    }
}

int main(void) {
    bool watchdog_reset = watchdog_caused_reboot();
    watchdog_enable(5000, true);  // generous during boot: the ToF upload takes ~1-3 s

    link_init();
    i2c_init(i2c0, I2C_BAUD_HZ);
    gpio_set_function(PIN_I2C_SDA, GPIO_FUNC_I2C);
    gpio_set_function(PIN_I2C_SCL, GPIO_FUNC_I2C);
    // Breakout boards normally carry their own pull-ups; these weak internal ones
    // (~50 kOhm) are only a fallback and are far too weak for 1 MHz. See docs/HARDWARE.md.
    gpio_pull_up(PIN_I2C_SDA);
    gpio_pull_up(PIN_I2C_SCL);

    for (uint pin = PIN_BTN_A; pin <= PIN_BTN_B; pin++) {
        gpio_init(pin);
        gpio_set_dir(pin, GPIO_IN);
        gpio_pull_up(pin);  // buttons to GND. Pull-ups, not pull-downs (RP2350 erratum E9)
    }
    motors_init();
    cfg = safety_default_config();
    safety_init(&sstate);
    haptics_init(&haptics);
    button_init(&btn_a);
    button_init(&btn_b);

    if (watchdog_reset) faults |= FAULT_WATCHDOG_RESET;
    if (tof_init() != 0) faults |= FAULT_TOF_INIT;
    if (imu_init() != 0) faults |= FAULT_IMU;

    watchdog_enable(WATCHDOG_MS, true);  // now tight: 500 ms
    uint32_t next_10ms = now_ms(), next_100ms = now_ms();
    uint32_t ticks_10ms = 0;
    uint16_t dist[64];
    uint8_t status[64];

    while (true) {
        if (debug_hang) {
            while (true) {  // deliberately stop kicking the watchdog
            }
        }
        link_task();
        uint32_t t = now_ms();

        // 1. Range frame: the safety path. Polling data-ready works without the INT wire.
        if (tof_take_ready() && tof_read(dist, status) == 0) {
            last_tof_ms = t;
            safety_update(&sstate, t, dist, status, pitch_deg, &cfg, &sout);
            haptics_set_threat(&haptics, sout.threat);
            send(proto_range(seq, now_us(), 0, 64, dist, status, tx));
            send(proto_safety(seq, now_us(), sout.threat, sout.min_mm, tx));
        }

        // 2. Fast housekeeping every 10 ms
        if ((int32_t)(t - next_10ms) >= 0) {
            next_10ms += 10;
            ticks_10ms++;
            int16_t q[4];
            if (!(faults & FAULT_IMU) && imu_poll(0.01f, q, &pitch_deg) == 0 &&
                ticks_10ms % 3 == 0) {
                send(proto_imu(seq, now_us(), q, tx));  // ~33 Hz to the host
            }
            int ea = button_poll(&btn_a, !gpio_get(PIN_BTN_A), t);
            int eb = button_poll(&btn_b, !gpio_get(PIN_BTN_B), t);
            if (ea) send(proto_button(seq, now_us(), 0, (uint8_t)ea, tx));
            if (eb) send(proto_button(seq, now_us(), 1, (uint8_t)eb, tx));
        }

        // 3. Faults and mode
        bool tof_stale = (faults & FAULT_TOF_INIT) || t - last_tof_ms > TOF_STALE_MS;
        bool host_lost = !host_seen || t - host_hb_ms > HOST_TIMEOUT_MS;
        faults = (uint16_t)((faults & ~(FAULT_TOF_STALE | FAULT_HOST_LOST)) |
                            (tof_stale ? FAULT_TOF_STALE : 0) | (host_lost ? FAULT_HOST_LOST : 0));
        if (tof_stale) {
            const uint8_t unknown[3] = {0, 0, 0};  // unknown, NOT clear: the fault pattern says so
            haptics_set_threat(&haptics, unknown);
            haptics_set_fault(&haptics, PAT_FAULT_SENSOR, t);
        } else if (host_lost) {
            haptics_set_fault(&haptics, PAT_FAULT_HOST_LOST, t);
        } else {
            haptics_set_fault(&haptics, PAT_OFF, t);
        }

        // 4. Motors: evaluated from the clock every loop, never blocking
        bool on[2];
        haptics_output(&haptics, t, on);
        motors_write(on, 80);

        // 5. Heartbeat every 100 ms
        if ((int32_t)(t - next_100ms) >= 0) {
            next_100ms += 100;
            send(proto_heartbeat(seq, t, host_lost ? 1 : 0, faults, tx));
        }

        // 6. Host -> MCU bytes
        uint8_t buf[64];
        size_t n = link_read(buf, sizeof buf);
        for (size_t i = 0; i < n; i++) {
            size_t flen = proto_splitter_feed(&rx_split, buf[i]);
            proto_rx_t msg;
            if (flen && proto_decode_rx(rx_split.buf, flen, &msg)) handle_rx(&msg);
        }

        watchdog_update();
    }
}
