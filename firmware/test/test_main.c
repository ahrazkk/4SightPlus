// Host-compiled unit tests for the hardware-free firmware modules.
// Build and run (WSL / Linux / macOS):
//   cmake -S firmware/test -B build/fwtest && cmake --build build/fwtest && ./build/fwtest/fw_tests
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "buttons.h"
#include "generated_vectors.h"
#include "haptics.h"
#include "proto.h"
#include "safety.h"
#include "tilt.h"
#include <math.h>

static int g_fail = 0, g_pass = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (cond) {                                                          \
            g_pass++;                                                        \
        } else {                                                             \
            g_fail++;                                                        \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
        }                                                                    \
    } while (0)

static void test_crc(void) {
    CHECK(crc16_ccitt_false((const uint8_t *)"123456789", 9) == 0x29B1);
    CHECK(crc16_ccitt_false(NULL, 0) == 0xFFFF);
}

// Same vectors as tests/test_cobs_crc.py
static void test_cobs_vectors(void) {
    struct { const char *raw; size_t rlen; const char *enc; size_t elen; } v[] = {
        {"", 0, "\x01", 1},
        {"\x00", 1, "\x01\x01", 2},
        {"\x00\x00", 2, "\x01\x01\x01", 3},
        {"\x00\x11\x00", 3, "\x01\x02\x11\x01", 4},
        {"\x11\x22\x00\x33", 4, "\x03\x11\x22\x02\x33", 5},
        {"\x11\x22\x33\x44", 4, "\x05\x11\x22\x33\x44", 5},
        {"\x11\x00\x00\x00", 4, "\x02\x11\x01\x01\x01", 5},
    };
    uint8_t out[600], back[600];
    for (size_t i = 0; i < sizeof v / sizeof v[0]; i++) {
        size_t n = cobs_encode((const uint8_t *)v[i].raw, v[i].rlen, out);
        CHECK(n == v[i].elen && memcmp(out, v[i].enc, n) == 0);
        size_t m = cobs_decode(out, n, back);
        CHECK(m == v[i].rlen && memcmp(back, v[i].raw, m) == 0);
    }
    // 254 and 255 non-zero bytes: block boundaries
    uint8_t raw[300];
    for (int i = 0; i < 255; i++) raw[i] = (uint8_t)(i + 1);
    size_t n = cobs_encode(raw, 254, out);
    CHECK(n == 255 && out[0] == 0xFF);
    n = cobs_encode(raw, 255, out);
    CHECK(n == 257 && out[0] == 0xFF && out[255] == 0x02 && out[256] == 0xFF);
    CHECK(cobs_decode(out, n, back) == 255 && memcmp(back, raw, 255) == 0);
}

static void test_cobs_random_round_trip(void) {
    uint8_t raw[700], enc[720], back[720];
    srand(1234);
    for (int iter = 0; iter < 2000; iter++) {
        size_t len = (size_t)(rand() % 700);
        for (size_t i = 0; i < len; i++) raw[i] = (rand() % 4 == 0) ? 0 : (uint8_t)rand();
        size_t n = cobs_encode(raw, len, enc);
        int has_zero = 0;
        for (size_t i = 0; i < n; i++) has_zero |= enc[i] == 0;
        CHECK(!has_zero);
        CHECK(cobs_decode(enc, n, back) == len && memcmp(raw, back, len) == 0);
    }
}

static void test_proto_rx_round_trip(void) {
    // Build a HAPTIC_CMD frame as the host would, then decode it on the "MCU".
    uint8_t p[5] = {0x03, 3, 255, 0x90, 0x01};  // mask, pattern, intensity, 400 ms LE
    uint8_t enc[PROTO_MAX_ENCODED];
    size_t n = proto_frame(MSG_HAPTIC_CMD, 9, p, sizeof p, enc);
    CHECK(enc[n - 1] == 0);
    proto_rx_t msg;
    CHECK(proto_decode_rx(enc, n - 1, &msg));
    CHECK(msg.type == MSG_HAPTIC_CMD && msg.seq == 9 && msg.u.haptic.duration_ms == 400);
    enc[3] ^= 0x40;  // corrupt one byte
    CHECK(!proto_decode_rx(enc, n - 1, &msg));
}

static void test_proto_splitter(void) {
    proto_splitter_t s = {0};
    uint8_t p[4] = {1, 2, 3, 4};
    uint8_t enc[PROTO_MAX_ENCODED];
    size_t n = proto_frame(MSG_HOST_HB, 1, p, sizeof p, enc);
    const uint8_t garbage[] = {7, 7, 7, 0};
    size_t got = 0;
    for (size_t i = 0; i < sizeof garbage; i++) got = proto_splitter_feed(&s, garbage[i]);
    proto_rx_t msg;
    CHECK(got == 3 && !proto_decode_rx(s.buf, got, &msg));  // garbage frame rejected
    for (size_t i = 0; i < n; i++) got = proto_splitter_feed(&s, enc[i]);
    CHECK(got == n - 1 && proto_decode_rx(s.buf, got, &msg) && msg.u.host_hb.host_ms == 0x04030201);
}

static void test_range_frame_size(void) {
    uint16_t d[64] = {0};
    uint8_t st[64] = {0};
    uint8_t enc[PROTO_MAX_ENCODED];
    size_t n = proto_range(0, 1, 0, 64, d, st, enc);
    CHECK(n > 200 && n <= PROTO_MAX_ENCODED);
}

static void test_safety_levels(void) {
    safety_config_t c = safety_default_config();
    CHECK(safety_level_of(3000, &c) == LEVEL_NONE);
    CHECK(safety_level_of(2200, &c) == LEVEL_LOW);
    CHECK(safety_level_hyst(1700, LEVEL_MID, &c) == LEVEL_MID);
    CHECK(safety_level_hyst(1760, LEVEL_MID, &c) == LEVEL_LOW);
    uint32_t t[8] = {0, 67, 133, 200, 267, 333, 400, 467};
    uint16_t d[8] = {3000, 2906, 2813, 2720, 900, 2533, 2440, 2346};
    int32_t v = safety_closing_speed(t, d, 8);
    CHECK(v >= 1250 && v <= 1550);  // one outlier frame does not fool Theil-Sen
}

static void test_safety_shared_vectors(void) {
    int frames = 0;
    for (int ci = 0; ci < VEC_NCASES; ci++) {
        const vec_case_t *vc = &VEC_CASES[ci];
        safety_state_t st;
        safety_init(&st);
        for (int k = 0; k < vc->n; k++) {
            const vec_frame_t *f = &vc->f[k];
            safety_output_t out;
            safety_update(&st, f->t_ms, f->dist, f->status, f->pitch, &vc->cfg, &out);
            int ok = memcmp(out.threat, f->threat, 3) == 0 &&
                     memcmp(out.min_mm, f->min_mm, sizeof out.min_mm) == 0;
            if (!ok) {
                fprintf(stderr, "  %s frame %d: C threat %d%d%d min %u/%u/%u vs Python %d%d%d %u/%u/%u\n",
                        vc->name, k, out.threat[0], out.threat[1], out.threat[2], out.min_mm[0],
                        out.min_mm[1], out.min_mm[2], f->threat[0], f->threat[1], f->threat[2],
                        f->min_mm[0], f->min_mm[1], f->min_mm[2]);
            }
            CHECK(ok);
            frames++;
        }
    }
    printf("  shared safety vectors: %d cases, %d frames\n", VEC_NCASES, frames);
}

static void test_haptics(void) {
    haptics_t h;
    haptics_init(&h);
    uint8_t centre[3] = {0, 3, 0};
    bool out[2];
    haptics_set_threat(&h, centre);
    haptics_output(&h, 1000, out);
    CHECK(out[0] && out[1]);
    uint8_t left[3] = {2, 0, 0};
    haptics_set_threat(&h, left);
    haptics_output(&h, 1010, out);
    CHECK(out[0] && !out[1]);
    uint8_t none[3] = {0, 0, 0};
    haptics_set_threat(&h, none);
    haptics_set_fault(&h, PAT_FAULT_HOST_LOST, 2000);
    haptics_output(&h, 2100, out);
    CHECK(out[0] && out[1]);
    haptics_output(&h, 2350, out);
    CHECK(!out[0] && !out[1]);
}

static void test_buttons(void) {
    button_t b;
    button_init(&b);
    int ev = 0;
    uint32_t t = 0;
    // bouncy short press: 5 ms chatter, held 100 ms, then released
    for (; t < 10; t += 1) ev |= button_poll(&b, t % 2, t);
    for (; t < 110; t += 5) ev |= button_poll(&b, true, t);
    for (; t < 600; t += 5) {
        int e = button_poll(&b, false, t);
        if (e) ev = e;
    }
    CHECK(ev == BTN_SHORT);
    // long press
    button_init(&b);
    ev = 0;
    for (t = 0; t < 1000; t += 5) {
        int e = button_poll(&b, true, t);
        if (e) ev = e;
    }
    CHECK(ev == BTN_LONG);
    // double press
    button_init(&b);
    int events[4] = {0}, ne = 0;
    for (t = 0; t < 1200; t += 5) {
        bool down = (t < 100) || (t >= 200 && t < 300);
        int e = button_poll(&b, down, t);
        if (e && ne < 4) events[ne++] = e;
    }
    CHECK(ne == 1 && events[0] == BTN_DOUBLE);
}

static void test_tilt(void) {
    tilt_t t;
    tilt_init(&t, 0.98f);
    // Level and still: gravity straight up the z axis
    for (int i = 0; i < 100; i++) tilt_update(&t, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.01f);
    CHECK(fabsf(t.pitch_deg) < 0.01f);
    // Head pitched 10 deg up: ay = sin(10), az = cos(10)
    float s10 = sinf(10.0f * 0.0174533f), c10 = cosf(10.0f * 0.0174533f);
    for (int i = 0; i < 500; i++) tilt_update(&t, 0.0f, s10, c10, 0.0f, 0.0f, 0.01f);
    CHECK(fabsf(t.pitch_deg - 10.0f) < 0.1f);
    // A walking bump (accelerometer spike) barely moves the filtered pitch
    tilt_update(&t, 0.0f, 0.8f, 0.6f, 0.0f, 0.0f, 0.01f);
    CHECK(fabsf(t.pitch_deg - 10.0f) < 1.0f);
    int16_t q[4];
    tilt_to_quat_q14(&t, q);
    CHECK(q[0] > 16000 && q[1] > 1000);  // matches the host's (w, x) for ~10 deg pitch
}

int main(void) {
    test_crc();
    test_cobs_vectors();
    test_cobs_random_round_trip();
    test_proto_rx_round_trip();
    test_proto_splitter();
    test_range_frame_size();
    test_safety_levels();
    test_safety_shared_vectors();
    test_haptics();
    test_buttons();
    test_tilt();
    printf("%d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
