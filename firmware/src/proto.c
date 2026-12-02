#include "proto.h"

#include <string.h>

uint16_t crc16_ccitt_false(const uint8_t *data, size_t len) {
    uint16_t crc = 0xFFFF;
    for (size_t i = 0; i < len; i++) {
        crc = (uint16_t)(crc ^ (uint16_t)(data[i] << 8));
        for (int b = 0; b < 8; b++) {
            uint32_t shifted = (uint32_t)crc << 1;
            crc = (uint16_t)((crc & 0x8000u) ? (shifted ^ 0x1021u) : shifted);
        }
    }
    return crc;
}

size_t cobs_encode(const uint8_t *in, size_t len, uint8_t *out) {
    size_t code_idx = 0, w = 1;
    uint8_t code = 1;
    for (size_t i = 0; i < len; i++) {
        if (in[i] != 0) {
            out[w++] = in[i];
            code++;
        }
        if (in[i] == 0 || code == 0xFF) {
            out[code_idx] = code;
            code = 1;
            code_idx = w;
            if (in[i] == 0 || i + 1 < len) {
                w++;  // reserve the next code byte
            }
        }
    }
    if (code_idx < w) {
        out[code_idx] = code;
    }
    return w;
}

size_t cobs_decode(const uint8_t *in, size_t len, uint8_t *out) {
    size_t r = 0, w = 0;
    while (r < len) {
        uint8_t code = in[r];
        if (code == 0 || r + code > len) {
            return 0;
        }
        for (uint8_t k = 1; k < code; k++) {
            uint8_t b = in[r + k];
            if (b == 0) {
                return 0;
            }
            out[w++] = b;
        }
        r += code;
        if (code != 0xFF && r < len) {
            out[w++] = 0;
        }
    }
    return w;
}

static void put_u16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
}

static void put_u32(uint8_t *p, uint32_t v) {
    for (int i = 0; i < 4; i++) {
        p[i] = (uint8_t)(v >> (8 * i));
    }
}

size_t proto_frame(uint8_t type, uint8_t seq, const uint8_t *payload, size_t plen, uint8_t *out) {
    uint8_t raw[PROTO_MAX_RAW];
    if (plen + 4 > sizeof raw) {
        return 0;
    }
    raw[0] = type;
    raw[1] = seq;
    memcpy(&raw[2], payload, plen);
    put_u16(&raw[2 + plen], crc16_ccitt_false(raw, 2 + plen));
    size_t n = cobs_encode(raw, plen + 4, out);
    out[n++] = 0x00;
    return n;
}

size_t proto_range(uint8_t seq, uint32_t t_us, uint8_t sensor, uint8_t res, const uint16_t *dist_mm,
                   const uint8_t *status, uint8_t *out) {
    uint8_t p[6 + 3 * 64];
    if (res != 16 && res != 64) {
        return 0;
    }
    put_u32(p, t_us);
    p[4] = sensor;
    p[5] = res;
    for (int i = 0; i < res; i++) {
        put_u16(&p[6 + 2 * i], dist_mm[i]);
    }
    memcpy(&p[6 + 2 * res], status, res);
    return proto_frame(MSG_RANGE, seq, p, 6 + 3 * (size_t)res, out);
}

size_t proto_imu(uint8_t seq, uint32_t t_us, const int16_t quat_q14[4], uint8_t *out) {
    uint8_t p[12];
    put_u32(p, t_us);
    for (int i = 0; i < 4; i++) {
        put_u16(&p[4 + 2 * i], (uint16_t)quat_q14[i]);
    }
    return proto_frame(MSG_IMU, seq, p, sizeof p, out);
}

size_t proto_button(uint8_t seq, uint32_t t_us, uint8_t button, uint8_t event, uint8_t *out) {
    uint8_t p[6];
    put_u32(p, t_us);
    p[4] = button;
    p[5] = event;
    return proto_frame(MSG_BUTTON, seq, p, sizeof p, out);
}

size_t proto_heartbeat(uint8_t seq, uint32_t uptime_ms, uint8_t mode, uint16_t faults,
                       uint8_t *out) {
    uint8_t p[7];
    put_u32(p, uptime_ms);
    p[4] = mode;
    put_u16(&p[5], faults);
    return proto_frame(MSG_HEARTBEAT, seq, p, sizeof p, out);
}

size_t proto_safety(uint8_t seq, uint32_t t_us, const uint8_t threat[3], const uint16_t min_mm[3],
                    uint8_t *out) {
    uint8_t p[13];
    put_u32(p, t_us);
    p[4] = threat[0];
    p[5] = threat[1];
    p[6] = threat[2];
    for (int i = 0; i < 3; i++) {
        put_u16(&p[7 + 2 * i], min_mm[i]);
    }
    return proto_frame(MSG_SAFETY, seq, p, sizeof p, out);
}

static uint16_t get_u16(const uint8_t *p) { return (uint16_t)(p[0] | (p[1] << 8)); }

static uint32_t get_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

bool proto_decode_rx(const uint8_t *encoded, size_t len, proto_rx_t *msg) {
    uint8_t raw[PROTO_MAX_RAW];
    if (len == 0 || len > PROTO_MAX_ENCODED) {
        return false;
    }
    size_t n = cobs_decode(encoded, len, raw);
    if (n < 4) {
        return false;
    }
    if (crc16_ccitt_false(raw, n - 2) != get_u16(&raw[n - 2])) {
        return false;
    }
    const uint8_t *p = &raw[2];
    size_t plen = n - 4;
    msg->type = raw[0];
    msg->seq = raw[1];
    switch (raw[0]) {
    case MSG_HAPTIC_CMD:
        if (plen != 5) return false;
        msg->u.haptic.motor_mask = p[0];
        msg->u.haptic.pattern = p[1];
        msg->u.haptic.intensity = p[2];
        msg->u.haptic.duration_ms = get_u16(&p[3]);
        return true;
    case MSG_HOST_HB:
        if (plen != 4) return false;
        msg->u.host_hb.host_ms = get_u32(p);
        return true;
    case MSG_CONFIG:
        if (plen != 5) return false;
        msg->u.config.key = p[0];
        msg->u.config.value = (int32_t)get_u32(&p[1]);
        return true;
    default:
        return false;
    }
}

size_t proto_splitter_feed(proto_splitter_t *s, uint8_t byte) {
    if (byte == 0) {
        size_t n = s->len;
        s->len = 0;
        return n;  // 0 for an empty frame: ignored by the caller
    }
    if (s->len >= sizeof s->buf) {
        s->len = 0;  // lost delimiter or garbage: drop and resync on the next 0x00
        s->overflows++;
    }
    s->buf[s->len++] = byte;
    return 0;
}
