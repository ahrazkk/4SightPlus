// MCU <-> host protocol. Mirrors src/foursight/devices/protocol.py byte for byte.
//
// Wire format before COBS:  type:u8 | seq:u8 | payload | crc16:u16   (little-endian)
// CRC-16/CCITT-FALSE covers type, seq and payload. After COBS, 0x00 ends each frame.
//
// Pure C, no hardware calls: compiled and unit-tested on the laptop (firmware/test).
#ifndef FOURSIGHT_PROTO_H
#define FOURSIGHT_PROTO_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum {
    MSG_RANGE = 0x01,
    MSG_IMU = 0x02,
    MSG_ULTRA = 0x03,
    MSG_BUTTON = 0x04,
    MSG_HEARTBEAT = 0x05,
    MSG_SAFETY = 0x06,
    MSG_HAPTIC_CMD = 0x10,
    MSG_HOST_HB = 0x11,
    MSG_CONFIG = 0x12,
};

enum {
    CFG_WARN_MM = 1,
    CFG_SENSOR_HEIGHT_MM = 2,
    CFG_MOUNT_TILT_CDEG = 3,
    CFG_DEBUG_HANG = 0x7F,  // deliberately hang the loop: watchdog test
};

// Fault bitmap in HEARTBEAT (mirrors foursight.contracts.Fault)
enum {
    FAULT_TOF_STALE = 1u << 0,
    FAULT_TOF_INIT = 1u << 1,
    FAULT_IMU = 1u << 2,
    FAULT_HOST_LOST = 1u << 3,
    FAULT_WATCHDOG_RESET = 1u << 4,
};

#define PROTO_MAX_RAW 260     // largest unencoded frame: RANGE 8x8 = 2+6+192+2 = 202
#define PROTO_MAX_ENCODED 270 // raw + COBS overhead (1 per 254) + delimiter

uint16_t crc16_ccitt_false(const uint8_t *data, size_t len);

// COBS encode without delimiter. Returns encoded length. out must hold len + len/254 + 1.
size_t cobs_encode(const uint8_t *in, size_t len, uint8_t *out);
// COBS decode (delimiter stripped). Returns decoded length, or 0 on malformed input.
size_t cobs_decode(const uint8_t *in, size_t len, uint8_t *out);

// Frame builder: wraps type+seq+payload with CRC, COBS-encodes, appends 0x00.
// Returns bytes written to out (<= PROTO_MAX_ENCODED), or 0 if the payload is too big.
size_t proto_frame(uint8_t type, uint8_t seq, const uint8_t *payload, size_t plen, uint8_t *out);

// Message encoders (MCU -> host). Each returns the encoded frame length.
size_t proto_range(uint8_t seq, uint32_t t_us, uint8_t sensor, uint8_t res, const uint16_t *dist_mm,
                   const uint8_t *status, uint8_t *out);
size_t proto_imu(uint8_t seq, uint32_t t_us, const int16_t quat_q14[4], uint8_t *out);
size_t proto_button(uint8_t seq, uint32_t t_us, uint8_t button, uint8_t event, uint8_t *out);
size_t proto_heartbeat(uint8_t seq, uint32_t uptime_ms, uint8_t mode, uint16_t faults,
                       uint8_t *out);
size_t proto_safety(uint8_t seq, uint32_t t_us, const uint8_t threat[3], const uint16_t min_mm[3],
                    uint8_t *out);

// Host -> MCU messages, decoded.
typedef struct {
    uint8_t type;
    uint8_t seq;
    union {
        struct { uint8_t motor_mask, pattern, intensity; uint16_t duration_ms; } haptic;
        struct { uint32_t host_ms; } host_hb;
        struct { uint8_t key; int32_t value; } config;
    } u;
} proto_rx_t;

// Decode one COBS frame (delimiter stripped). Returns true if valid and understood.
bool proto_decode_rx(const uint8_t *encoded, size_t len, proto_rx_t *msg);

// Byte-stream splitter for the RX side: feed bytes, get complete frames at each 0x00.
typedef struct {
    uint8_t buf[PROTO_MAX_ENCODED];
    size_t len;
    uint32_t overflows;
} proto_splitter_t;

// Feeds one byte. Returns frame length (>0) when a complete frame is in s->buf.
size_t proto_splitter_feed(proto_splitter_t *s, uint8_t byte);

#endif
