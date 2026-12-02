// Safety-loop logic: 8x8 range grid + head pitch -> threat level per sector.
// Line-for-line twin of src/foursight/safety.py; both are checked against the same
// vectors (tools/gen_vectors.py -> firmware/test/generated_vectors.h).
//
// Pure functions + a small state struct. No hardware, no clocks, no malloc.
#ifndef FOURSIGHT_SAFETY_H
#define FOURSIGHT_SAFETY_H

#include <stdint.h>

#define SAFETY_SIDE 8
#define SAFETY_ZONES (SAFETY_SIDE * SAFETY_SIDE)
#define SAFETY_HISTORY 8          // ~0.53 s at 15 Hz
#define SAFETY_MIN_SPEED_SAMPLES 4
#define STATUS_NO_TARGET 255      // firmware writes this when nb_target_detected == 0
#define NO_OBSTACLE_MM 0xFFFF

enum { LEVEL_NONE = 0, LEVEL_LOW = 1, LEVEL_MID = 2, LEVEL_HIGH = 3 };
enum { ZONE_INVALID = 0, ZONE_OBSTACLE = 1, ZONE_GROUND = 2, ZONE_OVERHEAD = 3 };
enum { SECTOR_LEFT = 0, SECTOR_CENTRE = 1, SECTOR_RIGHT = 2 };

typedef struct {
    int32_t warn_mm;           // N3: 2300
    int32_t mid_mm;            // 1600
    int32_t near_mm;           // 1000
    int32_t hard_floor_mm;     // S2: 500. Compile-time constant in practice; no CONFIG key.
    int32_t hyst_mm;           // 150
    int32_t sensor_height_mm;  // 1600, entered at setup
    float mount_tilt_deg;      // 7.0, + = tilted down
    float ground_tol;          // 0.15
    int32_t overhead_clear_mm; // 300
    float ttc_boost_s;         // 1.5
    int32_t min_closing_mm_s;  // 200
} safety_config_t;

typedef struct {
    uint8_t level;  // pre-boost level, for hysteresis
    uint8_t n;
    uint32_t hist_ms[SAFETY_HISTORY];
    uint16_t hist_mm[SAFETY_HISTORY];
} sector_state_t;

typedef struct {
    sector_state_t sectors[3];
} safety_state_t;

typedef struct {
    uint8_t threat[3];
    uint16_t min_mm[3];
    int32_t closing_mm_s[3];
    uint8_t classes[SAFETY_ZONES];
} safety_output_t;

safety_config_t safety_default_config(void);
void safety_init(safety_state_t *st);

// VL53L5CX target_status 5 ("range valid") and 9 ("valid, large pulse") per ST UM2884.
int safety_status_valid(uint8_t status);
int safety_sector_of_col(int col);
int safety_level_of(int32_t d_mm, const safety_config_t *cfg);
int safety_level_hyst(int32_t d_mm, int prev, const safety_config_t *cfg);
int32_t safety_closing_speed(const uint32_t *t_ms, const uint16_t *d_mm, int n);
void safety_classify(const uint16_t *dist_mm, const uint8_t *status, float head_pitch_deg,
                     const safety_config_t *cfg, uint8_t *classes);
void safety_update(safety_state_t *st, uint32_t t_ms, const uint16_t *dist_mm,
                   const uint8_t *status, float head_pitch_deg, const safety_config_t *cfg,
                   safety_output_t *out);

#endif
