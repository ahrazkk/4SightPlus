#include "safety.h"

#include <math.h>
#include <string.h>

#define FOV_DEG 45.0
#define DEG2RAD(x) ((x) * 3.14159265358979323846 / 180.0)

safety_config_t safety_default_config(void) {
    safety_config_t c = {
        .warn_mm = 2300,
        .mid_mm = 1600,
        .near_mm = 1000,
        .hard_floor_mm = 500,
        .hyst_mm = 150,
        .sensor_height_mm = 1600,
        .mount_tilt_deg = 7.0f,
        .ground_tol = 0.15f,
        .overhead_clear_mm = 300,
        .ttc_boost_s = 1.5f,
        .min_closing_mm_s = 200,
    };
    return c;
}

void safety_init(safety_state_t *st) { memset(st, 0, sizeof *st); }

int safety_status_valid(uint8_t status) { return status == 5 || status == 9; }

int safety_sector_of_col(int col) { return col <= 2 ? SECTOR_LEFT : (col <= 4 ? SECTOR_CENTRE : SECTOR_RIGHT); }

// Unit ray of zone (row, col) in the sensor frame (x right, y up, z forward), rotated
// by the boresight pitch about x. Only the vertical component is needed.
// Uses double for parity with the Python twin; the RP2350's Cortex-M33 has a
// single-precision FPU, so a float-only build is an easy later optimisation
// (precompute the 64 unit rays once at boot).
static double ray_vertical(int row, int col, double pitch_deg) {
    double step = FOV_DEG / SAFETY_SIDE;
    double az = DEG2RAD(-FOV_DEG / 2.0 + step * (col + 0.5));
    double el = DEG2RAD(-(-FOV_DEG / 2.0 + step * (row + 0.5)));  // row 0 looks up
    double x = tan(az), y = tan(el), z = 1.0;
    double n = sqrt(x * x + y * y + z * z);
    y /= n;
    z /= n;
    double p = DEG2RAD(pitch_deg);
    return y * cos(p) + z * sin(p);
}

void safety_classify(const uint16_t *dist_mm, const uint8_t *status, float head_pitch_deg,
                     const safety_config_t *cfg, uint8_t *classes) {
    double boresight = (double)head_pitch_deg - (double)cfg->mount_tilt_deg;
    for (int i = 0; i < SAFETY_ZONES; i++) {
        if (!safety_status_valid(status[i])) {
            classes[i] = ZONE_INVALID;
            continue;
        }
        double d = dist_mm[i];
        double vy = ray_vertical(i / SAFETY_SIDE, i % SAFETY_SIDE, boresight);
        if (vy < -0.03) {
            double d_ground = cfg->sensor_height_mm / -vy;
            if (d >= d_ground * (1.0 - (double)cfg->ground_tol)) {
                classes[i] = ZONE_GROUND;  // where the floor should be: not an obstacle
                continue;
            }
        }
        if (d * vy > cfg->overhead_clear_mm) {
            classes[i] = ZONE_OVERHEAD;  // passes over the head
            continue;
        }
        classes[i] = ZONE_OBSTACLE;
    }
}

int safety_level_of(int32_t d_mm, const safety_config_t *cfg) {
    if (d_mm < cfg->near_mm) return LEVEL_HIGH;
    if (d_mm < cfg->mid_mm) return LEVEL_MID;
    if (d_mm < cfg->warn_mm) return LEVEL_LOW;
    return LEVEL_NONE;
}

int safety_level_hyst(int32_t d_mm, int prev, const safety_config_t *cfg) {
    int raw = safety_level_of(d_mm, cfg);
    if (raw >= prev) return raw;  // escalate immediately
    int eased = safety_level_of(d_mm - cfg->hyst_mm, cfg);
    int keep = prev < eased ? prev : eased;
    return raw > keep ? raw : keep;
}

// Theil-Sen: median of all pairwise slopes. Robust to a single outlier frame.
int32_t safety_closing_speed(const uint32_t *t_ms, const uint16_t *d_mm, int n) {
    double s[SAFETY_HISTORY * (SAFETY_HISTORY - 1) / 2];
    int k = 0;
    if (n < SAFETY_MIN_SPEED_SAMPLES) return 0;
    for (int i = 0; i < n; i++) {
        for (int j = i + 1; j < n; j++) {
            int32_t dt = (int32_t)(t_ms[j] - t_ms[i]);
            if (dt > 0) {
                s[k++] = -((double)d_mm[j] - (double)d_mm[i]) * 1000.0 / dt;
            }
        }
    }
    if (k == 0) return 0;
    for (int i = 1; i < k; i++) {  // insertion sort: k <= 28
        double v = s[i];
        int j = i - 1;
        while (j >= 0 && s[j] > v) {
            s[j + 1] = s[j];
            j--;
        }
        s[j + 1] = v;
    }
    double mid = (k % 2) ? s[k / 2] : (s[k / 2 - 1] + s[k / 2]) / 2.0;
    return (int32_t)(mid >= 0 ? floor(mid + 0.5) : -floor(-mid + 0.5));
}

void safety_update(safety_state_t *st, uint32_t t_ms, const uint16_t *dist_mm,
                   const uint8_t *status, float head_pitch_deg, const safety_config_t *cfg,
                   safety_output_t *out) {
    safety_classify(dist_mm, status, head_pitch_deg, cfg, out->classes);
    for (int s = 0; s < 3; s++) {
        out->min_mm[s] = NO_OBSTACLE_MM;
    }
    for (int i = 0; i < SAFETY_ZONES; i++) {
        if (out->classes[i] != ZONE_OBSTACLE) continue;
        int s = safety_sector_of_col(i % SAFETY_SIDE);
        if (dist_mm[i] < out->min_mm[s]) out->min_mm[s] = dist_mm[i];
    }
    for (int s = 0; s < 3; s++) {
        sector_state_t *ss = &st->sectors[s];
        uint16_t d = out->min_mm[s];
        out->threat[s] = LEVEL_NONE;
        out->closing_mm_s[s] = 0;
        if (d == NO_OBSTACLE_MM) {
            ss->level = LEVEL_NONE;
            ss->n = 0;
            continue;
        }
        if (ss->n == SAFETY_HISTORY) {  // drop the oldest
            memmove(&ss->hist_ms[0], &ss->hist_ms[1], (SAFETY_HISTORY - 1) * sizeof ss->hist_ms[0]);
            memmove(&ss->hist_mm[0], &ss->hist_mm[1], (SAFETY_HISTORY - 1) * sizeof ss->hist_mm[0]);
            ss->n--;
        }
        ss->hist_ms[ss->n] = t_ms;
        ss->hist_mm[ss->n] = d;
        ss->n++;
        ss->level = (uint8_t)safety_level_hyst(d, ss->level, cfg);
        int level = ss->level;
        int32_t v = safety_closing_speed(ss->hist_ms, ss->hist_mm, ss->n);
        out->closing_mm_s[s] = v;
        if (v >= cfg->min_closing_mm_s && (double)d < (double)cfg->ttc_boost_s * v) {
            level = level + 1 > LEVEL_HIGH ? LEVEL_HIGH : level + 1;
        }
        if (s == SECTOR_CENTRE && d < cfg->hard_floor_mm) {
            level = LEVEL_HIGH;  // S2: nothing the host sends can suppress this
        }
        out->threat[s] = (uint8_t)level;
    }
}
