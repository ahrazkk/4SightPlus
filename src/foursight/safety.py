"""Safety-loop logic: 8x8 range grid + head pitch -> threat level per sector.

This is a line-for-line Python mirror of firmware/src/safety.c. Both are tested
against the same vectors in tests/vectors/safety_vectors.json, so the simulator
behaves like the real microcontroller.

Pure functions plus one small mutable state object. No I/O, no clocks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import IntEnum

from foursight.perception.geometry import rotate_pitch, zone_ray_sensor_frame

# VL53L5CX per-zone target_status values treated as a valid range (ST UM2884 lists
# 5 = "range valid" and 9 = "range valid with large pulse"). The firmware sends
# STATUS_NO_TARGET when the sensor reports zero targets in a zone.
VALID_STATUSES = frozenset({5, 9})
STATUS_NO_TARGET = 255
NO_OBSTACLE_MM = 0xFFFF

LEVEL_NONE, LEVEL_LOW, LEVEL_MID, LEVEL_HIGH = 0, 1, 2, 3
HISTORY_LEN = 8  # ~0.53 s at 15 Hz
MIN_SAMPLES_FOR_SPEED = 4  # fewer samples -> too noisy to trust


class ZoneClass(IntEnum):
    INVALID = 0  # bad status or no target
    OBSTACLE = 1
    GROUND = 2  # matches where the floor should be: ignored
    OVERHEAD = 3  # well above head height: ignored


@dataclass(frozen=True)
class SafetyConfig:
    warn_mm: int = 2300  # N3: 1.0 s reaction + 0.3 s latency at 1.4 m/s + 0.5 m margin
    mid_mm: int = 1600
    near_mm: int = 1000
    hard_floor_mm: int = 500  # S2: centre sector always HIGH below this. Not host-settable.
    hyst_mm: int = 150  # distance must clear a threshold by this much to drop a level
    sensor_height_mm: int = 1600  # entered by the user at setup
    mount_tilt_deg: float = 7.0  # sensor tilted down relative to the head, + = down
    ground_tol: float = 0.15  # +-15% around the expected floor distance
    overhead_clear_mm: int = 300  # returns this far above the sensor are ignored
    ttc_boost_s: float = 1.5  # raise a level when time to contact is below this
    min_closing_mm_s: int = 200  # ignore slower closing speeds (noise)
    side: int = 8


@dataclass
class SectorState:
    level: int = LEVEL_NONE  # pre-TTC-boost level, used for hysteresis
    hist_ms: list[int] = field(default_factory=list)
    hist_mm: list[int] = field(default_factory=list)


@dataclass
class SafetyState:
    sectors: list[SectorState] = field(default_factory=lambda: [SectorState() for _ in range(3)])


@dataclass(frozen=True)
class SafetyOutput:
    threat: tuple[int, int, int]
    min_mm: tuple[int, int, int]  # NO_OBSTACLE_MM when a sector has no obstacle
    closing_mm_s: tuple[int, int, int]
    classes: tuple[ZoneClass, ...]


_RAY_CACHE: dict[int, tuple[tuple[float, float, float], ...]] = {}


def _rays(side: int) -> tuple[tuple[float, float, float], ...]:
    if side not in _RAY_CACHE:
        _RAY_CACHE[side] = tuple(
            zone_ray_sensor_frame(r, c, side) for r in range(side) for c in range(side)
        )
    return _RAY_CACHE[side]


def sector_of_col(col: int, side: int = 8) -> int:
    """Left: cols 0-2, centre: 3-4, right: 5-7 (for 4x4: 0 | 1-2 | 3)."""
    if side == 8:
        return 0 if col <= 2 else (1 if col <= 4 else 2)
    return 0 if col == 0 else (1 if col <= 2 else 2)


def classify_zones(
    dist_mm: tuple[int, ...] | list[int],
    status: tuple[int, ...] | list[int],
    head_pitch_deg: float,
    cfg: SafetyConfig,
) -> tuple[ZoneClass, ...]:
    """Tilt correction: drop zones that see the floor or pass over the head."""
    boresight_pitch = head_pitch_deg - cfg.mount_tilt_deg
    out: list[ZoneClass] = []
    for i, ray in enumerate(_rays(cfg.side)):
        if status[i] not in VALID_STATUSES:
            out.append(ZoneClass.INVALID)
            continue
        d = float(dist_mm[i])
        vy = rotate_pitch(ray, boresight_pitch)[1]  # vertical component of the ray
        if vy < -0.03:
            d_ground = cfg.sensor_height_mm / -vy
            if d >= d_ground * (1.0 - cfg.ground_tol):
                out.append(ZoneClass.GROUND)
                continue
        if d * vy > cfg.overhead_clear_mm:
            out.append(ZoneClass.OVERHEAD)
            continue
        out.append(ZoneClass.OBSTACLE)
    return tuple(out)


def sector_minima(
    dist_mm: tuple[int, ...] | list[int], classes: tuple[ZoneClass, ...], side: int = 8
) -> tuple[int, int, int]:
    mins = [NO_OBSTACLE_MM, NO_OBSTACLE_MM, NO_OBSTACLE_MM]
    for i, cls in enumerate(classes):
        if cls != ZoneClass.OBSTACLE:
            continue
        s = sector_of_col(i % side, side)
        mins[s] = min(mins[s], int(dist_mm[i]))
    return (mins[0], mins[1], mins[2])


def level_of(d_mm: int, cfg: SafetyConfig) -> int:
    if d_mm < cfg.near_mm:
        return LEVEL_HIGH
    if d_mm < cfg.mid_mm:
        return LEVEL_MID
    if d_mm < cfg.warn_mm:
        return LEVEL_LOW
    return LEVEL_NONE


def level_with_hysteresis(d_mm: int, prev: int, cfg: SafetyConfig) -> int:
    """Escalate immediately; de-escalate only once the distance clears the threshold + hyst."""
    raw = level_of(d_mm, cfg)
    if raw >= prev:
        return raw
    return max(raw, min(prev, level_of(d_mm - cfg.hyst_mm, cfg)))


def closing_speed_mm_s(hist_ms: list[int], hist_mm: list[int]) -> int:
    """Theil-Sen estimate: the median of the slopes between every pair of samples.

    + = getting closer. Robust: a single outlier (e.g. the sector minimum jumping to a
    different object for one frame) cannot drag the median, and using all pairs over
    ~0.5 s averages out far more range noise than frame-to-frame differences do.
    8 samples -> 28 slopes, cheap enough for the MCU at 15 Hz.
    """
    n = len(hist_ms)
    if n < MIN_SAMPLES_FOR_SPEED:
        return 0
    speeds: list[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            dt = hist_ms[j] - hist_ms[i]
            if dt > 0:
                speeds.append(-(hist_mm[j] - hist_mm[i]) * 1000.0 / dt)
    if not speeds:
        return 0
    speeds.sort()
    k = len(speeds)
    mid = speeds[k // 2] if k % 2 else (speeds[k // 2 - 1] + speeds[k // 2]) / 2.0
    return math.floor(mid + 0.5) if mid >= 0 else -math.floor(-mid + 0.5)


def safety_update(
    state: SafetyState,
    t_ms: int,
    dist_mm: tuple[int, ...] | list[int],
    status: tuple[int, ...] | list[int],
    head_pitch_deg: float,
    cfg: SafetyConfig,
) -> SafetyOutput:
    classes = classify_zones(dist_mm, status, head_pitch_deg, cfg)
    mins = sector_minima(dist_mm, classes, cfg.side)
    threat = [LEVEL_NONE, LEVEL_NONE, LEVEL_NONE]
    closing = [0, 0, 0]
    for s in range(3):
        st = state.sectors[s]
        d = mins[s]
        if d == NO_OBSTACLE_MM:
            st.level = LEVEL_NONE
            st.hist_ms.clear()
            st.hist_mm.clear()
            continue
        st.hist_ms.append(t_ms)
        st.hist_mm.append(d)
        if len(st.hist_ms) > HISTORY_LEN:
            del st.hist_ms[0]
            del st.hist_mm[0]
        st.level = level_with_hysteresis(d, st.level, cfg)
        level = st.level
        v = closing_speed_mm_s(st.hist_ms, st.hist_mm)
        closing[s] = v
        if v >= cfg.min_closing_mm_s and d < cfg.ttc_boost_s * v:  # d / v < ttc_boost_s
            level = min(LEVEL_HIGH, level + 1)
        if s == 1 and d < cfg.hard_floor_mm:
            level = LEVEL_HIGH  # S2: the host cannot suppress this
        threat[s] = level
    return SafetyOutput(
        threat=(threat[0], threat[1], threat[2]),
        min_mm=mins,
        closing_mm_s=(closing[0], closing[1], closing[2]),
        classes=classes,
    )
