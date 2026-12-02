"""Fusion: camera detections + the ToF grid -> range observations.

1. Each detection's box is mapped to the ToF zones it overlaps. A low percentile of
   their valid distances becomes the object's range (source "fused"). A low
   percentile, not the median, because a box also contains background behind the
   object, and the object is the nearest thing in it.
2. No usable ToF in the box (outside the 45 deg cone, out of range, sunlight):
   use the camera depth model's estimate for the box (source "depth"), and failing
   that the size-based guess (source "mono"). Both are lower confidence. When depth
   says the object is much farther than its size does, the size guess wins: the
   depth model reads near things too far (a person at 1 m: ~1.9 m on sim renders,
   one at ~0.5 m: 2.3 m on the webcam), and the nearer reading is the safer mistake.
3. ToF obstacles that no detection explains become unknown-object observations
   (cls=None). An unknown object is still a hazard.
4. Camera-depth obstacles that no detection explains also become unknown objects
   (source "depth"), but only where the ToF cannot see (outside its cone, or the ToF
   is down), unless config says the ToF is simulated and the camera is real. A
   detected object at about the same bearing and no farther away explains it: it is
   that object, or behind it, and the nearer object is already reported.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cache
from typing import Literal

from foursight.contracts import DepthGrid, Detection, RangeGrid, RangeSource
from foursight.perception.geometry import (
    TOF_FOV_DEG,
    tof_columns_for_bearings,
    tof_rows_for_elevations,
    tof_zone_centres_deg,
)
from foursight.safety import (
    STATUS_NO_TARGET,
    SafetyConfig,
    ZoneClass,
    classify_zones,
    sector_of_col,
)

SECTOR_NAMES = ("LEFT", "CENTRE", "RIGHT")

# Where camera-depth obstacles count. outside_tof: only where the ToF cannot see.
# everywhere: the whole camera view (the ToF is simulated, or down).
DepthMode = Literal["off", "outside_tof", "everywhere"]


@dataclass(frozen=True)
class FusionConfig:
    tof_yaw_offset_deg: float = 0.0  # ToF boresight relative to the camera's, + = right
    tof_pitch_offset_deg: float = 0.0  # + = ToF looks higher than the camera
    foreground_percentile: float = 30.0
    unknown_report_m: float = 2.6  # report unknown obstacles nearer than this
    explain_tolerance_m: float = 0.4  # a detection "explains" a sector minimum this close
    depth_ground_tol: float = 0.3  # wider than the ToF's 15%: model depth is an estimate
    depth_centre_deg: float = 10.0  # camera-depth sectors: left | +-this | right
    depth_max_m: float = 8.0  # farther depth cells are "no target" (the model caps at 20 m)
    # Depth farther than the size guess by more than this: use the size guess. Real
    # sizes vary ~+-25% (people 1.5-1.9 m tall, 0.35-0.55 m wide); near-range depth
    # errors measured +78 to +360%.
    depth_max_over_size: float = 1.4


@dataclass(frozen=True)
class Observation:
    key: str
    t: float  # when the range was measured (ToF frame or camera capture)
    bearing_deg: float
    range_m: float | None
    source: RangeSource | None
    cls: str | None
    track_id: int | None = None
    conf: float = 1.0


def percentile(values: list[float], pct: float) -> float:
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * pct / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def grid_classes(grid: RangeGrid, pitch_deg: float, cfg: SafetyConfig) -> tuple[ZoneClass, ...]:
    """Run the MCU's own floor/overhead filter on the host copy of the grid."""
    dist_mm = [round(d * 1000) for d in grid.dist_m]
    status = [5 if v else STATUS_NO_TARGET for v in grid.valid]
    return classify_zones(dist_mm, status, pitch_deg, cfg)


def depth_classes(
    grid: DepthGrid,
    head_pitch_deg: float,
    safety: SafetyConfig,
    ground_tol: float,
    max_m: float = 8.0,
) -> tuple[ZoneClass, ...]:
    """The ToF's floor/overhead test, applied to each camera-depth cell's centre ray.

    The camera is tilted down by the same mount angle as the ToF."""
    p = math.radians(head_pitch_deg - safety.mount_tilt_deg)
    cos_p, sin_p = math.cos(p), math.sin(p)
    far_mm = max_m * 1000.0
    out: list[ZoneClass] = []
    for i, (_, y, z) in enumerate(_cell_rays(grid.bearing_deg, grid.elev_deg)):
        d = grid.dist_m[i] * 1000.0
        vy = y * cos_p + z * sin_p  # vertical part of the ray after tilt (see rotate_pitch)
        if not math.isfinite(d) or d <= 0 or d > far_mm:
            out.append(ZoneClass.INVALID)  # 0 = too little texture to judge; or too far
        elif vy < -0.03 and d >= safety.sensor_height_mm / -vy * (1.0 - ground_tol):
            out.append(ZoneClass.GROUND)
        elif d * vy > safety.overhead_clear_mm:
            out.append(ZoneClass.OVERHEAD)
        else:
            out.append(ZoneClass.OBSTACLE)
    return tuple(out)


@cache
def _cell_rays(
    bearings: tuple[float, ...], elevs: tuple[float, ...]
) -> tuple[tuple[float, float, float], ...]:
    """Unit centre ray of every cell, row-major. Cached: the grid layout never changes."""
    out = []
    for el in elevs:
        for b in bearings:
            x, y = math.tan(math.radians(b)), math.tan(math.radians(el))
            n = math.sqrt(x * x + y * y + 1.0)
            out.append((x / n, y / n, 1.0 / n))
    return tuple(out)


def fuse(
    detections: tuple[Detection, ...],
    grid: RangeGrid | None,
    classes: tuple[ZoneClass, ...] | None,
    t: float,
    cfg: FusionConfig,
    depth: DepthGrid | None = None,
    dclasses: tuple[ZoneClass, ...] | None = None,
    depth_mode: DepthMode = "off",
) -> list[Observation]:
    side = grid.side if grid else 8
    obstacle = [c == ZoneClass.OBSTACLE for c in classes] if grid is not None and classes else None
    obs: list[Observation] = []

    for det in detections:
        x1 = det.bbox_xyxy[0]
        left = det.bearing_left_deg - cfg.tof_yaw_offset_deg
        right = det.bearing_right_deg - cfg.tof_yaw_offset_deg
        rng: float | None = None
        src: RangeSource | None = None
        t_meas = det.t_capture
        if grid is not None and obstacle is not None:
            cols = tof_columns_for_bearings(left, right, side)
            rows = tof_rows_for_elevations(
                det.elev_top_deg - cfg.tof_pitch_offset_deg,
                det.elev_bottom_deg - cfg.tof_pitch_offset_deg,
                side,
            )
            vals = [grid.dist_m[r * side + c] for r in rows for c in cols if obstacle[r * side + c]]
            if vals:
                rng, src = percentile(vals, cfg.foreground_percentile), "fused"
                t_meas = grid.t
        if (
            rng is None
            and det.depth_range_m is not None
            and det.depth_t is not None
            and not (
                det.mono_range_m is not None
                and det.depth_range_m > det.mono_range_m * cfg.depth_max_over_size
            )
        ):
            rng, src, t_meas = det.depth_range_m, "depth", det.depth_t
        if rng is None and det.mono_range_m is not None:
            rng, src, t_meas = det.mono_range_m, "mono", det.t_capture
        key = f"track:{det.track_id}" if det.track_id is not None else f"det:{det.cls}:{x1:.0f}"
        obs.append(
            Observation(key, t_meas, det.bearing_deg, rng, src, det.cls, det.track_id, det.conf)
        )

    if grid is not None and obstacle is not None:
        obs.extend(_unknown_obstacles(grid, obstacle, obs, t, cfg))
    if depth is not None and dclasses is not None and depth_mode != "off":
        # With no ToF at all, camera depth is the only range left: let it cover the cone.
        mode = depth_mode if grid is not None else "everywhere"
        obs.extend(_depth_obstacles(depth, dclasses, obs, mode, cfg))
    return obs


def _depth_sector(bearing: float, cfg: FusionConfig) -> int:
    if bearing < -cfg.depth_centre_deg:
        return 0
    return 1 if bearing <= cfg.depth_centre_deg else 2


def _depth_obstacles(
    grid: DepthGrid,
    classes: tuple[ZoneClass, ...],
    detected: list[Observation],
    mode: DepthMode,
    cfg: FusionConfig,
) -> list[Observation]:
    best: list[tuple[float, float] | None] = [None, None, None]  # (dist, bearing) per sector
    for i, cls in enumerate(classes):
        if cls != ZoneClass.OBSTACLE:
            continue
        bearing = grid.bearing_deg[i % grid.cols]
        if mode == "outside_tof" and abs(bearing - cfg.tof_yaw_offset_deg) <= TOF_FOV_DEG / 2:
            continue
        d = grid.dist_m[i]
        s = _depth_sector(bearing, cfg)
        cur = best[s]
        if cur is None or d < cur[0]:
            best[s] = (d, bearing)
    out: list[Observation] = []
    for s, entry in enumerate(best):
        if entry is None or entry[0] > cfg.unknown_report_m:
            continue
        d, bearing = entry
        explained = any(
            o.range_m is not None
            and o.source in ("fused", "depth", "tof", "mono")
            and o.range_m <= d + cfg.explain_tolerance_m  # that object, or behind it
            and abs(o.bearing_deg - bearing) <= TOF_FOV_DEG / 3
            for o in detected
        )
        if not explained:
            out.append(Observation(f"depth:{SECTOR_NAMES[s]}", grid.t, bearing, d, "depth", None))
    return out


def _unknown_obstacles(
    grid: RangeGrid,
    obstacle: list[bool],
    detected: list[Observation],
    t: float,
    cfg: FusionConfig,
) -> list[Observation]:
    side = grid.side
    centres = tof_zone_centres_deg(side, TOF_FOV_DEG)
    best: list[tuple[float, int] | None] = [None, None, None]  # (dist, col) per sector
    for i, is_ob in enumerate(obstacle):
        if not is_ob:
            continue
        col = i % side
        s = sector_of_col(col, side)
        d = grid.dist_m[i]
        cur = best[s]
        if cur is None or d < cur[0]:
            best[s] = (d, col)
    out: list[Observation] = []
    for s, entry in enumerate(best):
        if entry is None or entry[0] > cfg.unknown_report_m:
            continue
        d, col = entry
        bearing = centres[col] + cfg.tof_yaw_offset_deg
        explained = any(
            o.range_m is not None
            and o.source == "fused"
            and abs(o.range_m - d) <= cfg.explain_tolerance_m
            and abs(o.bearing_deg - bearing) <= TOF_FOV_DEG / 3
            for o in detected
        )
        if not explained:
            out.append(Observation(f"sector:{SECTOR_NAMES[s]}", grid.t, bearing, d, "tof", None))
    return out
