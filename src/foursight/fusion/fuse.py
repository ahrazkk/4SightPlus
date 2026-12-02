"""Fusion: camera detections + the ToF grid -> range observations.

1. Each detection's box is mapped to the ToF zones it overlaps. A low percentile of
   their valid distances becomes the object's range (source "fused"). A low
   percentile, not the median, because a box also contains background behind the
   object, and the object is the nearest thing in it.
2. No usable ToF in the box (outside the 45 deg cone, out of range, sunlight):
   fall back to the monocular estimate (source "mono"), lower confidence.
3. ToF obstacles that no detection explains become unknown-object observations
   (cls=None). An unknown object is still a hazard.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from foursight.contracts import Detection, RangeGrid, RangeSource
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


@dataclass(frozen=True)
class FusionConfig:
    tof_yaw_offset_deg: float = 0.0  # ToF boresight relative to the camera's, + = right
    tof_pitch_offset_deg: float = 0.0  # + = ToF looks higher than the camera
    foreground_percentile: float = 30.0
    unknown_report_m: float = 2.6  # report unknown obstacles nearer than this
    explain_tolerance_m: float = 0.4  # a detection "explains" a sector minimum this close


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


def fuse(
    detections: tuple[Detection, ...],
    grid: RangeGrid | None,
    classes: tuple[ZoneClass, ...] | None,
    t: float,
    cfg: FusionConfig,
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
        if rng is None and det.mono_range_m is not None:
            rng, src = det.mono_range_m, "mono"
        key = f"track:{det.track_id}" if det.track_id is not None else f"det:{det.cls}:{x1:.0f}"
        obs.append(
            Observation(key, t_meas, det.bearing_deg, rng, src, det.cls, det.track_id, det.conf)
        )

    if grid is not None and obstacle is not None:
        obs.extend(_unknown_obstacles(grid, obstacle, obs, t, cfg))
    return obs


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
