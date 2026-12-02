"""Tracked boxes -> Detections with bearing, elevation and monocular range."""

from __future__ import annotations

from foursight.contracts import Detection, RawDetection
from foursight.perception.geometry import (
    CameraIntrinsics,
    bearing_deg,
    elevation_deg,
    mono_range_m,
)

EDGE_MARGIN_PX = 3.0


def undistort_point(u: float, v: float, intr: CameraIntrinsics) -> tuple[float, float]:
    """Remove lens distortion from one pixel, if the camera was calibrated."""
    if not intr.dist or not any(intr.dist):
        return u, v
    import cv2
    import numpy as np

    k = np.array([[intr.fx, 0, intr.cx], [0, intr.fy, intr.cy], [0, 0, 1]], dtype=np.float64)
    pts = np.array([[[u, v]]], dtype=np.float64)
    out = cv2.undistortPoints(pts, k, np.array(intr.dist, dtype=np.float64), P=k)
    return float(out[0, 0, 0]), float(out[0, 0, 1])


def enrich(
    tracked: list[tuple[int | None, RawDetection]], t_capture: float, intr: CameraIntrinsics
) -> tuple[Detection, ...]:
    out: list[Detection] = []
    for track_id, d in tracked:
        x1, y1, x2, y2 = d.bbox_xyxy
        xc, yc = (x1 + x2) / 2.0, (y1 + y2) / 2.0  # raw (distorted) pixel coordinates
        uc, _ = undistort_point(xc, yc, intr)
        _, vt = undistort_point(xc, y1, intr)
        _, vb = undistort_point(xc, y2, intr)
        ul, _ = undistort_point(x1, yc, intr)
        ur, _ = undistort_point(x2, yc, intr)
        clipped = y1 <= EDGE_MARGIN_PX or y2 >= intr.height - EDGE_MARGIN_PX
        out.append(
            Detection(
                t_capture=t_capture,
                track_id=track_id,
                cls=d.cls,
                conf=d.conf,
                bbox_xyxy=d.bbox_xyxy,
                bearing_deg=bearing_deg(uc, intr),
                bearing_left_deg=bearing_deg(ul, intr),
                bearing_right_deg=bearing_deg(ur, intr),
                elev_top_deg=elevation_deg(vt, intr),
                elev_bottom_deg=elevation_deg(vb, intr),
                mono_range_m=None if clipped else mono_range_m(d.cls, vb - vt, intr),
            )
        )
    return tuple(out)
