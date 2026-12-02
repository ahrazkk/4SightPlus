"""Tracked boxes -> Detections with bearing, elevation and monocular range."""

from __future__ import annotations

from foursight.contracts import Detection, RawDetection
from foursight.perception.geometry import (
    CameraIntrinsics,
    bearing_deg,
    elevation_deg,
    mono_range_m,
    width_range_m,
)

EDGE_MARGIN_PX = 3.0
# A box ending this close to the frame edge is cut off by it. 3 px alone was too tight:
# on the webcam the same box flipped between "whole" (bottom at 356 of 360 px, height
# guess ~3.5 m) and "cut off" (358 px, width guess ~0.8 m) from frame to frame.
EDGE_FRACTION = 0.02
# A whole standing person's box is tall and narrow (about 3:1). A squat box (head and
# shoulders above a desk, someone sitting or bending) is not a whole 1.7 m person, so
# its height says little; use its width instead.
MIN_STANDING_ASPECT = 1.6


def size_guesses(
    cls: str,
    box: tuple[float, float, float, float],
    box_h: float,
    left_deg: float,
    right_deg: float,
    intr: CameraIntrinsics,
) -> tuple[float | None, float | None, float | None]:
    """(from height, from width, the one to use). Either input can be None when the class
    has no typical size; the one to use is None when the box gives nothing reliable."""
    x1, y1, x2, y2 = box
    my = max(EDGE_MARGIN_PX, EDGE_FRACTION * intr.height)
    mx = max(EDGE_MARGIN_PX, EDGE_FRACTION * intr.width)
    cut_top_bottom = y1 <= my or y2 >= intr.height - my
    cut_sides = x1 <= mx or x2 >= intr.width - mx
    by_height = mono_range_m(cls, box_h, intr)
    by_width = width_range_m(cls, left_deg, right_deg)
    squat = by_width is not None and box_h < MIN_STANDING_ASPECT * (x2 - x1)
    if not cut_top_bottom and not squat:
        return by_height, by_width, by_height
    if not cut_sides:  # e.g. someone close: head and shoulders only
        return by_height, by_width, by_width
    return by_height, by_width, None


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
        left, right = bearing_deg(ul, intr), bearing_deg(ur, intr)
        by_h, by_w, size_guess = size_guesses(d.cls, d.bbox_xyxy, vb - vt, left, right, intr)
        out.append(
            Detection(
                t_capture=t_capture,
                track_id=track_id,
                cls=d.cls,
                conf=d.conf,
                bbox_xyxy=d.bbox_xyxy,
                bearing_deg=bearing_deg(uc, intr),
                bearing_left_deg=left,
                bearing_right_deg=right,
                elev_top_deg=elevation_deg(vt, intr),
                elev_bottom_deg=elevation_deg(vb, intr),
                mono_range_m=size_guess,
                size_height_m=by_h,
                size_width_m=by_w,
            )
        )
    return tuple(out)
