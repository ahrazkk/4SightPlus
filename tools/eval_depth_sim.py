"""Measure the camera-depth error where the true distance is known: simulator renders.

    uv run python tools/eval_depth_sim.py

For a person, a chair and a wall-like box placed at known distances, it renders the
shaded 3D camera view, runs the depth model, and compares:
- each object's box range (the number fusion uses) with the ray-cast distance to the
  object's nearest face through the box, and
- floor cells with the true floor distance (this sets how wide the floor test must be).

The results are for SIMULATED renders, not camera images: flat shading and no texture
are easier and harder than reality in different ways. Real-camera error needs a tape
measure (MEASUREMENTS.md says how).
"""

from __future__ import annotations

import argparse
import math
import statistics
from pathlib import Path

import numpy as np

from foursight.config import AppConfig
from foursight.perception.depth import DepthEstimator, to_grid
from foursight.perception.geometry import CameraIntrinsics, rotate_pitch
from foursight.sim.world import SimObstacle, SimWorld

OBJECTS = {
    "person": ("person", 0.0, 1.75, 0.5, 0.3, (60, 160, 230)),
    "chair": ("chair", 0.0, 0.9, 0.5, 0.5, (80, 140, 80)),
    "box": (None, 0.0, 1.9, 1.2, 0.3, (150, 90, 160)),
}
DISTANCES = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0)


def true_range(world: SimWorld, intr: CameraIntrinsics, tilt: float, u: float, v: float) -> float:
    pitch = world.current_pitch_deg() - tilt
    x, y = (u - intr.cx) / intr.fx, (intr.cy - v) / intr.fy
    n = math.sqrt(x * x + y * y + 1.0)
    ray = rotate_pitch((x / n, y / n, 1.0 / n), pitch)
    return world.raycast(world.sensor_pos(), world._sensor_to_world(ray))[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=AppConfig().depth.model)
    ap.add_argument("--hfov", type=float, default=70.0)
    ap.add_argument("--size", default="640x480", help="camera WxH, e.g. 640x360 for 16:9")
    ap.add_argument("--no-focal-correction", action="store_true")
    ap.add_argument("--no-texture-gate", action="store_true")
    args = ap.parse_args()
    cfg = AppConfig()
    tilt = cfg.safety.mount_tilt_deg
    cam_w, cam_h = (int(v) for v in args.size.lower().split("x"))
    intr = CameraIntrinsics.from_hfov(cam_w, cam_h, args.hfov)
    focal = not args.no_focal_correction
    gate = 0.0 if args.no_texture_gate else cfg.depth.min_texture
    est = DepthEstimator(args.model, correct_focal=focal, min_texture=gate)
    pct = cfg.fusion.foreground_percentile
    print(
        f"model input {est.in_w}x{est.in_h}, camera {cam_w}x{cam_h} HFOV {args.hfov} deg "
        "(simulated), "
        f"focal correction {'on' if focal else 'off'}"
    )
    print(f"{'object':8} {'true m':>7} {'est m':>7} {'error':>7}")
    rel_errs: list[float] = []
    unknown = 0
    floor_ratio: list[float] = []
    floor_unknown = 0
    for name, (cls, zb, zt, w, dpt, colour) in OBJECTS.items():
        for dist in DISTANCES:
            ob = SimObstacle(name, cls, 0.0, dist + dpt / 2, zb, zt, w, dpt, colour=colour)
            world = SimWorld(obstacles=[ob])
            img, raw = world.render_camera(intr, tilt)
            dm = est.estimate(img, intr, 0, 0.0)
            # Unlabelled objects get no oracle box: project the front face instead.
            box = raw[0].bbox_xyxy if raw else _project_box(world, ob, intr, tilt)
            got = dm.box_range(box, pct)
            x1, y1, x2, y2 = box
            truth = min(
                true_range(world, intr, tilt, x1 + (x2 - x1) * a, y1 + (y2 - y1) * b)
                for a in (0.3, 0.5, 0.7)
                for b in (0.3, 0.5, 0.7)
            )
            if got is None:
                unknown += 1
                print(f"{name:8} {truth:7.2f} {'unknown':>7}   (too little texture to judge)")
            else:
                err = (got - truth) / truth
                rel_errs.append(err)
                print(f"{name:8} {truth:7.2f} {got:7.2f} {err:+7.0%}")
            grid = to_grid(dm, intr, 16, 12, pct)
            for r, el in enumerate(grid.elev_deg):
                v = intr.cy - intr.fy * math.tan(math.radians(el))
                for c in (0, 1, grid.cols - 2, grid.cols - 1):  # edge columns: floor only
                    u = intr.cx + intr.fx * math.tan(math.radians(grid.bearing_deg[c]))
                    t_r = true_range(world, intr, tilt, u, v)
                    if not (math.isfinite(t_r) and t_r < 6.0):
                        continue
                    est_r = grid.dist_m[r * grid.cols + c]
                    if est_r > 0:
                        floor_ratio.append(est_r / t_r)
                    else:
                        floor_unknown += 1
    abs_errs = [abs(e) for e in rel_errs]
    print(f"\nobjects: {len(rel_errs)} with a range, {unknown} unknown (too little texture)")
    if rel_errs:
        print(
            f"  median |error| {statistics.median(abs_errs):.0%}, max |error| "
            f"{max(abs_errs):.0%}, median signed {statistics.median(rel_errs):+.0%}"
        )
    fr = np.array(floor_ratio)
    print(f"floor cells (< 6 m): {fr.size} with a range, {floor_unknown} unknown")
    if fr.size:
        print(
            f"  estimate/true median {np.median(fr):.2f}, 5th-95th percentile "
            f"{np.percentile(fr, 5):.2f}-{np.percentile(fr, 95):.2f}"
        )


def _project_box(
    world: SimWorld, ob: SimObstacle, intr: CameraIntrinsics, tilt: float
) -> tuple[float, float, float, float]:
    lo, hi = ob.bounds()
    pitch = world.current_pitch_deg() - tilt
    us, vs = [], []
    for x in (lo[0], hi[0]):
        for z in (lo[2], hi[2]):
            p = world._to_camera((x, lo[1], z), pitch)
            us.append(intr.cx + intr.fx * p[0] / p[2])
            vs.append(intr.cy - intr.fy * p[1] / p[2])
    return (
        max(0.0, min(us)),
        max(0.0, min(vs)),
        min(intr.width - 1.0, max(us)),
        min(intr.height - 1.0, max(vs)),
    )


if __name__ == "__main__":
    main()
