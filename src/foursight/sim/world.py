"""A small 3D world for testing without hardware.

Obstacles are axis-aligned boxes. The world renders:
- an 8x8 multizone ToF frame by ray-casting each zone's centre ray, and
- a synthetic camera image plus "oracle" detections for labelled obstacles.

World frame: x = right, y = forward, z = up, metres. The user stands at
(user_x, user_y) and faces +y. Everything here is simulated; nothing it produces
is a measurement.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from foursight.contracts import RawDetection
from foursight.perception.geometry import CameraIntrinsics, rotate_pitch, zone_ray_sensor_frame
from foursight.safety import STATUS_NO_TARGET

Vec3 = tuple[float, float, float]


@dataclass
class SimObstacle:
    name: str
    cls: str | None  # COCO class the oracle detector reports; None = unlabelled object
    x_m: float  # centre, lateral (+ right)
    y_m: float  # centre, forward
    z_bottom_m: float
    z_top_m: float
    width_m: float
    depth_m: float = 0.15
    vx: float = 0.0  # m/s
    vy: float = 0.0
    colour: tuple[int, int, int] = (90, 90, 200)  # BGR for the synthetic image

    def bounds(self) -> tuple[Vec3, Vec3]:
        lo = (self.x_m - self.width_m / 2, self.y_m - self.depth_m / 2, self.z_bottom_m)
        hi = (self.x_m + self.width_m / 2, self.y_m + self.depth_m / 2, self.z_top_m)
        return lo, hi


@dataclass
class TofSimParams:
    max_range_m: float = 4.0  # [datasheet] up to 400 cm per zone, in the dark
    noise_sigma_mm: float = 8.0  # [estimate] fixed part of the range noise
    noise_frac: float = 0.015  # [estimate] proportional part
    invalid_prob: float = 0.01  # [estimate] random bad-status zones


@dataclass
class SimWorld:
    obstacles: list[SimObstacle] = field(default_factory=list)
    sensor_height_m: float = 1.6
    user_x: float = 0.0
    user_y: float = 0.0
    walk_speed: float = 0.0  # m/s along +y
    head_pitch_deg: float = 0.0
    gait_bob_deg: float = 1.5  # head nods while walking [estimate]
    t: float = 0.0
    tof: TofSimParams = field(default_factory=TofSimParams)
    seed: int = 1

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)

    # ------------------------------------------------------------------ motion
    def step(self, dt: float) -> None:
        self.t += dt
        self.user_y += self.walk_speed * dt
        for ob in self.obstacles:
            ob.x_m += ob.vx * dt
            ob.y_m += ob.vy * dt

    def current_pitch_deg(self) -> float:
        bob = self.gait_bob_deg * math.sin(2 * math.pi * 1.8 * self.t) if self.walk_speed > 0 else 0
        return self.head_pitch_deg + bob

    def sensor_pos(self) -> Vec3:
        return (self.user_x, self.user_y, self.sensor_height_m)

    # ------------------------------------------------------------------ ray casting
    @staticmethod
    def _sensor_to_world(v: Vec3) -> Vec3:
        """Sensor frame (x right, y up, z forward) -> world (x right, y forward, z up)."""
        return (v[0], v[2], v[1])

    def raycast(self, origin: Vec3, d: Vec3) -> tuple[float, str]:
        """Distance to the first hit along unit direction d, and what was hit."""
        best = math.inf
        what = ""
        if d[2] < -1e-6:  # floor plane z = 0
            t_floor = -origin[2] / d[2]
            if t_floor > 0:
                best, what = t_floor, "floor"
        for ob in self.obstacles:
            t_hit = _ray_aabb(origin, d, *ob.bounds())
            if t_hit is not None and t_hit < best:
                best, what = t_hit, ob.name
        return best, what

    def render_tof(
        self, mount_tilt_deg: float, side: int = 8, noisy: bool = True
    ) -> tuple[list[int], list[int]]:
        """One multizone frame: (dist_mm, status), row-major, row 0 top, col 0 left."""
        boresight = self.current_pitch_deg() - mount_tilt_deg
        origin = self.sensor_pos()
        dist: list[int] = []
        status: list[int] = []
        for r in range(side):
            for c in range(side):
                ray = rotate_pitch(zone_ray_sensor_frame(r, c, side), boresight)
                rng_m, _ = self.raycast(origin, self._sensor_to_world(ray))
                if rng_m > self.tof.max_range_m:
                    dist.append(0)
                    status.append(STATUS_NO_TARGET)
                    continue
                mm = rng_m * 1000.0
                if noisy:
                    sigma = self.tof.noise_sigma_mm + self.tof.noise_frac * mm
                    mm += self._rng.gauss(0.0, sigma)
                    if self._rng.random() < self.tof.invalid_prob:
                        dist.append(max(0, int(mm)))
                        status.append(12)  # "target blurred by another one": treated invalid
                        continue
                dist.append(max(0, min(65534, round(mm))))
                status.append(5)
        return dist, status

    # ------------------------------------------------------------------ camera
    def _to_camera(self, p: Vec3, cam_pitch_deg: float) -> Vec3:
        """World point -> camera frame (x right, y up, z forward)."""
        o = self.sensor_pos()
        rel = (p[0] - o[0], p[2] - o[2], p[1] - o[1])  # (right, up, forward)
        return rotate_pitch(rel, -cam_pitch_deg)

    def render_camera(
        self, intr: CameraIntrinsics, mount_tilt_deg: float
    ) -> tuple[npt.NDArray[np.uint8], list[RawDetection]]:
        """A flat-shaded synthetic view plus perfect detections for labelled obstacles."""
        import cv2

        w, h = intr.width, intr.height
        img = np.full((h, w, 3), 60, dtype=np.uint8)
        cam_pitch = self.current_pitch_deg() - mount_tilt_deg
        horizon = intr.cy - intr.fy * math.tan(math.radians(-cam_pitch))
        hz = int(max(0, min(h, horizon)))
        img[hz:, :] = (70, 85, 95)  # floor
        dets: list[RawDetection] = []
        order = sorted(self.obstacles, key=lambda o: -(o.y_m - self.user_y))  # far to near
        for ob in order:
            lo, hi = ob.bounds()
            corners = [
                (x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])
            ]
            cam = [self._to_camera(p, cam_pitch) for p in corners]
            if any(c[2] < 0.25 for c in cam):
                continue  # behind or too close to project sensibly
            us = [intr.cx + intr.fx * c[0] / c[2] for c in cam]
            vs = [intr.cy - intr.fy * c[1] / c[2] for c in cam]
            x1, x2, y1, y2 = min(us), max(us), min(vs), max(vs)
            if x2 < 0 or x1 >= w or y2 < 0 or y1 >= h:
                continue
            cx1, cx2 = max(0.0, x1), min(w - 1.0, x2)
            cy1, cy2 = max(0.0, y1), min(h - 1.0, y2)
            shade = max(0.35, min(1.0, 2.5 / max(0.5, ob.y_m - self.user_y)))
            colour = tuple(int(ch * shade) for ch in ob.colour)
            cv2.rectangle(img, (int(cx1), int(cy1)), (int(cx2), int(cy2)), colour, -1)
            label = ob.cls or "?"
            cv2.putText(
                img,
                label,
                (int(cx1) + 3, int(cy1) + 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (230, 230, 230),
                1,
                cv2.LINE_AA,
            )
            if ob.cls is not None and (cx2 - cx1) > 4 and (cy2 - cy1) > 4:
                dets.append(RawDetection(cls=ob.cls, conf=0.9, bbox_xyxy=(cx1, cy1, cx2, cy2)))
        return img, dets


def _ray_aabb(o: Vec3, d: Vec3, lo: Vec3, hi: Vec3) -> float | None:
    """Slab test. Returns the entry distance, or None if the ray misses."""
    t_near, t_far = -math.inf, math.inf
    for i in range(3):
        if abs(d[i]) < 1e-12:
            if o[i] < lo[i] or o[i] > hi[i]:
                return None
            continue
        t1 = (lo[i] - o[i]) / d[i]
        t2 = (hi[i] - o[i]) / d[i]
        if t1 > t2:
            t1, t2 = t2, t1
        t_near, t_far = max(t_near, t1), min(t_far, t2)
        if t_near > t_far:
            return None
    if t_far < 0:
        return None
    return t_near if t_near > 0 else None
