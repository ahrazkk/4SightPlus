"""A small 3D world for testing without hardware.

Obstacles are axis-aligned boxes. The world renders:
- an 8x8 multizone ToF frame by ray-casting each zone's centre ray, and
- a synthetic camera image plus "oracle" detections for labelled obstacles, and
- a perfect camera-depth grid (the "oracle" for the depth model).

World frame: x = right, y = forward, z = up, metres. The user stands at
(user_x, user_y) and faces +y. Everything here is simulated; nothing it produces
is a measurement.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from foursight.contracts import DepthGrid, RawDetection
from foursight.perception.geometry import (
    CameraIntrinsics,
    bearing_deg,
    elevation_deg,
    rotate_pitch,
    zone_ray_sensor_frame,
)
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

    def depth_grid(
        self,
        intr: CameraIntrinsics,
        mount_tilt_deg: float,
        cols: int,
        rows: int,
        t: float,
        seq: int,
    ) -> DepthGrid:
        """A perfect camera-depth grid: the true distance along each cell's centre ray.

        Stands in for the depth model in tests, the way the oracle stands in for YOLO."""
        pitch = self.current_pitch_deg() - mount_tilt_deg
        origin = self.sensor_pos()
        bearings = tuple(
            round(bearing_deg((c + 0.5) * intr.width / cols, intr), 2) for c in range(cols)
        )
        elevs = tuple(
            round(elevation_deg((r + 0.5) * intr.height / rows, intr), 2) for r in range(rows)
        )
        dist: list[float] = []
        for el in elevs:
            for b in bearings:
                x, y = math.tan(math.radians(b)), math.tan(math.radians(el))
                n = math.sqrt(x * x + y * y + 1.0)
                ray = rotate_pitch((x / n, y / n, 1.0 / n), pitch)
                rng, _ = self.raycast(origin, self._sensor_to_world(ray))
                dist.append(round(min(rng, 20.0), 3))  # the model's output is capped at 20 m
        return DepthGrid(t, seq, cols, rows, bearings, elevs, tuple(dist))

    # ------------------------------------------------------------------ camera
    def _to_camera(self, p: Vec3, cam_pitch_deg: float) -> Vec3:
        """World point -> camera frame (x right, y up, z forward)."""
        o = self.sensor_pos()
        rel = (p[0] - o[0], p[2] - o[2], p[1] - o[1])  # (right, up, forward)
        return rotate_pitch(rel, -cam_pitch_deg)

    def render_camera(
        self, intr: CameraIntrinsics, mount_tilt_deg: float
    ) -> tuple[npt.NDArray[np.uint8], list[RawDetection]]:
        """A shaded 3D view (perspective floor grid, lit box faces, shadows, depth fog)
        plus perfect "oracle" detections for labelled obstacles. Simulated, not a camera."""
        import cv2

        w, h = intr.width, intr.height
        cam_pitch = self.current_pitch_deg() - mount_tilt_deg
        horizon = intr.cy - intr.fy * math.tan(math.radians(-cam_pitch))
        hz = int(max(0, min(h, horizon)))
        img = np.zeros((h, w, 3), dtype=np.uint8)
        # Sky/ceiling and floor gradients meeting in a soft horizon haze.
        for row in range(h):
            if row < hz:
                k = row / max(1, hz)
                img[row] = (int(52 + 40 * k), int(40 + 36 * k), int(32 + 30 * k))
            else:
                k = (row - hz) / max(1, h - hz)
                img[row] = (int(92 - 40 * k), int(84 - 38 * k), int(76 - 36 * k))
        fog = np.array([96.0, 88.0, 80.0])

        def project(p: Vec3) -> tuple[float, float, float]:
            c = self._to_camera(p, cam_pitch)
            if c[2] <= 0.05:
                return (0.0, 0.0, -1.0)
            return (intr.cx + intr.fx * c[0] / c[2], intr.cy - intr.fy * c[1] / c[2], c[2])

        # Perspective floor grid, fading with distance.
        overlay = img.copy()
        y0 = math.floor(self.user_y * 2) / 2
        for k in range(1, 30):
            gy = y0 + 0.5 * k
            ahead = gy - self.user_y
            if ahead < 0.3:
                continue
            half = ahead * 1.4 + 0.5  # just wider than the view: keeps pixels in range
            a, b = project((self.user_x - half, gy, 0.0)), project((self.user_x + half, gy, 0.0))
            if a[2] > 0 and b[2] > 0:
                shade = int(max(60, 150 - 6 * k))
                cv2.line(
                    overlay,
                    (int(a[0]), int(a[1])),
                    (int(b[0]), int(b[1])),
                    (shade, shade - 6, shade - 12),
                    1,
                    cv2.LINE_AA,
                )
        for gx in np.arange(-8.0, 8.01, 0.5):
            near_y = self.user_y + max(0.6, abs(float(gx) - self.user_x) / 1.4)  # clip to view
            a, b = project((float(gx), near_y, 0.0)), project((float(gx), y0 + 15, 0.0))
            if a[2] > 0 and b[2] > 0:
                cv2.line(
                    overlay,
                    (int(a[0]), int(a[1])),
                    (int(b[0]), int(b[1])),
                    (120, 112, 104),
                    1,
                    cv2.LINE_AA,
                )
        img = cv2.addWeighted(overlay, 0.55, img, 0.45, 0).astype(np.uint8)

        light = np.array([-0.35, -0.55, 0.76])  # world (x, y, z): from front-left, above
        light /= np.linalg.norm(light)
        eye = np.array(self.sensor_pos())
        dets: list[RawDetection] = []
        order = sorted(self.obstacles, key=lambda o: -(o.y_m - self.user_y))  # far to near
        for ob in order:
            lo, hi = ob.bounds()
            dist = max(0.3, ob.y_m - self.user_y)
            # Contact shadow on the floor (only for things standing on it).
            if ob.z_bottom_m < 0.05:
                pad = 0.12
                foot = [
                    project((x, y, 0.001))
                    for x, y in (
                        (lo[0] - pad, lo[1] - pad),
                        (hi[0] + pad, lo[1] - pad),
                        (hi[0] + pad, hi[1] + pad),
                        (lo[0] - pad, hi[1] + pad),
                    )
                ]
                if all(p[2] > 0 for p in foot):
                    shadow = img.copy()
                    pts = np.array([[int(p[0]), int(p[1])] for p in foot], dtype=np.int32)
                    cv2.fillConvexPoly(shadow, pts, (30, 26, 22), cv2.LINE_AA)
                    img = cv2.addWeighted(shadow, 0.45, img, 0.55, 0).astype(np.uint8)
            for plo, phi, pcol in _visual_parts(ob):
                _draw_box(img, plo, phi, pcol, project, eye, light, fog, min(0.75, dist / 16.0))
            corners8 = [
                (x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])
            ]
            cam = [self._to_camera(p, cam_pitch) for p in corners8]
            if any(c[2] < 0.25 for c in cam):
                continue  # behind or too close to project sensibly
            us = [intr.cx + intr.fx * c[0] / c[2] for c in cam]
            vs = [intr.cy - intr.fy * c[1] / c[2] for c in cam]
            x1, x2, y1, y2 = min(us), max(us), min(vs), max(vs)
            if x2 < 0 or x1 >= w or y2 < 0 or y1 >= h:
                continue
            cx1, cx2 = max(0.0, x1), min(w - 1.0, x2)
            cy1, cy2 = max(0.0, y1), min(h - 1.0, y2)
            if ob.cls is not None and (cx2 - cx1) > 4 and (cy2 - cy1) > 4:
                dets.append(RawDetection(cls=ob.cls, conf=0.9, bbox_xyxy=(cx1, cy1, cx2, cy2)))
        return img, dets


def _visual_parts(ob: SimObstacle) -> list[tuple[Vec3, Vec3, tuple[int, int, int]]]:
    """How an obstacle is drawn. Ray casting still uses its single bounding box."""
    lo, hi = ob.bounds()
    cx, cy, w, d = ob.x_m, ob.y_m, ob.width_m, ob.depth_m
    if ob.cls == "person":
        top = hi[2]
        return [
            (
                (cx - w * 0.3, cy - d * 0.3, 0.0),
                (cx + w * 0.3, cy + d * 0.3, top * 0.47),
                (70, 60, 55),
            ),
            ((cx - w / 2, cy - d / 2, top * 0.47), (cx + w / 2, cy + d / 2, top * 0.82), ob.colour),
            (
                (cx - w * 0.2, cy - d * 0.35, top * 0.84),
                (cx + w * 0.2, cy + d * 0.35, top),
                (120, 150, 200),
            ),
        ]
    if ob.cls == "chair":
        seat_h = (hi[2] - lo[2]) * 0.5
        parts: list[tuple[Vec3, Vec3, tuple[int, int, int]]] = []
        for lx in (lo[0] + 0.03, hi[0] - 0.07):
            for ly in (lo[1] + 0.03, hi[1] - 0.07):
                parts.append(((lx, ly, 0.0), (lx + 0.04, ly + 0.04, seat_h - 0.06), (40, 50, 45)))
        parts.append(((lo[0], lo[1], seat_h - 0.06), (hi[0], hi[1], seat_h), ob.colour))
        parts.append(((lo[0], hi[1] - 0.06, seat_h), (hi[0], hi[1], hi[2]), ob.colour))
        return parts
    return [(lo, hi, ob.colour)]


def _box_faces(lo: Vec3, hi: Vec3) -> list[tuple[tuple[int, int, int], list[Vec3]]]:
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    return [
        ((0, -1, 0), [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)]),
        ((0, 1, 0), [(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)]),
        ((-1, 0, 0), [(x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)]),
        ((1, 0, 0), [(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)]),
        ((0, 0, 1), [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]),
        ((0, 0, -1), [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)]),
    ]


def _draw_box(
    img: npt.NDArray[np.uint8],
    lo: Vec3,
    hi: Vec3,
    colour: tuple[int, int, int],
    project: Callable[[Vec3], tuple[float, float, float]],
    eye: npt.NDArray[np.float64],
    light: npt.NDArray[np.float64],
    fog: npt.NDArray[np.float64],
    fog_k: float,
) -> None:
    """Fill a box's front-facing faces with Lambert shading and depth fog."""
    import cv2

    base = np.array(colour, dtype=float)
    for normal, corners in _box_faces(lo, hi):
        n = np.array(normal, dtype=float)
        centre = np.mean(np.array(corners), axis=0)
        if float(np.dot(n, eye - centre)) <= 0:
            continue  # back face: a convex box never needs depth sorting otherwise
        pts = [project(c) for c in corners]
        if any(p[2] <= 0.1 for p in pts):
            continue
        lit = 0.38 + 0.62 * max(0.0, float(np.dot(n, -light)))
        col = (base * lit) * (1 - fog_k) + fog * fog_k
        poly = np.array([[int(p[0]), int(p[1])] for p in pts], dtype=np.int32)
        cv2.fillConvexPoly(img, poly, tuple(int(v) for v in col), cv2.LINE_AA)
        cv2.polylines(img, [poly], True, tuple(int(v * 0.6) for v in col), 1, cv2.LINE_AA)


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
