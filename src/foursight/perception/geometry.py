"""Camera and ToF geometry: pinhole bearing, clock face, monocular range, zone angles.

Conventions used everywhere in this project:
- bearing: degrees, 0 = straight ahead, + = right, - = left.
- elevation: degrees, 0 = level with the sensor boresight, + = up.
- image coordinates: u to the right, v down, origin top-left.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import yaml

# Typical heights used for the monocular range fallback. Rough on purpose:
# the result is flagged "mono" and treated as lower confidence.
KNOWN_HEIGHTS_M: dict[str, float] = {
    "person": 1.7,
    "car": 1.5,
    "bus": 3.0,
    "truck": 2.5,
    "bicycle": 1.0,
    "motorcycle": 1.1,
    "dog": 0.55,
    "chair": 0.9,
    "bench": 0.8,
    "fire hydrant": 0.75,
    "stop sign": 0.75,  # the sign face, not the pole
}

# Typical width (seen from the front or back) for the width fallback, used when the
# box's top or bottom is cut off by the frame, e.g. someone close to the camera. Rougher
# than height: side-on people (~0.3 m) read nearer, arms held out read farther.
KNOWN_WIDTHS_M: dict[str, float] = {"person": 0.45}

TOF_FOV_DEG = 45.0


@dataclass(frozen=True)
class CameraIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    dist: tuple[float, ...] = ()  # OpenCV distortion coefficients, if calibrated

    @classmethod
    def from_hfov(cls, width: int, height: int, hfov_deg: float) -> CameraIntrinsics:
        """Ideal pinhole from a horizontal field of view: fx = (W/2) / tan(HFOV/2)."""
        fx = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
        return cls(width=width, height=height, fx=fx, fy=fx, cx=width / 2.0, cy=height / 2.0)

    @classmethod
    def load(cls, path: Path) -> CameraIntrinsics:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return cls(
            width=int(data["width"]),
            height=int(data["height"]),
            fx=float(data["fx"]),
            fy=float(data["fy"]),
            cx=float(data["cx"]),
            cy=float(data["cy"]),
            dist=tuple(float(d) for d in data.get("dist", [])),
        )

    def save(self, path: Path) -> None:
        data = {
            "width": self.width,
            "height": self.height,
            "fx": self.fx,
            "fy": self.fy,
            "cx": self.cx,
            "cy": self.cy,
            "dist": list(self.dist),
        }
        path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    def scaled_to(self, width: int, height: int) -> CameraIntrinsics:
        """Rescale for a different capture resolution with the same lens."""
        if (width, height) == (self.width, self.height):
            return self
        sx, sy = width / self.width, height / self.height
        return CameraIntrinsics(
            width=width,
            height=height,
            fx=self.fx * sx,
            fy=self.fy * sy,
            cx=self.cx * sx,
            cy=self.cy * sy,
            dist=self.dist,
        )

    @property
    def hfov_deg(self) -> float:
        return math.degrees(2.0 * math.atan((self.width / 2.0) / self.fx))

    @property
    def vfov_deg(self) -> float:
        return math.degrees(2.0 * math.atan((self.height / 2.0) / self.fy))


def bearing_deg(u: float, intr: CameraIntrinsics) -> float:
    """Horizontal angle of image column u: atan((u - cx) / fx). + = right."""
    return math.degrees(math.atan((u - intr.cx) / intr.fx))


def elevation_deg(v: float, intr: CameraIntrinsics) -> float:
    """Vertical angle of image row v. + = up (v grows downward, hence the sign flip)."""
    return math.degrees(math.atan((intr.cy - v) / intr.fy))


def project_u(bearing: float, intr: CameraIntrinsics) -> float:
    """Inverse of bearing_deg."""
    return intr.cx + intr.fx * math.tan(math.radians(bearing))


def project_v(elevation: float, intr: CameraIntrinsics) -> float:
    """Inverse of elevation_deg."""
    return intr.cy - intr.fy * math.tan(math.radians(elevation))


def clock_hour(bearing: float) -> int:
    """Orientation-and-mobility clock face: 0 deg = 12 o'clock, 30 deg per hour."""
    hour = round(bearing / 30.0) % 12
    return 12 if hour == 0 else hour


def mono_range_m(cls_name: str, box_height_px: float, intr: CameraIntrinsics) -> float | None:
    """Z = f * H / h for classes with a known typical height. None when unknown or degenerate.

    Boxes touching the image top or bottom edge are cut off, which makes h too small
    and Z too large. The caller should pass only boxes that are not clipped.
    """
    height_m = KNOWN_HEIGHTS_M.get(cls_name)
    if height_m is None or box_height_px < 4.0:
        return None
    return intr.fy * height_m / box_height_px


def width_range_m(cls_name: str, left_deg: float, right_deg: float) -> float | None:
    """Z = W / (2 tan(a/2)) for classes with a known typical width; a = the box's angle.

    Measured on the webcam: a person ~0.5 m away (their estimate), box 47 deg wide and cut
    off at the bottom, gave ~0.5 m, where camera depth said 2.3 m. The caller should pass
    only boxes not cut off at the sides."""
    width_m = KNOWN_WIDTHS_M.get(cls_name)
    a = math.radians(right_deg - left_deg)
    if width_m is None or a < math.radians(0.5):
        return None
    return width_m / (2.0 * math.tan(a / 2.0))


def distance_band(range_m: float) -> str:
    """The four spoken distance bands from the design (section 9.7)."""
    if range_m < 0.75:
        return "very close"
    if range_m < 1.5:
        return "1 metre"
    if range_m < 2.5:
        return "2 metres"
    return "3 or more metres"


def tof_zone_centres_deg(side: int = 8, fov_deg: float = TOF_FOV_DEG) -> tuple[float, ...]:
    """Angles of zone centres across one axis, left/top to right/bottom.

    8x8 over 45 deg: 5.625 deg per zone, centres at +-2.8, +-8.4, +-14.1, +-19.7.
    """
    step = fov_deg / side
    return tuple(-fov_deg / 2.0 + step * (i + 0.5) for i in range(side))


def tof_columns_for_bearings(
    left_deg: float, right_deg: float, side: int = 8, fov_deg: float = TOF_FOV_DEG
) -> list[int]:
    """ToF columns (0 = left) whose angular span overlaps [left_deg, right_deg]."""
    step = fov_deg / side
    cols = []
    for c in range(side):
        lo = -fov_deg / 2.0 + step * c
        hi = lo + step
        if hi > left_deg and lo < right_deg:
            cols.append(c)
    return cols


def tof_rows_for_elevations(
    top_deg: float, bottom_deg: float, side: int = 8, fov_deg: float = TOF_FOV_DEG
) -> list[int]:
    """ToF rows (0 = top) whose angular span overlaps [bottom_deg, top_deg] (+ = up)."""
    step = fov_deg / side
    rows = []
    for r in range(side):
        hi = fov_deg / 2.0 - step * r
        lo = hi - step
        if hi > bottom_deg and lo < top_deg:
            rows.append(r)
    return rows


def zone_ray_sensor_frame(row: int, col: int, side: int = 8) -> tuple[float, float, float]:
    """Unit vector of a zone's centre ray in the sensor frame (x right, y up, z forward).

    The zone grid is treated as equal-angle steps projected on a plane:
    direction proportional to (tan(az), tan(el), 1). Mirrors firmware safety.c.
    """
    centres = tof_zone_centres_deg(side)
    az = math.radians(centres[col])
    el = math.radians(-centres[row])  # row 0 is the top, so it looks up
    x, y, z = math.tan(az), math.tan(el), 1.0
    n = math.sqrt(x * x + y * y + z * z)
    return (x / n, y / n, z / n)


def rotate_pitch(v: tuple[float, float, float], pitch_deg: float) -> tuple[float, float, float]:
    """Rotate a sensor-frame vector about the x axis. + pitch tilts the boresight up."""
    p = math.radians(pitch_deg)
    x, y, z = v
    return (x, y * math.cos(p) + z * math.sin(p), -y * math.sin(p) + z * math.cos(p))
