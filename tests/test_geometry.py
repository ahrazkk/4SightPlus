"""Worked numbers from design doc section 5. These are [computed] values."""

import pytest

from foursight.contracts import RawDetection
from foursight.perception.enrich import enrich
from foursight.perception.geometry import (
    CameraIntrinsics,
    bearing_deg,
    clock_hour,
    distance_band,
    elevation_deg,
    mono_range_m,
    project_u,
    rotate_pitch,
    tof_columns_for_bearings,
    tof_rows_for_elevations,
    tof_zone_centres_deg,
    width_range_m,
    zone_ray_sensor_frame,
)


def test_focal_length_from_hfov() -> None:
    assert CameraIntrinsics.from_hfov(640, 480, 70.0).fx == pytest.approx(457.0, abs=0.5)
    assert CameraIntrinsics.from_hfov(640, 480, 78.3).fx == pytest.approx(393.0, abs=0.5)


def test_bearing_worked_example() -> None:
    intr = CameraIntrinsics.from_hfov(640, 480, 70.0)
    b = bearing_deg(500, intr)
    assert b == pytest.approx(21.5, abs=0.1)
    assert clock_hour(b) == 1
    assert project_u(b, intr) == pytest.approx(500)


def test_elevation_sign() -> None:
    intr = CameraIntrinsics.from_hfov(640, 480, 70.0)
    assert elevation_deg(0, intr) > 0 > elevation_deg(479, intr)


@pytest.mark.parametrize(
    "bearing,hour",
    [(0, 12), (14, 12), (16, 1), (30, 1), (60, 2), (90, 3), (-30, 11), (-90, 9), (180, 6)],
)
def test_clock_face(bearing: float, hour: int) -> None:
    assert clock_hour(bearing) == hour


def test_mono_range_worked_example() -> None:
    intr = CameraIntrinsics(640, 480, 457.0, 457.0, 320, 240)
    assert mono_range_m("person", 300, intr) == pytest.approx(2.59, abs=0.01)
    assert mono_range_m("person", 330, intr) == pytest.approx(2.35, abs=0.01)  # +10% box
    assert mono_range_m("person", 270, intr) == pytest.approx(2.88, abs=0.01)  # -10% box
    assert mono_range_m("potted plant", 300, intr) is None  # no known height


def test_width_range_worked_example() -> None:
    # The webcam case: a 400 px wide box on a 640 px, 70 deg camera spans 47.3 deg.
    intr = CameraIntrinsics.from_hfov(640, 360, 70.0)
    left, right = bearing_deg(120, intr), bearing_deg(520, intr)
    assert right - left == pytest.approx(47.3, abs=0.1)
    assert width_range_m("person", left, right) == pytest.approx(0.514, abs=0.005)
    assert width_range_m("chair", left, right) is None  # no known width
    assert width_range_m("person", 0.0, 0.1) is None  # degenerate box


def test_enrich_uses_width_when_the_height_is_cut_off() -> None:
    intr = CameraIntrinsics.from_hfov(640, 360, 70.0)
    whole = RawDetection("person", 0.9, (300.0, 40.0, 340.0, 320.0))
    head_and_shoulders = RawDetection("person", 0.9, (120.0, 60.0, 520.0, 359.0))
    filling = RawDetection("person", 0.9, (0.0, 0.0, 639.0, 359.0))
    d = enrich([(1, whole), (2, head_and_shoulders), (3, filling)], 0.0, intr)
    assert d[0].mono_range_m == pytest.approx(mono_range_m("person", 280, intr), rel=1e-6)
    assert d[1].mono_range_m == pytest.approx(0.514, abs=0.005)
    assert d[2].mono_range_m is None  # cut off on every side: no size to go on
    assert d[1].size_height_m is not None and d[1].size_width_m is not None  # both kept


def test_the_size_guess_does_not_flip_on_a_box_ending_a_few_pixels_short() -> None:
    # Measured on the webcam: the same squat box ended at 356 or 358 of 360 px from frame
    # to frame, and the guess flipped between 3.5 m (height) and 0.8 m (width).
    intr = CameraIntrinsics.from_hfov(640, 360, 70.0)
    a = enrich([(1, RawDetection("person", 0.9, (198.0, 135.0, 453.0, 356.0)))], 0.0, intr)
    b = enrich([(1, RawDetection("person", 0.9, (198.0, 135.0, 453.0, 358.0)))], 0.0, intr)
    assert a[0].mono_range_m == pytest.approx(b[0].mono_range_m, rel=0.02)
    assert a[0].mono_range_m == a[0].size_width_m


def test_a_squat_whole_box_is_not_a_whole_standing_person() -> None:
    intr = CameraIntrinsics.from_hfov(640, 360, 70.0)
    seated = RawDetection("person", 0.9, (200.0, 100.0, 440.0, 300.0))  # 240 wide, 200 tall
    standing = RawDetection("person", 0.9, (300.0, 60.0, 360.0, 300.0))  # 60 wide, 240 tall
    s, t = enrich([(1, seated), (2, standing)], 0.0, intr)
    assert s.mono_range_m == s.size_width_m
    assert t.mono_range_m == t.size_height_m
    chair = enrich([(3, RawDetection("chair", 0.9, (200.0, 100.0, 440.0, 300.0)))], 0.0, intr)
    assert chair[0].mono_range_m == chair[0].size_height_m  # no width guess for chairs


def test_tof_zone_centres() -> None:
    c = tof_zone_centres_deg(8)
    assert [round(abs(x), 1) for x in c[4:]] == [2.8, 8.4, 14.1, 19.7]
    assert c[0] == pytest.approx(-c[7])


def test_tof_column_and_row_mapping() -> None:
    assert tof_columns_for_bearings(-1.0, 1.0) == [3, 4]
    assert tof_columns_for_bearings(-30, 30) == list(range(8))
    assert tof_columns_for_bearings(25, 40) == []  # outside the 45 deg cone
    assert tof_rows_for_elevations(22.0, 17.0) == [0]  # top row looks up


def test_zone_rays_and_pitch() -> None:
    top = zone_ray_sensor_frame(0, 4)
    bottom = zone_ray_sensor_frame(7, 4)
    assert top[1] > 0 > bottom[1]
    level = rotate_pitch((0.0, 0.0, 1.0), -10.0)
    assert level[1] == pytest.approx(-0.1736, abs=1e-3)  # tilting down looks down


def test_distance_bands() -> None:
    assert distance_band(0.5) == "very close"
    assert distance_band(1.2) == "1 metre"
    assert distance_band(2.0) == "2 metres"
    assert distance_band(4.0) == "3 or more metres"
