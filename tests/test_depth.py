"""Camera depth: geometry helpers, fusion rules, and the sim path end to end.

None of these need the ONNX model: the maths around it is tested with synthetic maps,
and the sim uses a perfect "oracle" depth grid, like the oracle detector."""

from __future__ import annotations

import math
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from foursight.app.recorder import Recorder, _depth, _upgrade, replay
from foursight.app.simrun import run_sim
from foursight.config import AppConfig, load_config
from foursight.contracts import DepthGrid, Detection, DetectionBatch, RangeGrid
from foursight.fusion.fuse import FusionConfig, depth_classes, fuse
from foursight.perception.depth import (
    DepthMap,
    attach_depth,
    focal_correction,
    letterbox,
    ray_length_factor,
    size_check,
    texture_mask,
    to_grid,
    track_depths,
    without_depth,
)
from foursight.perception.geometry import CameraIntrinsics, bearing_deg, elevation_deg
from foursight.safety import SafetyConfig, ZoneClass
from foursight.sim.scenarios import SCENARIOS
from foursight.sim.world import SimObstacle, SimWorld

INTR = CameraIntrinsics.from_hfov(640, 480, 70.0)


def det(
    track: int | None,
    bearing: float = 0.0,
    box: tuple[float, float, float, float] = (280, 140, 360, 400),
    t: float = 10.0,
    **kw: object,
) -> Detection:
    base = Detection(
        t_capture=t,
        track_id=track,
        cls="person",
        conf=0.9,
        bbox_xyxy=box,
        bearing_deg=bearing,
        bearing_left_deg=bearing - 3,
        bearing_right_deg=bearing + 3,
        elev_top_deg=10.0,
        elev_bottom_deg=-20.0,
        mono_range_m=None,
    )
    return replace(base, **kw)  # type: ignore[arg-type]


def dmap(rng: np.ndarray, frame: int = 1, reliable: np.ndarray | None = None) -> DepthMap:
    ok = np.ones(rng.shape, dtype=bool) if reliable is None else reliable
    return DepthMap(frame, 10.0, 10.0, 10.2, rng.astype(np.float32), (640, 480), ok)


# ----------------------------------------------------------------------------- geometry


def test_letterbox_keeps_aspect_and_reports_the_picture_area() -> None:
    img = np.zeros((360, 640, 3), dtype=np.uint8)  # 16:9 webcam frame
    out, (ox, oy, nw, nh) = letterbox(img, 336, 252)
    assert out.shape == (252, 336, 3)
    assert (nw, nh) == (336, 189) and ox == 0 and oy == 31
    assert tuple(out[0, 0]) == tuple(out[-1, -1]) != (0, 0, 0)  # padded, not black


def test_ray_length_factor_is_one_on_axis_and_grows_off_axis() -> None:
    f = ray_length_factor(64, 48, INTR)
    assert f.min() == pytest.approx(1.0, abs=2e-3)
    x = (640 - 5 - INTR.cx) / INTR.fx  # centre of the last column, in image pixels
    y = (480 - 5 - INTR.cy) / INTR.fy
    assert f[-1, -1] == pytest.approx(math.sqrt(1 + x * x + y * y), rel=1e-4)


def test_a_picture_of_the_input_shape_is_not_padded() -> None:
    img = np.zeros((360, 640, 3), dtype=np.uint8)  # 16:9 into the 16:9 model input
    out, box = letterbox(img, 448, 252)
    assert out.shape == (252, 448, 3) and box == (0, 0, 448, 252)


def test_focal_correction_compares_focal_lengths_over_the_short_side() -> None:
    hypersim = CameraIntrinsics(width=1024, height=768, fx=886.81, fy=886.81, cx=512, cy=384)
    assert focal_correction(hypersim, 336, 336, 252) == pytest.approx(1.0)
    # 4:3 in a 4:3 input: the same as comparing horizontal views, 70 deg vs 60 deg.
    k = focal_correction(INTR, 336, 336, 252)
    assert k == pytest.approx(math.tan(math.radians(30)) / math.tan(math.radians(35)), rel=1e-4)
    # 16:9 in a 16:9 input: by the short side. The 70 deg webcam is NARROWER than the
    # training camera vertically (43 vs 47 deg), so its output is scaled up, not down.
    wide = CameraIntrinsics.from_hfov(640, 360, 70.0)
    assert focal_correction(wide, 448, 448, 252) == pytest.approx((wide.fy / 360) / (886.81 / 768))
    assert focal_correction(wide, 448, 448, 252) > 1.0
    # Letterboxed into a 4:3 input, the picture is smaller than the input: scaled down.
    assert focal_correction(wide, 336, 336, 252) == pytest.approx(k)


def test_box_range_takes_the_near_part_of_the_box() -> None:
    rng = np.full((48, 64), 5.0, dtype=np.float32)
    rng[10:40, 30:40] = 1.2  # an object in front of a far background
    dm = dmap(rng)
    got = dm.box_range((280, 90, 420, 410), 30.0)  # box wider than the object
    assert got == pytest.approx(1.2)


def test_grid_cells_have_symmetric_angles_and_low_percentiles() -> None:
    rng = np.full((48, 64), 4.0, dtype=np.float32)
    rng[:, :8] = 1.0  # something near on the far left
    dm = dmap(rng, frame=7)
    g = to_grid(dm, INTR, 8, 6, 30.0)
    assert (g.cols, g.rows, g.seq, g.t) == (8, 6, 7, 10.0)
    assert g.bearing_deg[0] == pytest.approx(-g.bearing_deg[-1])
    assert g.elev_deg[0] > 0 > g.elev_deg[-1]
    assert g.dist_m[0] == 1.0 and g.dist_m[1] == 4.0


def test_blank_pictures_are_unknown_not_a_wall() -> None:
    """The model answers a black frame with a 'wall' ~1.2 m away. The mask refuses it."""
    blank = np.full((360, 640, 3), 17, dtype=np.uint8)  # a dark 16:9 webcam frame
    assert not texture_mask(blank, 336, 189, 10.0).any()
    noisy = np.clip(17 + np.random.default_rng(0).normal(0, 9, blank.shape), 0, 255)
    assert texture_mask(noisy.astype(np.uint8), 336, 189, 10.0).mean() < 0.01  # noise only
    checks = (np.indices((360, 640)).sum(axis=0) // 16 % 2 * 200).astype(np.uint8)
    assert texture_mask(np.dstack([checks] * 3), 336, 189, 10.0).all()


def test_unreliable_regions_give_no_range() -> None:
    rng = np.full((48, 64), 1.2, dtype=np.float32)
    ok = np.zeros((48, 64), dtype=bool)
    ok[:, 32:] = True  # only the right half has texture
    dm = dmap(rng, reliable=ok)
    assert dm.box_range((0, 0, 300, 480), 30.0) is None  # left: blank
    assert dm.box_range((340, 0, 640, 480), 30.0) == pytest.approx(1.2)
    g = to_grid(dm, INTR, 4, 2, 30.0)
    assert g.dist_m[:2] == (0.0, 0.0) and g.dist_m[2:4] == (1.2, 1.2)
    assert depth_classes(g, 0.0, SafetyConfig(), 0.3)[0] == ZoneClass.INVALID


# ----------------------------------------------------------------------------- pairing


def test_track_depth_uses_its_own_frame_and_follows_the_box_size() -> None:
    rng = np.full((48, 64), 3.0, dtype=np.float32)
    dm = dmap(rng, frame=5)
    batch = DetectionBatch(5, 10.0, 10.0, 10.05, 10.05, (det(4), det(None)), (640, 480))
    td = track_depths(dm, batch, 30.0)
    assert td.by_track == {4: (3.0, 260.0, False)}
    # Later, the same person's box is 1.25x taller: they are 1.25x nearer.
    taller = det(4, t=10.3, box=(270, 108, 370, 433))
    got = attach_depth((taller, det(9, t=10.3)), td, max_age_s=1.0)
    assert got[0].depth_range_m == pytest.approx(3.0 / 1.25) and got[0].depth_t == 10.3
    assert got[1].depth_range_m is None  # a track the depth frame did not see
    # Cut off by the bottom edge: size says nothing, keep the measured range and its time.
    cut = attach_depth((det(4, t=10.3, box=(270, 200, 370, 479)),), td, max_age_s=1.0)
    assert (cut[0].depth_range_m, cut[0].depth_t) == (3.0, 10.0)
    stale = attach_depth((det(4, t=11.1),), td, max_age_s=1.0)
    assert stale[0].depth_range_m is None


# ----------------------------------------------------------------------------- size check

WEBCAM = CameraIntrinsics.from_hfov(640, 360, 70.0)


def seen(cls: str, box: tuple[float, float, float, float], track: int | None = 1) -> Detection:
    """A detection whose angles match its box on the 16:9 webcam."""
    x1, y1, x2, y2 = box
    return det(
        track,
        box=box,
        cls=cls,
        bearing_left_deg=bearing_deg(x1, WEBCAM),
        bearing_right_deg=bearing_deg(x2, WEBCAM),
        elev_top_deg=elevation_deg(y1, WEBCAM),
        elev_bottom_deg=elevation_deg(y2, WEBCAM),
    )


def webcam_map(r: float) -> DepthMap:
    rng = np.full((36, 64), r, dtype=np.float32)
    return DepthMap(1, 10.0, 10.0, 10.2, rng, (640, 360), np.ones(rng.shape, dtype=bool))


def test_size_check_drops_a_frame_that_makes_a_person_impossibly_big() -> None:
    # Measured on the webcam: a person ~0.5 m away, box 400 of 640 px wide (47 deg) and
    # cut off at the bottom, read 2.3 m. At 2.3 m that box would be 1.8 m wide.
    batch = DetectionBatch(
        1, 10.0, 10.0, 10.05, 10.05, (seen("person", (120, 60, 520, 359)),), (640, 360)
    )
    why = size_check(webcam_map(2.3), batch, 30.0)
    assert why is not None and why.startswith("person 1.8 m wide")
    assert size_check(webcam_map(0.5), batch, 30.0) is None  # 0.4 m wide: possible


def test_size_check_ignores_classes_without_a_reliable_size_and_unknown_depth() -> None:
    chair = seen("chair", (120, 60, 520, 359))  # chair boxes are mostly background
    batch = DetectionBatch(1, 10.0, 10.0, 10.05, 10.05, (chair,), (640, 360))
    assert size_check(webcam_map(2.3), batch, 30.0) is None
    person = DetectionBatch(
        1, 10.0, 10.0, 10.05, 10.05, (seen("person", (120, 60, 520, 359)),), (640, 360)
    )
    blank = replace(webcam_map(2.3), reliable=np.zeros((36, 64), dtype=bool))
    assert size_check(blank, person, 30.0) is None


def test_a_dropped_frame_gives_no_ranges_and_an_empty_grid_with_the_reason() -> None:
    batch = DetectionBatch(
        1, 10.0, 10.0, 10.05, 10.05, (seen("person", (120, 60, 520, 359)),), (640, 360)
    )
    dm = without_depth(webcam_map(2.3))
    assert track_depths(dm, batch, 30.0).by_track == {}
    g = to_grid(dm, WEBCAM, 16, 12, 30.0, note="size check: person 1.8 m wide at 2.3 m")
    assert set(g.dist_m) == {0.0} and g.note.startswith("size check")
    assert all(c == ZoneClass.INVALID for c in depth_classes(g, 0.0, SafetyConfig(), 0.3))


def test_depth_grid_note_is_logged_and_old_logs_without_it_still_load() -> None:
    g = to_grid(webcam_map(2.0), WEBCAM, 4, 3, 30.0, note="size check: x")
    assert _depth(asdict(g)) == g
    old = {k: v for k, v in asdict(g).items() if k != "note"}
    assert _depth(old).note == ""


def test_logs_from_before_the_focal_change_still_replay() -> None:
    old = AppConfig().model_dump(mode="json")
    old["depth"]["train_hfov_deg"] = 60.0  # the key older session logs carry
    with pytest.raises(ValidationError):  # still an error in a user's config file
        AppConfig.model_validate(old)
    assert AppConfig.model_validate(_upgrade(old)).depth.focal_correction


# ----------------------------------------------------------------------------- fusion


def grid_with(dist: dict[tuple[int, int], float], far: float = 20.0) -> DepthGrid:
    """8 x 3 grid at bearings -35..35 deg, elevations +10/0/-25 deg."""
    cols, rows = 8, 3
    bearings = tuple(-35.0 + 10.0 * c for c in range(cols))
    d = [far] * (cols * rows)
    for (r, c), v in dist.items():
        d[r * cols + c] = v
    return DepthGrid(10.0, 3, cols, rows, bearings, (10.0, 0.0, -25.0), tuple(d))


def tof_grid(t: float = 10.0) -> RangeGrid:
    return RangeGrid(t, 1, 0, 64, tuple([0.0] * 64), tuple([False] * 64))


def classes(g: DepthGrid) -> tuple[ZoneClass, ...]:
    return depth_classes(g, 0.0, SafetyConfig(mount_tilt_deg=0.0), 0.3)


def test_floor_cells_are_ground_and_a_wall_is_an_obstacle() -> None:
    floor = 1.6 / math.sin(math.radians(25))  # the floor seen 25 deg down from 1.6 m
    g = grid_with({(2, 3): floor * 1.1, (1, 4): 1.5, (0, 5): 6.0})
    cl = classes(g)
    assert cl[2 * 8 + 3] == ZoneClass.GROUND
    assert cl[1 * 8 + 4] == ZoneClass.OBSTACLE
    assert cl[0 * 8 + 5] == ZoneClass.OVERHEAD  # 6 m out, 10 deg up: 1 m above the eyes


def test_detection_prefers_tof_then_depth_then_size_guess() -> None:
    cfg = FusionConfig()
    d = det(1, depth_range_m=2.0, depth_t=9.8, mono_range_m=2.6)
    obs = fuse((d,), None, None, 10.0, cfg)
    assert (obs[0].range_m, obs[0].source, obs[0].t) == (2.0, "depth", 9.8)
    obs = fuse((replace(d, depth_range_m=None, depth_t=None),), None, None, 10.0, cfg)
    assert (obs[0].range_m, obs[0].source) == (2.6, "mono")


def test_depth_obstacles_only_outside_the_tof_cone_when_the_tof_works() -> None:
    cfg = FusionConfig()
    g = grid_with({(1, 3): 1.4, (1, 7): 1.8})  # -5 deg (inside the cone), +35 deg (outside)
    cl = classes(g)
    obs = fuse((), tof_grid(), (ZoneClass.INVALID,) * 64, 10.0, cfg, g, cl, "outside_tof")
    assert [(o.key, o.range_m, o.source) for o in obs] == [("depth:RIGHT", 1.8, "depth")]
    every = fuse((), tof_grid(), (ZoneClass.INVALID,) * 64, 10.0, cfg, g, cl, "everywhere")
    assert {o.key for o in every} == {"depth:CENTRE", "depth:RIGHT"}
    no_tof = fuse((), None, None, 10.0, cfg, g, cl, "outside_tof")  # ToF down: depth covers
    assert {o.key for o in no_tof} == {"depth:CENTRE", "depth:RIGHT"}
    assert fuse((), None, None, 10.0, cfg, g, cl, "off") == []


def test_a_detected_object_explains_its_own_depth_cells() -> None:
    g = grid_with({(1, 3): 1.4})
    person = det(2, bearing=-4.0, depth_range_m=1.5, depth_t=10.0)
    obs = fuse((person,), None, None, 10.0, FusionConfig(), g, classes(g), "everywhere")
    assert [o.key for o in obs] == ["track:2"]


def test_the_size_guess_wins_when_depth_says_much_farther() -> None:
    cfg = FusionConfig()
    # Measured: a person ~0.5 m from the webcam; depth said 2.3 m, box width ~0.5 m.
    near = det(1, depth_range_m=2.3, depth_t=9.8, mono_range_m=0.5)
    o = fuse((near,), None, None, 10.0, cfg)[0]
    assert (o.range_m, o.source) == (0.5, "mono")
    # Within the spread of real sizes: depth is the better number.
    close_enough = replace(near, depth_range_m=2.6, mono_range_m=2.0)
    assert fuse((close_enough,), None, None, 10.0, cfg)[0].source == "depth"
    # Depth nearer than the size guess (a child, someone sitting): keep the nearer depth.
    nearer = replace(near, depth_range_m=1.2, mono_range_m=2.5)
    assert fuse((nearer,), None, None, 10.0, cfg)[0].range_m == 1.2


def test_a_nearer_object_explains_depth_cells_at_its_bearing_but_a_farther_one_does_not() -> None:
    g = grid_with({(1, 3): 1.9})  # depth reads the person, too far, at -5 deg
    person = det(2, bearing=-4.0, depth_range_m=1.9, depth_t=10.0, mono_range_m=1.0)
    obs = fuse((person,), None, None, 10.0, FusionConfig(), g, classes(g), "everywhere")
    assert [(o.key, o.range_m) for o in obs] == [("track:2", 1.0)]  # no extra obstacle
    behind = det(3, bearing=-4.0, mono_range_m=3.0)  # something in FRONT of a far person
    obs = fuse((behind,), None, None, 10.0, FusionConfig(), g, classes(g), "everywhere")
    assert {o.key for o in obs} == {"track:3", "depth:CENTRE"}


def test_auto_mode_follows_the_camera_and_mcu_sources() -> None:
    assert AppConfig().depth_mode() == "everywhere"  # webcam + simulated MCU
    sim = load_config(None, {"camera.source": "sim"})
    assert sim.depth_mode() == "outside_tof"
    real = load_config(None, {"mcu.kind": "serial"})
    assert real.depth_mode() == "outside_tof"
    off = load_config(None, {"depth.obstacles": "off"})
    assert off.depth_mode() == "off"


# ----------------------------------------------------------------------------- sim path


def sim_cfg(**overrides: object) -> AppConfig:
    return load_config(None, {"camera.source": "sim", "detector.kind": "oracle", **overrides})


def test_oracle_depth_grid_of_an_empty_floor_has_no_obstacles() -> None:
    g = SimWorld().depth_grid(INTR, 7.0, 16, 12, 0.0, 0)
    assert len(g.dist_m) == 16 * 12
    cl = depth_classes(g, 0.0, SafetyConfig(), 0.3)
    assert ZoneClass.OBSTACLE not in cl  # floor, or too far to be a target
    assert ZoneClass.GROUND in cl


def test_empty_floor_with_depth_raises_no_alarm() -> None:
    cfg = sim_cfg(**{"depth.obstacles": "everywhere"})
    res = run_sim(cfg, "empty_walk", 6.0, depth_oracle=True, keep_ticks=True)
    assert not [c for _, c in res.cues if c.kind in ("speech", "earcon", "haptic")]
    assert all(t.depth_classes is not None for t in res.ticks[10:])


def test_depth_sees_what_the_tof_cone_misses(monkeypatch: pytest.MonkeyPatch) -> None:
    """A shelf ~30 deg to the right at ~1.5 m: outside the 45 deg ToF cone."""
    shelf = SimObstacle("shelf", None, 1.0, 1.4, 0.0, 1.9, 0.6, 0.3)
    monkeypatch.setitem(SCENARIOS, "_side_shelf", lambda seed: SimWorld([shelf], seed=seed))
    cfg = sim_cfg()
    with_depth = run_sim(cfg, "_side_shelf", 2.0, depth_oracle=True, keep_ticks=True)
    without = run_sim(cfg, "_side_shelf", 2.0, keep_ticks=True)
    seen = [h for t in with_depth.ticks for h in t.hazards if h.key == "depth:RIGHT"]
    assert seen and all(h.range_source == "depth" and 1.3 < (h.range_m or 0) < 1.7 for h in seen)
    assert not [h for t in without.ticks for h in t.hazards if h.cls is None]


def test_sessions_with_depth_replay_exactly(tmp_path: Path) -> None:
    rec = Recorder(tmp_path / "d.jsonl")
    run_sim(sim_cfg(), "hallway", 4.0, recorder=rec, depth_oracle=True)
    rec.close()
    text = (tmp_path / "d.jsonl").read_text(encoding="utf-8")
    assert '"kind":"depth"' in text
    result = replay(tmp_path / "d.jsonl")
    assert result.ticks > 0 and result.deterministic
