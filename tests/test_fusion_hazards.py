import pytest

from foursight.contracts import Detection, RangeGrid
from foursight.fusion.fuse import FusionConfig, fuse, grid_classes, percentile
from foursight.fusion.hazards import HazardConfig, HazardTracker, closing_speed
from foursight.safety import SafetyConfig


def make_grid(zones: dict[int, float], t: float = 10.0) -> RangeGrid:
    dist = [0.0] * 64
    valid = [False] * 64
    for i, d in zones.items():
        dist[i], valid[i] = d, True
    return RangeGrid(t, 1, 0, 64, tuple(dist), tuple(valid))


def det(
    bearing: float,
    left: float,
    right: float,
    top: float,
    bottom: float,
    cls: str = "person",
    track: int | None = 1,
    mono: float | None = None,
) -> Detection:
    return Detection(10.0, track, cls, 0.9, (0, 0, 10, 10), bearing, left, right, top, bottom, mono)


def test_percentile() -> None:
    assert percentile([1.0, 2.0, 3.0, 4.0, 5.0], 50) == 3.0
    assert percentile([2.0], 30) == 2.0


def test_detection_gets_fused_range_from_its_zones() -> None:
    # A person straight ahead: columns 3-4, rows 2-5 at ~2.0 m; background at 3.5 m.
    zones = {r * 8 + c: 2.0 for r in range(2, 6) for c in (3, 4)}
    zones |= {r * 8 + c: 3.5 for r in range(2, 6) for c in (2, 5)}
    grid = make_grid(zones)
    cls = grid_classes(grid, 0.0, SafetyConfig(mount_tilt_deg=0.0))
    obs = fuse((det(0.0, -9.0, 9.0, 10.0, -10.0),), grid, cls, 10.0, FusionConfig())
    person = next(o for o in obs if o.cls == "person")
    assert person.source == "fused"
    assert person.range_m == pytest.approx(2.0)  # foreground percentile ignores background
    assert not any(o.cls is None for o in obs)  # the sector minimum is explained


def test_outside_tof_cone_falls_back_to_mono() -> None:
    grid = make_grid({})
    cls = grid_classes(grid, 0.0, SafetyConfig())
    obs = fuse((det(30.0, 26.0, 34.0, 5.0, -15.0, mono=3.1),), grid, cls, 10.0, FusionConfig())
    assert obs[0].source == "mono" and obs[0].range_m == 3.1


def test_unknown_obstacle_is_still_a_hazard() -> None:
    grid = make_grid({2 * 8 + 6: 1.2})  # something on the right, no detection
    cls = grid_classes(grid, 0.0, SafetyConfig(mount_tilt_deg=0.0))
    obs = fuse((), grid, cls, 10.0, FusionConfig())
    assert len(obs) == 1
    assert obs[0].cls is None and obs[0].key == "sector:RIGHT"
    assert obs[0].bearing_deg > 0 and obs[0].range_m == pytest.approx(1.2)


def test_hazard_hysteresis_enter_1_5_leave_1_8() -> None:
    from foursight.fusion.fuse import Observation

    tr = HazardTracker(HazardConfig())
    sev = []
    for i, r in enumerate([2.0, 1.45, 1.7, 1.75, 1.85]):
        h = tr.update([Observation("k", float(i), 0.0, r, "tof", None)], float(i))[0]
        sev.append(h.severity)
    assert sev == [1, 2, 2, 2, 1]


def test_closing_speed_and_ttc() -> None:
    from collections import deque

    hist = deque((t * 0.1, 3.0 - 0.14 * t) for t in range(6))
    v = closing_speed(hist, 0.5, 0.8)
    assert v == pytest.approx(1.4)


def test_corridor_rule_lowers_side_hazards() -> None:
    from foursight.fusion.fuse import Observation

    tr = HazardTracker()
    ahead = tr.update([Observation("a", 0.0, 0.0, 1.2, "tof", None)], 0.0)[0]
    side = tr.update([Observation("b", 0.0, 40.0, 1.2, "tof", None)], 0.0)[0]
    assert side.severity == ahead.severity - 1


def test_a_change_of_range_source_is_not_read_as_motion() -> None:
    """A still person: first a size guess (3.0 m), then camera depth (2.5 m). No TTC."""
    from foursight.fusion.fuse import Observation
    from foursight.fusion.hazards import HazardTracker

    tracker = HazardTracker()
    hz = []
    for i in range(12):
        t = 10.0 + i * 0.1
        src, rng = ("mono", 3.0) if i < 4 else ("depth", 2.5)
        ob = Observation("track:1", t, 0.0, rng, src, "person", 1)  # type: ignore[arg-type]
        hz = tracker.update([ob], t)
    assert hz[0].range_source == "depth" and hz[0].ttc_s is None
