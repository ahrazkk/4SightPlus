"""Safety logic (Python mirror of firmware/src/safety.c)."""

import json
from pathlib import Path

from foursight.safety import (
    LEVEL_HIGH,
    LEVEL_LOW,
    LEVEL_MID,
    LEVEL_NONE,
    NO_OBSTACLE_MM,
    STATUS_NO_TARGET,
    SafetyConfig,
    SafetyState,
    ZoneClass,
    classify_zones,
    closing_speed_mm_s,
    level_of,
    level_with_hysteresis,
    safety_update,
    sector_of_col,
)
from foursight.sim.world import SimWorld

CFG = SafetyConfig()
VECTORS = Path(__file__).parent / "vectors" / "safety_vectors.json"


def grid_with(zone_mm: dict[int, int]) -> tuple[list[int], list[int]]:
    dist = [0] * 64
    status = [STATUS_NO_TARGET] * 64
    for i, d in zone_mm.items():
        dist[i], status[i] = d, 5
    return dist, status


def test_levels_table() -> None:
    assert level_of(3000, CFG) == LEVEL_NONE
    assert level_of(2200, CFG) == LEVEL_LOW
    assert level_of(1500, CFG) == LEVEL_MID
    assert level_of(900, CFG) == LEVEL_HIGH


def test_hysteresis_escalates_fast_and_drops_late() -> None:
    assert level_with_hysteresis(1590, LEVEL_LOW, CFG) == LEVEL_MID
    assert level_with_hysteresis(1700, LEVEL_MID, CFG) == LEVEL_MID  # inside 150 mm band
    assert level_with_hysteresis(1760, LEVEL_MID, CFG) == LEVEL_LOW


def test_sector_columns() -> None:
    assert [sector_of_col(c) for c in range(8)] == [0, 0, 0, 1, 1, 2, 2, 2]


def test_hard_floor_centre_always_high() -> None:
    dist, status = grid_with({3 * 8 + 3: 450})
    out = safety_update(SafetyState(), 0, dist, status, 0.0, CFG)
    assert out.threat[1] == LEVEL_HIGH


def test_no_targets_means_no_threat_not_clear() -> None:
    dist, status = grid_with({})
    out = safety_update(SafetyState(), 0, dist, status, 0.0, CFG)
    assert out.threat == (0, 0, 0)
    assert out.min_mm == (NO_OBSTACLE_MM,) * 3


def test_flat_floor_is_not_an_obstacle() -> None:
    """Looking at an empty floor must not buzz: tilt correction drops the floor returns."""
    world = SimWorld(obstacles=[])
    for pitch in (-15.0, -5.0, 0.0, 5.0):
        world.head_pitch_deg = pitch
        dist, status = world.render_tof(CFG.mount_tilt_deg, noisy=False)
        classes = classify_zones(dist, status, pitch, CFG)
        assert ZoneClass.OBSTACLE not in classes, pitch


def test_theil_sen_ignores_single_outlier() -> None:
    t = [0, 67, 133, 200, 267, 333, 400, 467]
    d = [3000, 2906, 2813, 2720, 900, 2533, 2440, 2346]  # one frame saw something else
    v = closing_speed_mm_s(t, d)
    assert 1250 <= v <= 1550  # true closing speed 1400 mm/s


def test_ttc_boost_raises_level() -> None:
    st = SafetyState()
    out = None
    for k in range(8):
        dist, status = grid_with({3 * 8 + 3: 2200 - 100 * k})
        out = safety_update(st, k * 67, dist, status, 0.0, CFG)
    assert out is not None
    # at 1.5 m and ~1.5 m/s closing, TTC ~1 s < 1.5 s: MID boosted to HIGH
    assert out.threat[1] == LEVEL_HIGH


def test_shared_vectors_match() -> None:
    """The same vectors are compiled into the C tests (tools/gen_vectors.py)."""
    data = json.loads(VECTORS.read_text())
    for case in data["cases"]:
        cfg = SafetyConfig(**case["cfg"])
        st = SafetyState()
        for frame in case["frames"]:
            out = safety_update(
                st, frame["t_ms"], frame["dist"], frame["status"], frame["pitch"], cfg
            )
            assert list(out.threat) == frame["threat"], case["name"]
            assert list(out.min_mm) == frame["min_mm"], case["name"]
