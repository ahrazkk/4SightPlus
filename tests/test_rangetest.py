"""Distance test bookkeeping and the dashboard's range-methods panel (no camera needed)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from foursight.app.overlay import nearest_person, range_rows
from foursight.app.rangetest import Row, append_rows, method_stats, read_rows, summarise
from foursight.contracts import Detection, DetectionBatch, Hazard


def row(true_m: float, depth: float | None, width: float | None, label: str = "") -> Row:
    return Row(
        run="r1",
        label=label,
        true_m=true_m,
        t=0.0,
        width=640,
        height=360,
        x1=100.0,
        y1=50.0,
        x2=400.0,
        y2=359.0,
        persons=1,
        depth=depth,
        depth_raw=depth,
        size_height=None,
        size_width=width,
        size_guess=width,
        fused=width,
        fused_source="mono",
        size_check="",
        yolo_ms=80.0,
        depth_ms=240.0,
    )


def test_rows_round_trip_through_the_csv_with_missing_readings(tmp_path: Path) -> None:
    path = tmp_path / "rt.csv"
    rows = [row(0.5, 2.3, 0.51, "seated, lamp"), row(0.5, None, None)]
    append_rows(path, rows[:1])
    append_rows(path, rows[1:])  # appends without a second header
    assert read_rows(path) == rows


def test_method_stats_measure_error_against_the_taped_distance() -> None:
    rows = [row(0.5, 2.3, 0.5), row(0.5, 2.0, 0.6), row(0.5, None, 0.45)]
    depth = method_stats(rows, "depth")
    assert (depth.readings, depth.frames) == (2, 3)
    assert depth.median_rel == pytest.approx(((2.3 - 0.5) / 0.5 + (2.0 - 0.5) / 0.5) / 2)
    assert depth.worst_ratio == pytest.approx(4.6)
    width = method_stats(rows, "size_width")
    assert width.median_abs_cm == pytest.approx(5.0)
    assert width.within_10 == pytest.approx(2 / 3)


def test_summary_groups_runs_by_distance_band() -> None:
    text = summarise([row(0.5, 2.3, 0.5, "seated"), row(2.0, 2.1, 1.6, "standing")])
    assert "### 0.5-1 m: 1 frames (0.5 m seated)" in text
    assert "### 2-4 m: 1 frames (2 m standing)" in text
    assert "| depth | 1/1 | 2.30 m |" in text


def det(track: int, box: tuple[float, float, float, float], **kw: object) -> Detection:
    base = Detection(10.0, track, "person", 0.9, box, 0.0, -5.0, 5.0, 10.0, -20.0, None)
    return replace(base, **kw)  # type: ignore[arg-type]


def hazard(track: int, rng: float | None, src: str | None) -> Hazard:
    return Hazard(f"track:{track}", 10.0, 0.0, rng, src, None, "person", 1, track, 1.0)  # type: ignore[arg-type]


def test_the_panel_explains_why_the_size_guess_beat_camera_depth() -> None:
    me = det(
        1,
        (120, 60, 520, 359),
        depth_range_m=2.3,
        mono_range_m=0.51,
        size_height_m=3.5,
        size_width_m=0.51,
    )
    rows = range_rows(me, hazard(1, 0.51, "mono"), "", simulated_tof=True)
    assert rows[0] == ("ToF zones", "—", "simulated room", False)
    assert rows[1] == ("camera depth", "2.30 m", "ignored: >1.4x size", False)
    assert rows[2] == ("size · height", "3.50 m", "not whole body", False)
    assert rows[3] == ("size · width", "0.51 m", "guess", True)
    dropped = range_rows(replace(me, depth_range_m=None), None, "size check: x", True)
    assert dropped[1] == ("camera depth", "—", "frame dropped", False)


def test_the_panel_follows_the_nearest_person() -> None:
    far, near = det(1, (300, 100, 340, 300)), det(2, (100, 50, 500, 359))
    batch = DetectionBatch(1, 10.0, 10.0, 10.1, 10.1, (far, near), (640, 360))
    assert nearest_person(None, None) is None
    found = nearest_person(batch, None)  # no ranges yet: the biggest box
    assert found is not None and found[0].track_id == 2


def test_an_older_csv_is_not_silently_misaligned(tmp_path: Path) -> None:
    path = tmp_path / "old.csv"
    path.write_text("run,label,true_m\nr0,,1.0\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        append_rows(path, [row(1.0, 1.1, 1.0)])


def test_moge_shift_solver_recovers_a_known_offset() -> None:
    import numpy as np

    from foursight.perception.moge_depth import _solve_shift, view_plane_uv

    uv = view_plane_uv(64, 36).reshape(-1, 2)
    z_true = 1.5 + 0.5 * np.abs(uv[:, :1])  # a slanted surface, 1.5-1.9 m
    focal = 1.4
    xy = uv * z_true / focal  # points that project exactly onto their pixels
    xyz = np.concatenate([xy, z_true - 0.7], axis=1).astype(np.float32)  # z off by 0.7
    assert _solve_shift(uv.astype(np.float32), xyz, focal) == pytest.approx(0.7, abs=1e-3)
