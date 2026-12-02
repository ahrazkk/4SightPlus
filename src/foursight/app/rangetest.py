"""Distance test: how far off each range method is, by distance band, on THIS camera.

    uv run foursight rangetest --distance 1.0 --label "standing, lamp"
    uv run foursight rangetest --report

Put a person at a TAPED distance from the camera lens (measured to their chest), facing
the camera, and run it once per distance. Every frame records the nearest person's box
and what each method says about it. Rows are appended to a CSV (default
runs/rangetest.csv, git-ignored). Nothing else is saved; --save-frames N keeps a few
frames for checking what the detector boxed, faces blurred before writing.

Methods compared (no ToF here: the webcam has none):
  depth        camera depth model after the size check (what the app sees)
  depth_raw    the same model before the size check
  size_height  a 1.7 m tall person, from box height
  size_width   a 0.45 m wide person, from box width
  size_guess   the size guess the app picks (height, width or none)
  fused        what the app finally uses for the person
  moge         MoGe-2 ViT-S, told the camera's field of view (only with --moge; slow:
               several seconds a frame on the laptop CPU, so give it --seconds 30+)
"""

from __future__ import annotations

import csv
import math
import statistics
import time
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any

from foursight.clock import now
from foursight.config import AppConfig
from foursight.contracts import Detection, DetectionBatch
from foursight.fusion.fuse import fuse
from foursight.perception.depth import DepthEstimator, size_check
from foursight.perception.enrich import enrich
from foursight.perception.geometry import CameraIntrinsics

METHODS = ("depth", "depth_raw", "size_height", "size_width", "size_guess", "fused", "moge")
BINS = ((0.3, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 4.0))
WARMUP_S = 1.0  # webcams adjust exposure for the first second


@dataclass(frozen=True)
class Row:
    run: str
    label: str
    true_m: float
    t: float  # seconds since the run started
    width: int
    height: int
    x1: float
    y1: float
    x2: float
    y2: float
    persons: int
    depth: float | None
    depth_raw: float | None
    size_height: float | None
    size_width: float | None
    size_guess: float | None
    fused: float | None
    fused_source: str
    size_check: str
    yolo_ms: float
    depth_ms: float
    moge: float | None = None
    moge_ms: float = 0.0


_STR = {"run", "label", "fused_source", "size_check"}
_INT = {"width", "height", "persons"}


def append_rows(path: Path, rows: list[Row]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    names = [x.name for x in fields(Row)]
    new = not path.exists()
    if not new:
        with path.open(newline="", encoding="utf-8") as f:
            header = next(csv.reader(f), [])
        if header != names:
            raise SystemExit(f"{path} was written by an older version; use a new --out file")
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=names)
        if new:
            w.writeheader()
        for r in rows:
            w.writerow({k: "" if v is None else v for k, v in asdict(r).items()})


def read_rows(path: Path) -> list[Row]:
    out: list[Row] = []
    with path.open(newline="", encoding="utf-8") as f:
        for rec in csv.DictReader(f):
            kw: dict[str, Any] = {}
            for name, raw in rec.items():
                if name in _STR:
                    kw[name] = raw
                elif name in _INT:
                    kw[name] = int(raw)
                else:
                    kw[name] = float(raw) if raw != "" else None
            out.append(Row(**kw))
    return out


@dataclass(frozen=True)
class MethodStats:
    frames: int
    readings: int
    median_m: float | None
    median_abs_cm: float | None
    median_rel: float | None  # signed: + = reads too far
    p90_abs_rel: float | None
    within_10: float | None  # share of readings within +-10 %
    worst_ratio: float | None  # max of est/true and true/est


def method_stats(rows: list[Row], method: str) -> MethodStats:
    pairs = [(getattr(r, method), r.true_m) for r in rows]
    got = [(float(v), t) for v, t in pairs if v is not None]
    if not got:
        return MethodStats(len(rows), 0, None, None, None, None, None, None)
    rel = sorted((v - t) / t for v, t in got)
    absrel = sorted(abs(x) for x in rel)
    return MethodStats(
        frames=len(rows),
        readings=len(got),
        median_m=statistics.median(v for v, _ in got),
        median_abs_cm=100 * statistics.median(abs(v - t) for v, t in got),
        median_rel=statistics.median(rel),
        p90_abs_rel=absrel[min(len(absrel) - 1, math.ceil(0.9 * len(absrel)) - 1)],
        within_10=sum(x <= 0.10 for x in absrel) / len(absrel),
        worst_ratio=max(max(v / t, t / v) if v > 0 else math.inf for v, t in got),
    )


def _bin_of(true_m: float) -> str:
    for lo, hi in BINS:
        if lo <= true_m < hi or (hi == BINS[-1][1] and true_m == hi):
            return f"{lo:g}-{hi:g} m"
    return "outside 0.3-4 m"


def _fmt(v: float | None, spec: str, scale: float = 1.0) -> str:
    return "-" if v is None else format(v * scale, spec)


def summarise(rows: list[Row]) -> str:
    """Markdown: per distance band, each method's error against the taped distance."""
    if not rows:
        return "No runs recorded yet.\n"
    order = [f"{lo:g}-{hi:g} m" for lo, hi in BINS] + ["outside 0.3-4 m"]
    lines: list[str] = []
    for band in order:
        sub = [r for r in rows if _bin_of(r.true_m) == band]
        if not sub:
            continue
        runs = sorted({f"{r.true_m:g} m {r.label}".strip() for r in sub})
        lines += [
            f"### {band}: {len(sub)} frames ({'; '.join(runs)})",
            "",
            "| Method | Readings | Median | Median abs. error | Median error | "
            "90th pct abs. error | Within 10 % | Worst ratio |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for m in METHODS:
            s = method_stats(sub, m)
            if m == "moge" and s.readings == 0:
                continue  # MoGe only runs with --moge
            lines.append(
                f"| {m} | {s.readings}/{s.frames} | {_fmt(s.median_m, '.2f')} m | "
                f"{_fmt(s.median_abs_cm, '.0f')} cm | {_fmt(s.median_rel, '+.0%')} | "
                f"{_fmt(s.p90_abs_rel, '.0%')} | {_fmt(s.within_10, '.0%')} | "
                f"{_fmt(s.worst_ratio, '.2f')}x |"
            )
        lines.append("")
    lines.append(
        "Median error: + reads too far. Worst ratio: the largest estimate/true or "
        "true/estimate. Ground truth is the distance typed in for each run."
    )
    return "\n".join(lines) + "\n"


def _intrinsics(cfg: AppConfig, w: int, h: int) -> CameraIntrinsics:
    c = cfg.camera
    if c.intrinsics is not None and c.intrinsics.exists():
        return CameraIntrinsics.load(c.intrinsics).scaled_to(w, h)
    return CameraIntrinsics.from_hfov(w, h, c.hfov_deg)


def _area(d: Detection) -> float:
    x1, y1, x2, y2 = d.bbox_xyxy
    return (x2 - x1) * (y2 - y1)


def measure(
    cfg: AppConfig,
    true_m: float,
    seconds: float,
    label: str,
    save_frames: int = 0,
    frames_dir: Path = Path("runs/rangetest_frames"),
    with_moge: bool = False,
) -> tuple[list[Row], int]:
    """Run the camera, detector and depth model for `seconds`; one Row per frame with a
    person. Returns the rows and how many frames were looked at."""
    from foursight.devices.camera import OpenCVCamera
    from foursight.perception.detector import UltralyticsDetector
    from foursight.perception.moge_depth import MoGeEstimator

    moge = MoGeEstimator() if with_moge else None

    det = UltralyticsDetector(
        cfg.detector.weights, cfg.detector.imgsz, cfg.detector.conf, cfg.detector.device
    )
    d = cfg.depth
    est: DepthEstimator | None = None
    if d.enabled and d.model.exists():
        try:
            est = DepthEstimator(d.model, d.threads, d.scale, d.focal_correction, d.min_texture)
        except ImportError:
            est = None
    pct = cfg.fusion.foreground_percentile
    cam = OpenCVCamera(cfg.camera.index, cfg.camera.width, cfg.camera.height)
    cam.start()
    run = time.strftime("%Y%m%d-%H%M%S")
    rows: list[Row] = []
    frames = saved = 0
    try:
        first = cam.slot.wait_newer(0, timeout=10.0)
        if first is None:
            raise SystemExit(f"no camera frames ({cam.error or 'timed out'})")
        seen = first[0]
        t_start = now() + WARMUP_S
        while now() < t_start + seconds:
            got = cam.slot.wait_newer(seen, timeout=1.0)
            if got is None:
                continue
            seen, frame = got
            if frame.t_capture < t_start:
                continue
            frames += 1
            img = frame.image
            h, w = img.shape[:2]
            intr = _intrinsics(cfg, w, h)
            t0 = now()
            raw = det.detect(frame)
            t1 = now()
            dets = enrich([(None, r) for r in raw], frame.t_capture, intr)
            persons = [x for x in dets if x.cls == "person"]
            if not persons:
                continue
            target = max(persons, key=_area)
            depth_raw = depth = None
            why = ""
            t2 = t1
            if est is not None:
                dm = est.estimate(img, intr, frame.frame_id, frame.t_capture)
                t2 = now()
                depth_raw = dm.box_range(target.bbox_xyxy, pct)
                batch = DetectionBatch(frame.frame_id, frame.t_capture, t0, t1, t1, dets, (w, h))
                why = (size_check(dm, batch, pct) or "") if d.size_check else ""
                depth = None if why else depth_raw
            seen_by = replace(
                target,
                depth_range_m=depth,
                depth_t=frame.t_capture if depth is not None else None,
            )
            ob = fuse((seen_by,), None, None, frame.t_capture, cfg.fusion)[0]
            moge_m, t3 = None, now()
            if moge is not None:
                moge_m = moge.estimate(img, intr, frame.frame_id, frame.t_capture).box_range(
                    target.bbox_xyxy, pct
                )
            t4 = now()
            x1, y1, x2, y2 = target.bbox_xyxy
            rows.append(
                Row(
                    run,
                    label,
                    true_m,
                    round(frame.t_capture - t_start, 3),
                    w,
                    h,
                    round(x1, 1),
                    round(y1, 1),
                    round(x2, 1),
                    round(y2, 1),
                    len(persons),
                    depth,
                    depth_raw,
                    target.size_height_m,
                    target.size_width_m,
                    target.mono_range_m,
                    ob.range_m,
                    ob.source or "",
                    why,
                    round((t1 - t0) * 1000, 1),
                    round((t2 - t1) * 1000, 1),
                    moge_m,
                    round((t4 - t3) * 1000, 1),
                )
            )
            if saved < save_frames and len(rows) % 5 == 1:
                saved += _save_frame(img, dets, target, rows[-1], frames_dir, run, saved)
    finally:
        cam.stop()
    return rows, frames


def _save_frame(
    img: Any, dets: tuple[Detection, ...], target: Detection, row: Row, out: Path, run: str, i: int
) -> int:
    """Faces blurred FIRST, then the box and the numbers drawn, then written."""
    import cv2

    from foursight.describe.describe import blur_people

    view = img.copy()
    blur_people(view, dets)
    x1, y1, x2, y2 = (int(v) for v in target.bbox_xyxy)
    cv2.rectangle(view, (x1, y1), (x2, y2), (70, 190, 235), 2)
    text = (
        f"true {row.true_m:g} m | depth {_fmt(row.depth_raw, '.2f')} | "
        f"h {_fmt(row.size_height, '.2f')} | w {_fmt(row.size_width, '.2f')} | "
        f"used {_fmt(row.fused, '.2f')} {row.fused_source}"
    )
    cv2.putText(view, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    out.mkdir(parents=True, exist_ok=True)
    return int(cv2.imwrite(str(out / f"{run}_{row.true_m:g}m_{i}.jpg"), view))


def run_summary(rows: list[Row], frames: int, true_m: float) -> str:
    lines = [
        f"{frames} frames, {len(rows)} with a person; true distance {true_m:g} m",
        f"{'method':12} {'readings':>9} {'median':>8} {'error':>7}",
    ]
    for m in METHODS:
        s = method_stats(rows, m)
        if m == "moge" and s.readings == 0:
            continue
        lines.append(
            f"{m:12} {s.readings:>4}/{s.frames:<4} {_fmt(s.median_m, '.2f'):>7}m "
            f"{_fmt(s.median_rel, '+.0%'):>7}"
        )
    drops = [r.size_check for r in rows if r.size_check]
    if drops:
        lines.append(f"size check dropped depth on {len(drops)} frames, e.g. {drops[-1]}")
    return "\n".join(lines)
