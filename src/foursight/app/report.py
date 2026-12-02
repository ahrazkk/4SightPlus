"""Metrics report from a JSONL session log. Output is markdown for MEASUREMENTS.md.

Every number is labelled with where it came from (simulated or real hardware),
because the log's meta event records it.
"""

from __future__ import annotations

import itertools
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from foursight.app.recorder import read_events


def _pct(values: list[float]) -> str:
    if not values:
        return "n/a"
    if len(values) == 1:
        return f"{values[0]:.1f}"
    q = statistics.quantiles(values, n=20)
    return f"p50 {statistics.median(values):.1f} / p95 {q[18]:.1f} (n={len(values)})"


def build_report(path: Path) -> str:
    events = list(read_events(path))
    meta: dict[str, Any] = next((e for e in events if e["kind"] == "meta"), {})
    ticks = [e for e in events if e["kind"] == "tick"]
    dets = [e for e in events if e["kind"] == "dets"]
    ranges = [e for e in events if e["kind"] == "range"]
    plays = [e for e in events if e["kind"] == "play"]
    depths = {e["seq"]: e for e in events if e["kind"] == "depth"}

    cfg_meta: dict[str, Any] = meta.get("config", {})
    cam_src = cfg_meta.get("camera", {}).get("source", "sim")
    mcu_kind = cfg_meta.get("mcu", {}).get("kind", "sim")
    simulated = bool(meta.get("simulated", True))
    label = "SIMULATED" if simulated else "real hardware"
    # Each metric is labelled by where its data came from: the camera/detector rows are
    # real measurements whenever the frames are real, even if the MCU is simulated.
    cam_label = "SIMULATED" if cam_src == "sim" else f"MEASURED, laptop, camera={cam_src}"
    tof_label = "SIMULATED" if mcu_kind == "sim" else "MEASURED, real MCU"
    mixed = "SIMULATED" if "SIMULATED" in (cam_label, tof_label) else "MEASURED"
    duration = ticks[-1]["t"] - ticks[0]["t"] if len(ticks) > 1 else 0.0
    detector = meta.get("config", {}).get("detector", {})

    infer = [(d["t_infer_end"] - d["t_infer_start"]) * 1000 for d in dets]
    cap_done = [(d["t_done"] - d["t_capture"]) * 1000 for d in dets]
    decide = [t["decide_ms"] for t in ticks]
    vision = [(p["t"] - p["src_t"]) * 1000 for p in plays if p.get("src_t") is not None]
    range_dt = [(b["t"] - a["t"]) * 1000 for a, b in itertools.pairwise(ranges) if b["t"] > a["t"]]
    depth_t = sorted(d["t"] for d in depths.values())
    depth_dt = [(b - a) * 1000 for a, b in itertools.pairwise(depth_t)]
    depth_age = [
        (t["t"] - depths[t["depth_seq"]]["t"]) * 1000
        for t in ticks
        if t.get("depth_seq") is not None and t["depth_seq"] in depths
    ]
    sources = Counter(h["range_source"] or "none" for t in ticks for h in t["hazards"])
    dropped = sum(1 for d in depths.values() if d.get("note", "").startswith("size check"))

    cues = [c for t in ticks for c in t["cues"]]
    by_kind = Counter(f"P{c['priority']} {c['kind']}" for c in cues)
    speech_t = [c["created"] for c in cues if c["kind"] == "speech"]
    gaps = [b - a for a, b in itertools.pairwise(speech_t)]
    faults = Counter(f for t in ticks for f in t["faults"])
    minutes = max(duration / 60.0, 1e-9)

    lines = [
        f"### Session `{path.name}`",
        "",
        f"- Data source: camera={cam_src}, MCU={mcu_kind} -> **{label}** overall "
        f"(mode: {meta.get('mode', '?')}, "
        f"scenario: {meta.get('scenario', '-')})",
        f"- Detector: {detector.get('kind', '?')} {detector.get('weights', '')} "
        f"imgsz={detector.get('imgsz', '?')} device={detector.get('device', '?')}",
        f"- Duration: {duration:.1f} s, {len(ticks)} decision ticks",
        "",
        "| Metric | Value | Label |",
        "|---|---|---|",
        f"| Detector inference (ms) | {_pct(infer)} | {cam_label} |",
        f"| Capture -> detections ready (ms) | {_pct(cap_done)} | {cam_label} |",
        f"| Decision step (ms) | {_pct(decide)} | MEASURED (CPU time), inputs {mixed} |",
        f"| Vision path: capture -> cue played (ms) | {_pct(vision)} | {cam_label} |",
        f"| ToF frame interval (ms) | {_pct(range_dt)} | {tof_label} |",
        f"| Camera-depth frame interval (ms) | {_pct(depth_dt)} | {cam_label} |",
        f"| Camera-depth age when used (ms) | {_pct(depth_age)} | {cam_label} |",
        f"| Camera-depth frames dropped by the size check | {dropped} of {len(depths)} | "
        f"{cam_label} |",
        f"| Speech messages per minute | {len(speech_t) / minutes:.1f} | {mixed} |",
        f"| Shortest gap between speech starts (s) | {min(gaps):.2f} | {mixed} |"
        if gaps
        else "| Shortest gap between speech starts | n/a | |",
        f"| Haptic commands per minute (host P0) | "
        f"{by_kind.get('P0 haptic', 0) / minutes:.1f} | {mixed} |",
        "",
        "Cue counts: " + (", ".join(f"{k}: {v}" for k, v in sorted(by_kind.items())) or "none"),
        "",
        "Fault ticks: " + (", ".join(f"{k}: {v}" for k, v in sorted(faults.items())) or "none"),
        "",
        "Hazard-ticks by range source (depth = camera depth model, an estimate; "
        "mono = size guess): "
        + (", ".join(f"{k}: {v}" for k, v in sorted(sources.items())) or "none"),
        "",
        *person_methods(dets),
    ]
    return "\n".join(lines) + "\n"


def person_methods(dets: list[dict[str, Any]]) -> list[str]:
    """How the range methods compare on the people seen. No ground truth here: the
    spread between methods shows where they disagree; `foursight rangetest` measures
    which one is right."""
    people = [d for b in dets for d in b["detections"] if d["cls"] == "person"]
    if not people:
        return ["Range methods for people: no people detected."]
    fields = (
        ("camera depth", "depth_range_m"),
        ("size from height", "size_height_m"),
        ("size from width", "size_width_m"),
        ("size guess used", "mono_range_m"),
    )
    out = [
        f"Range methods for people ({len(people)} detections; no ground truth, see "
        "`foursight rangetest`):",
        "",
        "| Method | Readings | Median m | 10th-90th pct m |",
        "|---|---|---|---|",
    ]
    for name, key in fields:
        vals = sorted(float(d[key]) for d in people if d.get(key) is not None)
        if not vals:
            out.append(f"| {name} | 0 | - | - |")
            continue
        lo, hi = vals[len(vals) // 10], vals[(9 * len(vals)) // 10]
        out.append(f"| {name} | {len(vals)} | {statistics.median(vals):.2f} | {lo:.2f}-{hi:.2f} |")
    both = [
        float(d["depth_range_m"]) / float(d["mono_range_m"])
        for d in people
        if d.get("depth_range_m") and d.get("mono_range_m")
    ]
    if both:
        out += [
            "",
            f"Depth / size guess on the same detection: median {statistics.median(both):.2f}x "
            f"(over 1.4x the size guess wins: {sum(r > 1.4 for r in both)} of {len(both)})",
        ]
    return out
