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
    ]
    return "\n".join(lines) + "\n"
