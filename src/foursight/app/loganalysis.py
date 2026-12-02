"""Evidence-backed questions over session logs: "why did it buzz at 14 s?".

Every answer cites the JSONL line numbers it was built from, so a human (or an AI
agent using the MCP server in foursight.mcp_server) can check the claim against the
raw log instead of trusting a summary. Times are seconds since the session started.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from foursight.perception.geometry import clock_hour
from foursight.safety import sector_of_col

RUNS_DIR = Path("runs")
SECTORS = ("left", "centre", "right")


@dataclass
class Session:
    path: Path
    events: list[tuple[int, dict[str, Any]]]  # (1-based line number, event)
    t0: float

    def of(self, kind: str) -> list[tuple[int, dict[str, Any]]]:
        return [(n, e) for n, e in self.events if e["kind"] == kind]

    def rel(self, t: float) -> float:
        return round(t - self.t0, 3)


def resolve(session: str, runs_dir: Path = RUNS_DIR) -> Path:
    """Only a bare file name inside runs/ is accepted: no paths, no traversal."""
    name = Path(session).name
    if not name.endswith(".jsonl"):
        name += ".jsonl"
    path = (runs_dir / name).resolve()
    if path.parent != runs_dir.resolve() or not path.exists():
        raise FileNotFoundError(f"no session {name!r} in {runs_dir}")
    return path


def load(session: str, runs_dir: Path = RUNS_DIR) -> Session:
    path = resolve(session, runs_dir)
    events: list[tuple[int, dict[str, Any]]] = []
    with path.open(encoding="utf-8") as fh:
        for n, line in enumerate(fh, start=1):
            if line.strip():
                events.append((n, json.loads(line)))
    ticks = [e for _, e in events if e["kind"] == "tick"]
    t0 = ticks[0]["t"] if ticks else 0.0
    return Session(path, events, t0)


def list_sessions(runs_dir: Path = RUNS_DIR) -> list[dict[str, Any]]:
    out = []
    for path in sorted(runs_dir.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True):
        s = load(path.name, runs_dir)
        meta = next((e for _, e in s.of("meta")), {})
        cfg = meta.get("config", {})
        ticks = s.of("tick")
        out.append(
            {
                "session": path.name,
                "mode": meta.get("mode"),
                "scenario": meta.get("scenario"),
                "camera": cfg.get("camera", {}).get("source"),
                "mcu": cfg.get("mcu", {}).get("kind"),
                "duration_s": s.rel(ticks[-1][1]["t"]) if ticks else 0.0,
                "cues": sum(len(e["cues"]) for _, e in ticks),
                "describe_calls": len(s.of("describe")),
            }
        )
    return out


def cues(
    session: str,
    start_s: float | None = None,
    end_s: float | None = None,
    kind: str | None = None,
    runs_dir: Path = RUNS_DIR,
) -> list[dict[str, Any]]:
    s = load(session, runs_dir)
    out = []
    for n, e in s.of("tick"):
        t = s.rel(e["t"])
        if (start_s is not None and t < start_s) or (end_s is not None and t > end_s):
            continue
        for c in e["cues"]:
            if kind and c["kind"] != kind:
                continue
            out.append(
                {
                    "t_s": t,
                    "line": n,
                    "priority": c["priority"],
                    "kind": c["kind"],
                    "text": c["text"],
                    "reason": c["reason"],
                }
            )
    return out


def _round(v: float | None) -> float | None:
    return None if v is None else round(v, 2)


def _sector_minima(rng: dict[str, Any]) -> dict[str, float | None]:
    side = 8 if rng["res"] == 64 else 4
    mins: list[float | None] = [None, None, None]
    for i, (d, ok) in enumerate(zip(rng["dist_m"], rng["valid"], strict=True)):
        if not ok:
            continue
        sec = sector_of_col(i % side, side)
        cur = mins[sec]
        mins[sec] = d if cur is None else min(cur, d)
    return {SECTORS[i]: (round(m, 2) if m is not None else None) for i, m in enumerate(mins)}


def explain(
    session: str, at_s: float, window_s: float = 1.0, runs_dir: Path = RUNS_DIR
) -> dict[str, Any]:
    """What the system decided around at_s, and the inputs and rules behind it."""
    s = load(session, runs_dir)
    ticks = s.of("tick")
    if not ticks:
        return {"error": "session has no decision ticks"}
    near = [(n, e) for n, e in ticks if abs(s.rel(e["t"]) - at_s) <= window_s and e["cues"]]
    if not near:  # nothing said or felt there: explain the closest tick instead
        near = [min(ticks, key=lambda ne: abs(s.rel(ne[1]["t"]) - at_s))]
    ranges = {e["seq"]: (n, e) for n, e in s.of("range")}
    dets = {e["frame_id"]: (n, e) for n, e in s.of("dets")}
    depths = {e["seq"]: (n, e) for n, e in s.of("depth")}
    moments = []
    for n, e in near:
        moment: dict[str, Any] = {
            "t_s": s.rel(e["t"]),
            "evidence": [f"line {n}: tick"],
            "cues": [
                {
                    "kind": c["kind"],
                    "priority": c["priority"],
                    "text": c["text"],
                    "rule": c["reason"],
                }
                for c in e["cues"]
            ],
            "hazards": [
                {
                    "what": h["cls"] or "unknown obstacle",
                    "direction": f"{clock_hour(h['bearing_deg'])} o'clock",
                    "bearing_deg": round(h["bearing_deg"], 1),
                    "range_m": None if h["range_m"] is None else round(h["range_m"], 2),
                    "range_source": h["range_source"],
                    "ttc_s": None if h["ttc_s"] is None else round(h["ttc_s"], 2),
                    "severity": h["severity"],
                }
                for h in sorted(e["hazards"], key=lambda h: -h["severity"])
            ],
            "faults": e["faults"],
            "mcu": {
                "mode": "standalone" if e["mcu"]["mode"] else "normal",
                "threat_left_centre_right": e["mcu"]["threat"],
                "link_ok": e["mcu"]["link_ok"],
            },
        }
        if e["range_seq"] in ranges:
            rn, rng = ranges[e["range_seq"]]
            moment["range_sensor"] = {
                "frame_age_ms": round((e["t"] - rng["t"]) * 1000, 1),
                "nearest_valid_m_by_sector": _sector_minima(rng),
            }
            moment["evidence"].append(f"line {rn}: range frame {e['range_seq']}")
        if e["det_frame"] in dets:
            dn, batch = dets[e["det_frame"]]
            moment["camera"] = {
                "frame_age_ms": round((e["t"] - batch["t_capture"]) * 1000, 1),
                "detections": [
                    {
                        "cls": d["cls"],
                        "track": d["track_id"],
                        "conf": round(d["conf"], 2),
                        "bearing_deg": round(d["bearing_deg"], 1),
                        "depth_estimate_m": _round(d.get("depth_range_m")),
                        "size_guess_m": _round(d.get("mono_range_m")),
                    }
                    for d in batch["detections"]
                ],
            }
            moment["evidence"].append(f"line {dn}: camera frame {e['det_frame']}")
        if e.get("depth_seq") in depths:
            gn, grid = depths[e["depth_seq"]]
            moment["camera_depth"] = {
                "note": "estimate from the depth model, not a measurement",
                "frame_age_ms": round((e["t"] - grid["t"]) * 1000, 1),
            }
            moment["evidence"].append(f"line {gn}: camera depth grid {e['depth_seq']}")
        moments.append(moment)
    return {"session": s.path.name, "asked_about_s": at_s, "moments": moments}


def fault_timeline(session: str, runs_dir: Path = RUNS_DIR) -> list[dict[str, Any]]:
    s = load(session, runs_dir)
    active: dict[str, tuple[float, int]] = {}
    out: list[dict[str, Any]] = []
    last_t = 0.0
    for n, e in s.of("tick"):
        t = s.rel(e["t"])
        last_t = t
        now = set(e["faults"])
        for f in now - active.keys():
            active[f] = (t, n)
        for f in list(active.keys() - now):
            start, line = active.pop(f)
            out.append({"fault": f, "from_s": start, "to_s": t, "first_line": line})
    for f, (start, line) in active.items():
        out.append({"fault": f, "from_s": start, "to_s": last_t, "first_line": line, "open": True})
    return sorted(out, key=lambda x: x["from_s"])


def describe_calls(session: str, runs_dir: Path = RUNS_DIR) -> list[dict[str, Any]]:
    s = load(session, runs_dir)
    return [
        {
            "t_s": s.rel(e["t"]),
            "line": n,
            "ok": e["ok"],
            "text": e["text"],
            "latency_s": round(e["latency_s"], 2),
            "people_blurred": e["people_blurred"],
            "error": e["error"],
        }
        for n, e in s.of("describe")
    ]
