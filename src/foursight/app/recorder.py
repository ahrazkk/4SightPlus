"""JSONL event log (no images, ever, by default) and deterministic replay.

Every input is logged once (range frames by seq, detection batches and camera-depth
grids by frame_id),
and every tick logs which inputs it used. Replay rebuilds each tick's exact inputs
and runs a fresh DecisionPipeline over them. Python floats survive a JSON round
trip exactly, so a correct pipeline reproduces the recorded cues bit for bit.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, TextIO

from foursight.app.pipeline import DecisionPipeline, TickInputs, TickOutputs
from foursight.config import AppConfig
from foursight.contracts import (
    ButtonEvent,
    ButtonId,
    ButtonPress,
    Cue,
    DepthGrid,
    Detection,
    DetectionBatch,
    McuMode,
    McuStatus,
    RangeGrid,
)


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, set | frozenset):
        return sorted(_jsonable(v) for v in obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def cue_digest(c: Cue) -> dict[str, Any]:
    """The decision-relevant part of a cue, for comparing live and replayed runs."""
    return {
        "priority": c.priority,
        "kind": c.kind,
        "text": c.text,
        "clips": list(c.clips),
        "pan": c.pan,
        "mask": c.haptic_mask,
        "pattern": c.haptic_pattern,
        "reason": c.reason,
    }


class Recorder:
    def __init__(self, path: Path | None) -> None:
        self.path = path
        self._fh: TextIO | None = None
        self._lock = threading.Lock()
        self._seen_ranges: set[int] = set()
        self._seen_batches: set[int] = set()
        self._seen_depth: set[int] = set()
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = path.open("w", encoding="utf-8")

    @property
    def enabled(self) -> bool:
        return self._fh is not None

    def write(self, kind: str, **fields: Any) -> None:
        if self._fh is None:
            return
        line = json.dumps({"kind": kind, **_jsonable(fields)}, separators=(",", ":"))
        with self._lock:
            self._fh.write(line + "\n")

    def meta(self, cfg: AppConfig, **extra: Any) -> None:
        self.write("meta", config=cfg.model_dump(mode="json"), **extra)

    def tick(self, inp: TickInputs, out: TickOutputs) -> None:
        if self._fh is None:
            return
        if inp.grid is not None and inp.grid.seq not in self._seen_ranges:
            self._seen_ranges.add(inp.grid.seq)
            self.write("range", **asdict(inp.grid))
        batch = inp.detections
        if batch is not None and batch.frame_id not in self._seen_batches:
            self._seen_batches.add(batch.frame_id)
            self.write("dets", **asdict(batch))
        depth = inp.depth
        if depth is not None and depth.seq not in self._seen_depth:
            self._seen_depth.add(depth.seq)
            self.write("depth", **asdict(depth))
        self.write(
            "tick",
            t=inp.t,
            range_seq=inp.grid.seq if inp.grid else None,
            det_frame=batch.frame_id if batch else None,
            depth_seq=depth.seq if depth else None,
            pitch=inp.pitch_deg,
            buttons=[[b.t, int(b.button), int(b.event)] for b in inp.buttons],
            mcu=asdict(inp.mcu),
            camera_enabled=inp.camera_enabled,
            camera_ok=inp.camera_ok,
            describe_available=inp.describe_available,
            free_text=inp.free_text,
            faults=out.faults,
            decide_ms=out.decide_ms,
            hazards=[asdict(h) for h in out.hazards],
            cues=[
                cue_digest(c) | {"created": c.created, "src_t": c.source_t_capture}
                for c in out.cues
            ],
        )

    def play(self, cue: Cue, t_play: float) -> None:
        self.write(
            "play",
            t=t_play,
            created=cue.created,
            cue_kind=cue.kind,
            priority=cue.priority,
            text=cue.text,
            src_t=cue.source_t_capture,
        )

    def close(self) -> None:
        with self._lock:
            if self._fh is not None:
                self._fh.close()
                self._fh = None


# ----------------------------------------------------------------------------- reading


def read_events(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def _grid(e: dict[str, Any]) -> RangeGrid:
    return RangeGrid(
        t=e["t"],
        seq=e["seq"],
        sensor_id=e["sensor_id"],
        res=e["res"],
        dist_m=tuple(e["dist_m"]),
        valid=tuple(e["valid"]),
    )


def _batch(e: dict[str, Any]) -> DetectionBatch:
    dets = tuple(Detection(**{**d, "bbox_xyxy": tuple(d["bbox_xyxy"])}) for d in e["detections"])
    return DetectionBatch(
        frame_id=e["frame_id"],
        t_capture=e["t_capture"],
        t_infer_start=e["t_infer_start"],
        t_infer_end=e["t_infer_end"],
        t_done=e["t_done"],
        detections=dets,
        image_size=(e["image_size"][0], e["image_size"][1]),
    )


def _depth(e: dict[str, Any]) -> DepthGrid:
    return DepthGrid(
        t=e["t"],
        seq=e["seq"],
        cols=e["cols"],
        rows=e["rows"],
        bearing_deg=tuple(e["bearing_deg"]),
        elev_deg=tuple(e["elev_deg"]),
        dist_m=tuple(e["dist_m"]),
        note=e.get("note", ""),  # absent in logs from before the size check
    )


def _mcu(d: dict[str, Any]) -> McuStatus:
    return McuStatus(
        t=d["t"],
        mode=McuMode(d["mode"]),
        faults=d["faults"],
        threat=(d["threat"][0], d["threat"][1], d["threat"][2]),
        uptime_ms=d["uptime_ms"],
        link_ok=d["link_ok"],
    )


@dataclass
class ReplayResult:
    ticks: int
    cues_recorded: int
    cues_replayed: int
    mismatches: list[tuple[float, list[dict[str, Any]], list[dict[str, Any]]]]

    @property
    def deterministic(self) -> bool:
        return not self.mismatches


# Config keys older logs carry that no longer exist, with the section they lived in.
# None of them affects decisions, so dropping them keeps old sessions replayable while
# user config files stay strict (a typo there is still an error).
_RETIRED_KEYS = {"depth": ("train_hfov_deg",)}  # became depth.focal_correction (D26)


def _upgrade(config: dict[str, Any]) -> dict[str, Any]:
    out = dict(config)
    for section, keys in _RETIRED_KEYS.items():
        if isinstance(out.get(section), dict):
            out[section] = {k: v for k, v in out[section].items() if k not in keys}
    return out


def replay(path: Path, cfg: AppConfig | None = None) -> ReplayResult:
    """Feed a recorded session through a fresh pipeline and compare every tick's cues."""
    events = list(read_events(path))
    if cfg is None:
        meta = next((e for e in events if e["kind"] == "meta"), None)
        cfg = AppConfig.model_validate(_upgrade(meta["config"])) if meta else AppConfig()
    pipe = DecisionPipeline(cfg)
    ranges: dict[int, RangeGrid] = {}
    batches: dict[int, DetectionBatch] = {}
    depths: dict[int, DepthGrid] = {}
    result = ReplayResult(0, 0, 0, [])
    for e in events:
        kind = e["kind"]
        if kind == "range":
            ranges[e["seq"]] = _grid(e)
        elif kind == "dets":
            batches[e["frame_id"]] = _batch(e)
        elif kind == "depth":
            depths[e["seq"]] = _depth(e)
        elif kind == "tick":
            inp = TickInputs(
                t=e["t"],
                grid=ranges.get(e["range_seq"]) if e["range_seq"] is not None else None,
                pitch_deg=e["pitch"],
                detections=batches.get(e["det_frame"]) if e["det_frame"] is not None else None,
                buttons=tuple(
                    ButtonPress(b[0], ButtonId(b[1]), ButtonEvent(b[2])) for b in e["buttons"]
                ),
                mcu=_mcu(e["mcu"]),
                camera_enabled=e["camera_enabled"],
                camera_ok=e["camera_ok"],
                describe_available=e.get("describe_available", False),
                free_text=e.get("free_text"),
                depth=depths.get(e["depth_seq"]) if e.get("depth_seq") is not None else None,
            )
            out = pipe.step(inp)
            got = [cue_digest(c) for c in out.cues]
            want = [
                {k: v for k, v in c.items() if k not in ("created", "src_t")} for c in e["cues"]
            ]
            got_json = json.loads(json.dumps(got))
            result.ticks += 1
            result.cues_recorded += len(want)
            result.cues_replayed += len(got)
            if got_json != want:
                result.mismatches.append((e["t"], want, got_json))
    return result
