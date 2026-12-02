"""Debug dashboard drawn with OpenCV: camera + boxes, the 8x8 grid, sector threats,
simulated motors, MCU mode, faults, timings and the recent cue log."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from foursight.app.pipeline import TickOutputs
from foursight.contracts import Cue, DetectionBatch, McuMode, McuStatus, RangeGrid
from foursight.perception.geometry import clock_hour
from foursight.safety import ZoneClass

Image = npt.NDArray[np.uint8]
W, H = 1280, 720
FONT = 0  # cv2.FONT_HERSHEY_SIMPLEX
WHITE = (235, 235, 235)
GREY = (140, 140, 140)
THREAT_COLOURS = [(70, 70, 70), (0, 200, 255), (0, 120, 255), (0, 0, 255)]


@dataclass
class OverlayState:
    cue_log: deque[str] = field(default_factory=lambda: deque(maxlen=9))
    help_lines: tuple[str, ...] = ()


def _text(
    img: Image, s: str, x: int, y: int, scale: float = 0.5, col: tuple[int, ...] = WHITE
) -> None:
    import cv2

    cv2.putText(img, s, (x, y), FONT, scale, col, 1, cv2.LINE_AA)


def log_cue(state: OverlayState, t_rel: float, cue: Cue) -> None:
    if cue.kind == "haptic":
        label = f"HAPTIC mask={cue.haptic_mask:02b} {cue.text}"
    elif cue.kind == "stop_speech":
        label = "STOP SPEECH"
    else:
        label = f"{cue.kind.upper()} {cue.text}"
    state.cue_log.appendleft(f"{t_rel:7.2f}s P{cue.priority} {label}"[:70])


def draw(
    frame: Image | None,
    batch: DetectionBatch | None,
    grid: RangeGrid | None,
    out: TickOutputs | None,
    mcu: McuStatus,
    motors: tuple[bool, bool] | None,
    stats: dict[str, str],
    state: OverlayState,
) -> Image:
    import cv2

    canvas = np.full((H, W, 3), 28, dtype=np.uint8)

    # Camera panel (640x480)
    if frame is not None:
        cam = cv2.resize(frame, (640, 480)) if frame.shape[:2] != (480, 640) else frame.copy()
        sx = 640 / frame.shape[1]
        sy = 480 / frame.shape[0]
        if batch is not None:
            for d in batch.detections:
                x1, y1, x2, y2 = d.bbox_xyxy
                p1 = (int(x1 * sx), int(y1 * sy))
                p2 = (int(x2 * sx), int(y2 * sy))
                col = (0, 220, 0) if d.track_id is not None else (0, 160, 160)
                cv2.rectangle(cam, p1, p2, col, 2)
                hz = next(
                    (
                        h
                        for h in (out.hazards if out else [])
                        if h.track_id == d.track_id and d.track_id is not None
                    ),
                    None,
                )
                rng = ""
                if hz and hz.range_m is not None:
                    rng = f" {hz.range_m:.1f}m[{hz.range_source}]"
                label = f"#{d.track_id} {d.cls} {clock_hour(d.bearing_deg)}h{rng}"
                cv2.putText(cam, label, (p1[0], max(12, p1[1] - 5)), FONT, 0.45, col, 1)
        canvas[10:490, 10:650] = cam
    else:
        _text(canvas, "no camera", 280, 250, 0.8, GREY)

    # ToF grid panel
    gx, gy, cell = 670, 30, 36
    _text(canvas, "ToF 8x8 (G=floor, ^=overhead)", gx, gy - 8, 0.45, GREY)
    if grid is not None:
        side = grid.side
        classes = out.zone_classes if out else None
        for r in range(side):
            for c in range(side):
                i = r * side + c
                x, y = gx + c * cell, gy + r * cell
                if not grid.valid[i]:
                    col = (50, 50, 50)
                else:
                    dist = min(4.0, grid.dist_m[i])
                    k = dist / 4.0
                    col = (int(40 + 60 * k), int(255 * k), int(255 * (1 - k)))
                cv2.rectangle(canvas, (x, y), (x + cell - 2, y + cell - 2), col, -1)
                if classes is not None:
                    mark = {ZoneClass.GROUND: "G", ZoneClass.OVERHEAD: "^"}.get(classes[i], "")
                    if mark:
                        _text(canvas, mark, x + 12, y + 23, 0.5, (20, 20, 20))
                if grid.valid[i]:
                    _text(canvas, f"{grid.dist_m[i]:.1f}", x + 3, y + 33, 0.3, (20, 20, 20))

    # Sector threats (what the MCU decided) and motors
    ty = gy + 8 * cell + 20
    _text(canvas, "MCU threat  L / C / R", gx, ty, 0.45, GREY)
    for s, lvl in enumerate(mcu.threat):
        x = gx + s * 96
        cv2.rectangle(canvas, (x, ty + 8), (x + 88, ty + 38), THREAT_COLOURS[min(3, lvl)], -1)
        _text(canvas, str(lvl), x + 38, ty + 30, 0.6, (0, 0, 0))
    if motors is not None:
        my = ty + 70
        _text(canvas, "motors (simulated)", gx, my - 12, 0.45, GREY)
        for m, on in enumerate(motors):
            centre = (gx + 40 + m * 200, my + 20)
            cv2.circle(canvas, centre, 18, (0, 0, 255) if on else (60, 60, 60), -1)
            _text(canvas, "L" if m == 0 else "R", centre[0] - 5, centre[1] + 5, 0.5)

    # Status column
    sx0 = 990
    mode = "STANDALONE" if mcu.mode == McuMode.STANDALONE else "normal"
    lines = [
        f"MCU link: {'ok' if mcu.link_ok else 'LOST'}  mode: {mode}",
        f"faults: {', '.join(sorted(out.faults)) if out and out.faults else '-'}",
        *[f"{k}: {v}" for k, v in stats.items()],
    ]
    for i, line in enumerate(lines):
        _text(canvas, line[:38], sx0, 40 + i * 22, 0.45)

    # Hazards
    hy = 500
    _text(canvas, "hazards (sev, range, ttc)", 10, hy + 15, 0.45, GREY)
    if out:
        for i, h in enumerate(sorted(out.hazards, key=lambda z: -z.importance)[:6]):
            rng = f"{h.range_m:.2f}m {h.range_source}" if h.range_m is not None else "?"
            ttc = f"{h.ttc_s:.1f}s" if h.ttc_s is not None else "-"
            name = h.cls or "UNKNOWN"
            row = f"{name} {clock_hour(h.bearing_deg)}h sev{h.severity} {rng} ttc {ttc}"
            _text(
                canvas,
                row,
                10,
                hy + 38 + i * 20,
                0.45,
                THREAT_COLOURS[min(3, h.severity)] if h.severity else WHITE,
            )

    # Cue log
    _text(canvas, "cues", 430, hy + 15, 0.45, GREY)
    for i, line in enumerate(state.cue_log):
        _text(canvas, line, 430, hy + 38 + i * 20, 0.45)

    for i, line in enumerate(state.help_lines):
        _text(canvas, line, 990, 520 + i * 18, 0.4, GREY)
    return canvas
