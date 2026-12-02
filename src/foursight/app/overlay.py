"""Live system dashboard (OpenCV shapes + Pillow text for real fonts).

Layout, 1280x720:
  header  : title, data-source / MCU / link / fault chips
  left    : camera with tracked boxes and the camera-depth inset, below it the hazards
  middle  : 8x8 range grid (turbo colour map, floor/overhead marked), sector threat
            bars and the two motors (as the MCU drives them), and every range method
            for the nearest person side by side (which one is used, and why not the rest)
  right   : timings and the cue log, colour-coded by priority
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from foursight.app.pipeline import TickOutputs
from foursight.contracts import (
    Cue,
    Detection,
    DetectionBatch,
    Hazard,
    McuMode,
    McuStatus,
    RangeGrid,
)
from foursight.perception.depth import DepthMap
from foursight.perception.geometry import clock_hour
from foursight.safety import ZoneClass

Image = npt.NDArray[np.uint8]
Colour = tuple[int, int, int]
W, H = 1280, 720

# Colours are BGR (OpenCV). One palette, used everywhere.
BG: Colour = (21, 17, 15)
CARD: Colour = (34, 28, 24)
TEXT: Colour = (238, 234, 230)
MUTED: Colour = (150, 140, 130)
DARK: Colour = (20, 18, 16)
ACCENT: Colour = (235, 190, 70)
GOOD: Colour = (120, 200, 90)
AMBER: Colour = (40, 185, 245)
ORANGE: Colour = (40, 125, 250)
RED: Colour = (70, 70, 235)
OFF: Colour = (70, 64, 58)
THREAT: list[Colour] = [OFF, AMBER, ORANGE, RED]
PRIORITY: dict[int, Colour] = {0: RED, 1: ORANGE, 2: ACCENT, 3: GOOD}
# Where a range came from, in words a viewer can trust at a glance.
SOURCE_LABEL = {
    "fused": "ToF",
    "tof": "ToF",
    "depth": "depth est.",
    "mono": "size guess",
    "ultra": "ultrasonic",
}
DEPTH_FAR_M = 5.0  # inset colour scale: red = near ... blue = this far or more

FONT_CANDIDATES = {
    "regular": ["C:/Windows/Fonts/segoeui.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"],
    "bold": [
        "C:/Windows/Fonts/segoeuib.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ],
    "mono": [
        "C:/Windows/Fonts/consola.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ],
}


@cache
def _font(kind: str, size: int) -> Any:
    from PIL import ImageFont

    for path in FONT_CANDIDATES[kind]:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size)


@cache
def _turbo_lut() -> tuple[Colour, ...]:
    import cv2

    ramp = np.arange(256, dtype=np.uint8).reshape(1, 256)
    lut = cv2.applyColorMap(ramp, cv2.COLORMAP_TURBO)[0]
    return tuple((int(b), int(g), int(r)) for b, g, r in lut)


def _turbo(k: int) -> Colour:
    """Turbo colour map, k in 0..255 (0 = far / blue, 255 = near / red). Precomputed:
    calling applyColorMap per cell cost 65 ms a frame and halved the decision rate."""
    return _turbo_lut()[max(0, min(255, k))]


@dataclass
class OverlayState:
    cue_log: deque[tuple[str, int, str]] = field(default_factory=lambda: deque(maxlen=12))
    help_lines: tuple[str, ...] = ()


def log_cue(state: OverlayState, t_rel: float, cue: Cue) -> None:
    if cue.kind == "haptic":
        side = {1: "L", 2: "R"}.get(cue.haptic_mask, "L+R")
        label = f"buzz {side} · {cue.text}"
    elif cue.kind == "stop_speech":
        label = "stop speech (imminent)"
    elif cue.kind == "earcon":
        label = f"beep · {cue.text}"
    else:
        label = f"“{cue.text}”"
    state.cue_log.appendleft((f"{t_rel:6.1f}s", cue.priority, label[:46]))


class _Canvas:
    """Shapes drawn immediately with OpenCV; text queued and drawn last with Pillow."""

    def __init__(self) -> None:
        self.img = np.full((H, W, 3), BG, dtype=np.uint8)
        self.texts: list[tuple[int, int, str, int, Colour, str, str]] = []

    def card(self, x: int, y: int, w: int, h: int, title: str = "") -> None:
        import cv2

        r = 10
        for cx, cy in (
            (x + r, y + r),
            (x + w - r, y + r),
            (x + r, y + h - r),
            (x + w - r, y + h - r),
        ):
            cv2.circle(self.img, (cx, cy), r, CARD, -1, cv2.LINE_AA)
        cv2.rectangle(self.img, (x + r, y), (x + w - r, y + h), CARD, -1)
        cv2.rectangle(self.img, (x, y + r), (x + w, y + h - r), CARD, -1)
        if title:
            self.text(x + 14, y + 10, title.upper(), 12, MUTED, "bold")

    def pill(self, x: int, y: int, w: int, h: int, colour: Colour) -> None:
        import cv2

        r = h // 2
        cv2.rectangle(self.img, (x + r, y), (x + w - r, y + h), colour, -1)
        cv2.circle(self.img, (x + r, y + r), r, colour, -1, cv2.LINE_AA)
        cv2.circle(self.img, (x + w - r, y + r), r, colour, -1, cv2.LINE_AA)

    def text(
        self,
        x: int,
        y: int,
        s: str,
        size: int = 14,
        colour: Colour = TEXT,
        kind: str = "regular",
        anchor: str = "la",
    ) -> None:
        self.texts.append((x, y, s, size, colour, kind, anchor))

    def width(self, s: str, size: int, kind: str = "bold") -> int:
        return int(_font(kind, size).getlength(s))

    def finish(self) -> Image:
        from PIL import Image as PILImage
        from PIL import ImageDraw

        pil = PILImage.fromarray(np.ascontiguousarray(self.img[:, :, ::-1]))
        draw = ImageDraw.Draw(pil)
        for x, y, s, size, (b, g, r), kind, anchor in self.texts:
            draw.text((x, y), s, font=_font(kind, size), fill=(r, g, b), anchor=anchor)
        return np.ascontiguousarray(np.asarray(pil)[:, :, ::-1])


def _source(src: str | None) -> str:
    return SOURCE_LABEL.get(src or "", src or "")


def _draw_depth_inset(c: _Canvas, depth: DepthMap, right: int, bottom: int) -> None:
    """Small turbo-coloured picture of the camera-depth estimate, bottom-right."""
    import cv2

    mh, mw = depth.range_m.shape
    iw = 176
    ih = max(1, int(iw * mh / mw))
    x, y = right - iw - 8, bottom - ih - 8
    near = np.clip(255.0 * (1.0 - depth.range_m / DEPTH_FAR_M), 0, 255).astype(np.uint8)
    small = cv2.resize(near, (iw, ih), interpolation=cv2.INTER_AREA)
    ok = cv2.resize(depth.reliable.astype(np.uint8), (iw, ih), interpolation=cv2.INTER_NEAREST)
    inset = cv2.applyColorMap(small, cv2.COLORMAP_TURBO)
    inset[ok == 0] = (66, 58, 52)  # too little texture to judge: unknown, not far or near
    c.img[y : y + ih, x : x + iw] = inset
    cv2.rectangle(c.img, (x - 1, y - 1), (x + iw, y + ih), CARD, 2)
    label = "camera depth · estimate"
    tw = c.width(label, 11) + 12
    c.pill(x, y - 22, tw, 18, CARD)
    c.text(x + 6, y - 20, label, 11, TEXT, "bold")


def _draw_camera(
    c: _Canvas,
    frame: Image | None,
    batch: DetectionBatch | None,
    out: TickOutputs | None,
    depth: DepthMap | None = None,
) -> None:
    import cv2

    x0, y0, cw, ch = 16, 64, 640, 400
    c.card(x0, y0, cw, ch + 40, "camera · detector · tracker")
    area_y = y0 + 34
    if frame is None:
        c.text(x0 + cw // 2, area_y + ch // 2, "no camera", 18, MUTED, anchor="mm")
        return
    fh, fw = frame.shape[:2]
    scale = min((cw - 16) / fw, (ch - 4) / fh)
    dw, dh = int(fw * scale), int(fh * scale)
    ox, oy = x0 + (cw - dw) // 2, area_y + (ch - dh) // 2
    c.img[oy : oy + dh, ox : ox + dw] = cv2.resize(frame, (dw, dh), interpolation=cv2.INTER_AREA)
    if depth is not None:
        _draw_depth_inset(c, depth, ox + dw, oy + dh)
    if batch is None:
        return
    hazards = {h.track_id: h for h in (out.hazards if out else []) if h.track_id is not None}
    for d in batch.detections:
        x1, y1, x2, y2 = (int(v * scale) for v in d.bbox_xyxy)
        p1, p2 = (ox + x1, oy + y1), (ox + x2, oy + y2)
        colour = ACCENT if d.track_id is not None else MUTED
        cv2.rectangle(c.img, p1, p2, colour, 2, cv2.LINE_AA)
        hz = hazards.get(d.track_id) if d.track_id is not None else None
        rng = (
            f" · {hz.range_m:.1f} m {_source(hz.range_source)}"
            if hz and hz.range_m is not None
            else ""
        )
        label = f"{d.cls} · {clock_hour(d.bearing_deg)} o'clock{rng}"
        tw = c.width(label, 12) + 12
        ty = max(oy, p1[1] - 22)
        c.pill(p1[0], ty, tw, 20, colour)
        c.text(p1[0] + 6, ty + 3, label, 12, DARK, "bold")


def _draw_grid(c: _Canvas, grid: RangeGrid | None, out: TickOutputs | None) -> None:
    import cv2

    x0, y0 = 672, 64
    c.card(x0, y0, 300, 330, "range sensor · 8 x 8 zones")
    if grid is None:
        c.text(x0 + 150, y0 + 170, "no range data", 16, MUTED, anchor="mm")
        return
    side = grid.side
    cell = 272 // side
    gx, gy = x0 + 14, y0 + 36
    classes = out.zone_classes if out else None
    for r in range(side):
        for col in range(side):
            i = r * side + col
            x, y = gx + col * cell, gy + r * cell
            cls = classes[i] if classes is not None else ZoneClass.OBSTACLE
            if not grid.valid[i]:
                fill, mark, tone = (46, 40, 36), "", MUTED
            elif cls in (ZoneClass.GROUND, ZoneClass.OVERHEAD):
                fill, tone = (66, 58, 52), MUTED
                mark = "floor" if cls == ZoneClass.GROUND else "over"
            else:
                fill = _turbo(255 - int(255 * min(1.0, grid.dist_m[i] / 4.0)))
                mark, tone = f"{grid.dist_m[i]:.1f}", DARK
            cv2.rectangle(c.img, (x + 1, y + 1), (x + cell - 2, y + cell - 2), fill, -1)
            if mark:
                c.text(x + cell // 2, y + cell // 2, mark, 10, tone, "bold", "mm")
    base = gy + side * cell
    c.text(gx, base + 8, "near", 11, MUTED)
    c.text(gx + side * cell, base + 8, "4 m+", 11, MUTED, anchor="ra")
    span = side * cell - 90
    for k in range(span):
        x = gx + 44 + k
        cv2.line(c.img, (x, base + 13), (x, base + 18), _turbo(255 - int(255 * k / span)), 1)


def _draw_threats(c: _Canvas, mcu: McuStatus, motors: tuple[bool, bool] | None) -> None:
    import cv2

    x0, y0 = 672, 402
    c.card(x0, y0, 300, 190, "safety MCU · threat & motors")
    for s, lvl in enumerate(mcu.threat):
        x, y = x0 + 14 + s * 93, y0 + 36
        level = min(3, lvl)
        cv2.rectangle(c.img, (x, y), (x + 86, y + 54), THREAT[level], -1)
        tone = DARK if level else MUTED
        c.text(x + 43, y + 20, ("—", "low", "mid", "HIGH")[level], 15, tone, "bold", "mm")
        c.text(x + 43, y + 41, ("LEFT", "CENTRE", "RIGHT")[s], 10, tone, "bold", "mm")
    if motors is None:
        c.text(x0 + 150, y0 + 140, "motors driven by the real MCU", 12, MUTED, anchor="mm")
        return
    for m, on in enumerate(motors):
        cx, cy = x0 + 80 + m * 140, y0 + 136
        if on:
            cv2.circle(c.img, (cx, cy), 25, (70, 60, 150), -1, cv2.LINE_AA)
        cv2.circle(c.img, (cx, cy), 18, RED if on else OFF, -1, cv2.LINE_AA)
        c.text(cx, cy, "L" if m == 0 else "R", 14, TEXT, "bold", "mm")
    c.text(x0 + 150, y0 + 174, "vibration motors (simulated MCU)", 11, MUTED, anchor="mm")


def _draw_hazards(c: _Canvas, out: TickOutputs | None) -> None:
    x0, y0 = 16, 512
    c.card(x0, y0, 640, 192, "hazards · fused range · time to contact")
    if not out or not out.hazards:
        c.text(x0 + 14, y0 + 40, "nothing tracked (unknown is not the same as clear)", 13, MUTED)
        return
    cols = (14, 196, 300, 452, 530)
    for k, head in enumerate(("object", "direction", "range", "TTC", "severity")):
        c.text(x0 + cols[k], y0 + 34, head, 11, MUTED, "bold")
    for i, h in enumerate(sorted(out.hazards, key=lambda z: -z.importance)[:6]):
        y = y0 + 54 + i * 22
        src = _source(h.range_source)
        rng = f"{h.range_m:.2f} m · {src}" if h.range_m is not None else "unknown"
        ttc = f"{h.ttc_s:.1f} s" if h.ttc_s is not None else "—"
        colour = THREAT[min(3, h.severity)] if h.severity else TEXT
        kind = "bold" if h.severity else "regular"
        c.text(x0 + cols[0], y, h.cls or "unknown obstacle", 14, colour, kind)
        c.text(x0 + cols[1], y, f"{clock_hour(h.bearing_deg)} o'clock", 14)
        c.text(x0 + cols[2], y, rng, 14)
        c.text(x0 + cols[3], y, ttc, 14)
        c.text(x0 + cols[4], y, "●" * h.severity or "·", 14, colour)


def nearest_person(
    batch: DetectionBatch | None, out: TickOutputs | None
) -> tuple[Detection, Hazard | None] | None:
    """The person the range panel explains: the nearest by fused range, else the biggest."""
    persons = [d for d in (batch.detections if batch else ()) if d.cls == "person"]
    if not persons:
        return None
    by_track = {h.track_id: h for h in (out.hazards if out else []) if h.track_id is not None}

    def hazard_of(d: Detection) -> Hazard | None:
        return by_track.get(d.track_id) if d.track_id is not None else None

    def key(d: Detection) -> tuple[float, float]:
        h = hazard_of(d)
        x1, y1, x2, y2 = d.bbox_xyxy
        return (h.range_m if h and h.range_m is not None else 99.0, -(x2 - x1) * (y2 - y1))

    d = min(persons, key=key)
    return d, hazard_of(d)


def range_rows(
    d: Detection, hz: Hazard | None, depth_note: str, simulated_tof: bool
) -> list[tuple[str, str, str, bool]]:
    """(method, reading, why, used) for every way the system can range this person."""
    used = hz.range_source if hz else None
    rows: list[tuple[str, str, str, bool]] = []
    if used == "fused" and hz is not None and hz.range_m is not None:
        rows.append(("ToF zones", f"{hz.range_m:.2f} m", "measured", True))
    else:
        why = "simulated room" if simulated_tof else "no zone on it"
        rows.append(("ToF zones", "—", why, False))
    if d.depth_range_m is not None:
        why = {"depth": "estimate", "mono": "ignored: >1.4x size"}.get(used or "", "")
        rows.append(("camera depth", f"{d.depth_range_m:.2f} m", why, used == "depth"))
    else:
        why = "frame dropped" if depth_note.startswith("size check") else "no reading"
        rows.append(("camera depth", "—", why, False))
    size_used = used == "mono" and d.mono_range_m is not None
    for name, v in (("size · height", d.size_height_m), ("size · width", d.size_width_m)):
        if v is None:
            rows.append((name, "—", "", False))
            continue
        this = size_used and d.mono_range_m == v
        why = "guess" if this else ("not whole body" if name.endswith("height") else "")
        rows.append((name, f"{v:.2f} m", why, this))
    return rows


def _draw_ranges(
    c: _Canvas,
    batch: DetectionBatch | None,
    out: TickOutputs | None,
    depth_note: str,
    simulated_tof: bool,
) -> None:
    x0, y0 = 672, 600
    c.card(x0, y0, 300, 104, "range methods · nearest person")
    found = nearest_person(batch, out)
    if found is None:
        c.text(x0 + 14, y0 + 42, "no person in view", 12, MUTED)
        return
    for i, (name, value, why, used) in enumerate(range_rows(*found, depth_note, simulated_tof)):
        y = y0 + 30 + i * 17
        tone = GOOD if used else TEXT
        c.text(x0 + 14, y, ("▶ " if used else "  ") + name, 12, tone, "bold" if used else "regular")
        c.text(x0 + 186, y, value, 12, tone, "mono", "ra")
        c.text(x0 + 196, y, why[:17], 11, GOOD if used else MUTED)


def _draw_side(c: _Canvas, stats: dict[str, str], state: OverlayState) -> None:
    import cv2

    x0 = 988
    c.card(x0, 64, 276, 230, "timing & link")
    for i, (k, v) in enumerate(stats.items()):
        y = 100 + i * 21
        room = 248 - c.width(k, 12, "regular") - 12
        while len(v) > 4 and c.width(v, 12, "mono") > room:
            v = "…" + v[2:]  # keep the informative end (file name, numbers)
        c.text(x0 + 14, y, k, 12, MUTED)
        c.text(x0 + 262, y, v, 12, TEXT, "mono", "ra")
    c.card(x0, 302, 276, 300, "what the user hears & feels")
    for i, (t, prio, label) in enumerate(list(state.cue_log)[:11]):
        y = 338 + i * 23
        cv2.circle(c.img, (x0 + 20, y + 8), 5, PRIORITY.get(prio, MUTED), -1, cv2.LINE_AA)
        c.text(x0 + 32, y, t, 11, MUTED, "mono")
        c.text(x0 + 84, y, label[:34], 11, TEXT)
    c.card(x0, 610, 276, 94, "keys")
    for i, line in enumerate(state.help_lines[:4]):
        c.text(x0 + 14, 640 + i * 15, line, 11, MUTED)


def draw(
    frame: Image | None,
    batch: DetectionBatch | None,
    grid: RangeGrid | None,
    out: TickOutputs | None,
    mcu: McuStatus,
    motors: tuple[bool, bool] | None,
    stats: dict[str, str],
    state: OverlayState,
    depth: DepthMap | None = None,
    depth_note: str = "",
) -> Image:
    c = _Canvas()
    c.text(16, 14, "4SIGHT", 22, TEXT, "bold")
    c.text(106, 21, "assistive glasses · live system view", 14, MUTED)
    simulated = stats.get("data", "") == "SIMULATED"
    standalone = mcu.mode == McuMode.STANDALONE
    chips: list[tuple[str, Colour]] = [
        ("SIMULATED MCU" if simulated else "REAL MCU", AMBER if simulated else GOOD),
        ("STANDALONE" if standalone else "MCU NORMAL", ORANGE if standalone else GOOD),
        ("LINK OK" if mcu.link_ok else "LINK LOST", GOOD if mcu.link_ok else RED),
        *((f.replace("_", " ").upper(), RED) for f in sorted(out.faults if out else ())),
    ]
    x = W - 16
    for label, colour in reversed(chips):
        w = c.width(label, 12) + 22
        x -= w + 8
        c.pill(x, 17, w, 24, colour)
        c.text(x + 11, 21, label, 12, DARK, "bold")
    _draw_camera(c, frame, batch, out, depth)
    _draw_hazards(c, out)
    _draw_grid(c, grid, out)
    _draw_threats(c, mcu, motors)
    _draw_ranges(c, batch, out, depth_note, simulated)
    _draw_side(c, {k: v for k, v in stats.items() if k != "data"}, state)
    return c.finish()
