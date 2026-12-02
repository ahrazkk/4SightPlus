"""Hazard scoring: range history -> closing speed and TTC -> severity with hysteresis.

Hysteresis is what stops alerts flickering when an object sits right on a
threshold: severity 2 is entered at 1.5 m but only left again beyond 1.8 m.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

from foursight.contracts import Hazard
from foursight.fusion.fuse import Observation

CLASS_WEIGHT: dict[str | None, float] = {
    "car": 3.0,
    "bus": 3.0,
    "truck": 3.0,
    "motorcycle": 3.0,
    "bicycle": 2.5,
    "person": 2.0,
    "dog": 2.0,
    None: 1.5,  # unknown obstacle
}
DEFAULT_WEIGHT = 1.0  # furniture, signs, hydrants


@dataclass(frozen=True)
class HazardConfig:
    sev3_m: float = 0.8
    sev2_m: float = 1.5
    sev1_m: float = 2.3
    hyst_m: float = 0.3  # 1.5 m in, 1.8 m out
    ttc_sev3_s: float = 1.0
    min_closing_m_s: float = 0.25
    corridor_half_width_m: float = 0.6  # lateral offset beyond which you would walk past
    history_s: float = 0.8
    forget_s: float = 1.0


@dataclass
class _KeyState:
    severity: int = 0
    hist: deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=32))
    last_seen: float = 0.0
    source: str | None = None  # range source of the samples in hist


def closing_speed(hist: deque[tuple[float, float]], t: float, window_s: float) -> float | None:
    """Least-squares slope of range over the last window_s. + = getting closer."""
    pts = [(ti, r) for ti, r in hist if t - ti <= window_s]
    if len(pts) < 3:
        return None
    n = len(pts)
    mt = sum(p[0] for p in pts) / n
    mr = sum(p[1] for p in pts) / n
    var = sum((p[0] - mt) ** 2 for p in pts)
    if var < 1e-6:
        return None
    slope = sum((p[0] - mt) * (p[1] - mr) for p in pts) / var
    return -slope


def raw_severity(range_m: float, ttc_s: float | None, cfg: HazardConfig) -> int:
    if range_m < cfg.sev3_m or (ttc_s is not None and ttc_s < cfg.ttc_sev3_s):
        return 3
    if range_m < cfg.sev2_m:
        return 2
    if range_m < cfg.sev1_m:
        return 1
    return 0


def importance(cls: str | None, range_m: float | None, bearing_deg: float, severity: int) -> float:
    """Ranking for what to say first: class weight x nearness x centrality, plus severity."""
    weight = CLASS_WEIGHT.get(cls, DEFAULT_WEIGHT)
    near = 1.0 / (1.0 + range_m) if range_m is not None else 0.15
    centre = max(0.2, math.cos(math.radians(bearing_deg)))
    return weight * near * centre + 0.5 * severity


class HazardTracker:
    def __init__(self, cfg: HazardConfig | None = None) -> None:
        self.cfg = cfg or HazardConfig()
        self._state: dict[str, _KeyState] = {}

    def update(self, observations: list[Observation], t: float) -> list[Hazard]:
        cfg = self.cfg
        hazards: list[Hazard] = []
        for ob in observations:
            st = self._state.setdefault(ob.key, _KeyState())
            st.last_seen = t
            ttc: float | None = None
            severity = 0
            if ob.range_m is not None:
                if ob.source != st.source:
                    # Different sensors disagree by tens of cm (a size guess vs camera
                    # depth vs ToF). Mixing them in one history reads that jump as
                    # motion: a fake approach and a false TTC. Start the history over.
                    st.hist.clear()
                    st.source = ob.source
                if not st.hist or ob.t > st.hist[-1][0]:  # one sample per measurement
                    st.hist.append((ob.t, ob.range_m))
                v = closing_speed(st.hist, t, cfg.history_s)
                if v is not None and v >= cfg.min_closing_m_s:
                    ttc = ob.range_m / v
                raw = raw_severity(ob.range_m, ttc, cfg)
                if raw >= st.severity:
                    severity = raw
                else:  # de-escalate only once clear of the threshold by hyst_m
                    eased = raw_severity(ob.range_m - cfg.hyst_m, None, cfg)
                    severity = max(raw, min(st.severity, eased))
                st.severity = severity
                lateral = abs(ob.range_m * math.sin(math.radians(ob.bearing_deg)))
                if lateral > cfg.corridor_half_width_m:
                    severity = max(0, severity - 1)  # off to the side: you would walk past it
            hazards.append(
                Hazard(
                    key=ob.key,
                    t=t,
                    bearing_deg=ob.bearing_deg,
                    range_m=ob.range_m,
                    range_source=ob.source,
                    ttc_s=ttc,
                    cls=ob.cls,
                    severity=severity,
                    track_id=ob.track_id,
                    importance=importance(ob.cls, ob.range_m, ob.bearing_deg, severity),
                )
            )
        for key in [k for k, s in self._state.items() if t - s.last_seen > cfg.forget_s]:
            del self._state[key]
        return hazards
