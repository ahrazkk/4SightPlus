"""The arbiter decides what the user hears and feels, and when. (Design section 9.6.)

Priorities:
  P0 imminent        haptic command to the MCU now; stops any speech
  P1 approaching     earcon panned toward the hazard, interval shrinks with distance;
                     fault announcements also run at P1
  P2 new object      speech, announce each track once (re-announce on big change)
  P3 on request      button: the top 3 objects, built fresh when the channel frees

Hard rules:
  - At most one speech start every 2 s, for any input (N6). Property-tested.
  - Never "clear", "safe" or "nothing" (S4). No hazards on request -> a neutral tone.
  - Stale speech expires: proactive cues live 1 s, a button request waits at most 4 s.
  - One earcon stream at a time: only the most important approaching hazard beeps.
  - Mute (button B) silences proactive speech only. Haptics, faults and answers to
    an explicit button press still get through.

Everything is a pure function of the inputs and t, so replays are deterministic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from foursight.contracts import ButtonEvent, ButtonId, ButtonPress, Cue, Hazard
from foursight.decide.cues import (
    FAULT_TEXT,
    assert_no_reassurance,
    clip_id,
    estimate_speech_s,
    hazard_phrase,
    scrub_reassurance,
)
from foursight.devices.protocol import HapticPattern

PROACTIVE_CLASSES = frozenset({"person", "bicycle", "car", "motorcycle", "bus", "truck", "dog"})
VEHICLES = frozenset({"car", "bus", "truck", "motorcycle", "bicycle"})


@dataclass(frozen=True)
class ArbiterConfig:
    speech_min_gap_s: float = 2.0  # N6
    proactive_expiry_s: float = 1.0
    request_wait_s: float = 4.0
    reannounce_after_s: float = 10.0
    reannounce_bearing_deg: float = 30.0
    same_object_deg: float = 20.0  # same class within this bearing = same object, new ID or not
    proactive_max_range_m: float = 5.0
    earcon_min_severity: int = 2
    imminent_range_m: float = 0.5
    imminent_ttc_s: float = 1.0
    ahead_deg: float = 15.0
    haptic_refresh_s: float = 0.3
    haptic_duration_ms: int = 400
    mute_s: float = 60.0
    top_n: int = 3


@dataclass
class _Announced:
    t: float
    range_m: float | None
    bearing_deg: float
    cls: str | None = None


@dataclass
class ArbiterState:
    last_speech_start: float = -math.inf
    speech_busy_until: float = -math.inf
    muted_until: float = -math.inf
    request_pending_since: float | None = None
    announced: dict[str, _Announced] = field(default_factory=dict)
    next_earcon_t: float = -math.inf
    last_haptic: dict[str, float] = field(default_factory=dict)
    active_faults: set[str] = field(default_factory=set)
    fault_queue: list[str] = field(default_factory=list)
    describe_requested: bool = False  # read and cleared by the pipeline each tick
    free_text: tuple[float, str] | None = None  # (since, text): describe reply or prompt


def earcon_name(cls: str | None) -> str:
    if cls in VEHICLES:
        return "vehicle"
    if cls in ("person", "dog"):
        return "person"
    return "obstacle"


def pan_for(bearing_deg: float) -> float:
    return max(-1.0, min(1.0, bearing_deg / 45.0))


def haptic_mask_for(bearing_deg: float) -> int:
    if bearing_deg < -10.0:
        return 0b01
    if bearing_deg > 10.0:
        return 0b10
    return 0b11


class Arbiter:
    def __init__(self, cfg: ArbiterConfig | None = None) -> None:
        self.cfg = cfg or ArbiterConfig()
        self.s = ArbiterState()

    # --------------------------------------------------------------------- helpers
    def muted(self, t: float) -> bool:
        return t < self.s.muted_until

    def _speech_free(self, t: float) -> bool:
        return (
            t >= self.s.speech_busy_until
            and t - self.s.last_speech_start >= self.cfg.speech_min_gap_s
        )

    def _speech(
        self,
        t: float,
        priority: int,
        text: str,
        clips: tuple[str, ...],
        reason: str,
        pan: float = 0.0,
        source_t: float | None = None,
    ) -> Cue:
        assert_no_reassurance(text)
        dur = estimate_speech_s(text)
        self.s.last_speech_start = t
        self.s.speech_busy_until = t + dur
        return Cue(
            priority=priority,
            kind="speech",
            created=t,
            expires=t + self.cfg.proactive_expiry_s,
            text=text,
            clips=clips,
            pan=pan,
            reason=reason,
            est_duration_s=dur,
            source_t_capture=source_t,
        )

    # --------------------------------------------------------------------- main step
    def step(
        self,
        t: float,
        hazards: list[Hazard],
        buttons: list[ButtonPress],
        faults: set[str],
        source_t_capture: float | None = None,
        describe_available: bool = False,
        free_text: str | None = None,
    ) -> list[Cue]:
        cfg, s = self.cfg, self.s
        if free_text:
            s.free_text = (t, free_text)
        cues: list[Cue] = []

        # Buttons
        for b in buttons:
            if b.button == ButtonId.B and b.event == ButtonEvent.SHORT:
                if self.muted(t):
                    s.muted_until = -math.inf
                    cues.append(Cue(3, "earcon", t, t + 0.5, text="unmute", reason="button B"))
                else:
                    s.muted_until = t + cfg.mute_s
                    cues.append(Cue(3, "earcon", t, t + 0.5, text="mute", reason="button B"))
            elif b.button == ButtonId.A and b.event == ButtonEvent.SHORT:
                s.request_pending_since = t
            elif b.button == ButtonId.A and b.event == ButtonEvent.LONG:
                if describe_available:
                    # F8: the runtime grabs a frame and asks the cloud; acknowledge now so
                    # the user knows the press registered while the answer is on its way.
                    s.describe_requested = True
                    cues.append(Cue(3, "earcon", t, t + 0.5, text="unmute", reason="describe"))
                else:
                    s.fault_queue.append("description_unavailable")

        # Faults: announce each one once at onset (S3), queued ahead of P2/P3.
        for f in sorted(faults - s.active_faults):
            s.fault_queue.append(f)
        s.active_faults = set(faults)

        # P0: imminent. Haptic for camera-assisted hazards (the MCU already owns pure-ToF
        # ones), and stop any speech for all of them.
        imminent = [h for h in hazards if self._is_imminent(h)]
        if imminent:
            if t < s.speech_busy_until:
                s.speech_busy_until = t
                cues.append(Cue(0, "stop_speech", t, t + 0.2, reason="imminent hazard"))
            for h in imminent:
                if h.range_source == "tof":
                    continue
                if t - s.last_haptic.get(h.key, -math.inf) >= cfg.haptic_refresh_s:
                    s.last_haptic[h.key] = t
                    cues.append(
                        Cue(
                            priority=0,
                            kind="haptic",
                            created=t,
                            expires=t + 0.2,
                            text=f"imminent {h.cls or 'obstacle'}",
                            haptic_mask=haptic_mask_for(h.bearing_deg),
                            haptic_pattern=int(HapticPattern.CONTINUOUS),
                            reason=f"{h.key} range={h.range_m} ttc={h.ttc_s}",
                            source_t_capture=source_t_capture,
                            meta={"duration_ms": cfg.haptic_duration_ms},
                        )
                    )

        # P1: one earcon stream for the most important approaching hazard.
        approaching = [h for h in hazards if h.severity >= cfg.earcon_min_severity]
        if approaching and t >= s.next_earcon_t:
            h = max(approaching, key=lambda x: (x.severity, x.importance))
            rng = h.range_m if h.range_m is not None else 2.0
            interval = min(1.5, max(0.3, 0.25 + 0.45 * rng))
            s.next_earcon_t = t + interval
            cues.append(
                Cue(
                    priority=1,
                    kind="earcon",
                    created=t,
                    expires=t + 0.3,
                    text=earcon_name(h.cls),
                    pan=pan_for(h.bearing_deg),
                    reason=f"{h.key} sev={h.severity} range={rng:.2f}",
                    source_t_capture=source_t_capture,
                )
            )

        # Speech channel: faults first, then a pending button request, then P2.
        if self._speech_free(t):
            cue = self._next_speech(t, hazards, source_t_capture)
            if cue is not None:
                cues.append(cue)

        # Expire a button request that waited too long (stale answers are worse).
        if s.request_pending_since is not None and t - s.request_pending_since > cfg.request_wait_s:
            s.request_pending_since = None
        return cues

    def _is_imminent(self, h: Hazard) -> bool:
        cfg = self.cfg
        if h.range_m is None:
            return False
        ahead = abs(h.bearing_deg) <= cfg.ahead_deg
        if ahead and h.range_m < cfg.imminent_range_m:
            return True
        return h.ttc_s is not None and h.ttc_s < cfg.imminent_ttc_s and h.severity >= 2

    def _next_speech(self, t: float, hazards: list[Hazard], source_t: float | None) -> Cue | None:
        cfg, s = self.cfg, self.s
        if s.fault_queue:
            f = s.fault_queue.pop(0)
            text = FAULT_TEXT.get(f, f.replace("_", " "))
            return self._speech(t, 1, text, (clip_id(text),), f"fault {f}")

        if s.free_text is not None:
            since, raw = s.free_text
            s.free_text = None
            text = scrub_reassurance(raw)
            if text and t - since <= 10.0:
                # Live TTS (no clips): only the describe reply and consent prompt use this.
                return self._speech(t, 3, text, (), "describe")

        if s.request_pending_since is not None:
            s.request_pending_since = None
            ranked = sorted(hazards, key=lambda h: -h.importance)[: cfg.top_n]
            if not ranked:
                # S4: no words that could sound like "all clear". A neutral tone instead.
                return Cue(3, "earcon", t, t + 0.5, text="none", reason="request, no hazards")
            phrases = [hazard_phrase(h) for h in ranked]
            text = "; ".join(p[0] for p in phrases)
            clips = tuple(c for p in phrases for c in p[1])
            for h in ranked:
                s.announced[h.key] = _Announced(t, h.range_m, h.bearing_deg, h.cls)
            cue = self._speech(t, 3, text, clips, "button A", pan_for(ranked[0].bearing_deg) / 2)
            return cue

        if self.muted(t):
            return None
        for k in [k for k, a in s.announced.items() if t - a.t > 60.0]:
            del s.announced[k]  # bounded memory
        best: Hazard | None = None
        for h in hazards:
            if h.track_id is None or not self._worth_announcing(h, t):
                continue
            if best is None or h.importance > best.importance:
                best = h
        if best is None:
            return None
        text, clips = hazard_phrase(best)
        s.announced[best.key] = _Announced(t, best.range_m, best.bearing_deg, best.cls)
        return self._speech(
            t, 2, text, clips, f"new {best.key}", pan_for(best.bearing_deg) / 2, source_t
        )

    def _worth_announcing(self, h: Hazard, t: float) -> bool:
        cfg = self.cfg
        if h.cls is None:
            return False  # unknown obstacles get earcons and haptics, not speech
        if h.cls not in PROACTIVE_CLASSES and h.severity < 2:
            return False
        if h.range_m is not None and h.range_m > cfg.proactive_max_range_m:
            return False
        prev = self.s.announced.get(h.key) or self._same_object(h, t)
        if prev is None:
            return True
        if h.range_m is not None and prev.range_m is not None and h.range_m <= prev.range_m / 2:
            return True
        if abs(h.bearing_deg - prev.bearing_deg) > cfg.reannounce_bearing_deg:
            return True
        # Time alone is not news: a person sitting still is not re-announced every 10 s.
        # Only something still approaching (it has a TTC) earns a reminder.
        return t - prev.t >= cfg.reannounce_after_s and h.ttc_s is not None

    def _same_object(self, h: Hazard, t: float) -> _Announced | None:
        """A recent announcement of the same class in about the same direction.

        Trackers lose IDs (camera stalls, occlusion, a missed frame or two). Without this,
        a lost-and-found track is "new" and gets announced again. Measured on the laptop
        webcam: a 1.98 s camera stall caused exactly that (2026-12-02).
        """
        best: _Announced | None = None
        for a in self.s.announced.values():
            if (
                a.cls == h.cls
                and abs(a.bearing_deg - h.bearing_deg) <= self.cfg.same_object_deg
                and t - a.t < self.cfg.reannounce_after_s
                and (best is None or a.t > best.t)
            ):
                best = a
        return best
