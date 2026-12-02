"""The decision pipeline: one deterministic step per tick.

    inputs (latest range grid, latest detections, buttons, MCU status)
      -> fault detection -> fusion -> hazard scoring -> arbiter -> cues

No clocks, no threads, no I/O in here. The live runtime, the replay tool and the
scenario tests all drive this same class, which is why a recorded session replays
to the exact same decisions.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from foursight.config import AppConfig
from foursight.contracts import (
    ButtonPress,
    Cue,
    DepthGrid,
    Detection,
    DetectionBatch,
    Fault,
    Hazard,
    McuStatus,
    RangeGrid,
)
from foursight.decide.arbiter import Arbiter
from foursight.fusion.fuse import Observation, depth_classes, fuse, grid_classes
from foursight.fusion.hazards import HazardTracker
from foursight.safety import ZoneClass


@dataclass(frozen=True)
class TickInputs:
    t: float
    grid: RangeGrid | None
    pitch_deg: float
    detections: DetectionBatch | None
    buttons: tuple[ButtonPress, ...]
    mcu: McuStatus
    camera_enabled: bool
    camera_ok: bool
    describe_available: bool = False
    free_text: str | None = None  # a describe-mode reply (or consent prompt) to speak
    depth: DepthGrid | None = None  # newest camera-depth grid (an estimate)


@dataclass
class TickOutputs:
    t: float
    faults: set[str]
    observations: list[Observation]
    hazards: list[Hazard]
    cues: list[Cue]
    zone_classes: tuple[ZoneClass, ...] | None
    decide_ms: float = 0.0
    depth_classes: tuple[ZoneClass, ...] | None = None
    describe_requested: bool = False
    notes: dict[str, object] = field(default_factory=dict)


class DecisionPipeline:
    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        self.hazards = HazardTracker(cfg.hazards)
        self.arbiter = Arbiter(cfg.arbiter)
        self._last_uptime: int | None = None
        self._restart_until = 0.0
        self._start_t: float | None = None
        self.depth_mode = cfg.depth_mode()

    STARTUP_GRACE_S = 3.0  # the ToF firmware upload alone takes ~1-2 s at boot

    def faults(self, inp: TickInputs) -> set[str]:
        """S3: failures are announced, never silent."""
        out: set[str] = set()
        if self._start_t is None:
            self._start_t = inp.t
        if inp.t - self._start_t < self.STARTUP_GRACE_S:
            return out
        if not inp.mcu.link_ok:
            out.add("link_lost")
        else:
            if self._last_uptime is not None and inp.mcu.uptime_ms + 1000 < self._last_uptime:
                self._restart_until = inp.t + 3.0  # MCU rebooted (watchdog or power)
            self._last_uptime = inp.mcu.uptime_ms
            grid_stale = inp.grid is None or inp.t - inp.grid.t > 0.2
            if inp.mcu.has(Fault.TOF_STALE) or grid_stale:
                out.add("range_fault")
        if inp.t < self._restart_until:
            out.add("mcu_restart")
        if inp.camera_enabled and not inp.camera_ok:
            out.add("camera_fault")
        return out

    def step(self, inp: TickInputs) -> TickOutputs:
        t0 = time.perf_counter()
        faults = self.faults(inp)
        fresh = inp.grid is not None and inp.t - inp.grid.t <= 0.2 and inp.mcu.link_ok
        grid = inp.grid if fresh and "range_fault" not in faults else None
        classes = grid_classes(grid, inp.pitch_deg, self.cfg.safety) if grid else None

        dets: tuple[Detection, ...] = ()
        source_t: float | None = None
        batch = inp.detections
        if batch is not None and inp.t - batch.t_capture <= self.cfg.detection_max_age_s:
            dets = batch.detections
            source_t = batch.t_capture

        depth = inp.depth
        if depth is not None and inp.t - depth.t > self.cfg.depth.max_age_s:
            depth = None
        dclasses = None
        if depth is not None:
            fc = self.cfg.fusion
            dclasses = depth_classes(
                depth, inp.pitch_deg, self.cfg.safety, fc.depth_ground_tol, fc.depth_max_m
            )
        observations = fuse(
            dets, grid, classes, inp.t, self.cfg.fusion, depth, dclasses, self.depth_mode
        )
        hazards = self.hazards.update(observations, inp.t)
        cues = self.arbiter.step(
            inp.t,
            hazards,
            list(inp.buttons),
            faults,
            source_t,
            describe_available=inp.describe_available,
            free_text=inp.free_text,
        )
        describe_requested = self.arbiter.s.describe_requested
        self.arbiter.s.describe_requested = False
        return TickOutputs(
            t=inp.t,
            faults=faults,
            observations=observations,
            hazards=hazards,
            cues=cues,
            zone_classes=classes,
            decide_ms=(time.perf_counter() - t0) * 1000.0,
            depth_classes=dclasses,
            describe_requested=describe_requested,
        )
