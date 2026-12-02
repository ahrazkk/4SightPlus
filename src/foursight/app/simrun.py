"""Run the whole system in virtual time: world -> virtual MCU -> protocol bytes ->
host decoder -> synthetic camera -> tracker -> pipeline -> cues.

No threads and no wall clock, so a scenario produces the same result every run.
This drives the scenario tests and `foursight sim --headless`. Every number it
produces is SIMULATED and must be labelled that way.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from foursight.app.pipeline import DecisionPipeline, TickInputs, TickOutputs
from foursight.app.recorder import Recorder
from foursight.config import AppConfig
from foursight.contracts import (
    ButtonEvent,
    ButtonId,
    Cue,
    DepthGrid,
    DetectionBatch,
    McuMode,
)
from foursight.devices.mcu_link import McuStateTracker, SimMcuLink
from foursight.devices.protocol import HapticCmdMsg, HostHbMsg
from foursight.perception.enrich import enrich
from foursight.perception.geometry import CameraIntrinsics
from foursight.perception.tracker import IouTracker
from foursight.sim.scenarios import SCENARIOS
from foursight.sim.virtual_mcu import VirtualMcu

T0 = 1000.0  # virtual host clock start, seconds


def haptic_msg(cue: Cue) -> HapticCmdMsg:
    dur = cue.meta.get("duration_ms", 400)
    return HapticCmdMsg(
        cue.haptic_mask, cue.haptic_pattern, 255, dur if isinstance(dur, int) else 400
    )


@dataclass(frozen=True)
class SimEvent:
    t: float  # seconds after start
    what: str  # "press_a", "long_a", "press_b", "host_crash", "host_back", "tof_fault", "tof_ok"


@dataclass
class SimResult:
    cues: list[tuple[float, Cue]] = field(default_factory=list)  # (t since start, cue)
    mcu_threat: list[tuple[float, tuple[int, int, int]]] = field(default_factory=list)
    mcu_mode: list[tuple[float, McuMode]] = field(default_factory=list)
    motors: list[tuple[float, bool, bool]] = field(default_factory=list)
    ticks: list[TickOutputs] = field(default_factory=list)
    user_to_obstacle_m: list[tuple[float, float]] = field(default_factory=list)
    link_frames: int = 0
    link_bad: int = 0
    link_gaps: int = 0

    def speech(self) -> list[tuple[float, Cue]]:
        return [(t, c) for t, c in self.cues if c.kind == "speech"]

    def first(self, pred: str) -> float | None:
        for t, c in self.cues:
            if pred in c.text:
                return t
        return None


def run_sim(
    cfg: AppConfig,
    scenario: str,
    duration_s: float,
    *,
    seed: int = 1,
    events: tuple[SimEvent, ...] = (),
    recorder: Recorder | None = None,
    inference_delay_s: float = 0.05,
    camera_fps: float = 15.0,
    noisy: bool = True,
    keep_ticks: bool = False,
    depth_oracle: bool = False,
    depth_delay_s: float = 0.2,
) -> SimResult:
    """depth_oracle adds a perfect camera-depth grid every camera frame, delivered
    depth_delay_s late (the real model takes ~0.2 s on a laptop CPU)."""
    world = SCENARIOS[scenario](seed)
    mcu = VirtualMcu(world, cfg.safety, noisy=noisy)
    link = SimMcuLink(mcu)
    state = McuStateTracker()
    pipe = DecisionPipeline(cfg)
    tracker = IouTracker()
    intr = CameraIntrinsics.from_hfov(cfg.camera.width, cfg.camera.height, cfg.camera.hfov_deg)
    res = SimResult()
    if recorder:
        recorder.meta(cfg, mode="sim", scenario=scenario, seed=seed, simulated=True)

    step = 0.005
    tick_period = 1.0 / cfg.decision_hz
    cam_period = 1.0 / camera_fps
    next_tick, next_cam = 0.0, 0.0
    pending: list[tuple[float, DetectionBatch]] = []
    latest_batch: DetectionBatch | None = None
    pending_depth: list[tuple[float, DepthGrid]] = []
    latest_depth: DepthGrid | None = None
    frame_id = 0
    host_alive = True
    todo = sorted(events, key=lambda e: e.t)
    last_mode: McuMode | None = None

    for i in range(round(duration_s / step) + 1):
        rel = i * step
        t = T0 + rel
        while todo and todo[0].t <= rel:
            ev = todo.pop(0)
            if ev.what == "press_a":
                mcu.press(int(ButtonId.A), int(ButtonEvent.SHORT))
            elif ev.what == "long_a":
                mcu.press(int(ButtonId.A), int(ButtonEvent.LONG))
            elif ev.what == "press_b":
                mcu.press(int(ButtonId.B), int(ButtonEvent.SHORT))
            elif ev.what == "host_crash":
                host_alive = False
                link.host_alive = False
            elif ev.what == "host_back":
                host_alive = True
                link.host_alive = True
            elif ev.what == "tof_fault":
                mcu.tof_fault_injected = True
            elif ev.what == "tof_ok":
                mcu.tof_fault_injected = False

        link.pump(t)
        left, right = mcu.motors()
        res.motors.append((rel, left, right))
        if mcu.mode != last_mode:
            res.mcu_mode.append((rel, mcu.mode))
            last_mode = mcu.mode

        if rel >= next_cam:
            next_cam += cam_period
            _, oracle = world.render_camera(intr, cfg.safety.mount_tilt_deg)
            tracked = tracker.update(oracle, t)
            dets = enrich(tracked, t, intr)
            batch = DetectionBatch(
                frame_id,
                t,
                t,
                t + inference_delay_s,
                t + inference_delay_s,
                dets,
                (intr.width, intr.height),
            )
            if depth_oracle:
                d = cfg.depth
                grid = world.depth_grid(
                    intr, cfg.safety.mount_tilt_deg, d.grid_cols, d.grid_rows, t, frame_id
                )
                pending_depth.append((t + depth_delay_s, grid))
            frame_id += 1
            pending.append((t + inference_delay_s, batch))
        while pending and pending[0][0] <= t:
            latest_batch = pending.pop(0)[1]
        while pending_depth and pending_depth[0][0] <= t:
            latest_depth = pending_depth.pop(0)[1]

        if rel >= next_tick:
            next_tick += tick_period
            buttons = state.update(link.poll())
            if not host_alive:
                continue  # the host has "crashed": it neither thinks nor speaks
            inp = TickInputs(
                t=t,
                grid=state.range,
                pitch_deg=state.imu.pitch_deg if state.imu else 0.0,
                detections=latest_batch,
                buttons=tuple(buttons),
                mcu=state.status(t),
                camera_enabled=True,
                camera_ok=True,
                depth=latest_depth,
            )
            out = pipe.step(inp)
            if keep_ticks:
                res.ticks.append(out)
            if recorder:
                recorder.tick(inp, out)
            link.send(HostHbMsg(int((t - T0) * 1000) & 0xFFFFFFFF))
            for cue in out.cues:
                res.cues.append((rel, cue))
                if cue.kind == "haptic":
                    link.send(haptic_msg(cue))
            res.mcu_threat.append((rel, state.threat))
            if world.obstacles:
                nearest = min(o.y_m - o.depth_m / 2 - world.user_y for o in world.obstacles)
                res.user_to_obstacle_m.append((rel, nearest))

    res.link_frames = link.stats.frames
    res.link_bad = link.stats.bad_frames
    res.link_gaps = link.stats.seq_gaps
    return res
