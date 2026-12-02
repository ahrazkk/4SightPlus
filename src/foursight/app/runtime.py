"""Live runtime: threads, latest-value slots, the 20 Hz decision loop, overlay and keys.

    camera thread     grabs frames, overwrites a slot (never queues)
    inference thread  newest frame -> detector -> tracker -> geometry -> slot
    MCU link thread   bytes -> frames (real USB serial, or the virtual MCU)
    audio callback    mixes speech and earcons
    main thread       20 Hz: fuse -> hazards -> arbiter -> cues; overlay; keys

Threads are fine here because OpenCV and the inference runtimes release the GIL
while they compute. If measurement shows otherwise, inference moves to a process.
"""

from __future__ import annotations

import statistics
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

from foursight.app.overlay import OverlayState, draw, log_cue
from foursight.app.pipeline import DecisionPipeline, TickInputs, TickOutputs
from foursight.app.recorder import Recorder
from foursight.app.simrun import haptic_msg
from foursight.clock import now
from foursight.config import AppConfig
from foursight.contracts import (
    ButtonEvent,
    ButtonId,
    ButtonPress,
    Cue,
    DetectionBatch,
    RawDetection,
)
from foursight.devices.audio import AudioOut, ConsoleOut, SoundDeviceOut
from foursight.devices.camera import (
    Camera,
    CameraFrame,
    Image,
    OpenCVCamera,
    SimCamera,
    VideoFileCamera,
)
from foursight.devices.mcu_link import McuLink, McuStateTracker, SerialMcuLink, SimMcuLink
from foursight.devices.protocol import HostHbMsg
from foursight.mailbox import LatestSlot
from foursight.perception.detector import (
    Detector,
    NullDetector,
    OracleDetector,
    UltralyticsDetector,
)
from foursight.perception.enrich import enrich
from foursight.perception.geometry import CameraIntrinsics
from foursight.perception.tracker import IouTracker
from foursight.sim.scenarios import SCENARIOS
from foursight.sim.virtual_mcu import VirtualMcu
from foursight.sim.world import SimObstacle

HELP = (
    "keys: a=button A (what's ahead)",
    "      l=long A (describe)  m=button B (mute)",
    "sim:  w=walk/stop  o=add head-height obstacle",
    "      1-6=scenario  h=kill/restore host HB",
    "      f=ToF fault on/off   q=quit",
)


def p50_p95(values: deque[float] | list[float]) -> str:
    if len(values) < 2:
        return "-"
    qs = statistics.quantiles(values, n=20)
    return f"{statistics.median(values):.0f}/{qs[18]:.0f} ms"


class LiveApp:
    def __init__(self, cfg: AppConfig, show: bool = True, duration_s: float | None = None) -> None:
        self.cfg = cfg
        self.show = show
        self.duration_s = duration_s
        self.stop_event = threading.Event()
        self.det_slot: LatestSlot[DetectionBatch] = LatestSlot()
        self.frame_for_overlay: LatestSlot[CameraFrame] = LatestSlot()
        self.infer_ms: deque[float] = deque(maxlen=200)
        self.capture_to_done_ms: deque[float] = deque(maxlen=200)
        self.decide_ms: deque[float] = deque(maxlen=200)
        self.vision_path_ms: deque[float] = deque(maxlen=200)
        self.intr: CameraIntrinsics | None = None
        self.scenario = cfg.mcu.scenario
        self.sim_link: SimMcuLink | None = None

        self.link = self._make_link()
        self.camera = self._make_camera()
        self.detector = self._make_detector()
        self.audio = self._make_audio()
        self.tracker = IouTracker()
        self.state = McuStateTracker()
        self.pipe = DecisionPipeline(cfg)
        self.overlay = OverlayState(help_lines=HELP)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        path = cfg.record.dir / f"session-{stamp}.jsonl" if cfg.record.enabled else None
        self.recorder = Recorder(path)
        self.audio.on_play = self._on_play

    # ----------------------------------------------------------------- construction
    def _make_link(self) -> McuLink:
        if self.cfg.mcu.kind == "serial":
            return SerialMcuLink(self.cfg.mcu.port)
        world = SCENARIOS[self.scenario](1)
        world.sensor_height_m = self.cfg.safety.sensor_height_mm / 1000.0
        self.sim_link = SimMcuLink(VirtualMcu(world, self.cfg.safety, noisy=self.cfg.mcu.noisy))
        return self.sim_link

    def _sim_render(self) -> tuple[Image, list[RawDetection]]:
        assert self.sim_link is not None
        intr = CameraIntrinsics.from_hfov(
            self.cfg.camera.width, self.cfg.camera.height, self.cfg.camera.hfov_deg
        )
        with self.sim_link._mcu_lock:
            return self.sim_link.mcu.world.render_camera(intr, self.cfg.safety.mount_tilt_deg)

    def _make_camera(self) -> Camera | None:
        c = self.cfg.camera
        if c.source == "webcam":
            return OpenCVCamera(c.index, c.width, c.height)
        if c.source == "video" and c.video is not None:
            return VideoFileCamera(c.video, loop=True)
        if c.source == "sim":
            if self.sim_link is None:
                raise ValueError("camera.source=sim needs mcu.kind=sim")
            return SimCamera(self._sim_render)
        return None

    def _make_detector(self) -> Detector:
        d = self.cfg.detector
        if d.kind == "oracle":
            return OracleDetector()
        if d.kind == "ultralytics" and self.camera is not None:
            return UltralyticsDetector(d.weights, d.imgsz, d.conf, d.device)
        return NullDetector()

    def _make_audio(self) -> AudioOut:
        a = self.cfg.audio
        if a.kind == "sounddevice":
            return SoundDeviceOut(a.speech_dir, a.sample_rate, a.volume)
        return ConsoleOut(quiet=a.kind == "none")

    # ----------------------------------------------------------------- threads
    def _intrinsics_for(self, img: Image) -> CameraIntrinsics:
        h, w = img.shape[:2]
        if self.intr is None or (self.intr.width, self.intr.height) != (w, h):
            c = self.cfg.camera
            if c.intrinsics is not None and c.intrinsics.exists():
                self.intr = CameraIntrinsics.load(c.intrinsics).scaled_to(w, h)
            else:
                self.intr = CameraIntrinsics.from_hfov(w, h, c.hfov_deg)
        return self.intr

    def _inference_loop(self) -> None:
        assert self.camera is not None
        seen = 0
        while not self.stop_event.is_set():
            got = self.camera.slot.wait_newer(seen, timeout=0.2)
            if got is None:
                continue
            seen, frame = got
            self.frame_for_overlay.put(frame)
            t0 = now()
            raw = self.detector.detect(frame)
            t1 = now()
            intr = self._intrinsics_for(frame.image)
            dets = enrich(self.tracker.update(raw, frame.t_capture), frame.t_capture, intr)
            t2 = now()
            self.infer_ms.append((t1 - t0) * 1000)
            self.capture_to_done_ms.append((t2 - frame.t_capture) * 1000)
            self.det_slot.put(
                DetectionBatch(
                    frame.frame_id, frame.t_capture, t0, t1, t2, dets, (intr.width, intr.height)
                )
            )

    def _on_play(self, cue: Cue, t_play: float) -> None:
        self.recorder.play(cue, t_play)
        if cue.source_t_capture is not None:
            self.vision_path_ms.append((t_play - cue.source_t_capture) * 1000)

    # ----------------------------------------------------------------- keys
    def _handle_key(self, key: int, t: float, presses: list[ButtonPress]) -> None:
        ch = chr(key) if 0 <= key < 256 else ""
        if ch == "a":
            presses.append(ButtonPress(t, ButtonId.A, ButtonEvent.SHORT))
        elif ch == "l":
            presses.append(ButtonPress(t, ButtonId.A, ButtonEvent.LONG))
        elif ch == "m":
            presses.append(ButtonPress(t, ButtonId.B, ButtonEvent.SHORT))
        elif ch in ("q", "\x1b"):
            self.stop_event.set()
        if self.sim_link is None:
            return
        link = self.sim_link
        with link._mcu_lock:
            world = link.mcu.world
            if ch == "w":
                world.walk_speed = 0.0 if world.walk_speed > 0 else 1.0
            elif ch == "o":
                world.obstacles.append(
                    SimObstacle(
                        "obstacle",
                        None,
                        0.0,
                        world.user_y + 2.8,
                        1.45,
                        1.85,
                        0.6,
                        0.1,
                        colour=(150, 90, 160),
                    )
                )
            elif ch == "h":
                link.host_alive = not link.host_alive
            elif ch == "f":
                link.mcu.tof_fault_injected = not link.mcu.tof_fault_injected
            elif ch in "123456" and ch:
                names = list(SCENARIOS)
                idx = int(ch) - 1
                if idx < len(names):
                    new = SCENARIOS[names[idx]](1)
                    world.obstacles = new.obstacles
                    world.walk_speed = new.walk_speed
                    world.user_y = 0.0

    # ----------------------------------------------------------------- main loop
    def run(self) -> Path | None:
        import cv2

        self.recorder.meta(self.cfg, mode="live", simulated=self.cfg.mcu.kind == "sim")
        self.link.start()
        if self.camera is not None:
            self.camera.start()
            threading.Thread(target=self._inference_loop, name="inference", daemon=True).start()
        try:
            self.audio.start()
        except Exception as exc:  # no audio device: keep going, print instead
            print(f"audio unavailable ({exc}); printing cues instead")
            self.audio = ConsoleOut()
            self.audio.on_play = self._on_play
        period = 1.0 / self.cfg.decision_hz
        t_start = now()
        next_t = t_start
        presses: list[ButtonPress] = []
        out: TickOutputs | None = None
        try:
            while not self.stop_event.is_set():
                t = now()
                if self.duration_s is not None and t - t_start > self.duration_s:
                    break
                buttons = self.state.update(self.link.poll()) + presses
                presses = []
                cam_ok = (
                    self.camera is not None
                    and self.camera.last_frame_t is not None
                    and t - self.camera.last_frame_t < self.cfg.camera_timeout_s
                )
                inp = TickInputs(
                    t=t,
                    grid=self.state.range,
                    pitch_deg=self.state.imu.pitch_deg if self.state.imu else 0.0,
                    detections=self.det_slot.peek(),
                    buttons=tuple(buttons),
                    mcu=self.state.status(t),
                    camera_enabled=self.camera is not None,
                    camera_ok=cam_ok,
                )
                out = self.pipe.step(inp)
                self.decide_ms.append(out.decide_ms)
                self.recorder.tick(inp, out)
                self.link.send(HostHbMsg(int((t - t_start) * 1000) & 0xFFFFFFFF))
                for cue in out.cues:
                    log_cue(self.overlay, t - t_start, cue)
                    if cue.kind == "haptic":
                        self.link.send(haptic_msg(cue))
                    else:
                        self.audio.play(cue)

                if self.show:
                    frame = self.frame_for_overlay.peek()
                    motors = self.sim_link.mcu.motors() if self.sim_link else None
                    stats = {
                        "detector": self.detector.name,
                        "infer p50/p95": p50_p95(self.infer_ms),
                        "capture->dets": p50_p95(self.capture_to_done_ms),
                        "decide p50/p95": p50_p95(self.decide_ms),
                        "capture->cue": p50_p95(self.vision_path_ms),
                        "frames dropped": str(self.camera.slot.overwritten if self.camera else 0),
                        "link frames/bad/gaps": f"{self.link.stats.frames}/"
                        f"{self.link.stats.bad_frames}/{self.link.stats.seq_gaps}",
                        "data": "SIMULATED" if self.sim_link else "real MCU",
                    }
                    img = draw(
                        frame.image if frame else None,
                        self.det_slot.peek(),
                        self.state.range,
                        out,
                        inp.mcu,
                        motors,
                        stats,
                        self.overlay,
                    )
                    cv2.imshow("4Sight v2", img)
                    key = cv2.waitKey(1) & 0xFF
                    if key != 255:
                        self._handle_key(key, now(), presses)
                next_t += period
                delay = next_t - now()
                if delay > 0:
                    time.sleep(delay)
                else:
                    next_t = now()  # fell behind: do not try to catch up with a burst
        except KeyboardInterrupt:
            pass
        finally:
            self.stop_event.set()
            if self.camera is not None:
                self.camera.stop()
            self.link.stop()
            self.audio.stop()
            self.recorder.close()
            if self.show:
                cv2.destroyAllWindows()
        if isinstance(self.audio, SoundDeviceOut) and self.audio.missing_clips:
            print(
                "missing speech clips (run tools/make_speech_clips.py):",
                ", ".join(sorted(self.audio.missing_clips)),
            )
        return self.recorder.path
