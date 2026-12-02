"""A software stand-in for the RP2350 safety MCU.

It runs the same safety logic as the firmware (foursight.safety mirrors safety.c),
the same heartbeat/standalone rules, and talks to the host with the same binary
protocol bytes. The host cannot tell it apart from the real board, which is the
point: the whole host stack is exercised before any hardware exists.
"""

from __future__ import annotations

from dataclasses import replace

from foursight.contracts import Fault, McuMode
from foursight.devices.cobs_crc import FrameSplitter
from foursight.devices.protocol import (
    ButtonMsg,
    ConfigKey,
    ConfigMsg,
    HapticCmdMsg,
    HapticPattern,
    HeartbeatMsg,
    HostHbMsg,
    ImuMsg,
    Message,
    ProtocolError,
    RangeMsg,
    SafetyMsg,
    decode_frame,
    encode_frame,
    pitch_roll_to_quat_q14,
)
from foursight.safety import SafetyConfig, SafetyOutput, SafetyState, safety_update
from foursight.sim.haptics_model import HapticsPlayer
from foursight.sim.world import SimWorld

HOST_TIMEOUT_MS = 500
TOF_STALE_MS = 200


class VirtualMcu:
    def __init__(
        self,
        world: SimWorld,
        cfg: SafetyConfig | None = None,
        frame_hz: float = 15.0,
        noisy: bool = True,
    ) -> None:
        self.world = world
        self.cfg = cfg or SafetyConfig(sensor_height_mm=int(world.sensor_height_m * 1000))
        self.frame_period_ms = round(1000.0 / frame_hz)
        self.noisy = noisy
        self.haptics = HapticsPlayer()
        self.state = SafetyState()
        self.mode = McuMode.STANDALONE  # until the host says hello
        self.faults = 0
        self.last_output: SafetyOutput | None = None
        self.tof_fault_injected = False
        self.hung = False  # set by CONFIG DEBUG_HANG; a real watchdog would reboot
        self._seq = 0
        self._now_ms = 0
        self._next_tof = 0
        self._next_imu = 0
        self._next_hb = 0
        self._last_tof_ms = 0
        self._host_hb_ms: int | None = None
        self._rx = FrameSplitter()
        self._pending: list[Message] = []
        self.rx_errors = 0

    # ---------------------------------------------------------------- host -> MCU
    def receive(self, data: bytes) -> None:
        for raw in self._rx.feed(data):
            try:
                frame = decode_frame(raw)
            except ProtocolError:
                self.rx_errors += 1
                continue
            msg = frame.msg
            if isinstance(msg, HostHbMsg):
                self._host_hb_ms = self._now_ms
            elif isinstance(msg, HapticCmdMsg):
                self.haptics.command(msg.motor_mask, msg.pattern, msg.duration_ms, self._now_ms)
            elif isinstance(msg, ConfigMsg):
                self._apply_config(msg.key, msg.value)

    def _apply_config(self, key: int, value: int) -> None:
        if key == ConfigKey.WARN_MM and 800 <= value <= 4000:
            self.cfg = replace(self.cfg, warn_mm=value)
        elif key == ConfigKey.SENSOR_HEIGHT_MM and 800 <= value <= 2200:
            self.cfg = replace(self.cfg, sensor_height_mm=value)
        elif key == ConfigKey.MOUNT_TILT_CDEG and -3000 <= value <= 3000:
            self.cfg = replace(self.cfg, mount_tilt_deg=value / 100.0)
        elif key == ConfigKey.DEBUG_HANG:
            self.hung = True
        # Anything else, including attempts to change the hard floor, is ignored.

    # ---------------------------------------------------------------- user input
    def press(self, button: int, event: int) -> None:
        self._pending.append(ButtonMsg(self._now_ms * 1000 & 0xFFFFFFFF, button, event))

    # ---------------------------------------------------------------- main loop
    def step(self, now_ms: int) -> bytes:
        """Advance to now_ms (MCU uptime) and return the bytes it would send over USB."""
        if self.hung:
            return b""
        self._now_ms = now_ms
        out: list[Message] = list(self._pending)
        self._pending.clear()
        t_us = (now_ms * 1000) & 0xFFFFFFFF

        if now_ms >= self._next_tof:
            self._next_tof = now_ms + self.frame_period_ms
            if not self.tof_fault_injected:
                dist, status = self.world.render_tof(
                    self.cfg.mount_tilt_deg, self.cfg.side, noisy=self.noisy
                )
                pitch = self.world.current_pitch_deg()
                result = safety_update(self.state, now_ms, dist, status, pitch, self.cfg)
                self.last_output = result
                self._last_tof_ms = now_ms
                self.haptics.set_threat(result.threat)
                out.append(RangeMsg(t_us, 0, len(dist), tuple(dist), tuple(status)))
                out.append(SafetyMsg(t_us, result.threat, result.min_mm))

        if now_ms >= self._next_imu:
            self._next_imu = now_ms + 33
            q = pitch_roll_to_quat_q14(self.world.current_pitch_deg(), 0.0)
            out.append(ImuMsg(t_us, q))

        # Fault and mode bookkeeping, as the firmware does every loop.
        tof_stale = now_ms - self._last_tof_ms > TOF_STALE_MS
        host_lost = self._host_hb_ms is None or now_ms - self._host_hb_ms > HOST_TIMEOUT_MS
        self.faults = (int(tof_stale) << Fault.TOF_STALE) | (int(host_lost) << Fault.HOST_LOST)
        self.mode = McuMode.STANDALONE if host_lost else McuMode.NORMAL
        if tof_stale:
            self.haptics.set_threat((0, 0, 0))  # unknown, not "clear": the fault pattern says so
            self.haptics.set_fault(HapticPattern.FAULT_SENSOR, now_ms)
        elif host_lost:
            self.haptics.set_fault(HapticPattern.FAULT_HOST_LOST, now_ms)
        else:
            self.haptics.set_fault(HapticPattern.OFF, now_ms)

        if now_ms >= self._next_hb:
            self._next_hb = now_ms + 100
            out.append(HeartbeatMsg(now_ms & 0xFFFFFFFF, int(self.mode), self.faults))

        data = bytearray()
        for msg in out:
            data += encode_frame(msg, self._seq)
            self._seq = (self._seq + 1) & 0xFF
        return bytes(data)

    def motors(self) -> tuple[bool, bool]:
        return self.haptics.output(self._now_ms)
