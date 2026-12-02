"""Host side of the MCU link: transports, frame decoding and MCU state tracking.

    McuLink (protocol)
      ├── SerialMcuLink  real board over USB CDC (pyserial)
      └── SimMcuLink     VirtualMcu in software, same bytes, same decoder

Both feed raw bytes through FrameSplitter -> decode_frame, so the simulator
exercises exactly the code that will talk to the hardware.
"""

from __future__ import annotations

import contextlib
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Protocol

from foursight.clock import McuClockSync, now
from foursight.contracts import (
    ButtonEvent,
    ButtonId,
    ButtonPress,
    ImuSample,
    McuMode,
    McuStatus,
    RangeGrid,
)
from foursight.devices.cobs_crc import FrameSplitter
from foursight.devices.protocol import (
    ButtonMsg,
    Frame,
    HeartbeatMsg,
    ImuMsg,
    Message,
    ProtocolError,
    RangeMsg,
    SafetyMsg,
    decode_frame,
    encode_frame,
    quat_to_pitch_roll_deg,
)
from foursight.safety import VALID_STATUSES
from foursight.sim.virtual_mcu import VirtualMcu


@dataclass
class LinkStats:
    frames: int = 0
    bad_frames: int = 0  # COBS or CRC failures
    seq_gaps: int = 0  # frames lost, inferred from sequence numbers
    by_type: dict[str, int] = field(default_factory=dict)


class McuLink(Protocol):
    stats: LinkStats

    def start(self) -> None: ...
    def stop(self) -> None: ...
    def poll(self) -> list[tuple[float, Frame]]: ...
    def send(self, msg: Message) -> None: ...


class _FrameIngest:
    """Shared byte-stream -> frame logic with drop/corruption accounting."""

    def __init__(self) -> None:
        self.stats = LinkStats()
        self._splitter = FrameSplitter()
        self._frames: deque[tuple[float, Frame]] = deque(maxlen=2048)
        self._lock = threading.Lock()
        self._last_seq: int | None = None
        self._tx_seq = 0

    def _ingest(self, data: bytes, rx_t: float) -> None:
        for raw in self._splitter.feed(data):
            try:
                frame = decode_frame(raw)
            except ProtocolError:
                self.stats.bad_frames += 1
                continue
            if self._last_seq is not None:
                gap = (frame.seq - self._last_seq - 1) & 0xFF
                self.stats.seq_gaps += gap
            self._last_seq = frame.seq
            self.stats.frames += 1
            name = frame.type.name
            self.stats.by_type[name] = self.stats.by_type.get(name, 0) + 1
            with self._lock:
                self._frames.append((rx_t, frame))

    def poll(self) -> list[tuple[float, Frame]]:
        with self._lock:
            out = list(self._frames)
            self._frames.clear()
        return out

    def _encode(self, msg: Message) -> bytes:
        data = encode_frame(msg, self._tx_seq)
        self._tx_seq = (self._tx_seq + 1) & 0xFF
        return data


class SerialMcuLink(_FrameIngest):
    """The real board: USB CDC virtual serial port (baud rate is ignored by CDC)."""

    def __init__(self, port: str, baud: int = 115200) -> None:
        super().__init__()
        self.port = port
        self.baud = baud
        self._ser: object | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        import serial  # pyserial

        self._ser = serial.Serial(self.port, self.baud, timeout=0.05)
        self._thread = threading.Thread(target=self._reader, name="mcu-serial", daemon=True)
        self._thread.start()

    def _reader(self) -> None:
        import serial

        ser = self._ser
        assert isinstance(ser, serial.Serial)
        while not self._stop.is_set():
            try:
                chunk = ser.read(512)
            except serial.SerialException:
                break  # unplugged: the host-side staleness checks will report it
            if chunk:
                self._ingest(chunk, now())

    def send(self, msg: Message) -> None:
        import serial

        if isinstance(self._ser, serial.Serial):
            with contextlib.suppress(serial.SerialException):
                self._ser.write(self._encode(msg))

    def stop(self) -> None:
        import serial

        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)
        if isinstance(self._ser, serial.Serial):
            self._ser.close()


class SimMcuLink(_FrameIngest):
    """VirtualMcu behind the same decoder. Threaded for live use, or pumped in lockstep."""

    def __init__(self, mcu: VirtualMcu, tick_s: float = 0.005) -> None:
        super().__init__()
        self.mcu = mcu
        self.tick_s = tick_s
        self.host_alive = True  # set False to simulate the host crashing (no heartbeats)
        self._t0: float | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._mcu_lock = threading.Lock()

    def pump(self, host_t: float) -> None:
        """Advance the virtual MCU to host time host_t and ingest what it sent."""
        if self._t0 is None:
            self._t0 = host_t
        mcu_ms = int((host_t - self._t0) * 1000)
        with self._mcu_lock:
            dt = mcu_ms / 1000.0 - self.mcu.world.t
            if dt > 0:
                self.mcu.world.step(dt)
            data = self.mcu.step(mcu_ms)
        if data:
            self._ingest(data, host_t)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="mcu-sim", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(self.tick_s):
            self.pump(now())

    def send(self, msg: Message) -> None:
        if not self.host_alive:
            return
        with self._mcu_lock:
            self.mcu.receive(self._encode(msg))

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)


class McuStateTracker:
    """Turns decoded frames into the latest RangeGrid, IMU sample, status and buttons."""

    LINK_TIMEOUT_S = 0.5
    RANGE_STALE_S = 0.2

    def __init__(self) -> None:
        self.clock = McuClockSync()
        self.range: RangeGrid | None = None
        self.imu: ImuSample | None = None
        self.mode = McuMode.STANDALONE
        self.faults = 0
        self.threat: tuple[int, int, int] = (0, 0, 0)
        self.sector_min_mm: tuple[int, int, int] = (0xFFFF, 0xFFFF, 0xFFFF)
        self.uptime_ms = 0
        self.last_hb_rx: float | None = None
        self._range_seq = 0

    def update(self, frames: list[tuple[float, Frame]]) -> list[ButtonPress]:
        buttons: list[ButtonPress] = []
        for rx_t, frame in frames:
            msg = frame.msg
            if isinstance(msg, HeartbeatMsg):
                self.mode = McuMode(msg.mode)
                self.faults = msg.faults
                self.uptime_ms = msg.uptime_ms
                self.last_hb_rx = rx_t
                continue
            if not isinstance(msg, RangeMsg | SafetyMsg | ImuMsg | ButtonMsg):
                continue  # host-bound frames only; ULTRA is logged by a later milestone
            t_host = self.clock.observe(msg.t_us, rx_t)
            if isinstance(msg, RangeMsg):
                self._range_seq += 1
                self.range = RangeGrid(
                    t=t_host,
                    seq=self._range_seq,
                    sensor_id=msg.sensor,
                    res=msg.res,
                    dist_m=tuple(d / 1000.0 for d in msg.dist_mm),
                    valid=tuple(s in VALID_STATUSES for s in msg.status),
                )
            elif isinstance(msg, SafetyMsg):
                self.threat = msg.threat
                self.sector_min_mm = msg.min_mm
            elif isinstance(msg, ImuMsg):
                pitch, roll = quat_to_pitch_roll_deg(msg.quat_q14)
                self.imu = ImuSample(t_host, pitch, roll)
            elif isinstance(msg, ButtonMsg):
                buttons.append(ButtonPress(t_host, ButtonId(msg.button), ButtonEvent(msg.event)))
        return buttons

    def status(self, t: float) -> McuStatus:
        link_ok = self.last_hb_rx is not None and t - self.last_hb_rx < self.LINK_TIMEOUT_S
        return McuStatus(
            t=t,
            mode=self.mode,
            faults=self.faults,
            threat=self.threat,
            uptime_ms=self.uptime_ms,
            link_ok=link_ok,
        )

    def range_is_fresh(self, t: float) -> bool:
        return self.range is not None and t - self.range.t < self.RANGE_STALE_S
