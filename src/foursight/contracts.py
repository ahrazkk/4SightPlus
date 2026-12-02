"""Data contracts shared by every stage of the host pipeline.

These frozen dataclasses are the single source of truth for what flows between
threads. Every message carries a host-monotonic timestamp in seconds so each
stage can log its own latency.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Literal

TOF_COLS = 8
TOF_ROWS = 8


class Sector(IntEnum):
    """The three horizontal sectors the safety logic collapses the 8x8 grid into."""

    LEFT = 0
    CENTRE = 1
    RIGHT = 2


class ButtonId(IntEnum):
    A = 0  # short: "what's ahead", long: describe scene
    B = 1  # mute speech for 60 s (haptics are never muted)


class ButtonEvent(IntEnum):
    SHORT = 1
    LONG = 2
    DOUBLE = 3


class McuMode(IntEnum):
    NORMAL = 0
    STANDALONE = 1  # host heartbeat lost: MCU runs haptics on its own


class Fault(IntEnum):
    """Bit positions in the MCU heartbeat fault bitmap (mirrors firmware/src/proto.h)."""

    TOF_STALE = 0
    TOF_INIT = 1
    IMU = 2
    HOST_LOST = 3
    WATCHDOG_RESET = 4


@dataclass(frozen=True)
class RangeGrid:
    """One multizone ToF frame, row-major, row 0 = top, col 0 = user's left."""

    t: float
    seq: int
    sensor_id: int
    res: int  # 16 or 64
    dist_m: tuple[float, ...]
    valid: tuple[bool, ...]

    @property
    def side(self) -> int:
        return 4 if self.res == 16 else 8


@dataclass(frozen=True)
class ImuSample:
    t: float
    pitch_deg: float  # + = looking up
    roll_deg: float


@dataclass(frozen=True)
class ButtonPress:
    t: float
    button: ButtonId
    event: ButtonEvent


@dataclass(frozen=True)
class McuStatus:
    """What the host knows about the MCU, refreshed from HEARTBEAT and SAFETY frames."""

    t: float
    mode: McuMode
    faults: int  # bitmap of Fault
    threat: tuple[int, int, int]  # per Sector, 0..3, what the MCU decided
    uptime_ms: int
    link_ok: bool  # host saw a heartbeat recently

    def has(self, fault: Fault) -> bool:
        return bool(self.faults & (1 << fault))


@dataclass(frozen=True)
class RawDetection:
    """Detector output before tracking and geometry."""

    cls: str
    conf: float
    bbox_xyxy: tuple[float, float, float, float]


@dataclass(frozen=True)
class Detection:
    t_capture: float
    track_id: int | None
    cls: str
    conf: float
    bbox_xyxy: tuple[float, float, float, float]
    bearing_deg: float  # box centre, + right, - left
    bearing_left_deg: float  # box left edge
    bearing_right_deg: float  # box right edge
    elev_top_deg: float  # elevation of box top edge, + up
    elev_bottom_deg: float
    mono_range_m: float | None  # size guess used: from height, or width (see enrich)
    depth_range_m: float | None = None  # from the camera depth model (an estimate)
    depth_t: float | None = None  # capture time of the frame the depth came from
    # Both size guesses, whether used or not, so the dashboard and logs can compare.
    size_height_m: float | None = None
    size_width_m: float | None = None


@dataclass(frozen=True)
class DetectionBatch:
    """All detections from one camera frame, with the timing of each stage."""

    frame_id: int
    t_capture: float
    t_infer_start: float
    t_infer_end: float
    t_done: float  # after tracking + geometry
    detections: tuple[Detection, ...]
    image_size: tuple[int, int]  # (width, height)


@dataclass(frozen=True)
class DepthGrid:
    """Coarse camera-depth grid (an estimate, not a measurement), row-major, row 0 = top,
    col 0 = left. Each cell holds a low percentile of the distances along the rays in it."""

    t: float  # capture time of the camera frame
    seq: int  # camera frame id
    cols: int
    rows: int
    bearing_deg: tuple[float, ...]  # per column centre, + right
    elev_deg: tuple[float, ...]  # per row centre, + up, relative to the camera boresight
    dist_m: tuple[float, ...]
    note: str = ""  # why the frame was dropped (all cells unknown), e.g. by the size check


# tof: ToF only (unknown object). fused: ToF range for a camera detection.
# depth: camera depth model (estimate). mono: from box height and a typical size (guess).
RangeSource = Literal["tof", "ultra", "mono", "fused", "depth"]


@dataclass(frozen=True)
class Hazard:
    key: str  # "track:12" or "sector:CENTRE"; stable across frames for hysteresis
    t: float
    bearing_deg: float
    range_m: float | None  # None: seen by the camera but no usable range
    range_source: RangeSource | None
    ttc_s: float | None
    cls: str | None  # None = unknown object. Still a hazard.
    severity: int  # 0..3
    track_id: int | None = None
    importance: float = 0.0


CueKind = Literal["haptic", "earcon", "speech", "stop_speech"]


@dataclass(frozen=True)
class Cue:
    priority: int  # 0 = imminent ... 3 = on-request info
    kind: CueKind
    created: float
    expires: float  # drop if not played by then
    text: str = ""  # speech text, or earcon name
    pan: float = 0.0  # -1 left ... +1 right
    clips: tuple[str, ...] = ()  # pre-rendered speech clip ids
    haptic_mask: int = 0  # bit0 left, bit1 right
    haptic_pattern: int = 0
    source_t_capture: float | None = None  # camera capture time that led to this cue
    reason: str = ""
    est_duration_s: float = 0.0
    meta: dict[str, object] = field(default_factory=dict, compare=False, hash=False)
