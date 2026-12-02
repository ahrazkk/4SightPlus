"""MCU <-> host message layer. Mirrors firmware/src/proto.h.

Wire format, before COBS:  type:u8 | seq:u8 | payload | crc16:u16  (little-endian)
The CRC covers type, seq and payload. After COBS encoding a single 0x00 ends the frame.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import IntEnum

from foursight.devices.cobs_crc import CobsError, cobs_decode, cobs_encode, crc16_ccitt_false


class MsgType(IntEnum):
    RANGE = 0x01
    IMU = 0x02
    ULTRA = 0x03
    BUTTON = 0x04
    HEARTBEAT = 0x05
    SAFETY = 0x06
    HAPTIC_CMD = 0x10
    HOST_HB = 0x11
    CONFIG = 0x12


class ConfigKey(IntEnum):
    """CONFIG keys the host may set. The hard floor (S2) is deliberately not one of them."""

    WARN_MM = 1
    SENSOR_HEIGHT_MM = 2
    MOUNT_TILT_CDEG = 3  # centi-degrees, + = tilted down
    DEBUG_HANG = 0x7F  # deliberately hang the loop to test the watchdog


class HapticPattern(IntEnum):
    OFF = 0
    PULSE_SLOW = 1
    PULSE_FAST = 2
    CONTINUOUS = 3
    TAP = 4  # e.g. "person approaching"
    FAULT_HOST_LOST = 0x20
    FAULT_SENSOR = 0x21


@dataclass(frozen=True)
class RangeMsg:
    t_us: int
    sensor: int
    res: int
    dist_mm: tuple[int, ...]
    status: tuple[int, ...]  # 0 = valid target; anything else = invalid (see firmware)


@dataclass(frozen=True)
class ImuMsg:
    t_us: int
    quat_q14: tuple[int, int, int, int]  # w, x, y, z in Q14 fixed point (1.0 == 16384)


@dataclass(frozen=True)
class UltraMsg:
    t_us: int
    sensor: int
    dist_mm: int
    valid: bool


@dataclass(frozen=True)
class ButtonMsg:
    t_us: int
    button: int
    event: int


@dataclass(frozen=True)
class HeartbeatMsg:
    uptime_ms: int
    mode: int
    faults: int


@dataclass(frozen=True)
class SafetyMsg:
    t_us: int
    threat: tuple[int, int, int]
    min_mm: tuple[int, int, int]


@dataclass(frozen=True)
class HapticCmdMsg:
    motor_mask: int
    pattern: int
    intensity: int
    duration_ms: int


@dataclass(frozen=True)
class HostHbMsg:
    host_ms: int


@dataclass(frozen=True)
class ConfigMsg:
    key: int
    value: int


Message = (
    RangeMsg
    | ImuMsg
    | UltraMsg
    | ButtonMsg
    | HeartbeatMsg
    | SafetyMsg
    | HapticCmdMsg
    | HostHbMsg
    | ConfigMsg
)


@dataclass(frozen=True)
class Frame:
    type: MsgType
    seq: int
    msg: Message


class ProtocolError(ValueError):
    pass


def _payload(msg: Message) -> tuple[MsgType, bytes]:
    match msg:
        case RangeMsg():
            n = len(msg.dist_mm)
            if n != msg.res or len(msg.status) != n:
                raise ProtocolError("RANGE res does not match array lengths")
            head = struct.pack("<IBB", msg.t_us, msg.sensor, msg.res)
            return MsgType.RANGE, head + struct.pack(f"<{n}H", *msg.dist_mm) + bytes(msg.status)
        case ImuMsg():
            return MsgType.IMU, struct.pack("<I4h", msg.t_us, *msg.quat_q14)
        case UltraMsg():
            return MsgType.ULTRA, struct.pack(
                "<IBHB", msg.t_us, msg.sensor, msg.dist_mm, int(msg.valid)
            )
        case ButtonMsg():
            return MsgType.BUTTON, struct.pack("<IBB", msg.t_us, msg.button, msg.event)
        case HeartbeatMsg():
            return MsgType.HEARTBEAT, struct.pack("<IBH", msg.uptime_ms, msg.mode, msg.faults)
        case SafetyMsg():
            return MsgType.SAFETY, struct.pack("<I3B3H", msg.t_us, *msg.threat, *msg.min_mm)
        case HapticCmdMsg():
            return MsgType.HAPTIC_CMD, struct.pack(
                "<BBBH", msg.motor_mask, msg.pattern, msg.intensity, msg.duration_ms
            )
        case HostHbMsg():
            return MsgType.HOST_HB, struct.pack("<I", msg.host_ms)
        case ConfigMsg():
            return MsgType.CONFIG, struct.pack("<Bi", msg.key, msg.value)


def encode_frame(msg: Message, seq: int) -> bytes:
    """Message -> COBS-encoded bytes including the 0x00 delimiter."""
    mtype, payload = _payload(msg)
    body = bytes([mtype, seq & 0xFF]) + payload
    crc = crc16_ccitt_false(body)
    return cobs_encode(body + struct.pack("<H", crc)) + b"\x00"


def _parse(mtype: MsgType, p: bytes) -> Message:
    try:
        match mtype:
            case MsgType.RANGE:
                t_us, sensor, res = struct.unpack_from("<IBB", p)
                if res not in (16, 64) or len(p) != 6 + 3 * res:
                    raise ProtocolError(f"bad RANGE length {len(p)} for res {res}")
                dist = struct.unpack_from(f"<{res}H", p, 6)
                status = tuple(p[6 + 2 * res :])
                return RangeMsg(t_us, sensor, res, tuple(dist), status)
            case MsgType.IMU:
                t_us, w, x, y, z = struct.unpack("<I4h", p)
                return ImuMsg(t_us, (w, x, y, z))
            case MsgType.ULTRA:
                t_us, sensor, dist, valid = struct.unpack("<IBHB", p)
                return UltraMsg(t_us, sensor, dist, bool(valid))
            case MsgType.BUTTON:
                return ButtonMsg(*struct.unpack("<IBB", p))
            case MsgType.HEARTBEAT:
                return HeartbeatMsg(*struct.unpack("<IBH", p))
            case MsgType.SAFETY:
                t_us, t0, t1, t2, m0, m1, m2 = struct.unpack("<I3B3H", p)
                return SafetyMsg(t_us, (t0, t1, t2), (m0, m1, m2))
            case MsgType.HAPTIC_CMD:
                return HapticCmdMsg(*struct.unpack("<BBBH", p))
            case MsgType.HOST_HB:
                return HostHbMsg(*struct.unpack("<I", p))
            case MsgType.CONFIG:
                return ConfigMsg(*struct.unpack("<Bi", p))
    except struct.error as exc:
        raise ProtocolError(f"bad {mtype.name} payload length {len(p)}") from exc


def decode_frame(encoded: bytes) -> Frame:
    """COBS bytes (delimiter stripped) -> Frame. Raises ProtocolError on any corruption."""
    try:
        raw = cobs_decode(encoded)
    except CobsError as exc:
        raise ProtocolError(str(exc)) from exc
    if len(raw) < 4:
        raise ProtocolError("frame too short")
    body, (crc,) = raw[:-2], struct.unpack("<H", raw[-2:])
    if crc16_ccitt_false(body) != crc:
        raise ProtocolError("CRC mismatch")
    try:
        mtype = MsgType(body[0])
    except ValueError as exc:
        raise ProtocolError(f"unknown type 0x{body[0]:02x}") from exc
    return Frame(mtype, body[1], _parse(mtype, body[2:]))


def quat_to_pitch_roll_deg(q14: tuple[int, int, int, int]) -> tuple[float, float]:
    """Q14 quaternion (w, x, y, z) -> (pitch, roll) in degrees.

    Axis convention for the head unit: x = right, y = forward, z = up, so pitch is
    rotation about x (nodding) and + means looking up. Verify against the real IMU
    mounting on the bench; this is the one place to fix it.
    """
    import math

    w, x, y, z = (c / 16384.0 for c in q14)
    sin_p = 2.0 * (w * x + y * z)
    cos_p = 1.0 - 2.0 * (x * x + y * y)
    pitch = math.degrees(math.atan2(sin_p, cos_p))
    sin_r = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    roll = math.degrees(math.asin(sin_r))
    return pitch, roll


def pitch_roll_to_quat_q14(pitch_deg: float, roll_deg: float) -> tuple[int, int, int, int]:
    """Inverse of quat_to_pitch_roll_deg (used by the simulator)."""
    import math

    p = math.radians(pitch_deg) / 2.0
    r = math.radians(roll_deg) / 2.0
    # q = q_roll(about y) * q_pitch(about x)
    w = math.cos(r) * math.cos(p)
    x = math.cos(r) * math.sin(p)
    y = math.sin(r) * math.cos(p)
    z = -math.sin(r) * math.sin(p)
    return tuple(round(c * 16384) for c in (w, x, y, z))  # type: ignore[return-value]
