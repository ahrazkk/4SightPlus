import pytest
from hypothesis import given
from hypothesis import strategies as st

from foursight.devices.protocol import (
    ButtonMsg,
    ConfigMsg,
    HapticCmdMsg,
    HeartbeatMsg,
    HostHbMsg,
    ImuMsg,
    Message,
    MsgType,
    ProtocolError,
    RangeMsg,
    SafetyMsg,
    UltraMsg,
    decode_frame,
    encode_frame,
    pitch_roll_to_quat_q14,
    quat_to_pitch_roll_deg,
)

MESSAGES: list[Message] = [
    RangeMsg(123456, 0, 64, tuple(range(100, 164)), tuple([5] * 63 + [255])),
    RangeMsg(1, 1, 16, tuple([0] * 16), tuple([9] * 16)),
    ImuMsg(42, (16384, 0, -100, 200)),
    UltraMsg(99, 0, 1234, True),
    ButtonMsg(7, 0, 2),
    HeartbeatMsg(1000, 1, 0b1001),
    SafetyMsg(5, (0, 2, 3), (65535, 900, 400)),
    HapticCmdMsg(0b11, 3, 255, 400),
    HostHbMsg(0xFFFFFFFF),
    ConfigMsg(1, -5),
]


@pytest.mark.parametrize("msg", MESSAGES, ids=lambda m: type(m).__name__)
def test_round_trip(msg: Message) -> None:
    enc = encode_frame(msg, seq=200)
    assert enc.endswith(b"\x00") and 0 not in enc[:-1]
    frame = decode_frame(enc[:-1])
    assert frame.msg == msg
    assert frame.seq == 200


def test_range_frame_size_is_small() -> None:
    # 64 zones x 2 B + 64 status + header: about 200 B per frame, ~3 kB/s at 15 Hz [computed]
    enc = encode_frame(MESSAGES[0], 0)
    assert len(enc) < 210


@given(st.integers(min_value=0, max_value=200), st.integers(min_value=0, max_value=255))
def test_any_single_byte_corruption_is_detected(pos: int, flip: int) -> None:
    enc = bytearray(encode_frame(MESSAGES[6], 3)[:-1])
    i = pos % len(enc)
    new = enc[i] ^ (flip or 1)
    if new == 0:
        return  # a zero would split the frame; the splitter handles that case
    enc[i] = new
    # A flipped data byte is a <=8-bit burst, which CRC-16 always catches. A flipped COBS
    # code byte moves the zero bytes around, which breaks the length or the CRC.
    with pytest.raises(ProtocolError):
        decode_frame(bytes(enc))


def test_unknown_type_rejected() -> None:
    from foursight.devices.cobs_crc import cobs_encode, crc16_ccitt_false

    body = bytes([0x7E, 0])
    crc = crc16_ccitt_false(body)
    with pytest.raises(ProtocolError):
        decode_frame(cobs_encode(body + crc.to_bytes(2, "little")))


@pytest.mark.parametrize("pitch,roll", [(0, 0), (-12.5, 0), (20, 0), (-30, 5), (10, -8)])
def test_quaternion_pitch_roll_round_trip(pitch: float, roll: float) -> None:
    p, r = quat_to_pitch_roll_deg(pitch_roll_to_quat_q14(pitch, roll))
    assert p == pytest.approx(pitch, abs=0.05)
    assert r == pytest.approx(roll, abs=0.05)


def test_msg_type_values_match_design() -> None:
    assert [m.value for m in MsgType] == [1, 2, 3, 4, 5, 6, 0x10, 0x11, 0x12]
