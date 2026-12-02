import contextlib

from hypothesis import given
from hypothesis import strategies as st

from foursight.devices.cobs_crc import (
    CobsError,
    FrameSplitter,
    cobs_decode,
    cobs_encode,
    crc16_ccitt_false,
)


def test_crc_known_answer() -> None:
    # The standard check value for CRC-16/CCITT-FALSE.
    assert crc16_ccitt_false(b"123456789") == 0x29B1


def test_crc_empty_is_init() -> None:
    assert crc16_ccitt_false(b"") == 0xFFFF


# Vectors from the COBS paper / Wikipedia examples.
COBS_VECTORS = [
    (b"", b"\x01"),
    (b"\x00", b"\x01\x01"),
    (b"\x00\x00", b"\x01\x01\x01"),
    (b"\x00\x11\x00", b"\x01\x02\x11\x01"),
    (b"\x11\x22\x00\x33", b"\x03\x11\x22\x02\x33"),
    (b"\x11\x22\x33\x44", b"\x05\x11\x22\x33\x44"),
    (b"\x11\x00\x00\x00", b"\x02\x11\x01\x01\x01"),
    (bytes(range(1, 255)), b"\xff" + bytes(range(1, 255))),
    (bytes(range(0, 255)), b"\x01\xff" + bytes(range(1, 255))),
    (bytes(range(1, 256)), b"\xff" + bytes(range(1, 255)) + b"\x02\xff"),
]


def test_cobs_known_vectors() -> None:
    for raw, enc in COBS_VECTORS:
        assert cobs_encode(raw) == enc, raw[:8]
        assert cobs_decode(enc) == raw


@given(st.binary(max_size=1200))
def test_cobs_round_trip_and_no_zeros(data: bytes) -> None:
    enc = cobs_encode(data)
    assert 0 not in enc
    assert cobs_decode(enc) == data
    assert len(enc) <= len(data) + 1 + len(data) // 254 + 1


@given(st.binary(max_size=300))
def test_cobs_decode_garbage_only_raises_cobs_error(data: bytes) -> None:
    with contextlib.suppress(CobsError):
        cobs_decode(data)


def test_splitter_resyncs_after_garbage() -> None:
    sp = FrameSplitter()
    good = cobs_encode(b"\x01\x02\x00\x03")
    frames = sp.feed(b"\x07\x08garbage" + b"\x00" + good + b"\x00" + good[:2])
    assert frames[-1] == good
    assert sp.feed(good[2:] + b"\x00") == [good]
