"""COBS framing and CRC-16/CCITT-FALSE. Mirrors firmware/src/proto.c byte for byte.

COBS (Consistent Overhead Byte Stuffing) rewrites a frame so it contains no zero
bytes. A single 0x00 then marks the end of each frame, so a reader that joins
mid-stream, or sees corrupted bytes, resynchronises at the next zero.
"""

from __future__ import annotations


def crc16_ccitt_false(data: bytes, crc: int = 0xFFFF) -> int:
    """Polynomial 0x1021, init 0xFFFF, no reflection, no final XOR.

    Known answer: crc16_ccitt_false(b"123456789") == 0x29B1.
    """
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def cobs_encode(data: bytes) -> bytes:
    """Encode without the trailing 0x00 delimiter (the caller appends it).

    Canonical COBS: a block that fills up (254 data bytes) exactly at the end of the
    input does not get an extra empty block after it. firmware/src/proto.c matches.
    """
    out = bytearray([0])  # placeholder for the first code byte
    code_index = 0
    code = 1
    last = len(data) - 1
    for idx, byte in enumerate(data):
        if byte != 0:
            out.append(byte)
            code += 1
        if byte == 0 or code == 0xFF:
            out[code_index] = code
            code = 1
            code_index = len(out)
            if byte == 0 or idx < last:
                out.append(0)  # placeholder for the next code byte
    if code_index < len(out):
        out[code_index] = code
    return bytes(out)


class CobsError(ValueError):
    pass


def cobs_decode(data: bytes) -> bytes:
    """Decode one frame (delimiter already stripped). Raises CobsError on bad input."""
    out = bytearray()
    i = 0
    n = len(data)
    while i < n:
        code = data[i]
        if code == 0:
            raise CobsError("zero byte inside COBS frame")
        end = i + code
        if end > n:
            raise CobsError("COBS code runs past end of frame")
        block = data[i + 1 : end]
        if 0 in block:
            raise CobsError("zero byte inside COBS block")
        out += block
        i = end
        if code != 0xFF and i < n:
            out.append(0)
    return bytes(out)


class FrameSplitter:
    """Accumulates a byte stream and yields complete COBS frames split on 0x00."""

    def __init__(self, max_frame: int = 1024) -> None:
        self._buf = bytearray()
        self._max = max_frame
        self.overflows = 0

    def feed(self, chunk: bytes) -> list[bytes]:
        frames: list[bytes] = []
        for byte in chunk:
            if byte == 0:
                if self._buf:
                    frames.append(bytes(self._buf))
                self._buf.clear()
                continue
            if len(self._buf) >= self._max:
                self._buf.clear()  # garbage or a lost delimiter: drop and resync
                self.overflows += 1
            self._buf.append(byte)
        return frames
