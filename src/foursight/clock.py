"""Host time and MCU clock alignment."""

from __future__ import annotations

import math
import time


def now() -> float:
    """Host-monotonic seconds. Every timestamp in the pipeline uses this clock."""
    return time.monotonic()


class McuClockSync:
    """Maps MCU timestamps (u32 microseconds, wrapping every ~71.6 min) to host time.

    For each frame we know host_rx_time = t_mcu + offset + one_way_delay, and the
    delay is never negative. So the smallest (host_rx_time - t_mcu) seen so far is
    the best estimate of the offset: the minimum one-way delay. Good to about a
    millisecond over USB, which is plenty to line up range frames with camera frames.
    """

    WRAP_US = 1 << 32

    def __init__(self) -> None:
        self._last_raw: int | None = None
        self._wraps = 0
        self.offset_s = math.inf

    def unwrap_us(self, t_us: int) -> int:
        if self._last_raw is not None and t_us < self._last_raw - self.WRAP_US // 2:
            self._wraps += 1
        self._last_raw = t_us
        return t_us + self._wraps * self.WRAP_US

    def observe(self, t_us: int, host_rx: float) -> float:
        """Update with one frame and return its time on the host clock."""
        t_mcu = self.unwrap_us(t_us) / 1e6
        self.offset_s = min(self.offset_s, host_rx - t_mcu)
        return t_mcu + self.offset_s

    def to_host(self, t_us: int) -> float:
        """Convert without updating the offset (e.g. for a frame already observed)."""
        if math.isinf(self.offset_s):
            raise RuntimeError("no frames observed yet")
        unwrapped = t_us + self._wraps * self.WRAP_US
        return unwrapped / 1e6 + self.offset_s
