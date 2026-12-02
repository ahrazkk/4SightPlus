"""Single-slot "latest value" mailbox.

Sensor data must never queue. If inference is slower than the camera, a queue
makes latency grow without bound; a single slot that the producer overwrites keeps
latency bounded to one frame and simply counts the frames that were skipped.
"""

from __future__ import annotations

import threading


class LatestSlot[T]:
    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._value: T | None = None
        self._version = 0
        self.overwritten = 0  # values replaced before anyone read them
        self._read_version = 0

    def put(self, value: T) -> None:
        with self._cond:
            if self._version != self._read_version:
                self.overwritten += 1
            self._value = value
            self._version += 1
            self._cond.notify_all()

    def peek(self) -> T | None:
        with self._cond:
            return self._value

    def wait_newer(self, seen_version: int, timeout: float) -> tuple[int, T] | None:
        """Block until a value newer than seen_version exists; return (version, value)."""
        with self._cond:
            if not self._cond.wait_for(lambda: self._version > seen_version, timeout=timeout):
                return None
            self._read_version = self._version
            assert self._value is not None
            return self._version, self._value
