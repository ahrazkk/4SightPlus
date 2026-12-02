"""A webcam that is unplugged and plugged back in must come back by itself."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from foursight.devices.camera import OpenCVCamera


class FakeCapture:
    """Delivers `good` frames, then fails forever (the unplugged device's dead handle)."""

    def __init__(self, good: int) -> None:
        self.good = good
        self.released = False

    def read(self) -> tuple[bool, Any]:
        if self.good > 0:
            self.good -= 1
            return True, np.zeros((360, 640, 3), dtype=np.uint8)
        return False, None

    def release(self) -> None:
        self.released = True


def test_a_lost_camera_is_closed_and_reopened() -> None:
    opened: list[FakeCapture] = []
    plugged = iter([True, False, True])  # works, unplugged at the next open, back again

    class Cam(OpenCVCamera):
        RETRY_S = 0.05

        def _open(self) -> Any | None:
            if not next(plugged, True):
                return None
            opened.append(FakeCapture(good=3))
            return opened[-1]

    cam = Cam()
    cam.start()
    deadline = time.monotonic() + 3.0
    while len(opened) < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    cam.stop()
    assert len(opened) >= 2  # reopened after the failures
    assert opened[0].released  # the dead handle was closed, not reused
    assert cam.reopened >= 1
    assert cam.slot.peek() is not None
