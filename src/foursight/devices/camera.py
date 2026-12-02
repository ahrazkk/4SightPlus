"""Cameras behind one interface: a real webcam, a video file, or the simulator.

Each camera runs its own thread and overwrites a LatestSlot. The capture time is
stamped right after the grab returns, on the host-monotonic clock.
"""

from __future__ import annotations

import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

import numpy as np
import numpy.typing as npt

from foursight.clock import now
from foursight.contracts import RawDetection
from foursight.mailbox import LatestSlot

Image = npt.NDArray[np.uint8]


@dataclass(frozen=True)
class CameraFrame:
    frame_id: int
    t_capture: float
    image: Image
    oracle: tuple[RawDetection, ...] | None = None  # simulator ground truth, if any


class Camera(Protocol):
    slot: LatestSlot[CameraFrame]
    last_frame_t: float | None

    def start(self) -> None: ...
    def stop(self) -> None: ...


class _ThreadedCamera:
    def __init__(self) -> None:
        self.slot: LatestSlot[CameraFrame] = LatestSlot()
        self.last_frame_t: float | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._next_id = 0

    def _publish(self, image: Image, t: float, oracle: tuple[RawDetection, ...] | None) -> None:
        self.slot.put(CameraFrame(self._next_id, t, image, oracle))
        self._next_id += 1
        self.last_frame_t = t

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name=type(self).__name__, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        raise NotImplementedError

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)


class OpenCVCamera(_ThreadedCamera):
    def __init__(self, index: int = 0, width: int = 640, height: int = 480) -> None:
        super().__init__()
        self.index, self.width, self.height = index, width, height
        self.error: str | None = None

    def _run(self) -> None:
        import cv2

        # DirectShow opens webcams much faster than MSMF on Windows.
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        cap = cv2.VideoCapture(self.index, backend)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # do not let the driver queue stale frames
        if not cap.isOpened():
            self.error = f"could not open camera {self.index}"
            return
        try:
            while not self._stop.is_set():
                ok, img = cap.read()
                t = now()
                if not ok:
                    time.sleep(0.05)
                    continue
                self._publish(cast(Image, img), t, None)
        finally:
            cap.release()


class VideoFileCamera(_ThreadedCamera):
    """Plays a recorded video at its own frame rate, like a live camera would."""

    def __init__(self, path: Path, loop: bool = False) -> None:
        super().__init__()
        self.path, self.loop = path, loop

    def _run(self) -> None:
        import cv2

        cap = cv2.VideoCapture(str(self.path))
        period = 1.0 / (cap.get(cv2.CAP_PROP_FPS) or 30.0)
        try:
            while not self._stop.is_set():
                ok, img = cap.read()
                if not ok:
                    if not self.loop:
                        break
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                self._publish(cast(Image, img), now(), None)
                time.sleep(period)
        finally:
            cap.release()


class SimCamera(_ThreadedCamera):
    """Renders the simulated world. render() must be thread-safe (SimMcuLink provides that)."""

    def __init__(
        self,
        render: Callable[[], tuple[Image, list[RawDetection]]],
        fps: float = 20.0,
    ) -> None:
        super().__init__()
        self.render, self.period = render, 1.0 / fps

    def _run(self) -> None:
        while not self._stop.wait(self.period):
            t = now()
            img, dets = self.render()
            self._publish(img, t, tuple(dets))
