"""Object detectors behind one interface. Config picks the implementation.

The detector only names things. Safety is owned by the range sensors, because
COCO has no stairs, curb, pole, door or branch classes.
"""

from __future__ import annotations

from typing import Any, Protocol

from foursight.contracts import RawDetection
from foursight.devices.camera import CameraFrame

# COCO classes that matter to a pedestrian (design section 9.4).
WALKING_CLASSES: tuple[str, ...] = (
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
    "traffic light",
    "stop sign",
    "fire hydrant",
    "bench",
    "chair",
    "couch",
    "dining table",
    "potted plant",
    "dog",
)


class Detector(Protocol):
    name: str

    def detect(self, frame: CameraFrame) -> list[RawDetection]: ...


class NullDetector:
    """No vision: the system still runs on range data alone (degraded mode G4)."""

    name = "none"

    def detect(self, frame: CameraFrame) -> list[RawDetection]:
        return []


class OracleDetector:
    """Simulator ground truth: perfect boxes for labelled obstacles. Simulated, not measured."""

    name = "oracle"

    def detect(self, frame: CameraFrame) -> list[RawDetection]:
        return list(frame.oracle or ())


class UltralyticsDetector:
    """Ultralytics YOLO (YOLO26n by default). Licence: AGPL-3.0, see LICENSES.md.

    YOLO26 is NMS-free end to end: the network outputs final boxes, so there is no
    separate non-maximum-suppression step to run or tune.
    """

    def __init__(
        self,
        weights: str = "yolo26n.pt",
        imgsz: int = 640,
        conf: float = 0.35,
        device: str = "cpu",
        classes: tuple[str, ...] = WALKING_CLASSES,
    ) -> None:
        import os
        from pathlib import Path

        if Path(weights).exists():
            # Privacy: a pip-installed Ultralytics sends anonymous usage events and runs
            # online checks whenever it sees a network. With the weights already on disk
            # nothing needs the network, so go offline before the first import.
            os.environ.setdefault("YOLO_OFFLINE", "true")
        from ultralytics import YOLO

        self.model: Any = YOLO(weights)
        self.name = f"ultralytics:{weights}@{imgsz}"
        self.imgsz, self.conf, self.device = imgsz, conf, device
        names: dict[int, str] = self.model.names
        self.class_ids = [i for i, n in names.items() if n in classes]
        self.names = names
        self.warmup()

    def warmup(self) -> None:
        """Pay the one-time costs (lazy torch imports, graph fusing) before the live loop.

        Measured on the laptop: the first predict() took ~18 s and later ones ~43 ms
        (2026-12-01), so without this the first seconds of a session have no vision at all.
        """
        import numpy as np

        blank = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        self.model.predict(blank, imgsz=self.imgsz, device=self.device, verbose=False)

    def detect(self, frame: CameraFrame) -> list[RawDetection]:
        results = self.model.predict(
            frame.image,
            imgsz=self.imgsz,
            conf=self.conf,
            device=self.device,
            classes=self.class_ids,
            verbose=False,
        )
        out: list[RawDetection] = []
        boxes = results[0].boxes
        if boxes is None:
            return out
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy()
        for (x1, y1, x2, y2), c, k in zip(xyxy, confs, clss, strict=True):
            out.append(
                RawDetection(
                    cls=self.names[int(k)],
                    conf=float(c),
                    bbox_xyxy=(float(x1), float(y1), float(x2), float(y2)),
                )
            )
        return out
