"""A small IoU tracker that gives detections stable IDs across frames.

Stable IDs are what stop the system announcing the same chair on every frame.
Greedy matching by IoU within the same class is enough at walking speed and
15-30 fps; ByteTrack is the upgrade if crowded scenes need it.
"""

from __future__ import annotations

from dataclasses import dataclass

from foursight.contracts import RawDetection

Box = tuple[float, float, float, float]


def iou(a: Box, b: Box) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


@dataclass
class Track:
    track_id: int
    cls: str
    box: Box
    hits: int
    last_seen: float
    missed: int = 0


class IouTracker:
    def __init__(
        self,
        iou_thresh: float = 0.3,
        max_missed: int = 15,
        min_hits: int = 2,
        max_age_s: float = 5.0,
    ) -> None:
        self.iou_thresh = iou_thresh
        self.max_missed = max_missed  # processed frames without a match before a track dies
        self.max_age_s = max_age_s  # hard upper bound in wall time
        self.min_hits = min_hits
        self.tracks: list[Track] = []
        self._next_id = 1

    def update(self, dets: list[RawDetection], t: float) -> list[tuple[int | None, RawDetection]]:
        """Returns each detection with its track ID, or None while the track is tentative."""
        # Age tracks by frames we actually processed, not by wall time: if the camera
        # stalls for 2 s, nothing was observed, so nothing should be forgotten.
        self.tracks = [
            tr
            for tr in self.tracks
            if tr.missed < self.max_missed and t - tr.last_seen <= self.max_age_s
        ]
        pairs = sorted(
            (
                (iou(tr.box, d.bbox_xyxy), ti, di)
                for ti, tr in enumerate(self.tracks)
                for di, d in enumerate(dets)
                if tr.cls == d.cls
            ),
            reverse=True,
        )
        used_t: set[int] = set()
        assigned: dict[int, int] = {}
        for score, ti, di in pairs:
            if score < self.iou_thresh:
                break
            if ti in used_t or di in assigned:
                continue
            used_t.add(ti)
            assigned[di] = ti
        for ti, tr in enumerate(self.tracks):
            if ti not in used_t:
                tr.missed += 1
        out: list[tuple[int | None, RawDetection]] = []
        for di, d in enumerate(dets):
            if di in assigned:
                tr = self.tracks[assigned[di]]
                tr.box, tr.hits, tr.last_seen, tr.missed = d.bbox_xyxy, tr.hits + 1, t, 0
            else:
                tr = Track(self._next_id, d.cls, d.bbox_xyxy, 1, t)
                self._next_id += 1
                self.tracks.append(tr)
            out.append((tr.track_id if tr.hits >= self.min_hits else None, d))
        return out
