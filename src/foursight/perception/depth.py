"""Camera depth: one image -> distance per pixel, as an ESTIMATE.

Model: Depth Anything V2 Small, fine-tuned for indoor metric depth on Hypersim
(Apache-2.0). tools/export_depth_onnx.py exports it to ONNX once, and ONNX Runtime
runs it on the CPU.

What this is and is not:
- An estimate from one image. The model learned what indoor scenes usually look like;
  nothing is measured. Glass, mirrors, posters and screens can fool it.
- Its metric scale assumes the training camera (Hypersim: 886.81 px focal, 1024x768).
  A wider lens makes everything look farther away, so the output is rescaled by the
  ratio of focal lengths (focal_correction). Measured on simulator renders, this took
  the bias at 70 deg from +31% to about +8% and made it the same at 50, 60 and 70 deg
  (MEASUREMENTS.md).
- Feed it the camera's own shape. A 16:9 picture padded into a 4:3 input read about
  40% farther than the same picture unpadded (measured, webcam), so the exported input
  is 16:9 like the webcam and the glasses camera.
- It cannot judge close range. A person ~0.5 m from the webcam read 2.3 m (measured;
  the distance is the user's estimate). size_check drops any frame that would make a
  person impossibly big; the ToF is what measures close range.
- Where the picture has too little texture (a blank, dark or covered camera; a plain
  wall), the model still answers, with a made-up surface 1-2 m away: a black frame came
  back as a "wall" at 1.16 m. Those pixels are marked unreliable and give no range at
  all. Unknown stays unknown; the ToF covers what the camera cannot judge.
- Ranked below the ToF and above the size-based "mono" guess. It is labelled "depth"
  wherever it appears (hazard table, logs, report).
- Never sent to the safety MCU. The MCU's haptics come only from its own ToF.

Each frame gives two outputs:
- DepthMap: dense. Each tracked box of the same frame is measured on it (TrackDepth).
  Later detections of that track carry the range, rescaled by how the box has grown
  or shrunk since (see attach_depth).
- DepthGrid: a coarse grid of foreground distances for the decision pipeline. It is
  small enough to log every frame, so replay stays exact.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import numpy.typing as npt

from foursight.clock import now
from foursight.contracts import DepthGrid, Detection, DetectionBatch
from foursight.perception.geometry import CameraIntrinsics, bearing_deg, elevation_deg

FloatMap = npt.NDArray[np.float32]

# ImageNet normalisation, from the model's preprocessor_config.json.
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
PAD_BGR = tuple(round(float(m) * 255) for m in MEAN[::-1])  # pads normalise to ~0
MIN_RELIABLE_FRACTION = 0.5  # a box or grid cell needs this much textured picture


@dataclass(frozen=True)
class DepthMap:
    frame_id: int
    t_capture: float
    t_infer_start: float
    t_infer_end: float
    range_m: FloatMap  # distance along each pixel's ray, at map resolution
    image_size: tuple[int, int]  # (width, height) of the camera frame boxes refer to
    reliable: npt.NDArray[np.bool_]  # enough texture around the pixel to judge depth

    def region_range(self, rows: slice, cols: slice, pct: float) -> float | None:
        """A low percentile of the reliable distances in a region, or None (unknown)
        when less than half of it has enough texture."""
        ok = self.reliable[rows, cols]
        if ok.size == 0 or ok.mean() < MIN_RELIABLE_FRACTION:
            return None
        return float(np.percentile(self.range_m[rows, cols][ok], pct))

    def box_range(self, bbox_xyxy: tuple[float, float, float, float], pct: float) -> float | None:
        """The nearest solid part of a box: a low percentile of the distances inside it.

        Low, not the median, because a box also holds background behind the object."""
        w, h = self.image_size
        mh, mw = self.range_m.shape
        x1, y1, x2, y2 = bbox_xyxy
        c1 = max(0, min(mw - 1, int(x1 * mw / w)))
        c2 = max(c1 + 1, min(mw, math.ceil(x2 * mw / w)))
        r1 = max(0, min(mh - 1, int(y1 * mh / h)))
        r2 = max(r1 + 1, min(mh, math.ceil(y2 * mh / h)))
        return self.region_range(slice(r1, r2), slice(c1, c2), pct)


def texture_mask(
    image: npt.NDArray[np.uint8], out_w: int, out_h: int, min_texture: float, window: int = 11
) -> npt.NDArray[np.bool_]:
    """True where the picture has enough local texture for depth to mean something.

    The camera frame is area-downscaled to the depth map's size first (which also
    averages away sensor noise). Score: mean |Sobel x| + |Sobel y| of the lightly
    blurred grey image over a window. Measured at 336 px wide: blank 0, dark sensor
    noise 5-6, real photos 45-90 median per cell (5th percentile 12-29), flat
    simulator faces 0-13 (MEASUREMENTS.md)."""
    import cv2

    small = cv2.resize(image, (out_w, out_h), interpolation=cv2.INTER_AREA)
    grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    smooth = cv2.GaussianBlur(grey, (5, 5), 1.0)
    mag = np.abs(cv2.Sobel(smooth, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(smooth, cv2.CV_32F, 0, 1))
    return np.asarray(cv2.blur(mag, (window, window)) >= min_texture, dtype=np.bool_)


def letterbox(
    image: npt.NDArray[np.uint8], in_w: int, in_h: int
) -> tuple[npt.NDArray[np.uint8], tuple[int, int, int, int]]:
    """Fit the image inside the model input without stretching it; pad the rest.

    Returns the padded image and the (x, y, w, h) of the picture inside it, so the
    output can be cropped back to exactly the camera's field of view."""
    import cv2

    h, w = image.shape[:2]
    s = min(in_w / w, in_h / h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    ox, oy = (in_w - nw) // 2, (in_h - nh) // 2
    out = np.empty((in_h, in_w, 3), dtype=np.uint8)
    out[:] = PAD_BGR
    out[oy : oy + nh, ox : ox + nw] = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_CUBIC)
    return out, (ox, oy, nw, nh)


# Training camera (Hypersim): 1024x768 pictures, 886.81 px focal length. Training
# resized each picture by its SHORT side (to 518 px, then cropped square), so what the
# model learned is the focal length as a fraction of the input's short side.
TRAIN_FOCAL_PX = 886.81
TRAIN_SHORT_SIDE_PX = 768


def focal_correction(intr: CameraIntrinsics, fitted_w: int, input_w: int, input_h: int) -> float:
    """Rescale for a camera whose focal length differs from the training camera's.

    The model judges distance partly from how big familiar things look. Seen through a
    shorter focal length (wider view), they look smaller, so it guesses too far by
    f_train / f_ours. Both are taken in model-input pixels over the input's short side
    (fitted_w is the picture's width inside the input). For 4:3 this equals comparing
    horizontal fields of view; for 16:9 it does not, and on 16:9 simulator renders the
    width version read 15-27% short while this one was within about 13%
    (MEASUREMENTS.md)."""
    f_ours = intr.fx * (fitted_w / intr.width) / min(input_w, input_h)
    return f_ours / (TRAIN_FOCAL_PX / TRAIN_SHORT_SIDE_PX)


def ray_length_factor(map_w: int, map_h: int, intr: CameraIntrinsics) -> FloatMap:
    """Per-pixel factor from depth along the optical axis (z) to distance along the ray.

    The model outputs z. The rest of the system speaks in distance along the line of
    sight, like the ToF, so off-axis pixels are scaled by sqrt(1 + x^2 + y^2)."""
    u = (np.arange(map_w, dtype=np.float32) + 0.5) * (intr.width / map_w)
    v = (np.arange(map_h, dtype=np.float32) + 0.5) * (intr.height / map_h)
    x = (u - intr.cx) / intr.fx
    y = (v - intr.cy) / intr.fy
    return np.sqrt(1.0 + x[None, :] ** 2 + y[:, None] ** 2).astype(np.float32)


def to_grid(
    dm: DepthMap, intr: CameraIntrinsics, cols: int, rows: int, pct: float, note: str = ""
) -> DepthGrid:
    """Coarse foreground distance per cell, with each cell's centre bearing/elevation."""
    mh, mw = dm.range_m.shape
    xs = np.linspace(0, mw, cols + 1).round().astype(int)
    ys = np.linspace(0, mh, rows + 1).round().astype(int)
    dist: list[float] = []
    for r in range(rows):
        for c in range(cols):
            v = dm.region_range(slice(ys[r], ys[r + 1]), slice(xs[c], xs[c + 1]), pct)
            dist.append(0.0 if v is None else round(v, 3))  # 0 = no reliable depth
    sx, sy = intr.width / mw, intr.height / mh
    bearings = tuple(round(bearing_deg((xs[c] + xs[c + 1]) / 2 * sx, intr), 2) for c in range(cols))
    elevs = tuple(round(elevation_deg((ys[r] + ys[r + 1]) / 2 * sy, intr), 2) for r in range(rows))
    return DepthGrid(dm.t_capture, dm.frame_id, cols, rows, bearings, elevs, tuple(dist), note)


# The biggest a real object of the class can look, box included: (width, height) m.
# Generous on purpose (shoulders are ~0.45 m): this catches depth that is wrong by a
# lot, not by 20%. Only people for now: their boxes are mostly filled by the person.
# A chair, bicycle or dog box is mostly background, so its low percentile can land on
# the wall behind and condemn a good frame.
MAX_SIZE_M: dict[str, tuple[float, float]] = {"person": (1.0, 2.2)}


def size_check(dm: DepthMap, batch: DetectionBatch, pct: float) -> str | None:
    """Why this depth frame cannot be right, or None when nothing contradicts it.

    A box's angles and a distance give a size: at range r an angle a spans at least
    2 r sin(a/2) (less if the object is slanted, never more). The visible part of an
    object is never bigger than the object, so a box cut off by the frame edge still
    gives a valid lower bound. If that bound is bigger than any real one, the range is
    impossible. Near the camera the model reads everything too far (measured: a person
    ~0.5 m away read 2.3 m and the desk in front of them 1-1.6 m), so the rest of the
    near picture is suspect too and the whole frame is dropped. It is NOT one wrong
    scale for the picture: rescaling sim frames to the true floor left a person at 1 m
    still reading 1.8 m (MEASUREMENTS.md)."""
    assert batch.frame_id == dm.frame_id
    for d in batch.detections:
        limits = MAX_SIZE_M.get(d.cls)
        if limits is None:
            continue
        r = dm.box_range(d.bbox_xyxy, pct)
        if r is None:
            continue
        a_w = math.radians(d.bearing_right_deg - d.bearing_left_deg)
        a_h = math.radians(d.elev_top_deg - d.elev_bottom_deg)
        w, h = 2 * r * math.sin(a_w / 2), 2 * r * math.sin(a_h / 2)
        if w > limits[0] or h > limits[1]:
            what, size = ("wide", w) if w / limits[0] >= h / limits[1] else ("tall", h)
            return f"{d.cls} {size:.1f} m {what} at {r:.1f} m"
    return None


def without_depth(dm: DepthMap) -> DepthMap:
    """The same frame with every pixel unknown: no ranges, no grid, a grey inset."""
    return replace(dm, reliable=np.zeros_like(dm.reliable))


EDGE_MARGIN_PX = 3.0  # a box this close to the top/bottom edge is cut off by the frame
MAX_SIZE_RATIO = 2.0  # beyond this the box changed too much to trust (pose, occlusion)


@dataclass(frozen=True)
class TrackDepth:
    """Depth of each tracked object, measured on one frame with that frame's own boxes.

    by_track maps track id -> (range m, box height px, box cut off by the frame edge)."""

    t_capture: float
    frame_id: int
    image_h: int
    by_track: dict[int, tuple[float, float, bool]]


def _cut_off(y1: float, y2: float, image_h: int) -> bool:
    return y1 <= EDGE_MARGIN_PX or y2 >= image_h - EDGE_MARGIN_PX


def track_depths(dm: DepthMap, batch: DetectionBatch, pct: float) -> TrackDepth:
    """Measure every tracked box of the frame the depth map was made from.

    Depth runs ~2 Hz and finishes ~0.2-0.3 s after capture. Using the boxes of that same
    frame keeps box and depth aligned even when the head turns in between."""
    assert batch.frame_id == dm.frame_id
    image_h = batch.image_size[1]
    ranges: dict[int, tuple[float, float, bool]] = {}
    for d in batch.detections:
        if d.track_id is None:
            continue
        r = dm.box_range(d.bbox_xyxy, pct)
        if r is not None:
            y1, y2 = d.bbox_xyxy[1], d.bbox_xyxy[3]
            ranges[d.track_id] = (r, y2 - y1, _cut_off(y1, y2, image_h))
    return TrackDepth(dm.t_capture, dm.frame_id, image_h, ranges)


def attach_depth(
    dets: tuple[Detection, ...], td: TrackDepth | None, max_age_s: float
) -> tuple[Detection, ...]:
    """Give each tracked detection a depth range, brought up to date by its box size.

    Depth fixes the scale once; after that, apparent size is inversely proportional to
    distance, so range_now = range_then x height_then / height_now. That keeps ranges
    moving at the detector's rate (~11 Hz) between depth frames (~2 Hz). When either
    box is cut off by the frame edge, or the size changed too much (the object turned,
    sat down, was half hidden), the old range is kept, stamped with its own older time,
    so closing speed and TTC are computed from when it was actually measured."""
    if td is None:
        return dets
    out: list[Detection] = []
    for d in dets:
        entry = td.by_track.get(d.track_id) if d.track_id is not None else None
        if entry is None or d.t_capture - td.t_capture > max_age_s:
            out.append(d)
            continue
        r, h_then, cut_then = entry
        y1, y2 = d.bbox_xyxy[1], d.bbox_xyxy[3]
        h_now = y2 - y1
        ratio = h_then / h_now if h_now > 0 else 0.0
        if (
            not cut_then
            and not _cut_off(y1, y2, td.image_h)
            and (1 / MAX_SIZE_RATIO <= ratio <= MAX_SIZE_RATIO)
        ):
            out.append(replace(d, depth_range_m=r * ratio, depth_t=d.t_capture))
        else:
            out.append(replace(d, depth_range_m=r, depth_t=td.t_capture))
    return tuple(out)


class DepthEstimator:
    """ONNX Runtime session around the exported model. One call per frame takes
    ~0.16-0.2 s on a laptop CPU (MEASUREMENTS.md), so it runs in its own thread at a
    capped rate, taking turns with the detector (see LiveApp.compute_lock)."""

    name = "Depth Anything V2-S metric indoor (ONNX)"

    def __init__(
        self,
        model_path: Path,
        threads: int = 0,
        scale: float = 1.0,
        correct_focal: bool = True,
        min_texture: float = 10.0,
    ) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        if threads > 0:
            opts.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        _, _, in_h, in_w = inp.shape
        if not isinstance(in_h, int) or not isinstance(in_w, int):
            raise ValueError(f"{model_path}: expected a fixed input size, got {inp.shape}")
        self.input_name: str = inp.name
        self.in_w, self.in_h = in_w, in_h
        self.scale = scale
        self.correct_focal = correct_focal
        self.min_texture = min_texture
        self._factor_key: tuple[int, int, CameraIntrinsics] | None = None
        self._factor: FloatMap | None = None

    def estimate(
        self,
        image: npt.NDArray[np.uint8],
        intr: CameraIntrinsics,
        frame_id: int,
        t_capture: float,
    ) -> DepthMap:
        import cv2

        t0 = now()
        padded, (ox, oy, nw, nh) = letterbox(image, self.in_w, self.in_h)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = ((rgb - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)
        z = self.sess.run(None, {self.input_name: x})[0][0]
        k = self.scale
        if self.correct_focal:
            k *= focal_correction(intr, nw, self.in_w, self.in_h)
        z = np.asarray(z[oy : oy + nh, ox : ox + nw], dtype=np.float32) * k
        key = (nw, nh, intr)
        if self._factor_key != key or self._factor is None:
            self._factor = ray_length_factor(nw, nh, intr)
            self._factor_key = key
        rng = (z * self._factor).astype(np.float32)
        reliable = texture_mask(image, nw, nh, self.min_texture)
        t1 = now()
        return DepthMap(frame_id, t_capture, t0, t1, rng, (intr.width, intr.height), reliable)
