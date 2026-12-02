"""MoGe-2 ViT-S (Microsoft, MIT) as a second camera-depth model, for comparison.

Why this model (reports/Close range depth for 4Sight.md): unlike Depth Anything V2 Small
metric-Hypersim it was trained on real indoor depth (ARKitScenes, ScanNet++, Taskonomy
and more, 24 datasets) and it is told the camera's focal length instead of assuming the
training camera's. Neither guarantees close-range accuracy: nobody has published that.

Setup (one time, both git-ignored):
    git clone https://github.com/microsoft/MoGe third_party/MoGe   (code, MIT)
    models/moge-2-vits-normal/model.pt  from huggingface.co/Ruicheng/moge-2-vits-normal
    (140.6 MB, MIT, sha256 79a16621...3e1dc; see LICENSES.md)

It runs MoGe's own network code with the project's CPU PyTorch. MoGe's inference also
calls two helper packages; neither is needed here, so neither is installed:
- utils3d: used only to turn depth into a 3D point map and a camera matrix. Only
  depth is needed.
- scipy: used for a one-number fit, the depth offset that makes the predicted points
  project onto their pixels with the known focal length. _solve_shift does the same
  fit with Gauss-Newton in numpy.
huggingface_hub is imported at the top of MoGe's module but only used to download, and
the weights here are a local file. Both missing packages get empty stand-ins.

The weights are a PyTorch pickle; MoGe loads them with torch.load(weights_only=True),
which refuses to run code from the file.
"""

from __future__ import annotations

import importlib.util
import math
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from foursight.clock import now
from foursight.perception.depth import DepthMap, ray_length_factor
from foursight.perception.geometry import CameraIntrinsics

DEFAULT_CODE = Path("third_party/MoGe")
DEFAULT_WEIGHTS = Path("models/moge-2-vits-normal/model.pt")


# Imported at the top of MoGe's modules, never called on the depth path used here.
_STAND_INS: dict[str, tuple[str, ...]] = {
    "utils3d": ("pt", "np"),
    "huggingface_hub": ("hf_hub_download",),
    "scipy": (),
    "scipy.signal": ("fftconvolve",),
    "scipy.optimize": ("least_squares",),
}


def _stand_in(name: str, attrs: tuple[str, ...]) -> None:
    top = name.split(".")[0]
    if name in sys.modules:
        return
    if top not in sys.modules and importlib.util.find_spec(top) is not None:
        return  # really installed: use it
    mod = types.ModuleType(name)

    def unavailable(*_: object, **__: object) -> None:
        raise RuntimeError(f"{name} is not installed; only MoGe depth inference is supported")

    for attr in attrs:
        setattr(mod, attr, unavailable)
    sys.modules[name] = mod
    if "." in name:
        setattr(sys.modules[top], name.split(".")[1], mod)


def view_plane_uv(width: int, height: int) -> npt.NDArray[np.float32]:
    """MoGe's pixel grid: centred, scaled by the half-diagonal (geometry_torch.py)."""
    aspect = width / height
    sx = aspect / math.sqrt(1 + aspect * aspect)
    sy = 1 / math.sqrt(1 + aspect * aspect)
    u = np.linspace(-sx * (width - 1) / width, sx * (width - 1) / width, width)
    v = np.linspace(-sy * (height - 1) / height, sy * (height - 1) / height, height)
    uu, vv = np.meshgrid(u, v, indexing="xy")
    return np.stack([uu, vv], axis=-1).astype(np.float32)


def _solve_shift(
    uv: npt.NDArray[np.float32], xyz: npt.NDArray[np.float32], focal: float, iters: int = 30
) -> float:
    """min over s of |focal * xy / (z + s) - uv|^2 (MoGe's solve_optimal_shift)."""
    xy, z = xyz[:, :2].astype(np.float64), xyz[:, 2].astype(np.float64)
    target = uv.astype(np.float64)
    s = 0.0
    floor = -float(z.min()) + 1e-3  # keep every point in front of the camera
    for _ in range(iters):
        d = np.maximum(z + s, 1e-6)
        r = focal * xy / d[:, None] - target
        j = -focal * xy / (d * d)[:, None]
        step = float((r * j).sum() / max((j * j).sum(), 1e-12))
        s_new = max(s - step, floor)
        if abs(s_new - s) < 1e-6:
            s = s_new
            break
        s = s_new
    return s


class MoGeEstimator:
    """Same interface as DepthEstimator: estimate() -> DepthMap (distance along the ray)."""

    name = "MoGe-2 ViT-S (PyTorch, CPU)"

    def __init__(
        self,
        weights: Path = DEFAULT_WEIGHTS,
        code_dir: Path = DEFAULT_CODE,
        num_tokens: int | None = None,
    ) -> None:
        if not (code_dir / "moge").is_dir():
            raise FileNotFoundError(f"MoGe code not found in {code_dir} (see module docstring)")
        if not weights.exists():
            raise FileNotFoundError(f"MoGe weights not found: {weights}")
        if str(code_dir.resolve()) not in sys.path:
            sys.path.insert(0, str(code_dir.resolve()))
        for name, attrs in _STAND_INS.items():
            _stand_in(name, attrs)
        from moge.model.v2 import MoGeModel

        self.model: Any = MoGeModel.from_pretrained(weights).eval()
        lo, _ = self.model.num_tokens_range
        self.num_tokens = int(num_tokens or lo)  # fewest tokens: fastest on a CPU

    def estimate(
        self,
        image: npt.NDArray[np.uint8],
        intr: CameraIntrinsics,
        frame_id: int,
        t_capture: float,
    ) -> DepthMap:
        import cv2
        import torch
        import torch.nn.functional as F

        t0 = now()
        h, w = image.shape[:2]
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0)[None]
        with torch.inference_mode():
            out = self.model.forward(x, num_tokens=self.num_tokens)
        points = out["points"].float()[0]  # (H, W, 3), affine up to a z shift
        mask = out["mask"].float()[0] > 0.5
        scale = float(out["metric_scale"].float().reshape(-1)[0])
        # Our real focal length, in MoGe's units (relative to half the image diagonal).
        focal = intr.fx / (math.hypot(w, h) / 2.0)
        small = F.interpolate(points.permute(2, 0, 1)[None], (64, 64), mode="nearest")[0]
        small_mask = F.interpolate(mask[None, None].float(), (64, 64), mode="nearest")[0, 0] > 0
        xyz = small.permute(1, 2, 0).numpy()[small_mask.numpy()]
        uv = view_plane_uv(w, h)
        uv_small = cv2.resize(uv, (64, 64), interpolation=cv2.INTER_NEAREST)[small_mask.numpy()]
        shift = _solve_shift(uv_small, xyz, focal) if len(xyz) >= 2 else 0.0
        z = (points[..., 2].numpy() + shift) * scale
        reliable = mask.numpy() & (z > 0)
        rng = (np.where(reliable, z, 0.0) * ray_length_factor(w, h, intr)).astype(np.float32)
        return DepthMap(frame_id, t_capture, t0, now(), rng, (intr.width, intr.height), reliable)
