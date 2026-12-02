"""Export the camera-depth model to ONNX, once, so the app needs only ONNX Runtime.

    uv run --with "transformers>=4.45" --with onnx python tools/export_depth_onnx.py

Model: Depth Anything V2 Small, fine-tuned for indoor metric depth (Hypersim), from the
official depth-anything organisation on Hugging Face. Apache-2.0 (the V2 Small weights
only; Base/Large/Giant are CC-BY-NC-4.0 and must not be swapped in). See LICENSES.md.

Downloads ~99 MB of weights at a pinned commit and writes
models/depth_metric_indoor_small_<H>x<W>.onnx (git-ignored; config expects 252x448). Then
it checks ONNX Runtime against PyTorch on a random image. The graph has a fixed input
size (the app reads it from the file); re-export to change it. The output is depth in
metres along the optical axis (z), capped at 20 m by the model's sigmoid head.

The export needs PyTorch: run it after `uv sync --extra vision` (or add --with torch).
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

REPO = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
REVISION = "8078d68a9c75a972131914f6afd0c1723be0da7f"  # pinned: 2024-08-27
OUT_DIR = Path("models")


class DepthOnly(torch.nn.Module):
    """Wraps the Hugging Face model so the graph has one input and one output."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.model(pixel_values=pixel_values).predicted_depth  # type: ignore[no-any-return]


def main() -> None:
    from transformers import AutoModelForDepthEstimation

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None)
    # 252x448 = 16:9, the webcam's and the glasses camera's shape: a picture padded to
    # another shape reads farther (MEASUREMENTS.md). 252x336 for a 4:3 camera.
    ap.add_argument("--height", type=int, default=252, help="multiple of 14")
    ap.add_argument("--width", type=int, default=448, help="multiple of 14")
    args = ap.parse_args()
    if args.height % 14 or args.width % 14:
        raise SystemExit("height and width must be multiples of 14 (the ViT patch size)")
    if args.out is None:
        args.out = OUT_DIR / f"depth_metric_indoor_small_{args.height}x{args.width}.onnx"

    model = AutoModelForDepthEstimation.from_pretrained(REPO, revision=REVISION).eval()
    wrapped = DepthOnly(model).eval()
    dummy = torch.randn(1, 3, args.height, args.width)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapped,
        (dummy,),
        str(args.out),
        input_names=["pixel_values"],
        output_names=["depth"],
        opset_version=17,
        dynamo=False,
    )

    import onnxruntime as ort

    sess = ort.InferenceSession(str(args.out), providers=["CPUExecutionProvider"])
    x = torch.randn(1, 3, args.height, args.width)
    with torch.no_grad():
        ref = wrapped(x).numpy()
    got = sess.run(None, {"pixel_values": x.numpy()})[0]
    err = float(np.max(np.abs(ref - got)))
    print(f"{args.height}x{args.width}: output {got.shape}, max |torch - onnx| = {err:.2e} m")
    if err > 1e-2:
        raise SystemExit("ONNX output does not match PyTorch")
    digest = hashlib.sha256(args.out.read_bytes()).hexdigest()
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB) sha256 {digest}")


if __name__ == "__main__":
    main()
