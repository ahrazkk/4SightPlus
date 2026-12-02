# Licences

Checked 2026-12-01 from installed package metadata, except where a URL is given.

## Python runtime dependencies

| Package | Version | Licence | Notes |
|---|---|---|---|
| numpy | 2.5.5 | BSD-3-Clause (+ 0BSD, MIT, Zlib parts) | |
| opencv-python | 5.1.0.95 | Apache-2.0 (OpenCV); wheel packaging MIT | |
| pydantic / pydantic-core | 2.14.4 / 2.50.5 | MIT | config validation |
| pyserial | 3.5 | BSD-3-Clause | MCU link |
| PyYAML | 6.0.4 | MIT | |
| sounddevice | 0.5.6 | MIT | bundles PortAudio (MIT) on Windows/macOS |
| **ultralytics** (optional `vision` extra) | 8.4.225 | **AGPL-3.0** | YOLO26n code and weights. Fine for a public open-source repo. A closed commercial product would need an Ultralytics Enterprise licence, or an Apache-2.0 detector (RF-DETR, YOLOX; re-check their current licences). |
| **anthropic** (optional `ai` extra) | 2.16.0 | Apache-2.0 | describe mode (Claude vision) |
| **mcp** (optional `ai` extra) | 2.3.0 | MIT | MCP log server |
| pillow | 13.0.0 | MIT-CMU (HPND) | dashboard fonts |
| **onnxruntime** (optional `depth` extra) | 1.32.0 | MIT | runs the camera-depth model. Pulls in protobuf 7.36.2 (BSD-3-Clause) and flatbuffers 25.12.19 (Apache-2.0) |
| torch / torchvision (via ultralytics) | 2.15.0+cpu / 0.29.2 | BSD-3-Clause | |

## Camera-depth model (checked 2026-12-02)

| Item | Licence | In repo? |
|---|---|---|
| Depth Anything V2 **Small**, metric indoor fine-tune (Hypersim), `depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf` at commit `8078d68a` | **Apache-2.0**: the upstream README says "Depth-Anything-V2-Small model is under the Apache-2.0 license", and the same weights' original card (`Depth-Anything-V2-Metric-Hypersim-Small`) is tagged apache-2.0 | **no**: `tools/export_depth_onnx.py` downloads it and writes `models/*.onnx` (git-ignored) |
| Depth Anything V2 **Base / Large / Giant** | **CC-BY-NC-4.0** (non-commercial) | not used. Do not swap them in. |
| MoGe code (`microsoft/MoGe`, commit `74fbce05`), comparison only | **MIT** (its vendored DINOv2 code: Apache-2.0) | **no**: cloned into `third_party/MoGe` (git-ignored); only `moge.model.v2` is imported. Its other dependencies (utils3d, scipy, huggingface_hub, flex-gemm, gradio...) are not installed: `perception/moge_depth.py` explains the stand-ins |
| MoGe-2 ViT-S weights (`Ruicheng/moge-2-vits-normal`, commit `26b477f4`, linked from the MoGe README) | **MIT** by the Hugging Face tag; the README states no separate weight licence | **no**: `models/moge-2-vits-normal/model.pt` (git-ignored). Trained on 24 datasets, some non-commercial (e.g. ScanNet++, Taskonomy); whether their terms reach the weights is an open legal question (reports/Close range depth for 4Sight.md) |
| Export-time only: transformers 5.25.0, onnx 1.23.2 | Apache-2.0, Apache-2.0 | not dependencies; used through `uv run --with` |

## Development tools

pytest (MIT), hypothesis (**MPL-2.0**, test-only), mypy (MIT), ruff (MIT).

## Firmware

| Component | Licence | In repo? |
|---|---|---|
| Our firmware sources (`firmware/src`) | same as the repo | yes |
| Raspberry Pi Pico SDK | BSD-3-Clause | no (installed separately) |
| TinyUSB | MIT | no (ships with the Pico SDK) |
| ST VL53L5CX ULD | dual: ST proprietary SLA0081 **or BSD-3-Clause**, at the user's choice ([source header](https://raw.githubusercontent.com/ST-mirror/VL53L5CX_ULD_driver/en/VL53L5CX_ULD_API/src/vl53l5cx_api.c)) | **no**: download into `firmware/third_party/vl53l5cx_uld/` |
| akionu/pico-vl53l5cx (reference port) | BSD-3-Clause | no |

## Generated assets

- **Speech clips** (`assets/speech/*.wav`) are generated on each machine with the OS's own
  TTS (Windows SAPI voices, or espeak-ng, GPL-3.0, on Linux). They are git-ignored and not
  redistributed.
- **Piper / piper1-gpl** (GPL-3.0) was considered for nicer voices and not used.
- **Model weights** (`models/*.pt`) are downloaded by Ultralytics (AGPL-3.0) and git-ignored.
- **MoGe-2 ViT-S** (`models/moge-2-vits-normal/model.pt`, 140.6 MB, sha256
  `79a16621…3e1dc`, matching the Hugging Face listing) was downloaded on 2026-12-02 with
  the user's approval. MoGe loads it with `torch.load(weights_only=True)`.
- **Depth model** (`models/depth_metric_indoor_small_252x448.onnx`, 99.1 MB, sha256
  `39c39738…d54d3a`; the earlier 4:3 export `…_252x336.onnx` was `e8b34c4f…bb099`) is
  exported locally from the Apache-2.0 weights above and git-ignored.
