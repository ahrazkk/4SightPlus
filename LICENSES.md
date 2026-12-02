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
| torch / torchvision (via ultralytics) | 2.15.0+cpu / 0.29.2 | BSD-3-Clause | |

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
