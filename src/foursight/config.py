"""Application config. YAML in, validated objects out. Config picks implementations."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from foursight.decide.arbiter import ArbiterConfig
from foursight.fusion.fuse import DepthMode, FusionConfig
from foursight.fusion.hazards import HazardConfig
from foursight.safety import SafetyConfig


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class CameraCfg(_Strict):
    source: Literal["webcam", "sim", "video", "none"] = "webcam"
    index: int = 0
    width: int = 640
    height: int = 480
    hfov_deg: float = 70.0  # used until a calibration file exists
    intrinsics: Path | None = None  # camera.yaml from `foursight calibrate`
    video: Path | None = None


class DetectorCfg(_Strict):
    kind: Literal["ultralytics", "oracle", "none"] = "ultralytics"
    weights: str = "models/yolo26n.pt"
    imgsz: int = 640
    conf: float = 0.35
    device: str = "cpu"


class McuCfg(_Strict):
    kind: Literal["sim", "serial"] = "sim"
    port: str = "COM5"
    scenario: str = "empty"
    noisy: bool = True


class AudioCfg(_Strict):
    kind: Literal["sounddevice", "console", "none"] = "sounddevice"
    speech_dir: Path = Path("assets/speech")
    volume: float = 0.6
    sample_rate: int = 22050


class DescribeCfg(_Strict):
    enabled: bool = True  # needs ANTHROPIC_API_KEY (env, Windows user env, or .env)
    model: str = "claude-opus-5-5"
    effort: Literal["low", "medium", "high"] = "low"
    timeout_s: float = 15.0
    max_width: int = 768
    require_consent: bool = True


class DepthCfg(_Strict):
    """Camera depth (Depth Anything V2-S metric indoor). An estimate; see perception/depth.py."""

    enabled: bool = True  # needs the `depth` extra and the exported model file
    # 16:9 like the webcam and the glasses camera: padding a 16:9 picture into a 4:3
    # input made it read ~40% farther (measured). Export others with --height/--width.
    model: Path = Path("models/depth_metric_indoor_small_252x448.onnx")
    threads: int = 0  # ONNX Runtime intra-op threads; 0 = its default
    # Depth and the detector take turns on the CPU. Measured on the laptop (MEASUREMENTS.md):
    # 2 Hz keeps ~11 detections/s; 3 Hz drops to ~9.
    max_hz: float = 2.0
    scale: float = 1.0  # multiplies the model's output; calibrate with a tape measure
    # Rescale by the focal-length ratio of our camera to the training camera's
    # (Hypersim: 886.81 px over a 768 px short side). See depth.focal_correction.
    focal_correction: bool = True
    # Drop a whole depth frame when it would make a person impossibly big (a person
    # ~0.5 m away read 2.3 m: 1.6 m wide). See depth.size_check.
    size_check: bool = True
    # Below this texture score a pixel's depth is "unknown": blank or dark frames and
    # plain surfaces make the model invent a wall 1-2 m away (MEASUREMENTS.md).
    min_texture: float = 10.0
    # Older depth (grid or per-track range) is not used. At 2 Hz a reading is up to
    # ~0.8 s old before the next one lands, so this must be longer than that.
    max_age_s: float = 1.0
    grid_cols: int = 16
    grid_rows: int = 12
    # Where camera-depth obstacles count: auto = everywhere when the ToF is simulated but
    # the camera is real (it cannot see the same room), otherwise outside the ToF cone.
    obstacles: Literal["auto", "outside_tof", "everywhere", "off"] = "auto"


class RecordCfg(_Strict):
    enabled: bool = True
    dir: Path = Path("runs")


class AppConfig(_Strict):
    camera: CameraCfg = Field(default_factory=CameraCfg)
    detector: DetectorCfg = Field(default_factory=DetectorCfg)
    mcu: McuCfg = Field(default_factory=McuCfg)
    audio: AudioCfg = Field(default_factory=AudioCfg)
    record: RecordCfg = Field(default_factory=RecordCfg)
    describe: DescribeCfg = Field(default_factory=DescribeCfg)
    depth: DepthCfg = Field(default_factory=DepthCfg)
    safety: SafetyConfig = Field(default_factory=SafetyConfig)
    fusion: FusionConfig = Field(default_factory=FusionConfig)
    hazards: HazardConfig = Field(default_factory=HazardConfig)
    arbiter: ArbiterConfig = Field(default_factory=ArbiterConfig)
    decision_hz: float = 20.0
    camera_timeout_s: float = 1.0
    detection_max_age_s: float = 0.5

    def depth_mode(self) -> DepthMode:
        """Resolve depth.obstacles=auto from the camera and MCU sources."""
        mode = self.depth.obstacles
        if mode != "auto":
            return mode
        real_camera = self.camera.source in ("webcam", "video")
        return "everywhere" if real_camera and self.mcu.kind == "sim" else "outside_tof"


def load_config(path: Path | None, overrides: dict[str, object] | None = None) -> AppConfig:
    data: dict[str, object] = {}
    if path is not None:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"{path}: top level must be a mapping")
        data = loaded
    for dotted, value in (overrides or {}).items():
        node = data
        *parents, leaf = dotted.split(".")
        for p in parents:
            child = node.setdefault(p, {})
            if not isinstance(child, dict):
                raise ValueError(f"override {dotted}: {p} is not a section")
            node = child
        node[leaf] = value
    return AppConfig.model_validate(data)
