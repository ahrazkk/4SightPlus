"""Application config. YAML in, validated objects out. Config picks implementations."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from foursight.decide.arbiter import ArbiterConfig
from foursight.fusion.fuse import FusionConfig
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
    scenario: str = "hallway"
    noisy: bool = True


class AudioCfg(_Strict):
    kind: Literal["sounddevice", "console", "none"] = "sounddevice"
    speech_dir: Path = Path("assets/speech")
    volume: float = 0.6
    sample_rate: int = 22050


class RecordCfg(_Strict):
    enabled: bool = True
    dir: Path = Path("runs")


class AppConfig(_Strict):
    camera: CameraCfg = Field(default_factory=CameraCfg)
    detector: DetectorCfg = Field(default_factory=DetectorCfg)
    mcu: McuCfg = Field(default_factory=McuCfg)
    audio: AudioCfg = Field(default_factory=AudioCfg)
    record: RecordCfg = Field(default_factory=RecordCfg)
    safety: SafetyConfig = Field(default_factory=SafetyConfig)
    fusion: FusionConfig = Field(default_factory=FusionConfig)
    hazards: HazardConfig = Field(default_factory=HazardConfig)
    arbiter: ArbiterConfig = Field(default_factory=ArbiterConfig)
    decision_hz: float = 20.0
    camera_timeout_s: float = 1.0
    detection_max_age_s: float = 0.5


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
