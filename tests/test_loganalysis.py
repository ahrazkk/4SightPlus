"""Log investigation tools behind the MCP server, on real simulated sessions."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from foursight.app import loganalysis
from foursight.app.recorder import Recorder
from foursight.app.simrun import SimEvent, run_sim
from foursight.config import AppConfig


def record(tmp: Path, name: str, scenario: str, seconds: float, *events: SimEvent) -> str:
    rec = Recorder(tmp / name)
    run_sim(AppConfig(), scenario, seconds, recorder=rec, events=events)
    rec.close()
    return name


def test_explain_a_buzz_with_evidence(tmp_path: Path) -> None:
    name = record(tmp_path, "branch.jsonl", "branch", 3.0)
    earcons = loganalysis.cues(name, kind="earcon", runs_dir=tmp_path)
    assert earcons, "the branch scenario should beep"
    when = earcons[0]["t_s"]
    ans = loganalysis.explain(name, when, window_s=0.01, runs_dir=tmp_path)
    moment = ans["moments"][0]
    hazard = moment["hazards"][0]
    assert hazard["what"] == "unknown obstacle" and hazard["range_source"] == "tof"
    assert hazard["range_m"] is not None and hazard["range_m"] < 1.6
    assert any(e.startswith("line ") and "range frame" in e for e in moment["evidence"])
    assert moment["range_sensor"]["nearest_valid_m_by_sector"]["centre"] is not None


def test_fault_timeline_and_listing(tmp_path: Path) -> None:
    name = record(tmp_path, "fault.jsonl", "hallway", 6.0, SimEvent(4.0, "tof_fault"))
    faults = loganalysis.fault_timeline(name, runs_dir=tmp_path)
    assert [f["fault"] for f in faults] == ["range_fault"]
    assert 4.0 <= faults[0]["from_s"] <= 4.5
    listing = loganalysis.list_sessions(tmp_path)
    assert listing[0]["session"] == "fault.jsonl" and listing[0]["mcu"] == "sim"


def test_only_bare_session_names_are_accepted(tmp_path: Path) -> None:
    record(tmp_path, "ok.jsonl", "empty", 1.0)
    assert loganalysis.resolve("ok", tmp_path).name == "ok.jsonl"
    with pytest.raises(FileNotFoundError):
        loganalysis.resolve("../pyproject.toml", tmp_path)


def test_mcp_server_exposes_tools() -> None:
    pytest.importorskip("mcp")
    from foursight.mcp_server import server

    tools = asyncio.run(server.list_tools())
    names = {t.name for t in tools}
    assert {"list_sessions", "explain", "cues", "fault_timeline", "describe_calls"} <= names


def test_explain_cites_the_camera_depth_grid(tmp_path: Path) -> None:
    rec = Recorder(tmp_path / "depth.jsonl")
    cfg = AppConfig.model_validate({"camera": {"source": "sim"}})
    run_sim(cfg, "hallway", 2.0, recorder=rec, depth_oracle=True)
    rec.close()
    ans = loganalysis.explain("depth.jsonl", 1.5, window_s=0.01, runs_dir=tmp_path)
    moment = ans["moments"][0]
    assert any("camera depth grid" in ev for ev in moment["evidence"])
    assert moment["camera_depth"]["frame_age_ms"] >= 200.0  # the oracle arrives 0.2 s late
