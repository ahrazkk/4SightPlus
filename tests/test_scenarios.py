"""Scenario tests: the full system in virtual time (SIMULATED, not measured)."""

from pathlib import Path

from foursight.app.recorder import Recorder, replay
from foursight.app.simrun import SimEvent, run_sim
from foursight.config import AppConfig
from foursight.contracts import McuMode

CFG = AppConfig()


def test_branch_at_head_height_warns_in_time() -> None:
    """G1/N3: an overhanging branch a cane would miss. Walking at 1.4 m/s."""
    res = run_sim(CFG, "branch", 3.0)
    dist = dict(res.user_to_obstacle_m)
    first_warn = next(t for t, th in res.mcu_threat if th[1] >= 1)
    first_high = next(t for t, th in res.mcu_threat if th[1] >= 3)
    assert dist[first_warn] >= 2.0  # warned with >= 2 m to go (target: 2.3 m)
    assert dist[first_high] >= 1.0
    assert any(on for _, on, _ in res.motors)
    assert not res.speech()  # unknown object: haptics and earcons, never speech
    assert res.link_bad == 0 and res.link_gaps == 0


def test_empty_floor_has_no_false_alarms() -> None:
    """N7/S4: standing, then walking with head bob, over an empty floor: no alerts at all."""
    for scenario in ("empty", "empty_walk"):
        res = run_sim(CFG, scenario, 10.0)
        assert not res.cues, scenario
        assert all(th == (0, 0, 0) for _, th in res.mcu_threat), scenario
        assert not any(left or right for t, left, right in res.motors if t > 1.0), scenario


def test_person_approaching_is_announced_once_then_haptic() -> None:
    res = run_sim(CFG, "person", 6.0)
    speech = [c.text for _, c in res.speech()]
    assert speech[0].startswith("person, 12 o'clock")
    assert sum(1 for s in speech if s.startswith("person")) <= 2  # re-announce only on halving
    assert any(c.kind == "haptic" for _, c in res.cues)


def test_button_with_nothing_ahead_never_says_clear() -> None:
    res = run_sim(CFG, "empty", 3.0, events=(SimEvent(1.0, "press_a"),))
    assert [(c.kind, c.text) for _, c in res.cues] == [("earcon", "none")]


def test_host_crash_mcu_goes_standalone_and_keeps_buzzing() -> None:
    """G4/S1: the safety loop does not depend on the host."""
    res = run_sim(CFG, "branch", 3.0, events=(SimEvent(0.5, "host_crash"),))
    standalone_at = [t for t, m in res.mcu_mode if m == McuMode.STANDALONE and t > 0.5]
    assert standalone_at and standalone_at[0] - 0.5 <= 0.6  # 500 ms heartbeat timeout
    assert any(left or right for t, left, right in res.motors if t > 1.5)


def test_tof_fault_is_announced() -> None:
    """S3: failures are announced, never silent."""
    res = run_sim(CFG, "hallway", 6.0, events=(SimEvent(4.0, "tof_fault"),))
    assert "range sensor fault" in [c.text for _, c in res.speech()]


def test_long_press_describe_is_honest() -> None:
    res = run_sim(CFG, "empty", 4.0, events=(SimEvent(3.5, "long_a"),))
    assert "description unavailable" in [c.text for _, c in res.speech()]


def test_recorded_session_replays_deterministically(tmp_path: Path) -> None:
    log = tmp_path / "s.jsonl"
    rec = Recorder(log)
    run_sim(
        CFG,
        "hallway",
        8.0,
        recorder=rec,
        events=(SimEvent(2.0, "press_a"), SimEvent(5.0, "press_b")),
    )
    rec.close()
    result = replay(log)
    assert result.ticks > 100
    assert result.deterministic, result.mismatches[:1]
