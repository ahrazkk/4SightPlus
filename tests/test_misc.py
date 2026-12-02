from pathlib import Path

import pytest
from pydantic import ValidationError

from foursight.clock import McuClockSync
from foursight.config import load_config
from foursight.contracts import RawDetection
from foursight.devices.protocol import HapticPattern
from foursight.mailbox import LatestSlot
from foursight.perception.tracker import IouTracker, iou
from foursight.sim.haptics_model import HapticsPlayer, pattern_on

ROOT = Path(__file__).parent.parent


def test_default_config_loads_and_overrides() -> None:
    cfg = load_config(ROOT / "config" / "default.yaml", {"detector.imgsz": 320})
    assert cfg.detector.imgsz == 320
    assert cfg.safety.warn_mm == 2300


def test_config_rejects_typos() -> None:
    with pytest.raises(ValidationError):
        load_config(None, {"detector.imgszz": 320})


def test_latest_slot_counts_overwrites() -> None:
    slot: LatestSlot[int] = LatestSlot()
    slot.put(1)
    slot.put(2)
    slot.put(3)
    got = slot.wait_newer(0, timeout=0.1)
    assert got == (3, 3)
    assert slot.overwritten == 2
    assert slot.wait_newer(3, timeout=0.01) is None


def test_clock_sync_min_offset_and_wrap() -> None:
    c = McuClockSync()
    assert c.observe(1_000_000, 101.003) == pytest.approx(101.003)
    c.observe(1_100_000, 101.101)  # this one arrived faster: offset shrinks
    assert c.offset_s == pytest.approx(100.001)
    c2 = McuClockSync()
    c2.observe(0xFFFF_FF00, 10.0)
    t = c2.observe(0x0000_0100, 10.0009)  # u32 wrapped; arrived with more delay
    assert t == pytest.approx(10.0 + 0.000512, abs=1e-6)  # 512 us after the first frame


def test_tracker_keeps_ids_and_needs_two_hits() -> None:
    tr = IouTracker()
    a = RawDetection("person", 0.9, (100, 100, 200, 300))
    first = tr.update([a], 0.0)
    assert first[0][0] is None  # tentative
    second = tr.update([RawDetection("person", 0.9, (105, 100, 205, 300))], 0.05)
    tid = second[0][0]
    assert tid is not None
    third = tr.update([RawDetection("person", 0.9, (110, 102, 210, 302))], 0.1)
    assert third[0][0] == tid
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0


def test_tracker_does_not_merge_classes() -> None:
    tr = IouTracker(min_hits=1)
    p = tr.update([RawDetection("person", 0.9, (0, 0, 10, 10))], 0.0)[0][0]
    c = tr.update([RawDetection("chair", 0.9, (0, 0, 10, 10))], 0.05)[0][0]
    assert p != c


def test_haptic_patterns() -> None:
    assert pattern_on(HapticPattern.CONTINUOUS, 12345)
    assert pattern_on(HapticPattern.PULSE_SLOW, 10) and not pattern_on(
        HapticPattern.PULSE_SLOW, 100
    )
    hp = HapticsPlayer()
    hp.set_threat((0, 3, 0))
    assert hp.output(0) == (True, True)  # centre -> both motors
    hp.set_threat((2, 0, 0))
    assert hp.output(10) == (True, False)
    hp.set_threat((0, 0, 0))
    hp.set_fault(HapticPattern.FAULT_HOST_LOST, 1000)
    assert hp.output(1100) == (True, True) and hp.output(1350) == (False, False)


def test_tracker_survives_a_camera_stall() -> None:
    """Tracks age by processed frames: a 2 s gap with no frames forgets nothing."""
    tr = IouTracker()
    box = (100.0, 100.0, 200.0, 300.0)
    tid = None
    for k in range(3):
        tid = tr.update([RawDetection("person", 0.9, box)], k * 0.066)[0][0]
    after = tr.update([RawDetection("person", 0.9, box)], 0.2 + 2.0)[0][0]
    assert tid is not None and after == tid


def test_tracker_drops_tracks_after_missed_frames() -> None:
    tr = IouTracker(max_missed=3)
    box = (100.0, 100.0, 200.0, 300.0)
    for k in range(3):
        tr.update([RawDetection("person", 0.9, box)], k * 0.066)
    for k in range(3):
        tr.update([], 0.3 + k * 0.066)
    assert tr.update([RawDetection("person", 0.9, box)], 1.0)[0][0] is None  # new, tentative
