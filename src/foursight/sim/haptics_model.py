"""Non-blocking haptic pattern player. Mirror of firmware/src/haptics.c.

Each motor's on/off state is a pure function of the current time and the
patterns that are active, so the player never sleeps and never blocks.
"""

from __future__ import annotations

from dataclasses import dataclass

from foursight.devices.protocol import HapticPattern

# (on_ms, period_ms) for repeating pulse trains. Rate rises with threat, like a parking sensor.
PULSES: dict[int, tuple[int, int]] = {
    HapticPattern.PULSE_SLOW: (80, 600),
    HapticPattern.PULSE_FAST: (80, 250),
    HapticPattern.TAP: (60, 1_000_000),  # one short tap per command
}
# Fault patterns: n long pulses (300 on / 200 off) at the start of each repeat period.
FAULTS: dict[int, tuple[int, int]] = {
    HapticPattern.FAULT_HOST_LOST: (3, 30_000),
    HapticPattern.FAULT_SENSOR: (2, 5_000),
}
LEVEL_PATTERN = {
    0: HapticPattern.OFF,
    1: HapticPattern.PULSE_SLOW,
    2: HapticPattern.PULSE_FAST,
    3: HapticPattern.CONTINUOUS,
}

LEFT, RIGHT = 0, 1


def pattern_on(pattern: int, elapsed_ms: int) -> bool:
    if pattern == HapticPattern.OFF or elapsed_ms < 0:
        return False
    if pattern == HapticPattern.CONTINUOUS:
        return True
    if pattern in PULSES:
        on, period = PULSES[pattern]
        return elapsed_ms % period < on
    if pattern in FAULTS:
        count, period = FAULTS[pattern]
        phase = elapsed_ms % period
        return phase < count * 500 and phase % 500 < 300
    return False


@dataclass
class _Cmd:
    pattern: int = HapticPattern.OFF
    start_ms: int = 0
    until_ms: int = 0


class HapticsPlayer:
    def __init__(self) -> None:
        self._level = [0, 0]
        self._cmd = [_Cmd(), _Cmd()]
        self._fault = HapticPattern.OFF
        self._fault_start = 0

    def set_threat(self, threat: tuple[int, int, int]) -> None:
        """Side motor for the side sector, both motors for the centre sector."""
        left, centre, right = threat
        self._level = [max(left, centre), max(right, centre)]

    def command(self, mask: int, pattern: int, duration_ms: int, now_ms: int) -> None:
        for m in (LEFT, RIGHT):
            if mask & (1 << m):
                self._cmd[m] = _Cmd(pattern, now_ms, now_ms + duration_ms)

    def set_fault(self, pattern: int, now_ms: int) -> None:
        if pattern != self._fault:
            self._fault = HapticPattern(pattern)
            self._fault_start = now_ms

    def output(self, now_ms: int) -> tuple[bool, bool]:
        out = []
        for m in (LEFT, RIGHT):
            base = LEVEL_PATTERN[self._level[m]]
            on = pattern_on(base, now_ms)
            cmd = self._cmd[m]
            if now_ms < cmd.until_ms:
                on = on or pattern_on(cmd.pattern, now_ms - cmd.start_ms)
            if base == HapticPattern.OFF and now_ms >= cmd.until_ms:
                on = on or pattern_on(self._fault, now_ms - self._fault_start)
            out.append(on)
        return out[0], out[1]
