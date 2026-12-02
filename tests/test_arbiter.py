import math

from hypothesis import given, settings
from hypothesis import strategies as st

from foursight.contracts import ButtonEvent, ButtonId, ButtonPress, Cue, Hazard
from foursight.decide.arbiter import Arbiter, ArbiterConfig
from foursight.decide.cues import BANNED_WORDS, VOCABULARY, assert_no_reassurance


def hz(
    key: str,
    cls: str | None,
    rng: float | None,
    bearing: float = 0.0,
    sev: int = 0,
    ttc: float | None = None,
    track: int | None = 1,
    imp: float = 1.0,
) -> Hazard:
    return Hazard(key, 0.0, bearing, rng, "fused" if rng else None, ttc, cls, sev, track, imp)


def press(t: float, b: ButtonId = ButtonId.A, e: ButtonEvent = ButtonEvent.SHORT) -> ButtonPress:
    return ButtonPress(t, b, e)


def run(
    arb: Arbiter, timeline: list[tuple[float, list[Hazard], list[ButtonPress]]]
) -> list[tuple[float, Cue]]:
    out: list[tuple[float, Cue]] = []
    for t, hazards, buttons in timeline:
        out += [(t, c) for c in arb.step(t, hazards, buttons, set())]
    return out


def test_new_person_announced_once() -> None:
    arb = Arbiter()
    person = hz("track:1", "person", 3.0, bearing=20.0)
    cues = run(arb, [(i * 0.05, [person], []) for i in range(100)])  # 5 s
    speech = [c for _, c in cues if c.kind == "speech"]
    assert len(speech) == 1
    assert speech[0].text == "person, 1 o'clock, 3 or more metres"


def test_reannounce_when_range_halves() -> None:
    arb = Arbiter()
    t = 0.0
    arb.step(t, [hz("track:1", "person", 4.0)], [], set())
    cues = arb.step(3.0, [hz("track:1", "person", 1.9)], [], set())
    assert [c.text for c in cues if c.kind == "speech"] == ["person, 12 o'clock, 2 metres"]


def test_furniture_not_proactive_but_on_request() -> None:
    arb = Arbiter()
    chair = hz("track:2", "chair", 2.0, bearing=-30.0)
    assert not [c for c in arb.step(0.0, [chair], [], set()) if c.kind == "speech"]
    cues = arb.step(0.5, [chair], [press(0.5)], set())
    assert [c.text for c in cues if c.kind == "speech"] == ["chair, 11 o'clock, 2 metres"]


def test_request_with_nothing_gives_neutral_tone_not_words() -> None:
    cues = Arbiter().step(0.0, [], [press(0.0)], set())
    assert [(c.kind, c.text) for c in cues] == [("earcon", "none")]


def test_request_waits_for_channel_then_expires() -> None:
    cfg = ArbiterConfig()
    arb = Arbiter(cfg)
    arb.step(0.0, [hz("track:1", "person", 3.0)], [], set())  # speech starts at t=0
    cues = arb.step(0.5, [hz("track:1", "person", 3.0)], [press(0.5)], set())
    assert not [c for c in cues if c.kind == "speech"]  # channel busy, request pending
    later = arb.step(3.0, [hz("track:1", "person", 3.0)], [], set())
    assert [c.reason for c in later if c.kind == "speech"] == ["button A"]


def test_mute_silences_proactive_but_not_requests_or_faults() -> None:
    arb = Arbiter()
    arb.step(0.0, [], [press(0.0, ButtonId.B)], set())
    assert not [
        c for c in arb.step(0.1, [hz("track:1", "person", 3.0)], [], set()) if c.kind == "speech"
    ]
    fault = arb.step(2.5, [], [], {"camera_fault"})
    assert [c.text for c in fault if c.kind == "speech"] == ["camera fault"]


def test_fault_announced_once_per_onset() -> None:
    arb = Arbiter()
    texts = []
    for i in range(200):
        t = i * 0.05
        texts += [c.text for c in arb.step(t, [], [], {"range_fault"}) if c.kind == "speech"]
    assert texts == ["range sensor fault"]


def test_imminent_sends_haptic_and_stops_speech() -> None:
    arb = Arbiter()
    arb.step(0.0, [hz("track:1", "person", 3.0)], [], set())  # speaking until ~2.7 s
    close = hz("track:1", "person", 0.9, sev=3, ttc=0.7)
    cues = arb.step(0.5, [close], [], set())
    kinds = [c.kind for c in cues]
    assert "stop_speech" in kinds and "haptic" in kinds
    hap = next(c for c in cues if c.kind == "haptic")
    assert hap.priority == 0 and hap.haptic_mask == 0b11


def test_pure_tof_imminent_left_to_mcu() -> None:
    h = Hazard("sector:CENTRE", 0.0, 0.0, 0.4, "tof", None, None, 3)
    cues = Arbiter().step(0.0, [h], [], set())
    assert not [c for c in cues if c.kind == "haptic"]  # the MCU already buzzes for this


def test_earcon_interval_shrinks_with_distance() -> None:
    def beeps(rng: float) -> int:
        arb = Arbiter()
        h = hz("sector:CENTRE", None, rng, sev=2, track=None)
        return sum(
            1 for i in range(60) for c in arb.step(i * 0.05, [h], [], set()) if c.kind == "earcon"
        )

    assert beeps(0.6) > beeps(1.4)


def test_vocabulary_never_reassures() -> None:
    for text in VOCABULARY.values():
        assert_no_reassurance(text)
    assert "clear" in BANNED_WORDS


hazard_st = st.builds(
    hz,
    key=st.sampled_from(["track:1", "track:2", "track:3", "sector:LEFT", "sector:CENTRE"]),
    cls=st.sampled_from(["person", "car", "chair", "dog", None]),
    rng=st.one_of(st.none(), st.floats(0.2, 8.0)),
    bearing=st.floats(-60, 60),
    sev=st.integers(0, 3),
    ttc=st.one_of(st.none(), st.floats(0.1, 5.0)),
    track=st.sampled_from([1, 2, 3, None]),
    imp=st.floats(0, 3),
)
step_st = st.tuples(
    st.lists(hazard_st, max_size=4),
    st.lists(st.sampled_from(["a", "b", "long", None]), max_size=1),
    st.sets(st.sampled_from(["range_fault", "camera_fault", "link_lost"])),
)


@settings(max_examples=150, deadline=None)
@given(st.lists(step_st, min_size=1, max_size=120))
def test_property_speech_rate_and_no_reassurance(
    steps: list[tuple[list[Hazard], list[str | None], set[str]]],
) -> None:
    """N6 and S4 for any input sequence: speech starts >= 2 s apart, never reassuring."""
    arb = Arbiter()
    last = -math.inf
    for i, (hazards, btns, faults) in enumerate(steps):
        t = i * 0.05
        buttons = []
        for b in btns:
            if b == "a":
                buttons.append(press(t))
            elif b == "b":
                buttons.append(press(t, ButtonId.B))
            elif b == "long":
                buttons.append(press(t, ButtonId.A, ButtonEvent.LONG))
        for c in arb.step(t, hazards, buttons, set(faults)):
            assert_no_reassurance(c.text)
            if c.kind == "speech":
                assert t - last >= 2.0 - 1e-9
                last = t


def test_track_id_switch_is_not_a_new_person() -> None:
    """Regression (webcam, 2026-12-02): a 2 s camera stall gave the same person a new ID."""
    arb = Arbiter()
    first = run(
        arb, [(i * 0.05, [hz("track:1", "person", None, bearing=2.0)], []) for i in range(80)]
    )
    later = run(
        arb, [(4.0 + i * 0.05, [hz("track:2", "person", None, bearing=4.0)], []) for i in range(80)]
    )
    assert len([c for _, c in first if c.kind == "speech"]) == 1
    assert not [c for _, c in later if c.kind == "speech"]


def test_stationary_person_not_reannounced_after_10s() -> None:
    arb = Arbiter()
    still = hz("track:1", "person", 3.0)
    cues = run(arb, [(i * 0.05, [still], []) for i in range(500)])  # 25 s
    assert len([c for _, c in cues if c.kind == "speech"]) == 1


def test_approaching_person_gets_a_reminder_after_10s() -> None:
    arb = Arbiter()
    closing = hz("track:1", "person", 3.0, ttc=4.0)
    cues = run(arb, [(i * 0.05, [closing], []) for i in range(260)])  # 13 s
    assert len([c for _, c in cues if c.kind == "speech"]) == 2
