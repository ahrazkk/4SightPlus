"""Describe mode (F8) with a fake Claude client: no network, no key, no cost."""

from __future__ import annotations

import base64
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from foursight.contracts import ButtonEvent, ButtonId, ButtonPress, Detection
from foursight.decide.arbiter import Arbiter
from foursight.decide.cues import scrub_reassurance
from foursight.describe.describe import (
    UNAVAILABLE,
    ConsentGate,
    SceneDescriber,
    blur_people,
    clean_reply,
    read_env_file,
)


def person(box: tuple[float, float, float, float], cls: str = "person") -> Detection:
    return Detection(0.0, 1, cls, 0.9, box, 0.0, -5.0, 5.0, 10.0, -10.0, None)


def noisy_image() -> np.ndarray[Any, np.dtype[np.uint8]]:
    rng = np.random.default_rng(0)
    return rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)


class FakeMessages:
    def __init__(self, reply: str, stop_reason: str = "end_turn") -> None:
        self.reply, self.stop_reason = reply, stop_reason
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return SimpleNamespace(
            stop_reason=self.stop_reason,
            model=kwargs["model"],
            content=[SimpleNamespace(type="text", text=self.reply)],
        )


def fake_client(reply: str, stop_reason: str = "end_turn") -> Any:
    return SimpleNamespace(beta=SimpleNamespace(messages=FakeMessages(reply, stop_reason)))


def test_blur_hits_person_heads_only() -> None:
    img = noisy_image()
    before = img.copy()
    n = blur_people(img, (person((100, 100, 300, 460)), person((400, 50, 600, 300), "chair")))
    assert n == 1
    head = (slice(100, 240), slice(100, 300))
    assert img[head].std() < before[head].std() * 0.5  # heavily smoothed
    assert np.array_equal(img[300:460, 100:300], before[300:460, 100:300])  # body untouched
    assert np.array_equal(img[50:300, 400:600], before[50:300, 400:600])  # chair untouched


def test_describer_sends_blurred_jpeg_and_returns_clean_text() -> None:
    client = fake_client("A person at 12 o'clock, about 2 metres. The path is clear.")
    d = SceneDescriber(client=client)
    img = noisy_image()
    res = d.describe(img, (person((100, 100, 300, 460)),))
    assert res.ok and res.people_blurred == 1
    assert res.text == "A person at 12 o'clock, about 2 metres."  # reassurance scrubbed (S4)
    call = client.beta.messages.calls[0]
    assert call["model"] == "claude-opus-5-5"
    assert call["fallbacks"] == "default"
    image_block = call["messages"][0]["content"][0]
    jpeg = base64.standard_b64decode(image_block["source"]["data"])
    assert jpeg[:2] == b"\xff\xd8"  # a JPEG, not raw pixels
    assert np.array_equal(img, noisy_image())  # the caller's frame is not modified


def test_refusal_and_empty_replies_are_honest() -> None:
    assert SceneDescriber(client=fake_client("x", "refusal")).describe(noisy_image(), ()).text == (
        UNAVAILABLE
    )
    assert not SceneDescriber(client=fake_client("   ")).describe(noisy_image(), ()).ok


def test_clean_reply_caps_length_and_scrubs() -> None:
    assert clean_reply("It is safe to walk.") == UNAVAILABLE
    assert len(clean_reply("word " * 80).split()) == 30
    assert scrub_reassurance("Chair at 2 o'clock. Nothing else.") == "Chair at 2 o'clock."


def test_consent_needs_a_second_press(tmp_path: Path) -> None:
    gate = ConsentGate(tmp_path / "consent.json")
    assert gate.on_long_press(0.0) == "ask"
    assert gate.on_long_press(30.0) == "ask"  # too late: asks again
    assert gate.on_long_press(35.0) == "go"
    assert gate.granted() and ConsentGate(tmp_path / "consent.json").on_long_press(0) == "go"


def test_env_file_parsing(tmp_path: Path) -> None:
    f = tmp_path / ".env"
    f.write_text("# comment\nANTHROPIC_API_KEY=\nOTHER=1\n", encoding="utf-8")
    assert read_env_file(f, "ANTHROPIC_API_KEY") is None  # blank slot means no key
    f.write_text('ANTHROPIC_API_KEY="abc"\n', encoding="utf-8")
    assert read_env_file(f, "ANTHROPIC_API_KEY") == "abc"


def test_arbiter_long_press_requests_and_speaks_reply() -> None:
    arb = Arbiter()
    cues = arb.step(0.0, [], [ButtonPress(0.0, ButtonId.A, ButtonEvent.LONG)], set(), None, True)
    assert arb.s.describe_requested and [c.kind for c in cues] == ["earcon"]
    arb.s.describe_requested = False
    spoken = arb.step(2.0, [], [], set(), None, True, free_text="A bench at 2 o'clock. All clear.")
    speech = [c for c in spoken if c.kind == "speech"]
    assert [c.text for c in speech] == ["A bench at 2 o'clock."]
    assert speech[0].clips == ()  # live TTS, not pre-rendered clips


def test_long_press_without_key_says_unavailable() -> None:
    arb = Arbiter()
    cues = arb.step(0.0, [], [ButtonPress(0.0, ButtonId.A, ButtonEvent.LONG)], set())
    assert [c.text for c in cues if c.kind == "speech"] == ["description unavailable"]
