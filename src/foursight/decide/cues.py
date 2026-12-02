"""Spoken vocabulary, phrase building and the "never say clear" guard (S4).

Speech is built from a small set of pre-rendered clips (class names, clock
positions, distance bands, faults), so it plays instantly and works offline.
"""

from __future__ import annotations

import re

from foursight.contracts import Hazard
from foursight.perception.geometry import clock_hour, distance_band

# S4: the system never offers false reassurance. Enforced on every spoken string.
BANNED_WORDS = ("clear", "safe", "nothing", "all good", "no obstacle", "free")

DISTANCE_CLIPS = {
    "very close": "dist_very_close",
    "1 metre": "dist_1m",
    "2 metres": "dist_2m",
    "3 or more metres": "dist_3m_plus",
}

FAULT_TEXT = {
    "range_fault": "range sensor fault",
    "link_lost": "sensor fault",
    "camera_fault": "camera fault",
    "mcu_restart": "sensor restart",
}

CLASS_NAMES = (
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
    "traffic light",
    "stop sign",
    "fire hydrant",
    "bench",
    "chair",
    "couch",
    "dining table",
    "potted plant",
    "dog",
    "obstacle",  # unknown object from the range sensor
)


def clip_id(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def build_vocabulary() -> dict[str, str]:
    """clip id -> text to synthesise. tools/make_speech_clips.py renders these."""
    vocab: dict[str, str] = {clip_id(c): c for c in CLASS_NAMES}
    for h in range(1, 13):
        vocab[f"clock_{h}"] = f"{h} o'clock"
    for text, cid in DISTANCE_CLIPS.items():
        vocab[cid] = text
    for text in FAULT_TEXT.values():
        vocab[clip_id(text)] = text
    vocab["description_unavailable"] = "description unavailable"
    vocab["speech_muted"] = "speech muted"
    vocab["speech_on"] = "speech on"
    for text in vocab.values():
        assert_no_reassurance(text)
    return vocab


class ReassuranceError(AssertionError):
    pass


def assert_no_reassurance(text: str) -> None:
    lowered = text.lower()
    for word in BANNED_WORDS:
        if re.search(rf"\b{re.escape(word)}\b", lowered):
            raise ReassuranceError(f"S4 violation: {text!r} contains {word!r}")


def scrub_reassurance(text: str) -> str:
    """Drop any sentence that offers reassurance. For free text such as cloud replies.

    The fixed vocabulary can be checked once; a language model's reply cannot, so any
    sentence containing a banned word is removed rather than risking "the path is clear".
    """
    sentences = re.split(r"(?<=[.!?;])\s+", text.strip())
    kept = []
    for sentence in sentences:
        try:
            assert_no_reassurance(sentence)
        except ReassuranceError:
            continue
        kept.append(sentence)
    return " ".join(kept).strip()


def hazard_phrase(h: Hazard) -> tuple[str, tuple[str, ...]]:
    """'person, 1 o'clock, 2 metres' plus the clip ids that say it."""
    name = h.cls or "obstacle"
    hour = clock_hour(h.bearing_deg)
    parts = [name, f"{hour} o'clock"]
    clips = [clip_id(name), f"clock_{hour}"]
    if h.range_m is not None:
        band = distance_band(h.range_m)
        parts.append(band)
        clips.append(DISTANCE_CLIPS[band])
    text = ", ".join(parts)
    assert_no_reassurance(text)
    return text, tuple(clips)


def estimate_speech_s(text: str, wpm: float = 165.0) -> float:
    """At 150-180 words per minute, 5 words take about 1.7-2.0 s (design N6)."""
    words = len(text.replace(",", " ").split())
    return 0.2 + words * 60.0 / wpm


VOCABULARY = build_vocabulary()
