"""Describe mode (design doc F8): long press -> one privacy-blurred frame -> Claude -> speech.

Flow:
  1. Consent: the first time, the device says what will happen and waits for a second
     long press. Consent is stored locally.
  2. Privacy: every detected person's head region is blurred on the device before the
     image leaves it. No identity or appearance questions are asked or answered.
  3. Claude (vision) gets the image and a strict prompt: hazards and objects, with
     clock directions, under 25 words.
  4. The reply is scrubbed for false reassurance ("clear", "safe") and spoken with live
     TTS. Only the text is logged, never the image.

This is the one feature that needs a network. Everything safety-related stays offline.
"""

from __future__ import annotations

import base64
import json
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from foursight.contracts import Detection
from foursight.decide.cues import scrub_reassurance

Image = npt.NDArray[np.uint8]

DEFAULT_MODEL = "claude-opus-5-5"
UNAVAILABLE = "Description unavailable"

SYSTEM_PROMPT = """You describe a scene for a blind pedestrian wearing camera glasses.
The image is from a head-mounted camera looking straight ahead. Blurred regions are
people's faces, blurred on purpose for privacy.

Reply with one or two short sentences, under 25 words in total, to be read aloud:
- Name obstacles and objects that matter for walking, most important first.
- Give each one a clock direction (12 o'clock is straight ahead, 3 o'clock is right)
  and a rough distance if you can judge it.
- Mention people only as "a person"; never describe their identity, face, age, gender,
  race, clothing, or any other personal trait.
- Never say the way is clear, safe, or empty. If you see nothing notable, say what the
  scene is (for example "An office hallway") without judging safety.
- No preamble, no markdown."""

USER_PROMPT = "What is in front of me?"


def load_api_key() -> str | None:
    """ANTHROPIC_API_KEY from the process env, the Windows user env, or a local .env file.

    The Windows user-level variable is read from the registry so a key set with
    SetEnvironmentVariable(..., "User") works without restarting anything.
    """
    key = os.environ.get("ANTHROPIC_API_KEY")
    if key:
        return key.strip()
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
                value, _ = winreg.QueryValueEx(k, "ANTHROPIC_API_KEY")
                if isinstance(value, str) and value.strip():
                    return value.strip()
        except OSError:
            pass
    return read_env_file(Path(".env"), "ANTHROPIC_API_KEY")


def read_env_file(path: Path, name: str) -> str | None:
    """NAME=value from a .env file; comments and blank values are ignored."""
    if not path.exists():
        return None
    for line in path.read_text(encoding="utf-8").splitlines():
        key, _, value = line.partition("=")
        if key.strip() == name and value.strip():
            return value.strip().strip('"').strip("'")
    return None


def blur_people(image: Image, detections: tuple[Detection, ...], head_frac: float = 0.4) -> int:
    """Blur the upper part of every person box in place. Returns how many were blurred.

    Uses the detector's person boxes instead of a face detector: it also covers people
    seen from behind or in profile, where face detectors miss. head_frac is generous on
    purpose (a standing person's head is ~13 % of their height; a close, cut-off person
    can be mostly head and shoulders).
    """
    import cv2

    h, w = image.shape[:2]
    n = 0
    for d in detections:
        if d.cls != "person":
            continue
        x1, y1, x2, y2 = d.bbox_xyxy
        bh = y2 - y1
        xa, xb = max(0, int(x1)), min(w, int(x2) + 1)
        ya, yb = max(0, int(y1)), min(h, int(y1 + head_frac * bh) + 1)
        if xb - xa < 2 or yb - ya < 2:
            continue
        roi = image[ya:yb, xa:xb]
        small = cv2.resize(roi, (max(1, (xb - xa) // 16), max(1, (yb - ya) // 16)))
        pixel = cv2.resize(small, (xb - xa, yb - ya), interpolation=cv2.INTER_NEAREST)
        image[ya:yb, xa:xb] = cv2.GaussianBlur(pixel, (0, 0), 6)
        n += 1
    return n


def encode_jpeg(image: Image, max_width: int = 768, quality: int = 80) -> bytes:
    import cv2

    h, w = image.shape[:2]
    small = image
    if w > max_width:
        size = (max_width, round(h * max_width / w))
        small = cv2.resize(image, size, interpolation=cv2.INTER_AREA).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return bytes(buf.tobytes())


@dataclass(frozen=True)
class DescribeResult:
    ok: bool
    text: str
    latency_s: float
    people_blurred: int
    error: str = ""
    model: str = ""


def clean_reply(text: str, max_words: int = 30) -> str:
    words = " ".join(text.split()).split(" ")
    out = " ".join(words[:max_words])
    return scrub_reassurance(out) or UNAVAILABLE


class SceneDescriber:
    """One Claude vision call per long press. The client is injectable for tests."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        effort: str = "low",
        timeout_s: float = 15.0,
        max_width: int = 768,
        client: Any | None = None,
    ) -> None:
        self.model, self.effort, self.timeout_s, self.max_width = (
            model,
            effort,
            timeout_s,
            max_width,
        )
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            import anthropic

            key = load_api_key()
            self._client = (
                anthropic.Anthropic(api_key=key, timeout=self.timeout_s, max_retries=1)
                if key
                else anthropic.Anthropic(timeout=self.timeout_s, max_retries=1)
            )
        return self._client

    def describe(self, image: Image, detections: tuple[Detection, ...]) -> DescribeResult:
        t0 = time.perf_counter()
        frame = image.copy()
        n = blur_people(frame, detections)  # privacy first, before anything leaves
        data = base64.standard_b64encode(encode_jpeg(frame, self.max_width)).decode("ascii")
        try:
            import anthropic

            response = self._get_client().beta.messages.create(
                model=self.model,
                max_tokens=300,
                # Server-side refusal fallback (on by default for this model family): if a
                # safety classifier declines, the API retries on a fallback model in-call.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                output_config={"effort": self.effort},
                system=SYSTEM_PROMPT,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/jpeg",
                                    "data": data,
                                },
                            },
                            {"type": "text", "text": USER_PROMPT},
                        ],
                    }
                ],
            )
        except anthropic.AuthenticationError:
            return self._fail(t0, n, "no valid API key")
        except anthropic.RateLimitError:
            return self._fail(t0, n, "rate limited")
        except anthropic.APITimeoutError:
            return self._fail(t0, n, "timed out")
        except anthropic.APIConnectionError:
            return self._fail(t0, n, "no network")
        except anthropic.APIStatusError as exc:
            return self._fail(t0, n, f"API error {exc.status_code}")
        if response.stop_reason == "refusal":
            return self._fail(t0, n, "declined")
        text = " ".join(b.text for b in response.content if b.type == "text").strip()
        if not text:
            return self._fail(t0, n, "empty reply")
        return DescribeResult(
            True, clean_reply(text), time.perf_counter() - t0, n, model=str(response.model)
        )

    @staticmethod
    def _fail(t0: float, n: int, why: str) -> DescribeResult:
        return DescribeResult(False, UNAVAILABLE, time.perf_counter() - t0, n, error=why)


class ConsentGate:
    """The first long press explains what will happen; a second one within 10 s agrees."""

    PROMPT = "Scene description sends one blurred photo to the cloud. Long press again to agree."
    WINDOW_S = 10.0

    def __init__(self, path: Path | None = None, required: bool = True) -> None:
        self.path = path or Path.home() / ".foursight" / "describe_consent.json"
        self.required = required
        self._asked_at: float | None = None

    def granted(self) -> bool:
        return not self.required or self.path.exists()

    def on_long_press(self, t: float) -> str:
        """Returns "go" (describe now) or "ask" (speak the consent prompt)."""
        if self.granted():
            return "go"
        if self._asked_at is not None and t - self._asked_at <= self.WINDOW_S:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps({"agreed_at": time.time()}), encoding="utf-8")
            return "go"
        self._asked_at = t
        return "ask"


class DescribeWorker:
    """Runs one description at a time off the main loop; the result is collected later."""

    def __init__(self, describer: SceneDescriber) -> None:
        self.describer = describer
        self._lock = threading.Lock()
        self._busy = False
        self._result: DescribeResult | None = None

    @property
    def busy(self) -> bool:
        return self._busy

    def submit(self, image: Image, detections: tuple[Detection, ...]) -> bool:
        with self._lock:
            if self._busy:
                return False
            self._busy = True

        def run() -> None:
            try:
                res = self.describer.describe(image, detections)
            except Exception as exc:  # never leave the worker stuck "busy"
                res = DescribeResult(False, UNAVAILABLE, 0.0, 0, error=type(exc).__name__)
            with self._lock:
                self._result, self._busy = res, False

        threading.Thread(target=run, name="describe", daemon=True).start()
        return True

    def take_result(self) -> DescribeResult | None:
        with self._lock:
            res, self._result = self._result, None
            return res
