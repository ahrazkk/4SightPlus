"""Audio output: panned earcons and pre-rendered speech clips.

Earcons are short pure tones, panned toward the hazard with a constant-power pan,
with a fixed pitch per category so the user learns the sound. Speech is a
concatenation of clips from assets/speech (tools/make_speech_clips.py makes them).

Bone-conduction headphones must be wired: Bluetooth adds a delay [estimate:
roughly 100-300 ms, to measure] that is too much for anything time-sensitive.
"""

from __future__ import annotations

import math
import threading
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import numpy as np
import numpy.typing as npt

from foursight.clock import now
from foursight.contracts import Cue

Stereo = npt.NDArray[np.float32]

EARCON_HZ = {
    "obstacle": 880.0,
    "person": 660.0,
    "vehicle": 440.0,
    "none": 523.0,  # the neutral "I looked, nothing to name" tone. Never words (S4).
    "mute": 392.0,
    "unmute": 784.0,
}


def constant_power_pan(mono: npt.NDArray[np.float32], pan: float) -> Stereo:
    """pan -1 = left, +1 = right. L = cos(theta), R = sin(theta), theta in [0, pi/2].

    Total power L^2 + R^2 stays 1 at every position, so a sound does not get
    quieter as it moves through the centre (a linear pan dips by 3 dB there).
    """
    theta = (max(-1.0, min(1.0, pan)) + 1.0) * math.pi / 4.0
    return np.stack([mono * math.cos(theta), mono * math.sin(theta)], axis=1).astype(np.float32)


def tone(freq: float, dur_s: float, sr: int, ramp_s: float = 0.01) -> npt.NDArray[np.float32]:
    n = int(sr * dur_s)
    t = np.arange(n, dtype=np.float32) / sr
    env = np.ones(n, dtype=np.float32)
    r = max(1, int(sr * ramp_s))
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, r, dtype=np.float32))
    env[:r], env[-r:] = ramp, ramp[::-1]  # raised-cosine edges: no clicks
    return (np.sin(2 * math.pi * freq * t) * env).astype(np.float32)


def earcon(name: str, pan: float, sr: int) -> Stereo:
    f = EARCON_HZ.get(name, 700.0)
    if name == "vehicle":  # two-tone so it is distinct from a person
        mono = np.concatenate([tone(f, 0.06, sr), tone(f * 1.5, 0.06, sr)])
    elif name == "none":
        mono = tone(f, 0.12, sr) * 0.5
    else:
        mono = tone(f, 0.08, sr)
    return constant_power_pan(mono.astype(np.float32), pan)


def load_wav_mono(path: Path, sr: int) -> npt.NDArray[np.float32]:
    with wave.open(str(path), "rb") as w:
        rate, width, ch = w.getframerate(), w.getsampwidth(), w.getnchannels()
        raw = w.readframes(w.getnframes())
    if width != 2:
        raise ValueError(f"{path}: expected 16-bit PCM")
    data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        data = data.reshape(-1, ch).mean(axis=1)
    if rate != sr:  # linear resample; fine for speech prompts
        n = int(len(data) * sr / rate)
        data = np.interp(np.linspace(0, len(data) - 1, n), np.arange(len(data)), data)
    return trim_silence(data.astype(np.float32), sr)


def trim_silence(
    x: npt.NDArray[np.float32], sr: int, thresh: float = 0.01, pad_s: float = 0.02
) -> npt.NDArray[np.float32]:
    """TTS engines pad clips with silence; trimming it keeps phrases inside the N6 budget."""
    loud = np.flatnonzero(np.abs(x) > thresh)
    if loud.size == 0:
        return x
    pad = int(pad_s * sr)
    return x[max(0, int(loud[0]) - pad) : min(len(x), int(loud[-1]) + pad)]


class AudioOut(Protocol):
    on_play: Callable[[Cue, float], None] | None

    def start(self) -> None: ...
    def stop(self) -> None: ...
    def play(self, cue: Cue) -> None: ...


class ConsoleOut:
    """Prints cues. Used when no audio device is wanted, and in tests."""

    def __init__(self, quiet: bool = False) -> None:
        self.on_play: Callable[[Cue, float], None] | None = None
        self.quiet = quiet
        self.played: list[Cue] = []

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def play(self, cue: Cue) -> None:
        self.played.append(cue)
        if self.on_play:
            self.on_play(cue, now())
        if not self.quiet and cue.kind in ("speech", "earcon"):
            print(f"[{cue.kind} P{cue.priority} pan={cue.pan:+.2f}] {cue.text}")


class SoundDeviceOut:
    """Mixes one speech voice and any number of earcons in a sounddevice callback."""

    def __init__(self, speech_dir: Path, sr: int = 22050, volume: float = 0.6) -> None:
        self.on_play: Callable[[Cue, float], None] | None = None
        self.sr, self.volume = sr, volume
        self.speech_dir = speech_dir
        self._clips: dict[str, npt.NDArray[np.float32]] = {}
        self._speech: Stereo | None = None
        self._speech_pos = 0
        self._earcons: list[list[object]] = []  # [buffer, pos]
        self._lock = threading.Lock()
        self._stream: object | None = None
        self.missing_clips: set[str] = set()

    def _clip(self, cid: str) -> npt.NDArray[np.float32] | None:
        if cid not in self._clips:
            path = self.speech_dir / f"{cid}.wav"
            if not path.exists():
                self.missing_clips.add(cid)
                return None
            self._clips[cid] = load_wav_mono(path, self.sr)
        return self._clips[cid]

    def start(self) -> None:
        import sounddevice as sd

        stream = sd.OutputStream(
            samplerate=self.sr, channels=2, dtype="float32", callback=self._callback, latency="low"
        )
        stream.start()
        self._stream = stream

    def stop(self) -> None:
        import sounddevice as sd

        if isinstance(self._stream, sd.OutputStream):
            self._stream.stop()
            self._stream.close()

    def _speak_free_text(self, cue: Cue) -> None:
        def run() -> None:
            from foursight.devices.tts import synthesize_wav

            path = synthesize_wav(cue.text)
            if path is None:
                print(f"[speech, no TTS engine] {cue.text}")
                return
            try:
                buf = constant_power_pan(load_wav_mono(path, self.sr), cue.pan)
            finally:
                path.unlink(missing_ok=True)
            with self._lock:
                self._speech, self._speech_pos = buf, 0
            if self.on_play:
                self.on_play(cue, now())

        threading.Thread(target=run, name="tts", daemon=True).start()

    def _callback(self, out: Stereo, frames: int, _time: object, _status: object) -> None:
        out.fill(0.0)
        with self._lock:
            if self._speech is not None:
                chunk = self._speech[self._speech_pos : self._speech_pos + frames]
                out[: len(chunk)] += chunk
                self._speech_pos += frames
                if self._speech_pos >= len(self._speech):
                    self._speech = None
            alive = []
            for item in self._earcons:
                buf, pos = item
                assert isinstance(buf, np.ndarray) and isinstance(pos, int)
                chunk = buf[pos : pos + frames]
                out[: len(chunk)] += chunk
                if pos + frames < len(buf):
                    alive.append([buf, pos + frames])
            self._earcons = alive
        np.clip(out * self.volume, -1.0, 1.0, out=out)

    def play(self, cue: Cue) -> None:
        t = now()
        if t > cue.expires:
            return  # stale directions are worse than silence
        if cue.kind == "stop_speech":
            with self._lock:
                self._speech = None
        elif cue.kind == "earcon":
            buf = earcon(cue.text, cue.pan, self.sr)
            with self._lock:
                self._earcons.append([buf, 0])
        elif cue.kind == "speech":
            parts: list[npt.NDArray[np.float32]] = []
            gap = np.zeros(int(0.06 * self.sr), dtype=np.float32)
            for cid in cue.clips:
                clip = self._clip(cid)
                if clip is None:
                    continue
                parts += [clip, gap]
            if not parts and not cue.clips:
                self._speak_free_text(cue)  # describe reply: synthesise on demand
                return
            if not parts:
                print(f"[speech, no clips found: run tools/make_speech_clips.py] {cue.text}")
            else:
                buf = constant_power_pan(np.concatenate(parts), cue.pan)
                with self._lock:
                    self._speech, self._speech_pos = buf, 0
        else:
            return  # haptics go to the MCU, not here
        if self.on_play:
            self.on_play(cue, t)
