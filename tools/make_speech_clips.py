"""Render the spoken vocabulary to WAV clips with an offline, built-in TTS engine.

    uv run python tools/make_speech_clips.py            # Windows: System.Speech (SAPI)
    uv run python tools/make_speech_clips.py --engine espeak   # Linux / Pi: espeak-ng

Clips go to assets/speech/<clip_id>.wav and are NOT committed (.gitignore): each
machine renders its own, so no voice licence travels with the repo. Run
`foursight vocab` to see the list (~40 short phrases).
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from foursight.decide.cues import VOCABULARY

OUT = Path("assets/speech")


def render_sapi(items: dict[str, str], out: Path, rate: int) -> None:
    """One PowerShell process renders every clip (starting PowerShell is the slow part)."""
    lines = [
        "Add-Type -AssemblyName System.Speech",
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer",
        f"$s.Rate = {rate}",
        "$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(22050, "
        "[System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, "
        "[System.Speech.AudioFormat.AudioChannel]::Mono)",
    ]
    for cid, text in items.items():
        path = str((out / f"{cid}.wav").resolve()).replace("'", "''")
        safe = text.replace("'", "''")
        lines += [f"$s.SetOutputToWaveFile('{path}', $fmt)", f"$s.Speak('{safe}')"]
    lines.append("$s.SetOutputToNull()")
    with tempfile.NamedTemporaryFile("w", suffix=".ps1", delete=False, encoding="utf-8") as fh:
        fh.write("\n".join(lines))
        script = fh.name
    try:
        subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", script],
            check=True,
        )
    finally:
        Path(script).unlink(missing_ok=True)


def render_espeak(items: dict[str, str], out: Path, wpm: int) -> None:
    exe = shutil.which("espeak-ng") or shutil.which("espeak")
    if exe is None:
        sys.exit("espeak-ng not found: sudo apt install espeak-ng")
    for cid, text in items.items():
        subprocess.run([exe, "-s", str(wpm), "-w", str(out / f"{cid}.wav"), text], check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    default = "sapi" if sys.platform == "win32" else "espeak"
    ap.add_argument("--engine", choices=["sapi", "espeak"], default=default)
    ap.add_argument("--rate", type=int, default=2, help="SAPI rate -10..10")
    ap.add_argument("--wpm", type=int, default=175, help="espeak words per minute")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.engine == "sapi":
        render_sapi(VOCABULARY, OUT, args.rate)
    else:
        render_espeak(VOCABULARY, OUT, args.wpm)
    print(f"rendered {len(VOCABULARY)} clips -> {OUT}")


if __name__ == "__main__":
    main()
