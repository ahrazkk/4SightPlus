"""Live text-to-speech for free text (describe-mode replies).

Fixed phrases use pre-rendered clips; a cloud description is new text every time, so
it is synthesised on demand with the OS's offline engine: Windows SAPI, or espeak-ng
on Linux / the Pi. About a second of latency, which is fine for an on-request answer.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def synthesize_wav(text: str, rate: int = 2) -> Path | None:
    """Render text to a temporary 22.05 kHz mono WAV. None if no engine is available."""
    out = Path(tempfile.mkstemp(suffix=".wav", prefix="foursight-tts-")[1])
    if sys.platform == "win32":
        safe_text = text.replace("'", "''")
        safe_path = str(out).replace("'", "''")
        script = (
            "Add-Type -AssemblyName System.Speech;"
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer;"
            f"$s.Rate = {rate};"
            "$f = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(22050, "
            "[System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, "
            "[System.Speech.AudioFormat.AudioChannel]::Mono);"
            f"$s.SetOutputToWaveFile('{safe_path}', $f);"
            f"$s.Speak('{safe_text}'); $s.SetOutputToNull()"
        )
        cmd = ["powershell", "-NoProfile", "-Command", script]
    else:
        exe = shutil.which("espeak-ng") or shutil.which("espeak")
        if exe is None:
            return None
        cmd = [exe, "-s", "175", "-w", str(out), text]
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        out.unlink(missing_ok=True)
        return None
    return out
