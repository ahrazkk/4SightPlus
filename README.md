# 4Sight v2: assistive smart glasses (redesign of a student prototype)

A head-worn obstacle warning system for blind and low-vision pedestrians. It targets
the **head-height obstacles a white cane misses**: branches, open cabinet doors,
signs and truck mirrors. It augments a cane or guide dog and never replaces them.

> Student prototype, not a medical or mobility device. It never says "clear" or "safe":
> unknown stays unknown.

## The design in one picture

```
            HEAD UNIT                                       POCKET UNIT (laptop now, Pi 5 later)
 VL53L5CX 8x8 ToF ─I2C─┐                          ┌──────────────────────────────────────────┐
 LSM6DSOX IMU ─────I2C─┤  RP2350 (C, no RTOS)     │ camera → YOLO26n → IoU tracker → bearing │
 2 vibration motors ←──┤  SAFETY LOOP, 15 Hz ◄───►│   → FUSION with the ToF grid → hazards   │
 2 buttons ────────────┘  works with no host  USB │   → ARBITER → earcons / speech / haptics │
 USB camera ──────────────────────────────────────►│ logger · replay · report                 │
                                                   └──────────────────────────────────────────┘
```

- **Safety loop (MCU):** range grid → floor filter (IMU tilt) → three sectors → threat
  level with hysteresis and a time-to-contact boost → motors. There is no OS, model or
  garbage collector in this path. It keeps working if the host dies.
- **Perception loop (host):** names things ("person, 1 o'clock, 2 metres"), fuses camera
  boxes with ToF zones, and decides what is worth saying so the user isn't flooded.
- **Link:** USB CDC, COBS framing, CRC-16/CCITT-FALSE, sequence numbers, heartbeats both
  ways, min-offset clock sync.

The full design is in `4Sight_v2_Design.md` (kept outside the repo). Choices that differ
from it are in [DECISIONS.md](DECISIONS.md). Parts and wiring are in
[docs/HARDWARE.md](docs/HARDWARE.md).

## Status (2026-12-01)

| Area | State |
|---|---|
| Host pipeline: detector, tracker, geometry, fusion, hazards, arbiter, audio, recorder, replay, report | **Built and tested** (85 pytest tests incl. Hypothesis properties and full-system scenarios) |
| Simulator: 3D world, ray-cast 8×8 ToF, synthetic camera, virtual MCU speaking the real protocol | **Built** |
| Firmware logic: protocol, safety, haptics, buttons, tilt filter (C) | **Built and host-tested**, matching Python on 190 shared frames |
| Firmware hardware layer: Pico SDK loop, VL53L5CX glue, LSM6DSOX, TinyUSB | **Written, not compiled** (no SDK or board yet) |
| Real measurements | Laptop CPU detector timing only. See [MEASUREMENTS.md](MEASUREMENTS.md) |
| Hardware | **Not bought.** Plan and parts list in docs/HARDWARE.md |

## Quick start (Windows, from this folder)

```powershell
uv sync --all-extras
uv run python tools/make_speech_clips.py
uv run foursight sim
```

`foursight sim` opens the simulated world. Keys: `w` walk/stop, `a` button A ("what's
ahead"), `m` mute, `o` drop a head-height obstacle in front, `h` kill the host
heartbeat (watch the MCU go standalone), `f` ToF fault, `1`–`6` scenarios, `q` quit.

With your webcam and the real detector (simulated MCU, empty world unless you press `o`):

```powershell
uv run foursight run
```

Headless, deterministic, with a metrics report:

```powershell
uv run foursight sim --headless --scenario branch --duration 6
```

Replay any recorded session and check it reproduces the same decisions:

```powershell
uv run foursight replay runs\<session>.jsonl
```

Time the detector (writes nothing to disk):

```powershell
uv run foursight bench --imgsz 640
```

## Checks

```powershell
uv run ruff check src tests tools
```
```powershell
uv run mypy
```
```powershell
uv run pytest
```

Firmware host tests run in WSL; see [firmware/README.md](firmware/README.md).

## Layout

```
src/foursight/
  contracts.py        data passed between stages (frozen dataclasses)
  safety.py           Python twin of firmware/src/safety.c
  devices/            camera, MCU link + protocol (COBS/CRC), audio
  perception/         detector, tracker, geometry, calibration
  fusion/             detections + ToF grid → observations → hazards (TTC, hysteresis)
  decide/             arbiter (priorities, rate limits, expiry) and spoken vocabulary
  sim/                world, scenarios, virtual MCU, haptics model
  app/                pipeline (deterministic step), runtime (threads), overlay, recorder/replay, report, CLI
firmware/src/         RP2350 C firmware      firmware/test/   host-compiled C tests
tools/                gen_vectors.py (shared C/Python test vectors), make_speech_clips.py
config/default.yaml   every tunable. Override any value: --set detector.imgsz=320
```

## Privacy and safety rules built into the code

- No camera frames are saved, ever, by default. Logs hold detections and decisions only.
- No face recognition or identity tracking.
- The arbiter cannot emit "clear", "safe" or "nothing" (checked on every cue and property-tested).
- The host cannot disable the 0.5 m hard floor; the firmware has no config key for it.

Licences are listed in [LICENSES.md](LICENSES.md). Ultralytics YOLO is **AGPL-3.0**.
