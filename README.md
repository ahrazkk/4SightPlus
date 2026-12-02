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

## Status (2026-12-02)

| Area | State |
|---|---|
| Host pipeline: detector, tracker, geometry, fusion, hazards, arbiter, audio, recorder, replay, report | **Built and tested** (139 pytest tests incl. Hypothesis properties and full-system scenarios); run on the real webcam |
| Camera depth: a small neural depth model gives webcam runs real-world distances (an estimate, labelled) | **Built and measured on the laptop** (~0.24 s per frame, 2 Hz, taking turns with YOLO). Reads near things far too far (a person ~0.5 m away: 2.3 m), so a size check drops such frames. Accuracy from 2 m on not taped yet |
| AI: Claude describe mode (long press) and an MCP server for agent-assisted log debugging | **Built**; describe mode tested with a stand-in client (needs your `ANTHROPIC_API_KEY` for a real call); MCP server tested through a real MCP client |
| Simulator: 3D world, ray-cast 8×8 ToF, shaded 3D synthetic camera, virtual MCU speaking the real protocol | **Built** |
| Firmware logic: protocol, safety, haptics, buttons, tilt filter (C) | **Built and host-tested**, matching Python on 190 shared frames |
| Firmware hardware layer: Pico SDK loop, VL53L5CX glue, LSM6DSOX, TinyUSB | **Written, not compiled** (no SDK or board yet) |
| Real measurements | Laptop CPU detector timing only. See [MEASUREMENTS.md](MEASUREMENTS.md) |
| Hardware | **Not bought.** Plan and parts list in docs/HARDWARE.md |

## Quick start (Windows, from this folder)

```powershell
uv sync --all-extras
uv run python tools/make_speech_clips.py
uv run --with "transformers>=4.45" --with onnx python tools/export_depth_onnx.py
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

## Distance test (how accurate is each range method?)

Tape a distance from the camera lens to a person's chest, have them face the camera,
and run one test per distance (10 s each; numbers only, no images):

```powershell
uv run foursight rangetest --distance 0.5 --label "seated, lamp"
uv run foursight rangetest --distance 1 --label "standing, lamp"
uv run foursight rangetest --distance 2 --label "standing, lamp"
uv run foursight rangetest --distance 3 --label "standing, lamp"
uv run foursight rangetest --report
```

`--report` prints, per distance band (0.3-0.5, 0.5-1, 1-2, 2-4 m), each method's median
reading, median and 90th-percentile error, share within 10 % and worst ratio: camera
depth (after and before the size check), size from height, size from width, the size
guess the app picks, and the range the app finally uses. Rows go to `runs/rangetest.csv`.
`--save-frames 3` keeps three frames per run (faces blurred first) to check what the
detector boxed. The app must be closed: both need the camera.

Add `--moge --seconds 40` to also score **MoGe-2 ViT-S**, a second depth model trained on
real indoor depth that is told the camera's field of view. It takes ~3 s a frame on the
laptop CPU, so it is a comparison, not part of the live app. It needs
`third_party/MoGe` (git clone of microsoft/MoGe, MIT) and
`models/moge-2-vits-normal/model.pt` (140.6 MB, MIT); see `perception/moge_depth.py`.

While the app runs, the dashboard's **range methods** card shows the same comparison
live for the nearest person, with the one in use marked and why the others are not.
`foursight report` adds a table of how the methods compared over a session.

## Camera depth

The webcam has no range sensor, so before this only people, cars and other classes with a
typical size got a distance (a rough guess from box height). Now a small depth network
(Depth Anything V2 Small, indoor metric, Apache-2.0) estimates distance for every pixel:

- every tracked object gets a range, labelled **depth est.** on screen;
- objects YOLO has no class for (walls, cabinets, doors) become "unknown obstacle";
- the dashboard shows the depth picture in the corner of the camera view (red = near,
  blue = far, grey = too little texture to judge).

One-time setup (downloads 99 MB of weights, writes `models/…onnx`, git-ignored):

```powershell
uv run --with "transformers>=4.45" --with onnx python tools/export_depth_onnx.py
```

What to know before trusting it (all measured, see MEASUREMENTS.md):
- It is an **estimate**. Ranked below the ToF, never sent to the safety MCU.
- Given a blank or dark picture, the model invents a wall 1–2 m away. Low-texture areas
  are therefore marked unknown instead.
- It **cannot judge close range**. A person ~0.5 m from the webcam read 2.3 m, and on
  simulator renders 1 m read ~2 m; from 2 m on it was within ±12 %. When a frame would
  make a person impossibly big (1.8 m wide), the whole frame is dropped as unknown and the
  dashboard counts it ("depth dropped (size)"). For people, the **size guess** takes over
  when depth reads much farther: from box height, or from box width (a typical 0.45 m)
  when only head and shoulders are in view. It is labelled "size guess" on screen. On sim
  renders that took a person at 1 m from 1.96 m to 0.88 m. Close range for everything
  else is the ToF's job.
- The model input is 16:9, like the webcam and the glasses camera. Padding a 16:9
  picture into a 4:3 input made everything read ~30–40 % farther.
- It runs at 2 Hz and takes turns with YOLO on the CPU. Running both at once more than
  doubled YOLO's time.
- Turn it off with `--set depth.enabled=false`. Check it against simulator ground truth
  with `uv run python tools/eval_depth_sim.py`.

## AI features

**Describe mode (long press A, or `l` in the window).** One frame goes to Claude
(claude-opus-5-5) with every person's head region blurred on the device first; the reply
(under 25 words, clock directions, never "clear"/"safe") is spoken with live TTS. The first
use asks for consent. Only the text is logged. Put your key in `.env`
(`ANTHROPIC_API_KEY=...`, git-ignored) or a user environment variable. Without a key it
says "description unavailable" and everything else keeps working offline.

**MCP log server (agent tooling).** `.mcp.json` registers `foursight-mcp`, so Claude Code
(or any MCP client) opened in this folder can investigate recorded sessions:

> "In the latest session, why did it beep at 1.7 s?"
> → `explain(session, 1.7)`: unknown obstacle at 12 o'clock, 1.46 m, TTC 1.03 s, sector LEFT
> severity 2, evidence: line 85 (range frame 25), line 83 (camera frame 24).

Tools: `list_sessions`, `session_report`, `cues`, `explain`, `fault_timeline`, `describe_calls`.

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
  perception/         detector, tracker, geometry, calibration, camera depth
  fusion/             detections + ToF grid → observations → hazards (TTC, hysteresis)
  decide/             arbiter (priorities, rate limits, expiry) and spoken vocabulary
  sim/                world, scenarios, virtual MCU, haptics model
  app/                pipeline (deterministic step), runtime (threads), overlay, recorder/replay, report, CLI
firmware/src/         RP2350 C firmware      firmware/test/   host-compiled C tests
tools/                gen_vectors.py (shared C/Python test vectors), make_speech_clips.py,
                      export_depth_onnx.py, eval_depth_sim.py (depth error vs sim truth)
config/default.yaml   every tunable. Override any value: --set detector.imgsz=320
```

## Privacy and safety rules built into the code

- No camera frames are saved, ever, by default. Logs hold detections and decisions only.
- No face recognition or identity tracking.
- The arbiter cannot emit "clear", "safe" or "nothing" (checked on every cue and property-tested).
- The host cannot disable the 0.5 m hard floor; the firmware has no config key for it.

Licences are listed in [LICENSES.md](LICENSES.md). Ultralytics YOLO is **AGPL-3.0**.
