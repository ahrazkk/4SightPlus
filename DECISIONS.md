# Design decisions and deviations

The design doc (`4Sight_v2_Design.md`) is the source of truth. This file records the
choices made while building it, especially anywhere the code differs from the doc.

## Architecture (as designed)

- **Two loops, two computers.** The MCU safety loop never depends on the host (S1). The
  host perception loop may be slow or crash.
- **Latest value wins.** Camera frames and detections pass through single-slot mailboxes
  (`mailbox.py`), never queues. Skipped frames are counted, not buffered.
- **One deterministic decision step.** `app/pipeline.py` has no clocks, threads or I/O.
  Live runs, replay and scenario tests drive the same class, which is why replay is
  bit-exact.
- **The simulator speaks the real protocol.** `VirtualMcu` emits the same COBS/CRC bytes
  as the firmware. They go through the same decoder as the serial port, so the whole host
  stack runs before any hardware exists.

## Deviations from the design doc (with reasons)

| # | Doc said | Built | Why |
|---|---|---|---|
| D1 | SAFETY frame = `t_us, threat[3]` | Adds `min_mm:u16[3]` | The host logs what distance the MCU acted on, so replay and the "why did it buzz?" question can be answered from the log. Costs 6 bytes per frame. |
| D2 | Closing speed: "small median filter" | **Theil–Sen** (median of all pairwise slopes, last 8 frames, at least 4 samples) | The first version (median of frame-to-frame differences) jittered by about ±1 m/s with ~45 mm range noise at 67 ms spacing [simulated], so the TTC boost flickered. Theil–Sen still ignores single-frame outliers and averages over ~0.5 s. It is 28 slopes per frame, trivial for the MCU. |
| D3 | Fused range = median of ToF zones in the box | **30th percentile** (configurable) | A box contains background behind the object. The object is the nearest thing in it, so a low percentile picks it while still rejecting a single noisy zone. |
| D4 | — | MCU threat levels have **hysteresis** (150 mm) too, not only host hazards | Stops the motors flickering when an obstacle sits on a threshold. Escalation is always immediate; only de-escalation waits. |
| D5 | Host P0 → haptic command | Host P0 haptics only for **camera-assisted** hazards (`fused`/`mono`). Pure-ToF hazards are left to the MCU | The MCU already buzzes for ToF obstacles. A second command adds no information. P0 still stops speech for all imminent hazards. |
| D6 | Re-announce after 10 s | Re-announce on: range halves, bearing moves > 30°, or 10 s passed. Furniture is **not** proactive unless severity ≥ 2 | Announcing every chair proactively is the overload the arbiter exists to prevent. Furniture is still answered on request. |
| D7 | — | Corridor rule: severity −1 when the lateral offset > 0.6 m | You walk past an object 40° off to the side. Physically justified and easy to explain. |
| D8 | — | **One earcon stream** at a time (the most severe/important hazard) | Several overlapping beep trains are noise, not information. |
| D9 | — | Button request is a pending **request**; the answer is built when the speech channel frees (wait ≤ 4 s) | The answer reflects the scene *now*, not when the button was pressed. Stale directions are worse than silence. |
| D10 | CLI with typer | **argparse** (stdlib) | One less dependency; same commands. |
| D11 | IMU: BNO085 | **LSM6DSOX + complementary filter** (`firmware/src/tilt.c`) | BNO08x clock stretching is unreliable on RP2xxx I2C (docs/HARDWARE.md). Only pitch is needed. |
| D12 | ERMs via discrete MOSFET + diode | Driver boards (Adafruit #5648) | Same circuit, pre-assembled. Removes the riskiest hand wiring for a first build. |
| D13 | INT pin → ISR flag | Supported (`TOF_USE_INT 1`), **default is polling** data-ready | INT/LPn are not on the Qwiic cable. Polling costs one short I2C read per loop. |
| D14 | — | Own TinyUSB CDC, not `pico_stdio_usb` | stdio writes can block for up to the stdout timeout when the host stops reading. The safety loop must never block on USB, so frames are dropped when the TX buffer is full (the host sees sequence gaps). |
| D15 | — | Startup grace of 3 s before host fault announcements | The ToF firmware upload alone takes ~1–3 s at boot. Without the grace period, every start would announce "range sensor fault". |
| D17 | — | Ultralytics runs **offline** (`YOLO_OFFLINE=true`) once the weights are on disk; the detector does one **warm-up** inference at start-up | A pip-installed Ultralytics sends anonymous usage events from `predict()` when online. That conflicts with the privacy rules. The warm-up exists because the first `predict()` took ~18 s, lazily importing and byte-compiling torch modules [measured 2026-12-01], which would leave the first seconds of a session with no vision. |
| D18 | Re-announce after 10 s | Time alone never re-announces: only something still **approaching** (has a TTC) gets a reminder; announcements are remembered by **class + bearing** (±20°) as well as track ID | Found on the real webcam: a person sitting still was re-announced every 10 s, and a 2 s camera stall gave them a new track ID and a third announcement. |
| D19 | Tracks expire after 1 s | Tracks expire after **15 processed frames without a match** (5 s hard cap) | A camera stall is not evidence that the object left. |
| D20 | Describe mode: "a small face detector, then a Gaussian blur" | Blur the **head region of every person box** from YOLO before upload | OpenCV 5 no longer ships Haar cascades, and person boxes also catch people facing away or in profile, where face detectors fail. |
| D21 | Describe mode via "a vision-language model API" | **Claude (claude-opus-5-5, effort low)** with the server-side refusal fallback on; reply scrubbed of reassurance words, capped at 30 words; consent on first use; only text logged | One cloud call per long press; everything safety-related stays offline. |
| D22 | MCP server over logs (stretch) | Built: `foursight-mcp` (tools: list_sessions, session_report, cues, explain, fault_timeline, describe_calls), registered in `.mcp.json` | Every answer cites JSONL line numbers, so an agent's explanation can be checked against the raw log. |
| D23 | — | **Camera depth**: Depth Anything V2 Small, metric indoor fine-tune (Apache-2.0), exported to ONNX (252×448 input: 16:9 like the webcam and the glasses camera; first 252×336), run with ONNX Runtime on the CPU at 2 Hz. Ranked **ToF > camera depth > size guess**, labelled "depth est." everywhere, never sent to the MCU | Webcam runs only had ranges for classes with a typical size (person, car...). This is the only small metric-depth model I found with a permissive licence: V2 Base/Large are CC-BY-NC, and the DA3 metric model has 0.35 B parameters. Smaller inputs were less accurate on the sim check (+16 % at 210×280, +43 % at 168×224 vs +9 %). Padding a 16:9 picture into the 4:3 input read ~40 % farther on the webcam, and +30 % vs +12 % on 16:9 sim renders, hence the 16:9 export. |
| D24 | — | The detector and the depth model **take turns** (one lock in `LiveApp`) | Run at the same time, they oversubscribed the 4 cores: YOLO went from 32 ms to 125 ms p50 live, and over 1 s p95 in some settings. Taking turns at 2 Hz depth: YOLO 47 ms, ~11 detections/s (MEASUREMENTS.md). |
| D25 | — | **Texture gate**: pixels with too little texture give **no** depth (unknown), not a guess | Given a blank picture, the model invents a surface 1–2 m away (black frame: 1.16 m). In a dark room this produced false "obstacle" beeps. The same weakness caused the worst sim errors (+86 % on flat faces at 1 m). Unknown stays unknown; the ToF covers it. |
| D26 | — | **Focal-length correction** to the training camera (886.81 px focal over a 768 px short side), compared in model-input pixels over the input's **short side** | A wider lens makes things look farther away. Without the correction, the floor's estimate/true ratio was 0.90 / 1.09 / 1.31 at 50 / 60 / 70°; with it, 1.12 / 1.09 / 1.08 (1.00 at 90°). Training resized pictures by their short side. For 4:3 that equals comparing horizontal views (the first version); on 16:9 sim renders, comparing widths read 15–27 % short and the short side +13 % to −3 % (three input sizes). |
| D32 | — | **MoGe-2 ViT-S** (MIT, trained on real indoor depth, takes the camera's field of view) added as a **comparison method only** (`foursight rangetest --moge`), not to the live app | Simulator, exact truth (16:9): median \|error\| 10 % vs 13 % for the current model, and mostly within ±10 % at 2–4 m, but 1–1.5 m is as bad (59 % vs 62 %; a person at 1 m read 2.02 m). Laptop CPU: 3.1 s a frame at its fewest recommended tokens (1,200) vs 0.27 s; 600 or 300 tokens were faster (1.35 / 0.62 s) but worse (30 % / 20 %). On one live webcam frame of someone close it read 0.46 m where box width said 0.51 m and the current model 0.84 m: a hint, not a result. The taped test decides. |
| D31 | — | A box counts as **cut off** within 2 % of the frame edge (was 3 px), and a **squat person box** (height < 1.6× width) uses the width guess, not the 1.7 m height guess. The webcam reconnects by itself after being unplugged | On the webcam the same squat box ended at 356 or 358 of 360 px and the guess flipped between ~3.5 m (height) and ~0.8 m (width) frame to frame. A whole standing person's box is about 3:1; a squat one is a partial or seated person, whose height says little. The camera thread used to retry a dead capture handle forever: unplugging the webcam for a second lost it until restart. |
| D30 | — | **Size guess from box width** for people whose box is cut off at the top or bottom (0.45 m typical width), and the size guess **wins over camera depth when depth is more than 1.4× farther**. A depth obstacle is explained by any detected object at about its bearing that is no farther away | Close to the camera only head and shoulders are in view, so the height-based guess had nothing; depth read a person at ~0.5 m as 2.3 m while box width gave ~0.5 m (webcam, their estimate). On sim renders, people at 1.0 / 1.5 m went from +95 % / +78 % (depth) to −12 % / −12 %; from 2 m on depth agrees and is kept. Real sizes vary ~±25 %, so 1.4× is beyond normal disagreement; when they disagree the nearer reading is used, the safer mistake. Rescaling the whole frame to a known distance was tried first and did not fix near objects (MEASUREMENTS.md). |
| D29 | — | **Size check**: a depth frame that would make a person impossibly big (wider than 1.0 m or taller than 2.2 m at the depth it gives) is dropped whole: every range and grid cell from it is unknown, and the log says why | A person ~0.5 m from the webcam (their estimate) read 2.3 m, which makes them 1.8 m wide; the desk in front of them read 1.0–1.6 m and set off "obstacle" beeps. Near things all read too far (the desk too), so one impossible near object condemns the frame. It is not one wrong scale for the picture: rescaling sim frames to the true floor (or an ideal ToF) left a person at 1 m still at +80 %. People only: chair, bicycle and dog boxes are mostly background, so their low percentile can land on the wall behind. It catches gross errors only: it fired for a person ~0.5 m away (webcam) and not for one 1.0 m away read as 1.96 m (sim). |
| D27 | — | Per-track depth is **carried forward by box height** between depth frames. A hazard's range history **restarts when its range source changes** | Depth arrives ~2 Hz and is ~0.5–0.75 s old when used; apparent size ∝ 1/distance keeps ranges moving at detector rate. Mixing sources made a still person look like they were approaching (3.04 m size guess → 2.55 m depth read as TTC 1.7 s). |
| D28 | — | Camera-depth **unknown obstacles** count only **outside the ToF cone** when the ToF works; **everywhere** when the ToF is down, or simulated while the camera is real (`depth.obstacles: auto`) | Inside its cone the ToF measures. A simulated ToF looks at a different (virtual) room from the real webcam. |
| D16 | Speech clips committed? | Clips are **generated per machine** (`tools/make_speech_clips.py`: Windows SAPI or espeak-ng) and git-ignored | No voice licence travels with the repo. |

## Known simplifications (say these out loud if asked)

- **Radial vs horizontal distance.** The ToF reports distance along each zone's ray
  (assumed radial [to verify on hardware]). For a low object seen from head height, that
  is longer than the walking distance: a chair seat 2.45 m ahead reads ~2.7 m. Spoken
  bands use the radial value.
- **ToF zone geometry** uses equal-angle zone centres (5.625°) projected on a plane. The
  real optics may differ slightly; the ±15 % floor tolerance absorbs it.
- **Zone orientation** (which end of the ST array is the user's left) is a compile-time
  flip in `board.h`, set by a hand-wave test on the bench.
- **Camera and ToF are assumed co-boresighted.** The offsets are configurable
  (`fusion.tof_yaw_offset_deg`, `tof_pitch_offset_deg`). Parallax is negligible beyond
  ~1 m (design doc section 5).
- **The simulator's noise model** (8 mm + 1.5 % sigma, 1 % invalid zones) is an estimate,
  not from the datasheet.
- **Drop-offs** (a ToF return beyond the expected floor) are treated as floor and ignored.
  Stair detection is a stretch goal.
- **Camera depth lags.** At 2 Hz it is ~0.5–0.75 s old when used [measured, laptop], about
  0.7–1 m at walking pace. Tracked objects are brought up to date by box size; unknown
  depth obstacles are not. This is one reason it never replaces the ToF.
- **Camera depth is an indoor model.** Its scale comes from indoor training scenes
  (Hypersim). An outdoor fine-tune (Virtual KITTI, also Apache-2.0 for Small) exists and
  is not wired in. Real-camera accuracy has **not** been measured: it needs a tape measure.
- **Camera depth cannot judge close range.** On sim renders it read a person at 1.0 m as
  1.96 m and at 1.5 m as 2.69 m; from 2 m on it was within ±12 %. On the webcam a person
  ~0.5 m away read 2.3 m. For people the size guess now takes over (D30); for anything
  without a typical size (a near chair read +80 % on sim) it does not, so close range is
  the ToF's job. On the laptop, with no real ToF, near distances from camera depth read
  too far and must not be trusted.
