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
