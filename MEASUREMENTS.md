# Measurements

Rules (design doc section 10):
- Only numbers in this file may be quoted as results.
- Every row says **when**, **on what**, **under which conditions**, and whether it is **MEASURED** (real) or **SIMULATED**.
- Simulated numbers describe the software, not the device. Never quote them as device performance.

## Real measurements

| Date | What | Value | Hardware / conditions |
|---|---|---|---|
| 2026-12-01 | YOLO26n inference, 640 px, CPU (PyTorch) | **p50 43.1 ms, p95 48.3 ms** (min 40.3, max 56.6; n=60 after 5 warm-up) | Laptop i7-11370H, Windows 11, torch 2.15.0+cpu, ultralytics 8.4.225. Still image `bus.jpg` (Ultralytics sample), detector call only. `uv run foursight bench --image ... --imgsz 640` |
| 2026-12-01 | YOLO26n inference, 320 px, CPU (PyTorch) | **p50 22.2 ms, p95 25.2 ms** (min 20.3, max 25.7; n=60) | Same as above, `--imgsz 320` |
| 2026-12-01 | Detections on that image | 640 px: bus 0.88, person ×4 (0.66–0.87). 320 px: bus 0.82, person ×4 (0.43–0.83) | Same as above. A sanity check only, not an accuracy result. |
| 2026-12-01 | Speech phrase length, "person, 1 o'clock, 2 metres" | 1.61 s (3 clips + 2 × 60 ms gaps, silence trimmed) | Windows SAPI default voice, rate +2, 22.05 kHz. Fits the 2 s N6 budget. |
| 2026-12-01 | Detector start-up | First `predict()` ~18 s before the fixes. After `uv sync --compile-bytecode` + warm-up: import + load + warm-up 12.8 s (before the loop starts), first real detection 190 ms | Laptop, as above. One-time cost; this is why `UltralyticsDetector` warms up in its constructor. |
| 2026-12-01 | YOLO26n 640 px inference **inside the live threaded pipeline** | p50 110 ms, p95 125 ms (n=85) | Laptop CPU, frames from a 6 s video made from `bus.jpg` (pan + zoom), simulated MCU running in another thread. 2.5× slower than standalone (43 ms). Cause **not yet isolated**: suspect CPU/GIL contention with the pure-Python simulator (ray-casting 64 zones at 15 Hz). To do: re-measure with the real MCU and with `--set detector.imgsz=320`. |
| 2026-12-01 | Vision path, capture → cue handed to audio | p50 188 ms, p95 313 ms (**n=4 only, not quotable yet**) | Same session; console audio output, so audio-device latency is not included |
| 2026-12-01 | Python decision step (fuse + hazards + arbiter) | p50 0.2 ms, p95 0.3–0.4 ms | Laptop, Python 3.12. Measured inside simulated sessions, but the timing itself is real CPU time. |

Not measured yet: everything on the Pi 5, webcam end-to-end latency, ToF accuracy,
safety-path latency, battery, temperature, false alerts per minute.

### Context from published sources (not our measurements)

| Source | YOLO26n 640 px on a Raspberry Pi 5 CPU |
|---|---|
| [Ultralytics Raspberry Pi guide](https://docs.ultralytics.com/guides/raspberry-pi) | PyTorch 299 ms, ONNX 126 ms, OpenVINO 105 ms, NCNN 67 ms |

So the laptop CPU is about 7× faster than a Pi 5 running PyTorch. On the Pi, export to NCNN before measuring N2.

## Simulated runs (software behaviour only)

Generated with `uv run foursight sim --headless ...` and `uv run pytest`. All SIMULATED.

| Date | Scenario | Result |
|---|---|---|
| 2026-12-01 | `branch`: head-height branch, walking 1.4 m/s | MCU centre threat ≥ 1 at about 2.25 m, HIGH by about 1.6 m (TTC boost). No speech, haptics only. 0 bad frames, 0 sequence gaps. |
| 2026-12-01 | `empty` (standing) and `empty_walk` (1.4 m/s, ±1.5° head bob), 10 s each | 0 cues, 0 MCU threats, motors silent after start-up. A button press gives a neutral tone, never words. |
| 2026-12-01 | `person`: approaching at 1.2 m/s | Announced once, at about 5 m, as soon as it came inside the 5 m proactive range ("person, 12 o'clock, 3 or more metres"). Imminent haptic from TTC < 1 s at about 1.2 m; speech interrupted. |
| 2026-12-01 | Host crash at 0.5 s | MCU standalone within 0.6 s; motors keep running on range data. |
| 2026-12-01 | ToF fault | "range sensor fault" spoken once. |
| 2026-12-01 | Threaded live run (sim camera + virtual MCU), 7 s | Replay: 141 ticks, 8 of 8 cues identical (deterministic). |
| 2026-12-01 | C firmware vs Python safety model | 190 shared frames in 7 cases: identical threat levels and sector minima. |

## To fill in (templates)

### Safety-path latency (N1, target ≤ 150 ms): range sample → motor starts

| Date | p50 | p95 | Method |
|---|---|---|---|
| | | | logic analyzer: I2C read start → PWM edge; slow-motion video for motor spin-up |

### Vision-path latency (N2, target ≤ 400 ms p95): capture → cue starts

| Date | Host | Detector / format | p50 | p95 | Method |
|---|---|---|---|---|---|
| | laptop | YOLO26n PyTorch 640 | | | `foursight run` then `foursight report` (capture → play) |
| | Pi 5 | YOLO26n NCNN 640 | | | same |

### ToF range accuracy (tape measure)

| Date | True distance | Indoors (mean ± sd) | Sunny window | Sensor |
|---|---|---|---|---|
| | 0.5 m | | | |
| | 1.0 m | | | |
| | 2.0 m | | | |
| | 3.0 m | | | |

### Wearable

| Date | Battery runtime to 15 % | CPU temp max | Throttle events | False alerts / min (clear hallway) |
|---|---|---|---|---|
| | | | | |
