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
| 2026-12-02 | **Live webcam pipeline** (25 s, YOLO26n 640, CPU) | inference p50 47 ms / p95 63 ms; capture → detections p50 62 / p95 94 ms; ~15 fps processed | Laptop i7-11370H, built-in webcam (only offers 1920×1080 at 30 fps, now downscaled to 640 wide in software), simulated MCU |
| 2026-12-02 | Webcam stall | One 1.98 s gap with no frames (DirectShow) | Same. It caused a tracker ID switch and a repeated announcement → fixed (tracks now age by processed frames; arbiter de-duplicates by class + bearing). Re-test: 1 announcement in 25 s, one track ID |
| 2026-12-01 | Python decision step (fuse + hazards + arbiter) | p50 0.2 ms, p95 0.3–0.4 ms | Laptop, Python 3.12. Measured inside simulated sessions, but the timing itself is real CPU time. |

### Camera depth (Depth Anything V2-S metric indoor, ONNX), 2026-12-02

All on the laptop above (i7-11370H, 4 cores, CPU only, on mains power), onnxruntime 1.32.0.

| What | Value | Conditions |
|---|---|---|
| ONNX export check | max \|PyTorch − ONNX\| 9.1 µm (252×336), 2.9 µm (252×448), 6–18 µm at other sizes | `tools/export_depth_onnx.py`, random input |
| Depth inference, 252×336 input | **p50 157–197 ms** across runs (p95 172–270 ms) | still image, model call incl. pre/post-processing. One first run gave 329 ms p50 (other apps busy). PyTorch 2.15 on the same input: p50 218 ms |
| Int8 dynamic quantisation | p50 612 ms (**slower**), 7.7 % median difference from fp32 | rejected |
| YOLO + depth running **at the same time** (no coordination), live webcam, 30 s | YOLO inference p50 125 / p95 194 ms (32 / 47 without depth); 6.8 detections/s (13.4 without); capture → detections p50 156 / p95 234 ms | led to D24 |
| Same, **taking turns** (one lock), still image, camera paced at 15 fps, 15 s, 2 runs each | depth off: 15.0 det/s, capture → detections p50 42–44 / p95 61–62 ms. **Depth 2 Hz: 11.1–11.6 det/s, p50 43 / p95 184–202 ms**, depth 156–172 ms. Depth 3 Hz: 8.6–8.8 det/s, p50 47 / p95 218–226 ms | spinning on/off made no difference |
| **Live webcam, taking turns, depth 2 Hz**, 30 s (`session-20261202-080435`) | YOLO inference p50 47 / p95 63 ms; capture → detections p50 47 / p95 219 ms; 9.6 det/s; depth frame every p50 485 ms; **depth age when used p50 516 / p95 750 ms**; decision step p50 0.4 / p95 0.6 ms; replay deterministic | dark room, nobody in view, simulated MCU |
| Model output on **blank** 640×360 pictures | black → 1.16 m, dark grey → 1.05 m, mid grey → 1.53 m, white → 1.82 m (medians) | **it invents a surface**. Led to D25 |
| Texture score per 16×12 cell (mean \|Sobel\| at 336 px wide; gate = 10) | blank 0; dark sensor noise (sd 9) 4.7–6.2; `bus.jpg` p5 28.7 / p50 89.6; `zidane.jpg` p5 11.6 / p50 44.5; live webcam, dark room: p25 3.8 / p50 41.3 | |
| Live webcam room (dark, nobody in view) | Lower half of the picture read as a flat surface ~1.6 m ahead (14 "obstacle" beeps in 30 s); upper half unknown (too little texture) | **not verified**: no tape measure, and the frames were not looked at |
| **Person ~0.5 m from the webcam**, old 4:3 model, 122 s (`session-20261202-161314`) | Read **2.1–2.7 m** most of the time (0.8–1.0 m when leaning in); person box ~400 of 640 px wide (47°), i.e. 1.8 m wide at that range. Desk/arms read 1.0–1.6 m. 10 speech + 86 earcons (~42 a minute). YOLO p50 78 / p95 140 ms, 7.3 det/s; depth age p50 657 / p95 1318 ms | distance is **the user's estimate**, not taped. Frames not looked at |
| Same scene, 4 frames, raw model depth in the person box (30th pct) | app input (252×336, padded) **2.80–2.87 m**; reference preprocessing (518 px short side, unpadded) 1.29–1.35 m; 518 px padded 1.81–1.91 m. Unpadded 16:9: 252×448 2.07–2.14, 308×546 1.73–1.83, 364×644 1.53–1.59 m (PyTorch 0.22 / 0.34 / 0.53 s) | padding adds ~40 %, low resolution more; **no setting gets near 0.5 m** |
| MoGe-2 ViT-S, PyTorch CPU, 640×360 (`zidane.jpg`), app stopped | 1,200 tokens **3.13 s**, 600 tokens 1.35 s, 300 tokens 0.62 s (median of 3); current model 0.27 s on the same picture | not fast enough for the live loop |
| Live webcam, 4 frames, nothing saved, **no ground truth** | A person filling the frame (box 421×356, cut off): current model 0.84 m, **MoGe-2 0.46 m**, box width 0.51 m. Two small partial boxes disagreed widely (0.62–2.73 m) | a hint only; the taped test (`rangetest --moge`) decides |
| Depth inference alone, 640×360 picture | 252×336: p50 176 / p95 197 ms. **252×448: p50 239 / p95 252 ms (+36 %)** | app stopped, 20 runs each |
| **Person ~0.5 m, new 16:9 model + size check**, 120 s (`session-20261202-162817`) | **235 of 236 depth frames dropped** by the size check ("person 1.7 m wide at 2.0 m"); the one kept gave 1.08 m. 2 speech + 2 earcons in 2 minutes. YOLO p50 79 / p95 125 ms, **4.9 det/s** (depth takes longer under the lock); depth age p50 875 / p95 1281 ms; replay deterministic | user's distance estimate; YOLO was slower than this morning (47 ms) before this change too |
| **Person ~0.5 m, with the size-guess fallback (D30)**, 48 s (`session-20261202-164707`) | person range from the size guess: median **0.53 m** (10th–90th 0.40–1.12 m); spoken "person, 12 o'clock, very close". 58 of 94 depth frames dropped by the size check. Earcons ~1 a second and host haptics 32/min: the system treating a person at arm's length as very close, as designed. YOLO p50 94 / p95 141 ms, 4.3 det/s; capture → cue p50 414 / p95 484 ms (above the 400 ms p95 target); depth age p50 969 ms | user's distance estimate; YOLO has slowed through the afternoon (47 → 79 → 94 ms p50), cause not checked |
| Same session, distance from **box width** and a typical person width (0.45 m) | median **0.51 m** (10th–90th 0.46–0.61 m) over 685 detections; 0.40 / 0.63 m if people are 0.35 / 0.55 m wide | computed from the logged boxes; user estimated ~0.5 m |

Real-camera **accuracy against a tape measure** is not measured yet. The tool for it is
`foursight rangetest` (README, "Distance test"): a person stands at a taped distance,
and every method (camera depth before and after the size check, size from height, size
from width, the guess the app picks, and what fusion finally uses) is scored per
distance band (0.3-0.5, 0.5-1, 1-2, 2-4 m). A 6 s smoke run on 2026-12-02 confirmed it
works; its distance was a guess, so its numbers are not recorded here.

Not measured yet: everything on the Pi 5 (incl. camera depth), ToF accuracy, safety-path
latency, battery, temperature, false alerts per minute.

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
| 2026-12-02 | **Camera depth on simulator renders** (`tools/eval_depth_sim.py`): person, chair and a plain box at 1–4 m, 640×480, 70° | No corrections: median \|error\| 32 %, median **+32 % (too far)**, worst +126 % (plain box filling the view at 1 m). With the focal correction (D26): median \|error\| 11 %, median +9 %, worst +86 %. With the texture gate too (default): 5 of 18 got a range (median \|error\| 12 %, worst 16 %), 13 were "unknown" (flat-shaded faces have no texture). Floor cells: estimate/true 1.07 (5th–95th 0.98–1.23). Renders, not camera images: a check of the maths, not of real-world accuracy. |
| 2026-12-02 | Same, focal correction vs camera field of view | floor estimate/true at 50 / 60 / 70 / 90°: 1.12 / 1.09 / 1.08 / 1.00 (without correction at 50 / 60 / 70°: 0.90 / 1.09 / 1.31) |
| 2026-12-02 | **Camera depth at 16:9** (640×360, 70°, the webcam's shape), no texture gate, 18 objects | Old 4:3 model (picture padded into 252×336): median \|error\| 30 %, median **+30 %**, worst +219 %. New 16:9 model (252×448, unpadded) with the short-side focal correction (D26): median \|error\| 13 %, median +12 %, worst +95 %. Floor estimate/true 1.15 (5th–95th 1.03–1.39; old 0.97–3.00). A 4:3 camera on the 16:9 model: median +15 % (was +9 % on the 4:3 model). |
| 2026-12-02 | Same, by distance (new model) | person 1.0 / 1.5 / 2.0 / 2.5 / 3.0 / 4.0 m read 1.96 / 2.69 / 2.19 / 2.22 / 2.74 / 3.98 m: **too far below ~2 m** (+95 %, +78 %), within ±12 % from 2 m. Plain box: +46 % / +44 % at 1.0 / 1.5 m. Old model at 1.0 m: person +173 %, box +219 %. |
| 2026-12-02 | **Rescaling each frame to a known distance** (16:9 model): whole map scaled so the bottom-row floor, or an ideal 8×8 ToF over 45° (zones off the object only), reads true | Near objects **not fixed**: person at 1.0 / 1.5 m read 1.80 / 2.53 m (floor) and 1.79 / 2.49 m (ToF), vs 1.96 / 2.69 raw. Overall median \|error\| 13 % raw, 16 % floor, 15 % ToF; median signed +13 % / −3 % / −6 %. The model puts near things too far **relative to their surroundings**, not just at the wrong overall scale |
| 2026-12-02 | **Fused range** (depth vs size guess, D30) vs depth alone, person and chair at 1–4 m, 640×360 | person 1.0 / 1.5 m: depth 1.96 / 2.69 m → **0.88 / 1.32 m** (size guess from width); 2–4 m: depth kept (−12 % to +9 %). Near chairs unchanged (no width guess): +80 % at 1.5 m. Median \|error\| 20 % → **12 %**, worst 95 % → 80 % |
| 2026-12-02 | **MoGe-2 ViT-S vs current model** (16:9 renders, no texture gate, person/chair/box at 1–4 m) | Median \|error\|: current 13 %; MoGe-2 at 1,200 tokens **10 %**, 600 tokens 30 %, 300 tokens 20 %. At 1–1.5 m: 62 % vs 59 % / 65 % / 52 % (all fail). Person at 1.0 m: 1.96 vs 2.02 m; box at 1.0 m: 1.46 vs 2.68 m |
| 2026-12-02 | Focal correction for 16:9, by width or by short side (PyTorch, unpadded inputs 252×448 / 308×546 / 364×644) | By width (the first formula): median −15 % / −22 % / −27 %. By short side (how training resized): +13 % / +4 % / −3 %. |
| 2026-12-02 | Scenario tests with perfect ("oracle") camera depth | `empty_walk` 6 s: 0 cues (no floor false alarms). A shelf ~30° right at ~1.5 m, outside the ToF cone: found only with camera depth. Sessions with depth grids replay identically. |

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
