# Stereo depth with two small cameras on a Raspberry Pi 5 for assistive glasses (0.3-3 m), as of December 2026

Scope note: every number below has a URL or is labelled **[computed]** with formula and inputs. Older sources are marked with their date. Where a page could not be fetched (several Arducam, OpenCV and Medium pages returned HTTP 403), this is stated and the claim is moved to Gaps or flagged.

---

## 1. Theory: stereo depth error vs distance, baseline, focal length; minimum distance

### Takeaway
On paper, a 6-12 cm stereo pair of Camera Module 3s at 640-1280 px width gives centimetre-level error at 1 m and roughly 2-32 cm at 3 m (depending on baseline, resolution and disparity error). That is far better than the ~12% AbsRel of the best metric monocular models in a 2026 benchmark, but only if matching succeeds (texture) and calibration holds. The near limit (0.3 m) forces a large disparity search range (94-376 px), which is expensive on a Pi CPU.

### Cited Findings
- Depth from disparity is z = f·B/d, and the depth error is |εz| = z²/(f·B)·|εd|, where f is focal length in pixels, B the baseline and εd the disparity error. The paper treats εd as roughly constant for passive systems (Keselman et al., Intel, "Intel RealSense Stereoscopic Depth Cameras", 2017, Section 2.1, Eqs. 1-2). Equivalent percentage form: ε% = εd·z/(f·B) (Eq. 3) — [arXiv 1705.05548 (ar5iv)](https://ar5iv.labs.arxiv.org/html/1705.05548)
- Older (2017) measured sub-pixel accuracy of an active-stereo module (Intel R200, with IR projector): 0.08 px for static scenes and 0.05 px for moving scenes (Table 5). The same paper says no D400 units were available at publication, so these are R200 numbers — [arXiv 1705.05548](https://ar5iv.labs.arxiv.org/html/1705.05548)
- Intel's D4xx tuning guidance (as restated on Intel's community forum) recommends a sub-pixel RMS of about 0.08 and says a well-calibrated camera should be below 0.1 px — [Intel community thread](https://community.intel.com/t5/Items-with-no-label/D435-Resolution-VS-Depth-Image-Quality/m-p/548105) (forum restatement; I did not read the original BKM PDF)
- StereoNet (Khamis et al., 2018) states that under realistic conditions "the bound for subpixel precision is 1/10th of a pixel", citing Pinggera et al., "Know your limits", ECCV 2014. StereoNet itself reports 0.03 px sub-pixel precision on the synthetic Scene Flow set — [arXiv 1807.08865 (ar5iv)](https://ar5iv.labs.arxiv.org/html/1807.08865)
- LightStereo (2024, v3 Feb 2025) reports Scene Flow end-point error (EPE) of 0.51-0.73 px across its S/M/L/H variants (synthetic data) — [arXiv 2406.19833v3](https://arxiv.org/html/2406.19833v3)
- Sub-pixel interpolation in SGM-type matchers suffers from "pixel locking", a systematic bias towards certain sub-pixel values (Nedevschi et al., IEEE TIP 2012) — [Nedevschi 2012 PDF](https://comod.utcluj.ro/documents/articles/52_Nedevschi_IEEE-TIP_2012.pdf) (search snippet only, not read in full)
- Luxonis gives the same relation in practice: depth = f_x·B/disparity; "Depth accuracy decreases exponentially with the distance" (their wording); OAK-D (7.5 cm baseline) at ~70 cm with good texture has error below 2% (±1.5 cm) — [Luxonis: Configuring Stereo Depth](https://docs.luxonis.com/hardware/platform/depth/configuring-stereo-depth)
- Minimum depth: MinZ = f·B / max_disparity. OAK-D at 800P: 882.5 × 7.5 / 95 ≈ 70 cm; at 400P ≈ 35 cm; with 190-px "extended disparity" ≈ 35 cm at 800P — [Luxonis](https://docs.luxonis.com/hardware/platform/depth/configuring-stereo-depth)
- Older (2017) example of the same limit: Intel R200 used a fixed 64-disparity search range, giving a minimum distance of ~0.5 m at 480x360 and ~1/3 m at 320x240 (Table 5 lists 0.53 m) — [arXiv 1705.05548](https://ar5iv.labs.arxiv.org/html/1705.05548)
- Camera Module 3 (standard): Sony IMX708, 4608 × 2592 sensor, 1.4 µm pixels, 4.74 mm focal length, 66° × 41° FoV, F1.8, motorised focus ~10 cm to ∞. Camera Module 3 Wide: 2.75 mm focal length, 102° × 67° FoV, F2.2 — [Raspberry Pi camera docs](https://www.raspberrypi.com/documentation/accessories/camera.html)
- Empirical stereo vs mono comparison (2026, single-author arXiv preprint, Jetson AGX Orin, Middlebury 2014 ground truth): "Stereo is far more accurate". Learned stereo NVIDIA ESS reached 0.70% AbsRel at 8.6 ms, libSGM 0.73% at 25 ms, Fast-FoundationStereo 0.33%. The best monocular metric models reached ~12% AbsRel with the true focal length (3.8-4.0% only with an oracle per-image scale). Monocular models scattered 17-46% of edge points at depth discontinuities vs 2-9% for learned stereo and 1% for libSGM — [arXiv 2610.27199 (L. Jiang, Oct 2026)](https://arxiv.org/abs/2610.27199). Caveat: Middlebury is static, well-textured, high-resolution and perfectly calibrated, which favours stereo.

#### [computed] Focal length in pixels for Camera Module 3 at the working resolutions
Formula: f_px = (focal length / pixel pitch) × (output width / 4608). The 16:9 1280x720 and 640x360 outputs are assumed to be scaled from the full-width 16:9 sensor area (4608 × 2592 is 16:9), so no crop.
- Full-res: 4.74 mm / 1.4 µm = 3386 px. (Cross-check from FoV: 2304 / tan(33°) = 3548 px, ~5% higher; the nominal 66° FoV and 4.74 mm do not agree exactly. The table uses 3386 px. After calibration, use the measured f.)
- 1280 px wide: f ≈ **940 px**; 640 px wide: f ≈ **470 px**.
- Camera Module 3 Wide: 2.75 mm / 1.4 µm = 1964 px full-res → **546 px** at 1280 wide, **273 px** at 640 wide (before distortion correction; rectified f will differ).

#### [computed] Depth error dz = z² / (f·B) · εd, Camera Module 3 standard lens
Inputs: f = 470 px (640x360) or 940 px (1280x720); B = 6, 9, 12 cm; εd = 0.25 / 0.5 / 1.0 px (εd = 0.1 px is the "realistic bound" cited above; 0.25-1 px is a plausible range for passive SGBM on cheap rolling-shutter cameras, but I found **no source that measures SGBM sub-pixel error on Pi-class cameras**, so treat the εd values as assumptions).

640 x 360 (f ≈ 470 px), dz in cm for εd = 0.25 / 0.5 / 1.0 px:

| z | B = 6 cm | B = 9 cm | B = 12 cm |
|---|---|---|---|
| 0.5 m | 0.22 / 0.44 / 0.89 | 0.15 / 0.30 / 0.59 | 0.11 / 0.22 / 0.44 |
| 1 m | 0.89 / 1.77 / 3.54 | 0.59 / 1.18 / 2.36 | 0.44 / 0.89 / 1.77 |
| 2 m | 3.54 / 7.09 / 14.2 | 2.36 / 4.73 / 9.45 | 1.77 / 3.54 / 7.09 |
| 3 m | 7.97 / 15.9 / 31.9 | 5.32 / 10.6 / 21.3 | 3.99 / 7.97 / 15.9 |

1280 x 720 (f ≈ 940 px), dz in cm for εd = 0.25 / 0.5 / 1.0 px:

| z | B = 6 cm | B = 9 cm | B = 12 cm |
|---|---|---|---|
| 0.5 m | 0.11 / 0.22 / 0.44 | 0.07 / 0.15 / 0.30 | 0.06 / 0.11 / 0.22 |
| 1 m | 0.44 / 0.89 / 1.77 | 0.30 / 0.59 / 1.18 | 0.22 / 0.44 / 0.89 |
| 2 m | 1.77 / 3.54 / 7.09 | 1.18 / 2.36 / 4.73 | 0.89 / 1.77 / 3.54 |
| 3 m | 3.99 / 7.97 / 15.9 | 2.66 / 5.32 / 10.6 | 1.99 / 3.99 / 7.97 |

Camera Module 3 **Wide** at 640 px (f ≈ 273 px), εd = 0.5 px: B = 6 cm → 0.76 cm at 0.5 m, 3.05 cm at 1 m, 12.2 cm at 2 m, 27.5 cm at 3 m; B = 12 cm → 0.38 / 1.53 / 6.11 / 13.7 cm. [computed, same formula]

#### [computed] Disparity at each distance and minimum distance for a given disparity search range
Disparity d = f·B/z. MinZ = f·B/d_max.

| Config | d at 0.3 m | d at 3 m | MinZ @ 64 | @ 96 | @ 128 | @ 192 | @ 256 |
|---|---|---|---|---|---|---|---|
| 640 px, B 6 cm | 94 px | 9.4 px | 44 cm | 29 cm | 22 cm | 15 cm | 11 cm |
| 640 px, B 9 cm | 141 px | 14.1 px | 66 cm | 44 cm | 33 cm | 22 cm | 17 cm |
| 640 px, B 12 cm | 188 px | 18.8 px | 88 cm | 59 cm | 44 cm | 29 cm | 22 cm |
| 1280 px, B 6 cm | 188 px | 18.8 px | 88 cm | 59 cm | 44 cm | 29 cm | 22 cm |
| 1280 px, B 9 cm | 282 px | 28.2 px | 132 cm | 88 cm | 66 cm | 44 cm | 33 cm |
| 1280 px, B 12 cm | 376 px | 37.6 px | 176 cm | 118 cm | 88 cm | 59 cm | 44 cm |
| Wide 640 px, B 6 cm | 55 px | 5.5 px | 26 cm | 17 cm | 13 cm | 8.5 cm | 6.4 cm |

#### [computed] Effect of a calibration (yaw/convergence) error
A relative yaw error Δθ between the cameras adds a constant disparity offset Δd ≈ f·tan(Δθ). First-order relative depth error ≈ Δd/d = Δθ(rad)·z/B. This does **not** depend on resolution, so more pixels do not fix it.
- Δθ = 0.1°: offset 0.82 px (f 470) / 1.64 px (f 940); depth error 2.9% at 1 m and 8.7% at 3 m for B = 6 cm; 1.9% / 5.8% for B = 9 cm; 1.5% / 4.4% for B = 12 cm.
- Δθ = 0.5°: 14.5% at 1 m and 43.6% at 3 m for B = 6 cm; 7.3% / 21.8% for B = 12 cm.

### Inferences
- With good texture and a stable calibration, stereo at 640 px and B ≥ 6 cm should beat metric monocular depth by a wide margin across 0.3-3 m. Example: B = 6 cm, 640 px, εd = 0.5 px gives ~1.8% error at 1 m and ~5.3% at 3 m [computed: 1.77/100 and 15.9/300], vs ~12% AbsRel for the best metric mono models in the 2026 Jetson benchmark.
- The bigger risk is not resolution but calibration. A 0.1° yaw drift already costs as much as ~0.8-1.6 px of disparity error, more than the matcher's own sub-pixel noise. Longer baselines (12 cm) halve the relative error from calibration drift vs 6 cm.
- Near-field (0.3-0.5 m) is the expensive end. At 640 px with B = 6 cm you need ~96 disparities to reach 0.3 m; at 1280 px with B = 12 cm you need ~376. Practical pattern: run matching at 640 px (or lower), or use a two-scale approach where near-field uses a downscaled pair.
- A wide lens (CM3 Wide) eases the minimum distance (55 px at 0.3 m for 6 cm) but roughly doubles depth error at 2-3 m compared with the standard lens at the same resolution.
- Arducam CamArray kits that compress each camera horizontally by half ("half-spelling mode", see section 4) halve f_px horizontally and so double depth error for the same pixel-level disparity error [computed: dz ∝ 1/f].

### Gaps
- No source found that measures OpenCV StereoBM/SGBM sub-pixel disparity error (in px RMS) on real images from Pi-class rolling-shutter cameras. The 0.25-1 px values above are assumptions bracketing the "1/10 px realistic bound" (Pinggera via Khamis) and the 0.05-0.08 px of active-projector modules.
- Pinggera et al. (ECCV 2014) full text was not retrieved; the 1/10 px figure is cited second-hand via StereoNet.
- OpenCV's StereoSGBM documentation (disparity fixed-point format, modes) returned 403 and was not verified.

---

## 2. Raspberry Pi 5 dual cameras: ports, frame sync, libcamera/Picamera2 support, rolling shutter

### Takeaway
A Pi 5 can run two Camera Module 3s directly (two MIPI connectors). Official software camera sync aligns frame start times to "several tens of microseconds" for same-model cameras on one Pi. Wired hardware sync is documented only for the HQ and Global Shutter cameras, not for Camera Module 3. libcamera has no stereo support, and auto-exposure/white balance are not shared between the two cameras.

### Cited Findings
- "Raspberry Pi 5: two cameras connect directly using the dual MIPI connectors." Compute Module I/O boards also support two simultaneous cameras; on other Pis a mux board allows only one camera at a time — [Raspberry Pi camera software docs](https://www.raspberrypi.com/documentation/computers/camera_software.html)
- Official statement: "`libcamera` does not yet provide stereoscopic camera support." With rpicam-apps, two cameras run in separate processes, so their 3A (auto exposure, auto white balance, autofocus) cannot be synchronised directly — [camera software docs](https://www.raspberrypi.com/documentation/computers/camera_software.html)
- Software camera synchronisation (`--sync server` / `--sync client` in rpicam-vid): the server broadcasts timing messages (default once per second), clients adjust frame timing, the server runs 100 frames by default before the sync point, both must use the same fixed framerate. For the same camera make on the same Pi, frame start times should match within "several tens of microseconds"; with different models the gap "could be significantly larger" — [camera software docs](https://www.raspberrypi.com/documentation/computers/camera_software.html)
- The fixed framerate must be below the maximum for the sensor mode; frames can be dropped on client or server at higher framerates or under load (fixes: lower framerate, `--buffer-count`, less load) — [camera software docs](https://www.raspberrypi.com/documentation/computers/camera_software.html)
- The HQ camera page says wired sync is "largely superseded" by software sync, which has "sub-millisecond accuracy" and needs no extra wires — [High Quality Camera docs](https://www.raspberrypi.com/documentation/accessories/high-quality-camera.html)
- Wired (hardware) sync is documented for the HQ Camera (IMX477): solder XVS and GND between cameras, `dtoverlay=imx477,always-on,sync-source` / `sync-sink`, append `,cam0` for the CAM0 port on a Pi 5; or set the `trigger_mode` module parameter (1 = source, 2 = sink) — [HQ Camera docs](https://www.raspberrypi.com/documentation/accessories/high-quality-camera.html)
- Global Shutter Camera (IMX296): synchronous mode by connecting XVS, GND and XHS and bridging the MAS pad on the sink; Raspberry Pi recommends an external trigger instead (pulse XTR on both cameras; "multiple cameras can be connected to the same pulse"). Exposure = low pulse width + 14.26 µs. A GS camera cannot be synced with an HQ camera — [Global Shutter Camera docs](https://www.raspberrypi.com/documentation/accessories/global-shutter-camera.html)
- Neither the camera accessory page nor the HQ page mentions hardware sync for Camera Module 3 — [camera docs](https://www.raspberrypi.com/documentation/accessories/camera.html), [HQ docs](https://www.raspberrypi.com/documentation/accessories/high-quality-camera.html)
- Camera Module 3 video modes: 2304 × 1296p56, 2304 × 1296p30 HDR, 1536 × 864p120. Global Shutter: 1456 × 1088p60. The page describes only the GS camera as global shutter — [camera docs](https://www.raspberrypi.com/documentation/accessories/camera.html)
- IMX708 is listed as a rolling-shutter sensor by Luxonis — [Luxonis IMX708 page](https://docs.luxonis.com/hardware/sensors/IMX708) (search snippet; not opened)
- Example of a working Pi 5 stereo rig (Oct 2026): two HQ cameras (IMX477), 8 mm lenses, 8 cm apart, cameras delivering 30 fps at 480 × 270 — [OVCS PR #253](https://github.com/open-vehicle-control-system/ovcs/pull/253)

#### [computed] How much sync error matters when the head turns
A yaw rate ω during a capture time offset Δt shifts one image horizontally by ≈ f·ω·Δt px, which adds directly to disparity.
- Per 10°/s of head yaw: Δt = 50 µs → 0.004 px (f 470) / 0.008 px (f 940); Δt = 1 ms → 0.08 / 0.16 px; Δt = 16.7 ms (half a frame at 30 fps, i.e. unsynchronised) → 1.37 / 2.74 px.
- So software sync at "tens of µs" makes timing error negligible; free-running unsynchronised cameras can add multiple pixels of error during normal head turns. (I did not find a sourced figure for typical head angular velocity during walking, so results are given per 10°/s.)

#### [computed] Rolling-shutter readout upper bound
The frame period bounds readout time: CM3 1536 × 864p120 → ≤ 8.3 ms; 2304 × 1296p56 → ≤ 17.9 ms (1/fps). Actual readout times for the IMX708 were not found.

### Inferences
- For a glasses prototype, two Camera Module 3s on the Pi 5's two CSI ports plus rpicam/libcamera software sync is the lowest-effort synced setup. It needs a fixed framerate and identical sensor modes.
- Because both sensors are rolling shutter, synced and run in identical modes, each row is captured at about the same time in both images, so rolling-shutter skew affects both views similarly. Residual error comes from rectification warping rows and from vertical head motion. This reasoning is mine and was not tested in any source.
- AE/AWB are independent per camera. Mismatched exposure/gain hurts block matching. Lock exposure, gain and white balance manually, or copy one camera's settings to the other. Also lock focus: Camera Module 3 has motorised autofocus, and a moving lens changes the intrinsics that calibration assumes (general optics reasoning, not from a source).
- Picamera2 can probably open both cameras in one Python process, which would allow copying exposure settings across. This was not confirmed in the pages read (see Gaps).

### Gaps
- No official Raspberry Pi stereo example or tutorial was found; the docs explicitly say libcamera has no stereo support.
- Picamera2 multi-camera (two cameras in one process) details were not in the fetched portion of the docs.
- No measured IMX708 rolling-shutter readout time or line time was found.
- Whether software sync uses the same mechanism for Camera Module 3 as for HQ/GS was not stated; the docs don't restrict it by model ("camera models can differ").

---

## 3. CPU/accelerator cost: OpenCV StereoBM/SGBM and learned stereo on Pi 5 / Hailo

### Takeaway
On the Pi 5 CPU, classical semi-global matching is the only real-time option found: ~9-24 Hz at 480 × 360 / 480 × 270 with 64 disparities using ~90% CPU (one measured project). Learned stereo models run at ~0.5-7 s per frame on desktop or phone CPUs at VGA, so they are not real-time on a Pi 5 CPU. On Hailo, only StereoNet is in the model zoo: 10.8 FPS on Hailo-8, with no Hailo-8L build.

### Cited Findings
**Raspberry Pi 5 (measured, small projects — note who measured)**
- OVCS project (PR merged 31 Oct 2026; Rust native 3-path semi-global matcher, 64 disparities, two HQ cameras, 8 cm baseline): 480 × 360 → 8.9 Hz with one pair in flight, 16 Hz with two pairs in flight; 480 × 270 → 20-24 Hz (two pairs in flight); ~48 ms per segment at 480 × 270, about two-thirds of it in matching; CPU load ~90%. The same stages compiled through Nx/nx_iree for CPU ran at 0.017 Hz (0.02 Hz in the commit message). This is classical matching, not a neural net — [OVCS PR #253](https://github.com/open-vehicle-control-system/ovcs/pull/253)
- pi5-stereo-perception repo (archived 1 Nov 2026): OpenCV SGBM ~150 ms per frame, full pipeline ~266 ms (3.75 FPS) on a Pi 5, numDisparities 96, 640 × 480 geometry. Measured on a **synthetic** scene because the cameras had not arrived; learned stereo (HITNet, Fast-FoundationStereo) was not run — [zmmmawzfl/pi5-stereo-perception](https://github.com/zmmmawzfl/pi5-stereo-perception)
- SRECONICS issue (opened 2 Dec 2026): claims 15-20 FPS StereoSGBM depth maps with two Camera Module 3s on a Pi 5 (720p downscaled to 640 × 360, numDisparities 96, blockSize 5), plus a table of 18-22 / 25-30 / 30+ FPS. No test method is shown, so these read as claims or targets, not measurements — [SRECONICS issue #83](https://github.com/SRECONICS/SRECONICS/issues/83)

**Older Pi measurements**
- StereoPi (Compute Module 3+, circa Jan 2020, date inferred from image paths): ~17 FPS depth map while cameras captured 20 FPS, with 1280 × 480 stereo pair downscaled to 640 × 240 on the GPU; matcher and parameters not stated in the article — [StereoPi tutorial](https://stereopi.com/blog/opencv-and-depth-map-stereopi-tutorial.html)
- StereoPi robot series uses 320 × 240 as the working depth-map resolution (no FPS given) — [StereoPi robot part 1](https://stereopi.com/blog/robot-stereopi-part-1-fisheye-cameras)

**Desktop/phone CPU reference points for learned stereo (older, 2022-2023)**
- Burrus (June 2022), 640 × 480, Intel i9-9900K, 8 cores / 1 core: OpenCV StereoBM 9 / 22 ms; StereoSGBM 70 / 70 ms; RealtimeStereo 70 / 130 ms; RAFT-Stereo (fast) 550 / 2,600 ms; HITNet (fast) 720 / 1,370 ms; CREStereo (fast) 1,440 / 4,240 ms; HITNet (accurate) 2,240 / 4,100 ms; RAFT-Stereo (accurate) 6,800 / 32,500 ms — [Burrus stereo comparison](https://nicolas.burrus.name/stereo-comparison/)
- Same source, RTX 3090 GPU at 640 × 480: RealtimeStereo 8 ms, RAFT-Stereo fast 35 ms, HITNet fast 40 ms, CREStereo fast 56 ms — [Burrus](https://nicolas.burrus.name/stereo-comparison/)
- Meta smart-glasses stereo system (CVPR 2023): stereo network ~965 ms on a Samsung Galaxy S8 CPU at 384 × 288; online rectification 300-400 ms on the same phone — [ar5iv 2211.10551](https://ar5iv.labs.arxiv.org/html/2211.10551)

**Newer lightweight learned stereo (GPU-only figures)**
- LightStereo (v3, Feb 2025): S/M/L/H = 22.7 / 36.4 / 91.9 / 159.3 GFLOPs, 3.44 / 7.64 / 24.3 / 45.6 M params, 17 / 23 / 34 / 49 ms on KITTI, measured on an RTX 3090. No edge, mobile or CPU measurements — [arXiv 2406.19833v3](https://arxiv.org/html/2406.19833v3)
- Fast-FoundationStereo (arXiv Dec 2025, CVPR 2026) claims over 10× faster than FoundationStereo with close zero-shot accuracy, timed on an RTX 3090 — [arXiv 2512.11130](https://arxiv.org/abs/2512.11130v1). NVIDIA's model card lists about 14.6 M parameters and TensorRT as the engine — [NGC model card](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tao/models/fast-foundationstereo) (both via search summary, not opened)
- On Jetson AGX Orin (2026 benchmark): NVIDIA ESS 8.6 ms, libSGM 25 ms — [arXiv 2610.27199](https://arxiv.org/abs/2610.27199)

**Hailo**
- Hailo Model Zoo (DFC v2.20.0), HAILO8 stereo depth: `stereonet` on KITTI Stereo 2015, input 368 × 1232 × 3, 10.8 FPS at both batch 1 and batch 8, EPE 8.22 (float) / 10.3 (on hardware), 112.2 GOPs. The page lists params as "623.1 M" (as printed; looks inconsistent with a small network, not cross-checked). No HAILO8L entry on that page — [Hailo Model Zoo HAILO8 stereo](https://github.com/hailo-ai/hailo_model_zoo/blob/master/docs/public_models/HAILO8/HAILO8_stereo_depth_estimation.rst)
- Hailo community (Apr 2025): a user with a Hailo-8L reported the StereoNet HEF in Hailo's example repo is built for Hailo-8 and did not work on their 8L; no Hailo reply on 8L support appears in the thread — [Hailo community thread](https://community.hailo.ai/t/stereo-depth-with-raspberry-pi/13820)
- Model zoo public-models table reportedly marks stereo depth as NA for Hailo-8L — [PUBLIC_MODELS.rst](https://github.com/hailo-ai/hailo_model_zoo/blob/master/docs/PUBLIC_MODELS.rst) (search summary, not opened)

### Inferences
- On the Pi 5 CPU, budget ~50-110 ms per frame for classical SGM at ~480 × 360 and 64 disparities (OVCS: 8.9 Hz serial ≈ 112 ms, ~48 ms per segment at 480 × 270). It will take most of the CPU, which competes with object detection, TTS and so on. More disparities for the 0.3 m near limit (96-128) will cost proportionally more, since SGM cost scales with width × height × disparities. That scaling is standard algorithm complexity, not measured here.
- Learned stereo on the Pi 5 CPU is not viable for real time. A 2022 i9 needed 550-720 ms for the "fast" RAFT-Stereo/HITNet at VGA, and Meta's phone CPU needed ~1 s at 384 × 288. A Pi 5 is slower than an i9-9900K (no measured ratio found), so expect several seconds per frame.
- With a Hailo-8 (not 8L), StereoNet at ~10.8 FPS is a possible accelerator path, but it is trained and compiled for KITTI-shaped 368 × 1232 input (outdoor driving). Reusing it for indoor glasses footage would likely need retraining or recompiling.
- From background knowledge, not verified in this session: the 26 TOPS Raspberry Pi AI HAT+ uses the Hailo-8 and the 13 TOPS version uses the Hailo-8L. Check this before relying on it.
- A pragmatic hybrid for 4Sight: CPU SGBM at low resolution for metric distance where texture exists, plus the existing monocular network (on Hailo) for dense fill-in and fallback. Meta's production glasses pipeline does a variant of this: it falls back to mono when stereo rectification fails.

### Gaps
- No independent, documented OpenCV StereoBM/StereoSGBM benchmark on a Pi 4 or Pi 5 at 320 × 240 or 640 × 480 with stated parameters was found. A Finnish UAV thesis (Theseus) reportedly measured Pi block matching at ~5 fps at 480p and ~0.1 fps at 1080p, and says the Pi 5 is 2-3× faster than the Pi 4 — [Theseus thesis](https://www.theseus.fi/server/api/core/bitstreams/5d0cefd4-68f7-4777-b687-b1d341ad9ba0/content). That is from a search snippet only; the PDF returned 403. A StereoPi Medium post comparing C++ and Python speed on the Pi also returned 403.
- No measured HITNet, CREStereo, RAFT-Stereo, MobileStereoNet, LightStereo or Fast-FoundationStereo speeds on a Pi 5 CPU or a Hailo-8L were found.
- Hailo-8L monocular depth FPS (depth_anything variants) could not be verified; the HAILO8L depth page returned 404.

---

## 4. Weight, power, size; Arducam synchronized stereo kits

### Takeaway
Two Camera Module 3s weigh ~8 g (4 g each, 25 × 24 × 11.5 mm). The Global Shutter Camera (34 g without lens, 38 × 38 × 19.8 mm) is too bulky for a glasses frame. Arducam's CamArray kits give hardware-locked frames through one CSI port, but they use different sensors (OV9281, AR0234, IMX477, IMX708 quad), some compress each image's width, and their Pi 5 support and prices could only partly be verified.

### Cited Findings
- Camera Module 3: ~25 × 24 × 11.5 mm, 4 g (Wide: 25 × 24 × 12.4 mm, 4 g). Global Shutter Camera: 38 × 38 × 19.8 mm, 34 g (41 g with adaptor and dust cap), C/CS lens mount, IMX296 1456 × 1088, 3.45 µm pixels — [Raspberry Pi camera docs](https://www.raspberrypi.com/documentation/accessories/camera.html)
- GS camera lenses: 6 mm CS-mount (45° × 34° FoV, φ30 × 34 mm) or 16 mm C-mount (φ39 × 50 mm) — [GS camera docs](https://www.raspberrypi.com/documentation/accessories/global-shutter-camera.html)
- No official power figure for Camera Module 3 appears in the camera documentation fetched — [camera docs](https://www.raspberrypi.com/documentation/accessories/camera.html)
- Arducam CamArray stereo kits (Arducam docs): B0263/B0266 OV9281 1 MP global-shutter mono, combined modes 2560 × 800@60, 2560 × 720@65, 1280 × 400@150; B0492R AR0234 2 MP global-shutter colour, 2560 × 720@93, 3840 × 1080@38; B0347R/B0265R IMX477 12 MP, 4056 × 3040@10, 2028 × 1080@50; quad kits including B0440 IMX708 12 MP (4608 × 2592@10) and B0484 IMX708 wide quad kit — [Arducam CamArray docs](https://docs.arducam.com/Raspberry-Pi-Camera/Multi-Camera-CamArray/Multi-Camera-CamArray/)
- Sync mechanism: fixed-baseline kits put two sensors on one board sharing clock and I2C; variable-baseline kits use the CamArray HAT to sync clock and I2C, with cameras on MIPI cables; quad kits share one CSI-2 slot — [Arducam CamArray docs](https://docs.arducam.com/Raspberry-Pi-Camera/Multi-Camera-CamArray/Multi-Camera-CamArray/)
- Arducam 12MP×2 synchronized stereo kit at RobotShop: $237.20, backorder; two 12.3 MP 1/2.3″ modules with CS-mount lenses; frames "locked together at the hardware level"; "half-spelling mode" compresses each camera's image by half horizontally to keep the combined resolution; CamArray HAT not sold separately and standard Pi cameras do not work with it; Pi 5 support not stated — [RobotShop listing](https://www.robotshop.com/products/arducam-12mp2-synchronized-stereo-camera-bundle-kit-for-raspberry-pi)
- Pi 5 compatibility in practice: a user got the Arducam 12MP IMX708 quad kit (B0484) with CamArray HAT working on a Pi 5 in May 2025 after changing to `dtoverlay=imx708,cam0` and enabling I2C. Arducam support said the IMX708 does not need Arducam's libcamera fork — [Arducam forum](https://forum.arducam.com/t/camarray-hat-wont-connect-to-raspberry-pi-5/8281)
- The Pi 5 itself takes two cameras natively (two MIPI connectors), so a HAT is not required for two-camera capture — [camera software docs](https://www.raspberrypi.com/documentation/computers/camera_software.html)

### Inferences
- [computed] Optics mass for a 2 × CM3 stereo pair ≈ 2 × 4 g = 8 g, excluding FPC cables and mounting. Two GS cameras would be ≥ 68 g before lenses.
- For glasses, two plain Camera Module 3s (or CM3 Wide) on the Pi 5's two CSI ports plus software sync is lighter and simpler than a CamArray HAT. The HAT adds a board, merges both into one CSI port, and on some kits halves horizontal resolution per eye.
- If global shutter matters (fast head motion), the Arducam OV9281 or AR0234 stereo kits are the off-the-shelf synced global-shutter option. Camera board size and weight were not available.

### Gaps
- Camera Module 3 power draw: no official figure found. A community report (via a Reddit mirror search snippet, not opened) claims ~3-5 mA idle and ~160-225 mA active at 5 V — [Reddit mirror thread](https://libreddit.winscloud.net/r/raspberry_pi/comments/1mc4x4g/anyone_know_the_power_consumption_of_the_pi). This is unverified; measure on the real rig.
- Arducam official prices and specs: product pages on arducam.com returned HTTP 403. Search-result snippets showed $164.99 (OV9281 ×2 kit), $199.99 (IMX708 quad kit) and $259.99 (AR0234 ×2 kit), e.g. [AR0234 kit page](https://www.arducam.com/product/arducam-2-3mp2-ar0234-color-global-shutter-synchronized-stereo-camera-bundle-kit-for-raspberry-pi/). Arducam's page titles and URLs are mismatched, so treat these prices as unverified. A search snippet also quoted an Arducam page saying the IMX708 multi-camera board was "not currently supported on the Raspberry Pi Bookworm system", which conflicts with the May 2025 forum success above.
- No baseline (cm), board weight or power figures for Arducam stereo kits were found.

---

## 5. Practical issues: calibration and rectification, frame flex, textureless surfaces, exposure sync, no active IR

### Takeaway
The hard problems for stereo on glasses are calibration drift from frame flex and heat, and textureless surfaces. Meta's production glasses stereo pipeline needed per-frame online rectification and still fell back to mono for ~10% of images. Without an IR dot projector (as on Luxonis OAK Pro or Intel RealSense), blank walls and floors give noisy or invalid passive stereo, which is the same weakness 4Sight's monocular model already has.

### Cited Findings
- Meta "A Practical Stereo Depth System for Smart Glasses" (CVPR 2023): glasses frames can undergo "significant bending (>10°)"; focal length drifts with temperature, and compensating for relative scale is "very important" — [ar5iv 2211.10551](https://ar5iv.labs.arxiv.org/html/2211.10551)
- Meta's online rectification: Harris corners plus sub-pixel ZSSD matching and robust least squares; success needs ≥ 100 matches and ≥ 60% inliers with |Δy| ≤ 1.0 px; adding a relative-scale term raised success from 77% to 85% of test pairs; it falls back to monocular depth when rectification fails, "roughly 10% of user-taken images", typically feature-poor indoor scenes or an obstructed camera — [ar5iv 2211.10551](https://ar5iv.labs.arxiv.org/html/2211.10551)
- Meta's failure cases: textureless and half-occluded regions, specular reflections, thin structures such as fences, imperfect rectification — [ar5iv 2211.10551](https://ar5iv.labs.arxiv.org/html/2211.10551)
- Meta's accuracy on Middlebury 2014 (15 pairs): stereo network AbsRel 0.075 (internal training data) or 0.107 (SceneFlow training) vs monocular network 0.253 — [ar5iv 2211.10551](https://ar5iv.labs.arxiv.org/html/2211.10551)
- Patents describe the same problem: Google says factory calibration drifts as the device is worn, from mechanical stress and temperature ([US12260588B2](https://patents.google.com/patent/US12260588)); another eyewear patent says bending of the frame breaks the fixed relationship between the two cameras ([US11856179B2](https://patents.google.com/patent/US11856179)) (search summaries)
- Online markerless extrinsic calibration research reports intrinsics stay fairly stable through crashes and vibration, while extrinsics deviate more — [arXiv 1903.10705](https://arxiv.org/pdf/1903.10705) (search summary)
- Passive stereo needs texture: on blank walls or floors "the depth will be noisy/invalid"; OAK Pro adds an IR laser dot projector that "projects thousands of little dots" — [Luxonis](https://docs.luxonis.com/hardware/platform/depth/configuring-stereo-depth)
- Intel: classical stereo struggles on textureless surfaces; Intel modules add "an active texture projector" — [arXiv 1705.05548](https://ar5iv.labs.arxiv.org/html/1705.05548)
- Learned vs classical behaviour on hard scenes (2022): deep stereo handles textureless scenes much better than block matching but can produce smooth wrong geometry ("warped walls", HITNet in particular); block matching gives sparser, noisier depth but does not invent geometry — [Burrus](https://nicolas.burrus.name/stereo-comparison/)
- AE/AWB/AF are not synchronised between two cameras in rpicam-apps (separate processes) — [camera software docs](https://www.raspberrypi.com/documentation/computers/camera_software.html)
- Synthetic Pi 5 example of calibration quality achievable in ideal conditions: calibration RMS 0.047 px, median epipolar |dy| 0.011 px (synthetic views, not real hardware) — [pi5-stereo-perception](https://github.com/zmmmawzfl/pi5-stereo-perception)

### Inferences
- [computed, from section 1] A 0.1° relative yaw change gives ~3% depth error at 1 m and ~9% at 3 m for a 6 cm baseline. Meta reports >10° of frame bending. So a glasses frame stereo pair needs either a rigid bracket holding both cameras (decoupled from the flexing temple arms) or per-frame or periodic online re-rectification. Meta's version took 300-400 ms on a phone CPU.
- Vertical misalignment matters as much: matching needs |Δy| well under ~1 px (Meta's inlier threshold). [computed] At f ≈ 940 px, a 0.06° pitch or roll error already shifts rows by ~1 px (940 × tan 0.06° ≈ 0.98 px).
- Textureless failure is shared with the monocular model, but differently. Stereo returns holes (detectable as invalid), while mono returns confident but possibly wrong depth. For a safety-oriented assistive device, stereo's "don't know" may be more useful than mono's wrong answer. A cheap IR dot projector plus NoIR cameras (Camera Module 3 has NoIR versions per the [camera docs](https://www.raspberrypi.com/documentation/accessories/camera.html)) would be the DIY route to active stereo, but no Pi-based implementation was found.
- Exposure: lock exposure, gain and white balance on both cameras, or the matcher's photometric consistency assumption breaks. Camera Module 3 autofocus should be fixed after calibration.

### Gaps
- No quantitative measurement found of how much a typical plastic glasses frame changes camera extrinsics (degrees) during normal wear, other than Meta's ">10°" bending statement, which is a range-of-motion figure, not a per-wear drift number.
- No Pi-based active-IR-pattern stereo build was found.

---

## 6. Existing wearable/assistive projects using stereo on a Pi, and reported accuracy

### Takeaway
Very few assistive stereo projects on a Pi report accuracy. The best documented one (Waseda, 2023, Pi 3B+ with a 10 cm baseline at 320 × 240) reported 4.8-11 cm average error from 0.5 to 3 m, using object-level template matching rather than dense SGBM. Most recent Pi 5 "smart glasses for the blind" projects use ultrasonic or monocular heuristics instead of stereo.

### Cited Findings
- Chen, Shen & Sawada (Waseda Univ.), *Intelligence & Robotics* 2023;3(3):420-35: wearable assistive system with a Raspberry Pi 3B+ and Intel NCS2, two cameras in a 3D-printed box, **10 cm baseline, 320 × 240**. Objects are matched between left and right with normalised squared-difference template matching, then distance from parallax. Average error over 5 trials: 0.048 m at 0.5 m, 0.062 m at 1 m, 0.058 m at 1.5 m, 0.072 m at 2 m, 0.11 m at 3 m, 0.16 m at 4 m. Whole-system estimation "within 0.7 s"; detection inference 5.7-14 ms on the NCS2 — [OAE Publish ir.2023.24](https://www.oaepublish.com/articles/ir.2023.24)
- Meta smart-glasses stereo (CVPR 2023): phone-processed stereo from glasses cameras (2592 × 1944 fisheye, network at 384 × 288); user study (24 participants) rated stereo 3.44 vs mono 2.96 on a 1-5 scale (for 3D photo effects, not navigation) — [ar5iv 2211.10551](https://ar5iv.labs.arxiv.org/html/2211.10551)
- Pi 5 smart-glasses project for blind users using YOLOv11 plus an **ultrasonic** sensor (not stereo): 92% obstacle detection accuracy below 1 m and 88% at 2 m (self-reported) — [abirounifi GitHub](https://github.com/abirounifi/Smart-Glass-for-Blind-People-bas-sur-Raspberry-Pi-5) (search summary, not opened)
- A 2025 review of vision-based assistive systems characterises stereo depth accuracy as roughly centimetre-level vs millimetre-to-centimetre for ToF RGB-D — [arXiv 2505.14298](https://arxiv.org/pdf/2505.14298) (search summary, not opened)

### Inferences
- [computed comparison] The Waseda errors are consistent with theory for a low-resolution pair. Their camera FoV isn't stated, but at 320 px width the focal length is roughly 134-246 px for 100-66° HFoV lenses [computed: 160 / tan(HFoV/2)]. With B = 10 cm, a 1 px error at 3 m gives dz = 9 / (f × 0.1) ≈ 37-67 cm, and 0.25 px gives ~9-17 cm. Their measured 11 cm at 3 m implies roughly quarter-pixel effective matching on object-level templates (averaging over a whole object box helps).
- Moving from 320 px to 640 px and keeping B ≈ 10 cm should roughly halve error at the same pixel-level accuracy (dz ∝ 1/f), giving ~5 cm at 3 m (consistent with the section 1 table for 9-12 cm baselines at εd ≈ 0.25 px).
- Object-level stereo (match only detected obstacle boxes, as Waseda did) is much cheaper than dense SGBM on a Pi, and fits an assistive "how far is that object" use case well.

### Gaps
- No Pi 5-based assistive glasses project with dense stereo and published, controlled distance-error measurements was found as of December 2026.
- The arXiv 2505.14298 review and the ultrasonic Pi 5 glasses repo were not opened; their figures come from search summaries.
