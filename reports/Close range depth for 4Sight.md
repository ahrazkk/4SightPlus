# Anchor close-range depth to the ToF

As of December 2026, no small monocular model publishes its accuracy in the 0.3-2 m band, and none on a Raspberry Pi 5 can be trusted to measure arm's-length distance from one image. The most accurate route for 4Sight is to treat the planned 8x8 ToF sensor (VL53L5CX/L8CX) as the measuring instrument inside its 45° cone. The camera's job is then only to decide which object, and which pixels, each of the 64 zones belongs to, fitting a separate scale per zone instead of one scale per frame. That targets the failure the project has already found. Depth Anything V2 Small metric-Hypersim reads a person at 0.5 m as 2.3 m, and a whole-frame rescale cannot fix it, because the error is local. The literature agrees: on NYU with 50 sparse points, one global scale-and-shift fit gives REL 0.063, against 0.029 for a local method ([OMNI-DC](https://arxiv.org/html/2411.19278); [OMNI-DC GitHub](https://github.com/princeton-vl/OMNI-DC)). The sensor's datasheet accuracy, **±5% in the dark and ±8-11% under 5 klx ambient light from 0.2 to 4 m** ([ST datasheet](https://www.st.com/resource/en/datasheet/vl53l5cx.pdf)), is far better than a 4.6x overestimate. The second step is to swap the depth model for one that knows the camera's focal length and was trained on real indoor depth. MoGe-2 ViT-S (35M parameters, MIT, official ONNX) is the cleanest candidate, with Metric3D v2 ViT-S and a distilled DA3-metric ViT-S as comparisons. On NYU, the two small models in this group with published numbers reach δ1 0.91-0.945, against 0.818 for the current model, but none of these models has been tested at 0.3-2 m. The third step is to capture a few thousand frames with a rig of Camera Module 3, ToF and iPhone LiDAR, then fine-tune the depth model or train a small ToF-completion head. Published adaptations of this kind halved NYU AbsRel, and one 4.8K-frame adaptation cut object-distance error by 30%. Estimated GPU cost is under about $4-12. Two Camera Module 3s in stereo are the strongest passive alternative: about 2 cm theoretical error at 1 m, for 8 g of cameras. That holds only with a rigid bracket and textured scenes, so stereo becomes the priority if the ToF fails outdoors. Every choice here depends on one cheap benchmark on 4Sight's own camera, with errors reported for 0.3-0.5, 0.5-1, 1-2 and 2-4 m.

*How to read this report.* Labels used throughout:

| Label | Meaning |
|---|---|
| **Project measurement** | 4Sight's own tests, not independently verified |
| **[computed]** | My arithmetic from cited inputs; the formula is shown |
| *Inference*, *estimate* | My reasoning, not a published result |

Every other factual claim carries a source link. Recurring terms:

| Term | Meaning |
|---|---|
| Metric depth | Distance in metres |
| Relative depth | Orders things from near to far, but the scale is unknown |
| Intrinsics | The camera's focal length in pixels, or equivalently its field of view (FOV); they tell a model how large a real object should appear at a given distance |
| δ1 | Share of pixels whose estimate is within a factor of 1.25 of the truth (a 1 m object read as 1.2 m still counts as correct) |
| AbsRel (REL, Rel) | Average of \|error\| ÷ true distance |
| RMSE | Root-mean-square error, in metres |
| Zero-shot | Tested on data the model never saw in training |
| Depth completion | Filling a dense depth map from a few real measurements, guided by the image |

## A 4.6x overestimate at 0.5 m is a local error, so one global scale cannot fix it

Start with the **project measurements**. Depth Anything V2 Small metric-Hypersim runs as ONNX at 252x448, at about 0.24 s per frame on an i7-11370H laptop CPU. It read a person about 0.5 m from a webcam as **2.3 m, 4.6 times too far**. On simulator renders, a person at 1.0 m read 1.96 m and a person at 1.5 m read 2.69 m, while targets at 2-4 m stayed within ±12%. Rescaling the whole frame to the true floor distance, or to an ideal ToF reading, did not fix the near person. A size-based fallback, which compares the detection box to a typical person's size, now gives about 0.5 m. Two things stand out. The model is accurate at room scale and drifts further off as things get closer, and a global rescale does not help. Together they say the model gets the *shape* of the near scene wrong, not just its overall scale.

The model's design explains much of this. The metric versions were made by fine-tuning the Depth Anything V2 encoder only on synthetic data: Hypersim for indoor and Virtual KITTI 2 for outdoor. The indoor `max_depth` is 20 m, and the network has no camera-intrinsics input ([DA V2 metric README](https://github.com/DepthAnything/Depth-Anything-V2/tree/main/metric_depth)). Hypersim's public release has **74,619 of its 77,400 rendered images, because "images with people and prominent logos were manually excluded"** ([ml-hypersim](https://github.com/apple/ml-hypersim)). *Inference:* the indoor metric head has therefore had almost no supervised exposure to people at conversational distance, which is exactly the case 4Sight cares about.

The training loader also assumes one fixed camera: a 1024x768 image with an 886.81 px focal length ([hypersim.py](https://github.com/DepthAnything/Depth-Anything-V2/blob/main/metric_depth/dataset/hypersim.py)). That is about a **60° horizontal FOV [computed: 2·atan(512/886.81)]**. The Pi Camera Module 3's standard lens covers 66° x 41°, and the Wide lens 102° x 67° ([Raspberry Pi camera docs](https://www.raspberrypi.com/documentation/accessories/camera.html)). *Inference:* with the standard lens, focal mismatch alone is about a 12% effect [computed: tan(33°) ÷ tan(30°) ≈ 1.12], far too small to explain a 4.6x error. With the Wide lens, or an uncalibrated webcam, it becomes a larger factor.

Independent numbers put the current model in context. Zero-shot on NYU Depth V2, a room-scale Kinect benchmark, the shipped ViT-S Hypersim checkpoint scores **δ1 0.818, AbsRel 0.143, RMSE 0.515 m** ([Ali & Jun, Sensors 2026](https://www.mdpi.com/1424-8220/26/16/5013)). The same architecture fine-tuned on NYU itself scores δ1 0.961, AbsRel 0.073, RMSE 0.261 m ([DA V2 paper, Table 4](https://arxiv.org/html/2406.09414)). The relative-depth encoder underneath is strong: NYU δ1 is 0.973 once scale and shift are aligned per image ([DA V2 paper](https://arxiv.org/html/2406.09414)). A November 2026 study of 11 architectures found that 78.8% of whole-image failures still had intact structure, and that 98.3% stopped failing after per-image scale correction ([What the Averages Hide, arXiv 2611.20518](https://arxiv.org/abs/2611.20518)).

That finding does not contradict 4Sight's. Benchmarks score whole images that are mostly 1-5 m of room, so one wrongly placed person at 0.5 m barely moves the average. Across all the sources gathered for this report, **no paper reports any model's error by distance band within 0.3-2 m, and none evaluates head-mounted, close-range imagery**. That gap is why the recommendation below starts with a benchmark on 4Sight's own camera.

## Focal-aware small models reach NYU δ1 0.91-0.95, but nobody has tested them at arm's length

Independent tables agree on one pattern. Models trained on real indoor depth (ARKitScenes, ScanNet/ScanNet++, Taskonomy) that also estimate or accept the focal length reach NYU zero-shot δ1 of about 0.92-0.97. Synthetic-only models without focal handling sit near 0.81-0.88. MoGe-2's paper scores "DA V2" metric at δ1 80.9 on NYU, against 96.1 for MoGe-2 ViT-L ([MoGe-2 paper](https://arxiv.org/html/2507.02546)). The Video Depth Anything release table gives its synthetic-only small metric model 0.850 ([VDA repo](https://github.com/DepthAnything/Video-Depth-Anything)). Supplying the true camera helps further: MoGe-2 ViT-L's iBims-1 AbsRel drops from 13.6% to 9.92% when it is given ground-truth intrinsics ([MoGe-2 paper](https://arxiv.org/html/2507.02546)). A glasses camera can be calibrated once, so a model that accepts the focal length replaces a guess with a known quantity. Four families have small (≤40M parameter) members that qualify.

**MoGe-2 ViT-S is the cleanest drop-in.** Microsoft's MoGe-2 comes in ViT-S (35M), ViT-B (104M) and ViT-L (326M), all predicting metric point maps. It estimates the FOV itself, or accepts a known horizontal FOV through `fov_x` ([MoGe repo](https://github.com/microsoft/MoGe)). Its training mix has 24 datasets, including ARKitScenes, ScanNet++, Taskonomy and Hypersim, with NYU held out for testing ([MoGe-2 paper](https://arxiv.org/html/2507.02546)). The code is MIT, with DINOv2 parts under Apache-2.0. The ViT-S weights carry an MIT tag on Hugging Face, but the README states no separate weight licence ([MoGe repo](https://github.com/microsoft/MoGe); [HF moge-2-vits-normal](https://huggingface.co/Ruicheng/moge-2-vits-normal)). Official FP32 ONNX exports exist for S, B and L. They are fixed at 518x518, and the focal/shift recovery step has to be reimplemented outside the graph ([MoGe ONNX doc](https://github.com/microsoft/MoGe/blob/main/docs/onnx.md)).

The catch is that **published accuracy exists only for ViT-L**. Its NYU metric depth scores are Rel 7.33% and δ1 96.1. On iBims-1 it scores 13.6% and 83.0, improving to 9.92% and 92.4 with true intrinsics ([MoGe-2 paper](https://arxiv.org/html/2507.02546)). These values were extracted from a flattened HTML table, so check them against the PDF. No CPU, Pi or Hailo timing exists for any MoGe model. *Inference:* the static 518x518 ONNX processes about 2.4 times the pixels of 4Sight's current 252x448 input [computed: 268,324 ÷ 112,896]. Expect it to be slower than 0.24 s per frame on the laptop unless it is re-exported at a smaller size.

**Distilled DA3-metric students have published numbers but an unclear licence.** ByteDance's Depth Anything 3 ships one official monocular metric model, DA3METRIC-LARGE (0.35B, Apache-2.0). It converts its output to metres as focal × output ÷ 300, and it was trained on real indoor sets including Taskonomy, ScanNet++ and ARKitScenes. DA3-SMALL and DA3-BASE, both Apache-2.0, output only relative depth ([DA3 repo](https://github.com/ByteDance-Seed/Depth-Anything-3); [DA3 paper](https://arxiv.org/html/2511.10647)). Lightly distilled DA3METRIC-LARGE into three smaller students and published zero-shot NYU numbers ([LightlyTrain docs](https://docs.lightly.ai/train/stable/depth_estimation.html)):

| Student | Params | NYU δ1 | NYU AbsRel |
|---|---|---|---|
| ViT-S | 24.7M | **0.912** | **0.099** |
| ViT-T+ | 7.9M | 0.846 | 0.123 |
| ViT-T | 6.2M | 0.818 | 0.131 |

The ViT-S student's δ1 rises only to 0.938 when scale is aligned per image. *Inference:* global scale is a modest part of its error. LightlyTrain itself is AGPL-3.0 or commercial, and neither its repo nor its docs state a licence for these distilled weights ([lightly-train repo](https://github.com/lightly-ai/lightly-train)). The two tiny students also use DINOv3 backbones, whose licence was not checked.

**Metric3D v2 ViT-S has the best small-model NYU score but heavy defaults and unlicensed weights.** It maps all training data to a canonical camera with a 1000 px focal length, takes the real focal length at inference, and was trained on ScanNet, Taskonomy, Matterport3D, DIML, Hypersim and others. Its own paper reports ViT-S zero-shot NYU AbsRel 0.084 and δ1 0.945 ([Metric3D v2 paper](https://arxiv.org/html/2404.15506v4)). An independent re-evaluation in the UniDepthV2 paper scored "Metric3Dv2" much lower on iBims-1, at δ1 68.4, but it does not say which size was tested ([UniDepthV2 paper](https://arxiv.org/html/2502.20110)).

The licence and the size are both problems. The code is BSD-2-Clause, but the weights have no stated licence, and the README gives a contact for commercial inquiries ([Metric3D GitHub](https://github.com/YvanYin/Metric3D)). A third-party ONNX copy tagged CC0 cannot relicense them ([HF onnx-community/metric3d-vit-small](https://huggingface.co/onnx-community/metric3d-vit-small)). That FP32 ONNX file is about 151 MB, which implies about 38M parameters including the decoder [computed: 151 MB ÷ 4 bytes]. The paper gives 22M, probably for the encoder alone. Default inference resolution is about 512x1088. A Hailo-forum user reported "about 10 seconds" per inference on a Pi 5 CPU, without saying which variant ([Hailo Community](https://community.hailo.ai/t/metric3d-depth-estimation-using-raspberry-pi-5-and-hailo-ai-kit-8/17952)). An Aalborg MSc thesis on a Pi 5 with Hailo found it "too heavy for the current real-time loop" ([AAU project page](https://projekter.aau.dk/real-time-depth-estimation-in-limited-hardware-environments-a-performance-and-resource-trade-off-ana-489a5e62.html)). One user also reports that the community ONNX gives different answers from the PyTorch model under ONNX Runtime on CPU ([HF discussion](https://huggingface.co/onnx-community/metric3d-vit-small/discussions/1)).

**UniDepthV2-S is the accuracy ceiling, but it is non-commercial.** UniDepthV2-S (34.2M) predicts its own camera and also accepts a known intrinsics matrix. Zero-shot it scores **iBims-1 δ1 86.6 with ARel 13.5**, and SUN-RGBD 90.8 with 10.5. In the same table, Metric3Dv2 scores 68.4 / 20.7 and Depth Pro 82.3 / 17.0. It runs at 23 ms on an A6000 for a 0.5-megapixel input ([UniDepthV2 paper](https://arxiv.org/html/2502.20110)). Its sibling UniK3D-S (35.4M) handles any camera model, including fisheye ([UniK3D GitHub](https://github.com/lpiccinelli-eth/UniK3D)). Both are **CC BY-NC 4.0**, confirmed in the LICENSE file ([UniDepth LICENSE](https://raw.githubusercontent.com/lpiccinelli-eth/UniDepth/main/LICENSE)). They suit a research prototype and a benchmark reference, not a product.

**YOLO26-depth is the only metric model already running fast on a Pi 5 NPU.** Ultralytics added depth estimation in July 2026, in sizes n to x from 6.3M to 57M parameters, with export to ONNX, TFLite, NCNN, Hailo and other formats ([Ultralytics depth docs](https://docs.ultralytics.com/tasks/depth/); [Ultralytics blog](https://www.ultralytics.com/blog/ultralytics-yolo26-now-supports-monocular-depth-estimation)). On a Pi 5 with an AI HAT+ (Hailo-8), yolo26n-depth takes **29.6 ms per image**, excluding pre- and post-processing, against 2,133 ms in PyTorch on the Pi CPU ([Ultralytics Hailo docs](https://docs.ultralytics.com/integrations/hailo)). A Hailo-8L build exists (14.4 MB HEF, input fixed at 768). In the Hailo-8L emulator, INT8 δ1 was 0.770 with NYU calibration images, against 0.518 with the default 4-image set, so the calibration set matters.

The "metric" output is a learned relative log-depth plus one global scale. That scale is either baked into the release or fitted by `model.calibrate()` on about 100 labelled frames, and there is no intrinsics input ([Ultralytics depth docs](https://docs.ultralytics.com/tasks/depth/)). The headline NYU δ1 (0.882 for n) uses test-time augmentation plus per-image alignment. With median scale alignment instead, the n and s models drop to **0.783 and 0.793**. The licence is AGPL-3.0 or a paid Enterprise licence ([ultralytics GitHub](https://github.com/ultralytics/ultralytics)), the same terms 4Sight already accepts for its YOLO detector.

Several other models are not worth benchmarking for this job:

| Model | Why to skip it |
|---|---|
| Video Depth Anything (metric) | Synthetic-only training (Virtual KITTI + IRS), no focal input ([VDA repo](https://github.com/DepthAnything/Video-Depth-Anything)) |
| ZoeDepth | MIT, but about 345M parameters with weak zero-shot iBims δ1 of 0.658 ([ZoeDepth paper](https://arxiv.org/html/2302.12288v1)) |
| FastDepth, GuideDepth | Fast, but only NYU δ1 0.77-0.84, and both assume NYU's camera ([FastDepth](https://github.com/dwofk/fast-depth); [GuideDepth paper](https://arxiv.org/pdf/2203.04206)). GuideDepth has no licence file ([GuideDepth repo](https://github.com/mic-rud/GuidedDecoding)) |
| Apple Depth Pro | 504M parameters with a 1536x1536 input ([Depth Pro paper](https://arxiv.org/html/2410.02073)). Its Hugging Face weights fall under Apple's research-only licence, which excludes "use in any commercial product or service" ([HF apple/DepthPro LICENSE](https://huggingface.co/apple/DepthPro/blob/main/LICENSE)) |
| MoGe-3, MetricAnything (2026) | Smallest models are 370M and 326M ([MoGe repo](https://github.com/microsoft/MoGe); [MetricAnything](https://arxiv.org/html/2601.22054)) |

### Edge speed is the binding constraint, and nobody has measured a Pi 5 CPU

No source reports Pi 5 CPU latency for any ViT-S depth model. The closest CPU data point is a desktop Intel i7-14700F running DA V2 ViT-S under ONNX Runtime at **285 ms with 4 threads** and 865 ms with one ([Mazaya et al., SIET 2026](https://www.atlantis-press.com/article/126028687.pdf)). In the same study, converting the model to NCNN collapsed accuracy from δ1 95.5% to 47.0%. Check numerical parity after every export. *Estimate:* the Pi 5's Cortex-A76 cores are well behind a desktop i7, so any 25-38M ViT on the Pi CPU is likely to run below 2 Hz at default resolution. Measure it before planning around it.

The Hailo side is only slightly better. The official model zoo still ships only two depth models, fast_depth and scdepthv3 ([Hailo-8L depth zoo](https://github.com/hailo-ai/hailo_model_zoo/blob/master/docs/public_models/HAILO8L/HAILO8L_depth_estimation.rst)). scdepthv3's source is GPL-3.0 ([sc_depth_pl](https://github.com/JiawangBian/sc_depth_pl)), and Hailo staff say it "mainly provides relative depth information" ([Hailo Community](https://community.hailo.ai/t/highly-accurate-model-for-estimating-depth-and-distance-in-space/13589)). A vendor build of relative DA V2 ViT-S runs at 14.94 FPS at 224x224 on a CM5 with Hailo-8 ([Seeed SenseCraft](https://sensecraft.seeed.cc/ai-lab/en/models/depth_anything_v2_vits)). I found no public, successfully compiled HEF of a ViT-based metric model. Compiling a HEF requires Hailo's Dataflow Compiler on x86-64 Linux ([Ultralytics Hailo docs](https://docs.ultralytics.com/integrations/hailo)), and one forum post says DFC 5.3.0 dropped Hailo-8 from its CLI ([Hailo Community](https://community.hailo.ai/t/raspberyy-pi-5-hailo-8/19490)). Check which chip your AI HAT carries before relying on any published timing.

A 2026 design is worth borrowing for the Pi. AsyncMDE runs a heavy model occasionally and a 3.83M-parameter model every frame ([arXiv 2603.10438](https://arxiv.org/abs/2603.10438)). On a Pi, that could mean an accurate ViT-S on the CPU at about 1 Hz and a fast NPU model at full rate, both aligned to the ToF (*inference*).

## The 8x8 ToF measures 0.3-2 m directly; the camera's job is to say which zone is which

The VL53L5CX reports 64 zones (8x8) over a 45° x 45° cone, 65° on the diagonal. Each zone ranges from 2 to 400 cm, at up to 60 Hz; the 8x8 mode is characterised at 15 Hz ([ST datasheet](https://www.st.com/resource/en/datasheet/vl53l5cx.pdf)). Its stated accuracy in 8x8 at 15 Hz is:

| Range | Dark | Under 5 klx ambient light |
|---|---|---|
| 20-200 mm | ±15 mm (the extracted table does not split this by lighting) | see left |
| 201-4,000 mm | **±5%** | **±8% (white target), ±11% (grey)** |

Maximum range falls from about 3,500 mm in the dark to roughly 1,100 mm or less under 5 klx. The extracted datasheet table is ambiguous about which value belongs to which target ([ST datasheet](https://www.st.com/resource/en/datasheet/vl53l5cx.pdf)).

The sensor detects multiple targets per zone using on-chip histogram processing ([ST datasheet](https://www.st.com/resource/en/datasheet/vl53l5cx.pdf)). Only a per-zone summary leaves the chip: DELTAR's authors describe each zone's photon histogram as fitted to a Gaussian, with only the mean and variance output. They put its power at about 200 mW, against roughly 4 W for Apple's LiDAR ([DELTAR](https://arxiv.org/html/2209.13362v1)). The VL53L8CX is described as performing better under ambient light at lower power, but that comes from a search snippet of its datasheet, not a full read ([ST VL53L8CX datasheet](https://www.st.com/resource/en/datasheet/vl53l8cx.pdf)). The diagonal FOV is given as 63° in an older user manual and 65° in the current datasheet ([UM2884](https://st.com/resource/en/user_manual/um2884-a-guide-to-using-the-vl53l5cx-multizone-timeofflight-ranging-sensor-with-a-wide-field-of-view-ultra-lite-driver-uld-stmicroelectronics.pdf)).

Geometry makes the case. Each zone spans about 5.6° (45° ÷ 8), which is **about 5 cm wide at 0.5 m, 10 cm at 1 m and 20 cm at 2 m [computed: 2·z·tan(2.8°)]**. A person or chair at arm's length therefore covers several whole zones. Inside its cone, the ToF does not need the camera to estimate distance at all; it needs the camera to say which zones belong to which object.

Two geometric caveats matter. First, coverage: with the Camera Module 3's standard 66° x 41° view, a co-located, aligned 45° cone covers the full image height but only **about 60-65% of the image width** [computed: tan(22.5°) ÷ tan(33°) ≈ 0.64; using the 4.74 mm lens and 1.4 µm pixels instead of the nominal FOV gives ≈ 0.61]. Objects at the left and right edges fall back to the camera alone. Second, parallax: if the sensor sits 2 cm from the camera, the angular offset is **about 3.8° at 0.3 m (two-thirds of a zone) but 1.1° at 1 m** [computed: atan(0.02/z)]. Mount the ToF as close to the lens as possible, and correct each zone's position using its own measured distance (*inference*).

The literature is consistent that **one global scale cannot rescue local errors, and local alignment can**. In OMNI-DC's zero-shot NYU table, DA V2 fitted with one global scale and shift reaches REL 0.063 from 50 sparse points, against 0.029 for OMNI-DC v1.1. From 5 points, the figures are 0.136 against 0.070 ([OMNI-DC paper](https://arxiv.org/html/2411.19278); [OMNI-DC GitHub](https://github.com/princeton-vl/OMNI-DC)). Marigold-DC's authors found that globally aligned depth "frequently exhibit[s] layout distortions": on NYU with 500 points, RMSE was 0.294 m aligned, against 0.124 m with guided completion ([Marigold-DC paper](https://arxiv.org/html/2412.13389)).

Local methods exist at several levels of effort. VI-Depth adds a small learned per-pixel scale correction on top of a global fit. That cut inverse AbsRel from 0.103 to 0.063 with 150 points, but by only 9-14% with 50 or fewer noisier points. Its code is MIT, and it ran at 18.5-41.9 ms on a Jetson AGX Orin ([VI-Depth paper](https://arxiv.org/html/2303.12134)). Prior Depth Anything (PriorDA) offers a training-free recipe: for each pixel, fit a scale and shift to its K nearest measured points, with K = 5 by default and distance weighting ([PriorDA paper](https://arxiv.org/html/2505.10565)). Applied to 4Sight's 64 zones, this is the direct remedy for the failed whole-frame rescale: the near person's zones get their own scale.

Real 8x8 data tempers expectations. DELTAR (ECCV 2022) built the ZJU-L5 dataset: 1,027 VL53L5CX-RGB pairs from 15 indoor scenes, with RealSense D435i ground truth ([DELTAR](https://arxiv.org/html/2209.13362v1)). Under DEPTHOR++'s evaluation protocol, which differs from the zero-shot test further down, the published scores are ([DEPTHOR++](https://arxiv.org/html/2509.26498v1); [DEPTHOR](https://arxiv.org/html/2504.01596v2)):

| Method | REL | RMSE (m) |
|---|---|---|
| DELTAR | 0.123 | 0.436 |
| CFPNet | 0.103 | 0.431 |
| PromptDA | 0.096 | 0.444 |
| DEPTHOR Small | 0.080 | 0.379 |
| DEPTHOR Large | **0.075** | **0.350** |

In a strict zero-shot comparison from August 2026, everything clusters around 10-13% Rel on ZJU-L5 ([Kim et al. 2026](https://arxiv.org/pdf/2608.04737)). The research notes reconstructed this table's row alignment from scrambled PDF text, so treat individual rows with some caution:

| Method (zero-shot) | ZJU-L5 Rel |
|---|---|
| PromptDA ViT-S | 13.25% |
| DA V2 + one global least-squares fit | 13.19% |
| PriorDA ViT-S | 11.53% |
| Kim et al. ViT-S | 11.13% |
| **MoGe + robust alignment** | **10.30%** |

Two lessons follow (*inference*). At 8x8 resolution, a geometrically accurate depth model with robust alignment is about as good out of the box as a heavy completion network. Methods designed and trained for this sensor class, such as DEPTHOR, report a few points better, although the two protocols are not directly comparable. The ZJU-L5 ground truth is itself a RealSense, which limits what can be verified.

Two methods should not be used off the shelf. PromptDA expects a dense low-resolution depth map, the 192x256 iPhone LiDAR. Given 100 random points it breaks down, with NYU AbsRel 16.96% against PriorDA's 1.97% ([PriorDA paper](https://arxiv.org/html/2505.10565)). The 2026 PromptDA++ revision accepts arbitrary points, but it was tested only at 1,200-1,500 points, and its code and models "will be released" ([PromptDA++ v3](https://arxiv.org/html/2412.14015v3); [PromptDA GitHub](https://github.com/DepthAnything/PromptDA)). The other two are too heavy for the target hardware. Marigold-DC has about 1.3B parameters and takes 3.7-10.7 s per frame on an A100 ([Marigold-DC GitHub](https://github.com/prs-eth/Marigold-DC)). OMNI-DC has 85M and takes 0.13-0.64 s per frame on an A100, depending on which paper measured it ([PromptDA++ v3](https://arxiv.org/html/2412.14015v3); [PriorDA paper](https://arxiv.org/html/2505.10565); [Kim et al. 2026](https://arxiv.org/pdf/2608.04737)). Both are GPU-only.

Licences narrow the field further:

| Method | Licence status |
|---|---|
| DELTAR, CFPNet | GPL-3.0 ([DELTAR GitHub](https://github.com/zju3dv/deltar); [CFPNet repo](https://github.com/denyingmxd/CFPNet)) |
| DEPTHOR | No licence file, so no reuse rights by default ([Depthor repo](https://github.com/ShadowBbBb/Depthor)) |
| DEPTHOR++, Kim et al. | Not yet released |
| PriorDA | Code Apache-2.0, but its default frozen predictor is DA V2 Base, which is CC BY-NC 4.0 ([PriorDA GitHub](https://github.com/SpatialVision/Prior-Depth-Anything); [DA V2 README](https://github.com/DepthAnything/Depth-Anything-V2)) |
| OMNI-DC v1.1 | Code BSD-3, but it requires the DA V2 Large checkpoint, which is CC BY-NC 4.0 ([OMNI-DC GitHub](https://github.com/princeton-vl/OMNI-DC)) |
| PromptDA-S (25.1M) | Apache-2.0 for code and Hugging Face weights ([HF prompt-depth-anything-vits](https://huggingface.co/depth-anything/prompt-depth-anything-vits)) |

The ToF has two hard limits. The first is sunlight. The datasheet's 5 klx test already cuts 8x8 range towards about 1 m, and outdoor daylight is generally much brighter than that test condition (*inference*; the datasheet does not characterise it). Expect missing zones outdoors, and test it. The second is object edges. A zone that straddles a near object and the wall behind it reports a summary that can sit between the two ([DELTAR](https://arxiv.org/html/2209.13362v1)). The sensor's per-zone multi-target output is the natural fix, but I found no paper that evaluates it.

## Two 4-gram cameras give centimetre stereo at 1 m, if the bracket never bends

Stereo measures depth from disparity, the horizontal shift of a point between two cameras. Depth is z = f·B/d, and the error grows as z²/(f·B) times the disparity error, where f is the focal length in pixels and B is the baseline, the spacing between the cameras ([Keselman et al., Intel](https://ar5iv.labs.arxiv.org/html/1705.05548)). The Camera Module 3 has a 4.74 mm lens and 1.4 µm pixels ([Raspberry Pi camera docs](https://www.raspberrypi.com/documentation/accessories/camera.html)), so f is about 470 px at 640 px width [computed: 4.74 ÷ 0.0014 × 640 ÷ 4608].

With a 6 cm baseline and a half-pixel matching error, the computed errors are:

| Distance | Error, 6 cm baseline [computed] |
|---|---|
| 0.5 m | about 0.4 cm |
| 1 m | about 1.8 cm |
| 2 m | about 7.1 cm |
| 3 m | about 16 cm |

A 12 cm baseline halves these. The half-pixel figure is an assumption, not a measurement. The realistic sub-pixel bound cited by StereoNet's authors is about 0.1 px ([StereoNet](https://ar5iv.labs.arxiv.org/html/1807.08865)), and no source measured SGBM's sub-pixel error on Pi-class cameras, so treat 0.25-1 px as the plausible range. A 2026 Jetson benchmark on Middlebury found learned and classical stereo at 0.33-0.73% AbsRel, against about 12% for the best monocular metric models even when given the true focal length ([Jiang 2026](https://arxiv.org/abs/2610.27199)). Middlebury is static, textured and perfectly calibrated, which flatters stereo.

The near limit is the expensive end. The minimum measurable distance is f·B divided by the largest disparity the matcher searches ([Luxonis](https://docs.luxonis.com/hardware/platform/depth/configuring-stereo-depth)). At 640 px with a 6 cm baseline, reaching 0.3 m needs about 94 px of disparity search [computed]; at 1280 px with a 12 cm baseline it needs about 376 px.

Measured evidence on the Pi 5 is thin:

| Setup | Resolution | Speed | Source |
|---|---|---|---|
| Rust semi-global matcher, 64 disparities | 480x360 | **8.9 Hz** (one pair in flight) | [OVCS PR #253](https://github.com/open-vehicle-control-system/ovcs/pull/253) |
| Same matcher, two pairs in flight | 480x270 | **20-24 Hz**, about 90% of the CPU | [OVCS PR #253](https://github.com/open-vehicle-control-system/ovcs/pull/253) |
| OpenCV SGBM, 96 disparities | 640x480 | about 150 ms per frame, synthetic scene only | [pi5-stereo-perception](https://github.com/zmmmawzfl/pi5-stereo-perception) |

Learned stereo is not viable on the Pi CPU: even a 2022 desktop i9 needed 550-720 ms for "fast" RAFT-Stereo or HITNet at VGA ([Burrus](https://nicolas.burrus.name/stereo-comparison/)). Hailo's only stereo model, StereoNet, is built for Hailo-8 at KITTI's 368x1232 input and runs at 10.8 FPS ([Hailo-8 stereo zoo](https://github.com/hailo-ai/hailo_model_zoo/blob/master/docs/public_models/HAILO8/HAILO8_stereo_depth_estimation.rst)). A Hailo-8L user reported that it did not work on their chip ([Hailo Community](https://community.hailo.ai/t/stereo-depth-with-raspberry-pi/13820)).

A cheaper pattern suits 4Sight. Waseda's assistive rig (Pi 3B+, 10 cm baseline, 320x240) matched only detected objects between the two views, rather than every pixel. Its measured average errors were **4.8 cm at 0.5 m, 6.2 cm at 1 m, 7.2 cm at 2 m and 11 cm at 3 m** ([Chen et al. 2023](https://www.oaepublish.com/articles/ir.2023.24)).

The Pi 5 makes the hardware side easy. Two cameras connect directly to its two MIPI connectors, and software sync aligns frame starts to "several tens of microseconds" for the same camera model at a fixed frame rate ([Raspberry Pi camera software docs](https://www.raspberrypi.com/documentation/computers/camera_software.html)). There are gaps, though. libcamera "does not yet provide stereoscopic camera support", and the two cameras' auto-exposure, white balance and autofocus are not synchronised ([same](https://www.raspberrypi.com/documentation/computers/camera_software.html)). Wired hardware sync is documented only for the HQ and Global Shutter cameras ([HQ camera docs](https://www.raspberrypi.com/documentation/accessories/high-quality-camera.html)). *Inference:* lock exposure, gain, white balance and focus on both cameras, since mismatched exposure breaks matching and a moving autofocus lens changes the calibration. Two Camera Module 3s weigh about **8 g**, 4 g each ([Raspberry Pi camera docs](https://www.raspberrypi.com/documentation/accessories/camera.html)), against the 61-72 g depth cameras 4Sight ruled out (**project measurement**).

The real risk is calibration. A relative yaw error between the cameras adds a constant disparity offset. **0.1° of yaw costs about 2.9% depth error at 1 m and 8.7% at 3 m with a 6 cm baseline** [computed: Δθ·z/B]. A 0.06° pitch or roll error shifts image rows by about 1 px at a 940 px focal length [computed]. Meta's smart-glasses stereo work reports frames bending by more than 10° and focal length drifting with temperature. Their pipeline needs per-frame online re-rectification, which takes 300-400 ms on a phone CPU, and it still falls back to monocular depth on about 10% of images ([Meta, CVPR 2023](https://ar5iv.labs.arxiv.org/html/2211.10551)).

Passive stereo also fails on blank walls and floors, where depth goes "noisy/invalid" without a projector ([Luxonis](https://docs.luxonis.com/hardware/platform/depth/configuring-stereo-depth)). These are the scenes where ToF works best. *Inference:* stereo's holes are at least detectable, whereas a monocular model returns a confident wrong number. Arducam's CamArray kits give hardware-locked frames through one CSI port, but some modes halve each image's width ([RobotShop listing](https://www.robotshop.com/products/arducam-12mp2-synchronized-stereo-camera-bundle-kit-for-raspberry-pi)), which doubles depth error [computed: error ∝ 1/f].

## Fine-tuning costs a few GPU-hours; collecting the right data is the real work

The official recipe is simple ([train.py](https://github.com/DepthAnything/Depth-Anything-V2/blob/main/metric_depth/train.py); [dist_train.sh](https://github.com/DepthAnything/Depth-Anything-V2/blob/main/metric_depth/dist_train.sh); [loss.py](https://github.com/DepthAnything/Depth-Anything-V2/blob/main/metric_depth/util/loss.py)):

| Setting | Official value |
|---|---|
| Loss | SiLog (a log-space error that partly ignores global scale), λ = 0.5 |
| Crop size | 518x518 |
| Optimiser | AdamW; encoder learning rate 5e-6, decoder 10 times higher; poly decay |
| Depth range | Loss masked to the `min_depth`-`max_depth` range |
| Augmentation | Random horizontal flips only |
| Shipped launcher | ViT-L, 120 epochs, 8 GPUs, batch 4 per GPU; no GPU type or hours stated |

Adding a dataset means copying the Hypersim loader and writing a file list ([hypersim.py](https://github.com/DepthAnything/Depth-Anything-V2/blob/main/metric_depth/dataset/hypersim.py)). A community guide fine-tuned the ViT-S metric model on a 40K-frame NYU subset with `max_depth` set to 10, on Kaggle, and reported results close to the paper's ([HF blog](https://huggingface.co/blog/Isayoften/monocular-depth-estimation-guide)).

The expected gain is real if the data matches the camera and the scenes. In-domain NYU fine-tuning took ViT-S from zero-shot AbsRel 0.143 to 0.073, **roughly halving it** ([Sensors 2026](https://www.mdpi.com/1424-8220/26/16/5013); [DA V2 paper](https://arxiv.org/html/2406.09414)). A four-stage curriculum ending with just **4.8K SUN RGB-D frames cut ViT-S per-object distance error from 0.185 m to 0.129 m (−30.5%)** ([Sensors 2026](https://www.mdpi.com/1424-8220/26/16/5013)).

Small models can also overfit. Fully fine-tuning a small model on NYU worsened its zero-shot iBims-1 error from 0.333 to 0.421 ([DepthART](https://arxiv.org/html/2607.17099v1)). A DA V2 ViT-S fine-tuned for underwater scenes improved on two test sets but regressed on a third ([arXiv 2507.02148](https://arxiv.org/html/2507.02148)). Distilling better relative depth from a large teacher helps little: Distill Any Depth moved NYU AbsRel only from 0.045 to 0.043 ([Distill Any Depth](https://arxiv.org/html/2502.19204v2)). *Inference:* the lever for close-range metric accuracy is camera and scale adaptation, not finer structure.

Public data is mostly non-commercial:

| Dataset | Terms |
|---|---|
| ScanNet, ScanNet++, Matterport3D/HM3D, Replica, Taskonomy | Commercial use forbidden ([ScanNet](https://github.com/ScanNet/ScanNet); [ScanNet++ terms](https://scannetpp.mlsg.cit.tum.de/scannetpp/static/scannetpp-terms-of-use.pdf); [Matterport EULA](https://matterport.com/legal/matterport-end-user-license-agreement-academic-use-model-data); [Replica](https://github.com/facebookresearch/Replica-Dataset/blob/main/LICENSE); [Taskonomy](https://github.com/StanfordVL/taskonomy/blob/master/data/LICENSE)) |
| Aria Digital Twin, Aria Synthetic Environments (egocentric, glasses-like) | Non-commercial research only, no product development ([ADT licence](https://www.projectaria.com/datasets/adt/license/); [ASE licence](https://www.projectaria.com/datasets/ase/license/)) |
| HOI4D (hands and objects at arm's length) | CC BY-NC 4.0 ([HOI4D](https://hoi4d.github.io)) |
| Hypersim | CC BY-SA 3.0, commercial-friendly ([ml-hypersim](https://github.com/apple/ml-hypersim)) |
| DIODE (laser-scanned) | MIT ([DIODE](https://diode-dataset.org/)) |
| ARKitScenes | Possibly commercial: the September 2024 licence adds "Commercial License terms" for licensees under 700M monthly active users, but it grants rights to "Apple Software" without mentioning the data ([ARKitScenes LICENSE](https://github.com/apple/ARKitScenes/blob/main/LICENSE)) |
| NYU Depth V2 | No licence stated on the official page ([NYU page](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html)) |

For a portfolio prototype the research-only sets are usable. A future product would have to retrain without them (*inference*).

That makes your own data the best data. Stray Scanner, a free MIT-licensed app for LiDAR iPhones and iPads, exports 256x192 LiDAR depth as 16-bit millimetre PNGs, a confidence map from 0 to 2, and per-frame intrinsics and poses ([Stray Scanner format](https://github.com/strayrobots/scanner/blob/main/docs/format.md)). Apple's LiDAR ranges up to 5 m ([Apple Newsroom](https://www.apple.com/newsroom/2020/03/apple-unveils-new-ipad-pro-with-lidar-scanner-and-trackpad-support-in-ipados/)), and iPhone 12 Pro LiDAR measured about ±1 cm on objects larger than 10 cm ([Luetzenburg et al.](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8593014/)). It has blind spots: ARKit lowers its confidence on reflective or light-absorbing surfaces ([Apple confidenceMap](https://developer.apple.com/documentation/arkit/ardepthdata/confidencemap)), and transparent objects are missed ([PromptDA paper](https://arxiv.org/html/2412.14015)). For the 0.3-0.5 m bin, an Intel RealSense D405 has an "ideal range of 7 cm to 50 cm" ([Intel D405](https://intelrealsense.com/depth-camera-d405/)).

A recommended capture recipe (*inference*):

| Stage | What to do |
|---|---|
| Rig | Bolt the Camera Module 3, the VL53L5CX and the phone to one rigid bracket, and calibrate their relative positions |
| Labels | Reproject LiDAR depth into the CM3 image, keep only confidence-2 pixels, and erode depth edges |
| Depth convention | Convert every label to planar depth. Hypersim stores distance to the camera, while ARKit is already planar ([ml-hypersim](https://github.com/apple/ml-hypersim); [Apple ARDepthData](https://developer.apple.com/documentation/arkit/ardepthdata)) |
| Camera independence | Scale labels to a canonical focal length (depth × f_canonical ÷ f_actual), as Metric3D does ([Metric3D](https://arxiv.org/abs/2307.10984)) |
| Training | Mix 20-50% Hypersim into each batch, keep the low encoder learning rate, and hold out whole rooms for validation |
| Privacy | Blur faces before saving with EgoBlur, which is Apache-2.0 with over 90% recall, so not perfect ([EgoBlur](https://projectaria.com/tools/egoblur)) |

This rig records the real ToF alongside dense ground truth, so the same captures can train a ToF-completion head. Methods trained this way for the sensor class, such as DEPTHOR at 7.5-8% REL on ZJU-L5 under its own protocol, outperform the 10-13% zero-shot cluster, though the protocols differ. DEPTHOR's simulation recipe shows how to pre-train before real data arrives: Hypersim images with simulated dToF zones, about 5% noise, 5% blank points and 0-2 pixel calibration shifts ([DEPTHOR](https://arxiv.org/html/2504.01596v2)).

Pseudo-labels stretch the data further. Run a large teacher model over unlabelled CM3 video, then rescale each frame to the LiDAR or ToF readings. DA V2 itself was built by pseudo-labelling 62M real images this way ([DA V2 paper](https://arxiv.org/html/2406.09414)). The licence-clean teachers are **DA3METRIC-LARGE (Apache-2.0, needs the focal length) and MoGe-2 ViT-L (MIT)** ([DA3 repo](https://github.com/ByteDance-Seed/Depth-Anything-3); [MoGe repo](https://github.com/microsoft/MoGe)). Depth Pro is not: its licence defines "Model Derivatives" to include artifacts created "by any retraining, fine-tuning" ([HF DepthPro LICENSE](https://huggingface.co/apple/DepthPro/blob/main/LICENSE)). DA3-LARGE, DA3-GIANT and DA V2 Base/Large are CC BY-NC 4.0 ([DA3 repo](https://github.com/ByteDance-Seed/Depth-Anything-3); [DA V2 README](https://github.com/DepthAnything/Depth-Anything-V2)).

Compute is cheap; the figures below are *estimates*. A ViT-S training step costs about three forward passes, and DA V2 ViT-S inference takes 10.8 ms per 518x518 image in FP16 on an A40 ([Sensors 2026](https://www.mdpi.com/1424-8220/26/16/5013)). On that basis, 10K images for 20 epochs is roughly 0.6-2 GPU-hours, and 50K images for 20 epochs roughly 3-10. RunPod's community rates, updated 1 December 2026, are $0.34/hour for an RTX 4090 and $1.19/hour for an A100 80GB ([RunPod](https://www.runpod.io/pricing)), which puts a run **under about $4-12**. Kaggle's free tier reportedly gives about 30 GPU-hours a week, according to secondary sources ([aicreditmart](https://aicreditmart.com/ai-credits-providers/kaggle-free-gpu-tpu-30-hours-week-access-guide-2026/)). Training on the laptop CPU would take days to over a week for the same job (*estimate*), so use the laptop only for training the decoder head on cached features. One untested tweak: lowering `max_depth` from 20 m to 5-10 m focuses the output range on the distances the glasses need (*inference*).

## Settle these licence questions and source conflicts before building on them

The candidates sort into licence groups:

| Group | Members |
|---|---|
| **Clean (Apache, MIT or BSD, with weights covered)** | DA V2 Small metric (Apache-2.0); PromptDA-S (Apache-2.0); DA3METRIC-LARGE as a teacher (Apache-2.0); MoGe-2 (MIT code, weights MIT by Hugging Face tag only); VI-Depth (MIT); EgoBlur (Apache-2.0); Stray Scanner (MIT); DIODE (MIT) |
| **Non-commercial (flag clearly)** | UniDepth and UniK3D; DA V2 Base, Large and Giant; DA3-LARGE and DA3-GIANT; Video Depth Anything Base and Large; HOI4D; Depth Pro weights (research-only) |
| **Copyleft** | DELTAR and CFPNet (GPL-3.0); scdepthv3's source (GPL-3.0); Ultralytics YOLO26 (AGPL-3.0 or paid Enterprise, already in 4Sight); LightlyTrain (AGPL-3.0) |
| **No licence file (all rights reserved)** | GuideDepth, DEPTHOR, DepthPrompting, G2-MonoDepth, SPNet |

Sources for the first three groups appear in the sections above. The no-licence group is based on each repository's GitHub licence field: [GuideDepth](https://github.com/mic-rud/GuidedDecoding), [DEPTHOR](https://github.com/ShadowBbBb/Depthor), [DepthPrompting](https://github.com/JinhwiPark/DepthPrompting), [G2-MonoDepth](https://github.com/Wang-xjtu/G2-MonoDepth), [SPNet](https://github.com/Wang-xjtu/SPNet).

Several licence questions remain unresolved:

| Item | Open question |
|---|---|
| Metric3D weights | No licence statement; the CC0 tag on the community ONNX does not count ([HF JUGGHM/Metric3D](https://huggingface.co/JUGGHM/Metric3D)) |
| Lightly's distilled DA3-metric weights | No licence statement; the DINOv3 backbone licence was not checked ([LightlyTrain docs](https://docs.lightly.ai/train/stable/depth_estimation.html)) |
| YOLO26-depth weights | Repo-level AGPL is assumed; nothing is stated for the weights separately |
| PriorDA, OMNI-DC and Marigold-DC checkpoints | Not stated |
| ZJU-L5 dataset | Not stated |
| ARKitScenes | Whether the commercial terms cover the data. Ask ARKitScenes-license@group.apple.com, the contact given in the [ARKitScenes README](https://github.com/apple/ARKitScenes) |
| NYU Depth V2, SUN RGB-D, iBims-1 | No licence found |
| Training-data terms vs weights | Whether Hypersim's share-alike clause, or the non-commercial terms of datasets such as ScanNet++ and Taskonomy (used to train MIT-tagged MoGe-2 and others), reach trained weights or pseudo-labels. This is a legal question with no authoritative answer |

Sources also conflict in several places:

| Topic | The conflict |
|---|---|
| DA V2 metric licences | The README says Base and Large are CC BY-NC 4.0, yet the Metric-Hypersim-Large Hugging Face card is tagged apache-2.0 ([HF Metric-Hypersim-Large](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Hypersim-Large)). LightlyTrain says the VKITTI metric variants are CC BY-NC-SA-3.0, while the VKITTI-Small card says apache-2.0 ([LightlyTrain docs](https://docs.lightly.ai/train/stable/depth_estimation.html); [HF VKITTI-Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-VKITTI-Small)). The current Hypersim-Small model is consistently Apache-2.0 |
| Depth Pro licence | A permissive GitHub notice ([ml-depth-pro LICENSE](https://raw.githubusercontent.com/apple/ml-depth-pro/main/LICENSE)) vs the research-only Hugging Face licence; treat it as research-only |
| DA3 Small size | 0.03B in the paper vs 0.08B in the repo ([DA3 paper](https://arxiv.org/html/2511.10647); [DA3 repo](https://github.com/ByteDance-Seed/Depth-Anything-3)) |
| Depth Pro size | 504M per its paper vs 952M per MetricAnything ([MetricAnything](https://arxiv.org/html/2601.22054)) |
| Metric3D ViT-S size | 22M in the paper vs about 38M implied by the ONNX file |
| VL53L5CX diagonal FOV | 63° vs 65° |
| ZoeDepth iBims-1 δ1 | 0.658 in its own paper vs 49.8 in UniDepthV2's re-evaluation |
| Camera Module 3 focal length | 4.74 mm ÷ 1.4 µm gives 3,386 px at full resolution, while the nominal 66° FOV implies about 3,548 px, a 5% gap. Calibrate the real camera |
| Table extraction | The MoGe-2 per-dataset table and the Kim et al. ZJU-L5 table were extracted with uncertain or reconstructed row alignment |

## Fuse first, swap the depth model second, train third

The table below compares every candidate approach. The published numbers come from different protocols, so compare them only loosely and let 4Sight's own benchmark decide.

| Approach | Size | Licence (code / weights) | Uses the real focal length? | Best published evidence | Speed evidence | Biggest risk at 0.3-2 m |
|---|---|---|---|---|---|---|
| **Current: DA V2 Small metric-Hypersim** | 24.8M | Apache-2.0 / Apache-2.0 ([HF](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Hypersim-Small)) | No | NYU zero-shot δ1 0.818, AbsRel 0.143 ([Sensors](https://www.mdpi.com/1424-8220/26/16/5013)); project: 0.5 m read as 2.3 m | Project: 0.24 s on laptop i7 at 252x448 | No people in metric training data |
| **MoGe-2 ViT-S** | 35M | MIT / MIT, HF tag only ([MoGe](https://github.com/microsoft/MoGe)) | Estimates FOV or takes `fov_x` | No ViT-S numbers; ViT-L NYU δ1 96.1, iBims 83.0 → 92.4 with true intrinsics ([MoGe-2](https://arxiv.org/html/2507.02546)) | Official ONNX, static 518x518; no CPU or Pi timing | Accuracy and speed unmeasured at S |
| **DA3-metric ViT-S (Lightly)** | 24.7M | AGPL-3.0 tool / weights unstated | Needs focal | NYU zero-shot δ1 0.912, AbsRel 0.099 ([Lightly](https://docs.lightly.ai/train/stable/depth_estimation.html)) | ONNX/TensorRT export; no CPU timing | Licence unknown |
| **Metric3D v2 ViT-S** | 22M encoder (about 38M implied) | BSD-2 / none stated | Needs focal | NYU zero-shot δ1 0.945, AbsRel 0.084 ([paper](https://arxiv.org/html/2404.15506v4)) | About 10 s/frame on Pi 5 CPU, variant unknown ([forum](https://community.hailo.ai/t/metric3d-depth-estimation-using-raspberry-pi-5-and-hailo-ai-kit-8/17952)) | Heavy default resolution; weights licence |
| **UniDepthV2-S** | 34.2M | CC BY-NC 4.0 | Predicts camera or takes K | iBims δ1 86.6, ARel 13.5 ([paper](https://arxiv.org/html/2502.20110)) | 23 ms on A6000 at 0.5 MP | Non-commercial |
| **YOLO26n/s-depth** | 6.3M / 13.2M | AGPL-3.0 or Enterprise | No; one global scale | NYU δ1 0.783 / 0.793, median-scaled ([docs](https://docs.ultralytics.com/tasks/depth/)) | 29.6 ms on Pi 5 + Hailo-8 (n) ([Hailo docs](https://docs.ultralytics.com/integrations/hailo)) | Global scale only |
| **Any model above + per-zone ToF alignment** | +0 (64 zones) | Own code (PriorDA recipe) | n/a | ZJU-L5 zero-shot: DA V2 + global fit 13.19% Rel; MoGe + robust fit 10.30% ([Kim 2026](https://arxiv.org/pdf/2608.04737)); per-zone variant unpublished | Not measured (*estimate*: negligible for 64 zones) | Sunlight; 45° cone; mixed zones at edges |
| **Trained ToF-completion head (DEPTHOR-style)** | 6M + 24M | Reimplement (DEPTHOR has no licence; DELTAR/CFPNet are GPL-3.0) | n/a | ZJU-L5 REL 0.080 (S) / 0.075 (L) ([DEPTHOR](https://arxiv.org/html/2504.01596v2)) | 24 ms on RTX 3090; no Pi data ([DEPTHOR++](https://arxiv.org/html/2509.26498v1)) | Research-grade engineering |
| **Stereo, 2 × Camera Module 3** | +4 g camera | Classical matching, no weights | Calibrated pair | [computed] about 1.8 cm at 1 m; Waseda measured 4.8-7.2 cm at 0.5-2 m ([Chen 2023](https://www.oaepublish.com/articles/ir.2023.24)) | SGM 8.9-24 Hz at 480x360/270 on Pi 5, about 90% CPU ([OVCS](https://github.com/open-vehicle-control-system/ovcs/pull/253)) | Frame flex; blank walls |
| **Fine-tuned or distilled ViT-S on own data** | 25-35M | Base model plus data terms | Via canonical focal | NYU AbsRel 0.143 → 0.073 in-domain; −30.5% object error from 4.8K frames ([Sensors](https://www.mdpi.com/1424-8220/26/16/5013)) | Same as the base model | Overfitting; capture effort |

The plan follows. The accuracy column cites published proxies, not 4Sight results. Costs and go/no-go thresholds are my estimates and suggestions.

| Order | What to build | Expected accuracy (proxy evidence) | Cost (estimate) | Main risks | Go / no-go test |
|---|---|---|---|---|---|
| **0** | Distance-binned benchmark on the CM3 (and the webcam) | n/a | About 1 day; tape measure plus a LiDAR iPhone with Stray Scanner | LiDAR errors on glass, dark surfaces and edges | Must exist before any other change |
| **1** | Raw ToF zones per YOLO box (nearest valid target, robust median), plus per-zone K-nearest scale-and-shift fit of the current DA V2 S in inverse depth; size fallback outside the cone | Inside the cone, for objects that fill whole zones: close to the datasheet's ±5-11%. Dense map: 10-13% Rel zero-shot on ZJU-L5 | 2-4 engineering days; no GPU | Sunlight; cone covers about 60-65% of the width; ToF-camera calibration and parallax | Keep if median 0.3-2 m indoor error falls below 10-15% |
| **2** | Swap the depth model: MoGe-2 ViT-S with calibrated `fov_x`, against Metric3D v2 S and Lightly DA3-S, with UniDepthV2-S as a research ceiling. Pi path: YOLO26s-depth on Hailo plus per-zone ToF | NYU δ1 0.91-0.945 vs 0.818 today; close range unknown | 1-2 days per model (export, focal solve, parity check) | Below 2 Hz on the Pi CPU; ONNX mismatches; licences | Adopt if outside-cone 0.5-2 m error drops by at least a third at no more than 0.5 s per frame on the laptop |
| **3** | Capture a few thousand frames (CM3 + ToF + LiDAR, plus a D405 under 0.5 m) across dozens of rooms. Fine-tune the chosen ViT-S with canonical focal and a Hypersim mix; pseudo-label with DA3METRIC-L or MoGe-2-L; optionally train a ~6M DEPTHOR-style completion head | NYU AbsRel about halved in-domain; −30% object error from 4.8K frames; trained ZJU-L5 heads reach REL 0.075-0.080 | 3-5 days of capture; 1-10 GPU-hours (under about $4-12) or free Kaggle | Overfitting; LiDAR edges; privacy | Keep only if error on held-out rooms beats step 2 |
| **Branch** | Second CM3 on a rigid 6-12 cm bracket; match only inside YOLO boxes; SGBM at 640 px or less | [computed] 0.4-1.8 cm at 0.5-1 m; measured 4.8-7.2 cm at 0.5-2 m (Waseda) | 1-2 weeks of engineering | Bracket flex (0.1° costs about 3% at 1 m); texture; CPU load | Trigger if the ToF's no-reading rate outdoors is high, or edge-of-view obstacles are missed |

The benchmark is the step that ends the guesswork, so here is how to make it concrete (my design, not a published protocol).

| Element | Specification |
|---|---|
| Camera | Camera Module 3 at the resolution 4Sight will ship (16:9, 448 px wide today), with the ToF mounted beside it |
| Distance bins | 0.3-0.5, 0.5-1, 1-2 and 2-4 m |
| Ground truth | Tape measure from the lens to a marked point, such as a person's sternum or a box face. For dense checks, capture the same scene with Stray Scanner and keep only confidence-2 pixels |
| Targets | A person standing and seated, a hand-held object, a chair, a door frame, a table edge, a blank wall, a glass door, a dark sofa |
| Lighting | Lamp light, window light, outdoor shade and direct sun |
| Per detection, record | The method's distance (median depth over the central part of the box), the true distance, and whether the method returned nothing |
| Per bin, report | Median absolute error in centimetres; median and 90th-percentile relative error; share within ±10%; δ1 (for comparison with papers); no-reading rate; latency and frame rate on the laptop and the Pi 5 |
| Methods | Current DA V2, size fallback, raw ToF, DA V2 + per-zone ToF, MoGe-2 S, Metric3D S, Lightly DA3-S, UniDepthV2-S, YOLO26-depth, all through the same script |
| Sample size | Start with about 20-30 samples per bin per lighting condition; this is a suggestion, not a published threshold |

A reasonable pass bar for an assistive prototype is median relative error of 10% or less in 0.5-2 m, 15% or less in 0.3-0.5 m, and no reading off by more than 1.5 times. This is my suggestion, not an industry standard.

## Conclusion

The useful reframing is that close-range depth on glasses is a sensor-fusion problem disguised as a choice of model. A single image cannot reliably say whether a face fills the frame at 0.5 m or at 2 m. The published fixes (focal-aware models, real indoor training data) help, but none has been shown to work at arm's length. A 200 mW, 64-zone ToF sensor answers that question physically, with a few percent of error, across most of the image, and the camera only has to say which zone belongs to which object. ToF and stereo also fail in opposite places: ToF loses range in bright sun, where outdoor texture favours stereo, and stereo fails on blank walls, where ToF works best. If the benchmark shows outdoor gaps, the second camera becomes a complement rather than a replacement.

The benchmark is also the most valuable artefact for a portfolio. No paper reports 0.3-2 m errors broken out by distance on a head-mounted camera, so an honest, binned evaluation with a tape measure and a LiDAR phone is both the decision tool and something few published systems can show. The data it produces compounds. The same CM3, ToF and LiDAR captures that score the models become the training set for a sensor-specific fusion model. Published results, measured under differing protocols, put such trained models near 7-8% error against 10-13% for zero-shot fusion. That makes collecting data the training step that matters, more than choosing the next model.
