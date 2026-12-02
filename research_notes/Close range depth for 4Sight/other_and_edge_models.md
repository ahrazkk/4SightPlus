# Monocular metric depth models outside Depth Anything / MoGe / Depth Pro, plus edge/NPU-ready depth models (as of December 2026)

Scope: candidates for close-range (0.3-2 m) depth on 4Sight assistive glasses running on a Raspberry Pi 5 (optionally with a Hailo-8L AI Kit or Hailo-8 AI HAT+) or a laptop CPU, with a target of at least 2 Hz. Baseline for comparison: Depth Anything V2 Small metric indoor (Hypersim-trained, Apache-2.0, about 25M params, 0.24 s/frame on a laptop i7 at 252x448), which badly overestimates at 0.5-1 m.

Dating convention: anything published before 2025 is marked "(older)". All pages were read on 2 Dec 2026.

## Q1. Metric3D v1/v2 (ViT-S especially; ConvNeXt variants)

### Takeaway
Metric3D v2 ViT-S is the only small (tens of millions of params) metric model in this group whose code is under a permissive licence (BSD-2-Clause). It handles intrinsics explicitly through a canonical camera (focal 1000), was trained on real indoor RGB-D (ScanNet, Taskonomy, Matterport3D, DIML) plus Hypersim, and scores AbsRel 0.084 / δ1 0.945 zero-shot on NYU. The weights have no stated licence, and the only Raspberry Pi report is about 10 s per frame on the Pi 5 CPU.

### Cited Findings
**Licence**
- Code: the README says "The Metric 3D code is under a 2-clause BSD License", and the repo's LICENSE file is labelled BSD-2-Clause — [Metric3D GitHub](https://github.com/YvanYin/Metric3D), [LICENSE](https://github.com/YvanYin/Metric3D/blob/main/LICENSE)
- Weights: the README states no separate weights licence and gives a contact for "further commercial inquiries". The official HF weights repo has no licence tag and no model card — [Metric3D GitHub](https://github.com/YvanYin/Metric3D), [HF JUGGHM/Metric3D](https://huggingface.co/JUGGHM/Metric3D)
- A third-party ONNX conversion (onnx-community/metric3d-vit-small) is tagged CC0-1.0 — [HF onnx-community/metric3d-vit-small](https://huggingface.co/onnx-community/metric3d-vit-small). That tag was applied by the converter, not by the Metric3D authors (see Inferences).

**Variants and size**
- The model zoo has v1-T (ConvNeXt-Tiny with Hourglass decoder), v1-L (ConvNeXt-Large with Hourglass decoder), v2-S (DINO2reg-ViT-Small with RAFT-4iter decoder), v2-L (ViT-Large, RAFT-8iter) and v2-g (ViT-giant2, RAFT-8iter) — [Metric3D GitHub](https://github.com/YvanYin/Metric3D)
- The Metric3D v2 paper's Table IV #Params column gives ViT-Small 22M, ViT-Large 306M, ViT-giant 1011M and ConvNeXt-Large 198M. The extracted table's column alignment was garbled, so treat these as approximate. They may count the encoder only — [Metric3D v2 paper, arXiv 2404.15506](https://arxiv.org/html/2404.15506v4)
- The ONNX ViT-S export is `model.onnx` at about 151 MB (fp32) and `model_fp16.onnx` at about 75.8 MB — [HF onnx-community/metric3d-vit-small](https://huggingface.co/onnx-community/metric3d-vit-small/tree/main/onnx)

**Training data**
- Table V of the v2 paper lists DDAD, Lyft, DrivingStereo, DIML, Argoverse2, Cityscapes, DSEC, Mapillary PSD, Pandaset, UASOL, Virtual KITTI, Waymo, Matterport3D, Taskonomy, Replica, ScanNet†, HM3D and Hypersim. The text says "16 publicly available RGB-D datasets" while the table has 18 rows. NYU and KITTI appear only as test sets, and ARKitScenes is not mentioned. ScanNet is footnoted as non-zero-shot for the ViT models — [Metric3D v2 paper](https://arxiv.org/html/2404.15506v4)

**Intrinsics handling (canonical camera space)**
- All training data is mapped to a canonical camera. In CSTM_label, ground-truth depth is scaled by ωd = fc/f and the image is left unchanged; at inference the prediction is divided by ωd. In CSTM_image, the image is instead resized by fc/f. An ablation over fc ∈ {250, 500, 1000, 1500, 2500} found 1000 slightly best — [Metric3D v2 paper](https://arxiv.org/html/2404.15506v4)
- In the README configs the canonical space is `img_size=(512, 960)` with `focal_length=1000.0`, and images are resized to the crop size before inference (`crop_size=(512, 1088)` as extracted). Real intrinsics `[fx, fy, cx, cy]` are passed for dataset evaluation. For in-the-wild use without intrinsics the repo "provided by default 9 settings of focal length", and its FAQ warns that a wrong focal length distorts the point cloud — [Metric3D GitHub](https://github.com/YvanYin/Metric3D)

**Accuracy (metric, zero-shot unless noted)**
- ViT-Small, zero-shot without fine-tuning (supplementary Table 1): NYUv2 AbsRel 0.084, δ1 0.945; KITTI AbsRel 0.070, δ1 0.937 — [Metric3D v2 paper, supplementary](https://arxiv.org/html/2404.15506v4)
- Table I, zero-shot NYUv2: ConvNeXt-L CSTM_label AbsRel 0.083, δ1 0.944; ConvNeXt-L CSTM_image 0.092 / 0.925; ViT-L 0.063 / 0.975; ViT-g 0.067 / 0.980. Fine-tuned on NYU: ViT-L 0.047 / 0.989; ViT-g 0.045 / 0.987 — [Metric3D v2 paper](https://arxiv.org/html/2404.15506v4). The README repeats only the fine-tuned ViT-L and ViT-g rows — [Metric3D GitHub](https://github.com/YvanYin/Metric3D)
- Table III, unseen benchmarks (AbsRel / RMS; no δ1 given; ViT-S not included):

  | Model | iBims-1 | DIODE indoor |
  |---|---|---|
  | ConvNeXt-L CSTM_label | 0.160 / 0.521 | 0.252 / 1.440 |
  | ConvNeXt-L CSTM_image | 0.144 / 0.646 | 0.268 / 1.429 |
  | ViT-L CSTM_image | 0.185 / 0.592 | 0.093 / 0.389 |
  | ViT-g CSTM_image | 0.249 / 0.611 | 0.081 / 0.359 |

  Source: [Metric3D v2 paper](https://arxiv.org/html/2404.15506v4)
- Table IV is affine-invariant, so scale and shift are aligned and these are not metric numbers. ViT-S scores NYU 0.056 / 0.965, ScanNet† 0.033 / 0.985 and DIODE (full) 0.247 / 0.789 — [Metric3D v2 paper](https://arxiv.org/html/2404.15506v4)
- In the independent UniDepthV2 comparison (Table I, zero-shot, needing the ground-truth camera; the Metric3Dv2 variant is not stated in my extraction), Metric3Dv2 scores iBims-1 δ1 68.4 / ARel 20.7, SUN-RGBD 81.2 / 13.3 and TUM-RGBD 63.0 / 9.3 — [UniDepthV2 paper, arXiv 2502.20110](https://arxiv.org/html/2502.20110)
- I found no ConvNeXt-Tiny (v1-T) accuracy numbers.

**Speed and export**
- Supplementary Table 1, A100 40G, original PyTorch (ViTs in bf16): ViT-Small 11.6 fps (2.9 GB), ConvNeXt-Large 10.5 fps, ViT-Large 9.5 fps, ViT-giant 5.0 fps — [Metric3D v2 paper, supplementary](https://arxiv.org/html/2404.15506v4)
- Raspberry Pi 5: a Hailo-forum user running Metric3D (variant and resolution not stated) reported accurate results but "about 10 seconds" per inference on the Pi 5 (20 Oct 2025). Hailo staff offered to check compilation, and the thread shows no successful HEF — [Hailo Community thread](https://community.hailo.ai/t/metric3d-depth-estimation-using-raspberry-pi-5-and-hailo-ai-kit-8/17952)
- An Aalborg University MSc thesis (submitted 3 Jun 2026) on a Pi 5 with Hailo AI HAT+ found that Metric3D gives useful metric reference values on desktop but is "too heavy for the current real-time loop" — [AAU project page](https://projekter.aau.dk/real-time-depth-estimation-in-limited-hardware-environments-a-performance-and-resource-trade-off-ana-489a5e62.html), [PDF](https://projekter.aau.dk/projekter/files/835813981/Master_Thesis_Simao.pdf)
- ONNX: the official repo offers ONNX "with dynamic shapes" for v2-S, v2-L and v2-g (on HF) plus an export script (`onnx/metric3d_onnx_export.py`) — [Metric3D GitHub](https://github.com/YvanYin/Metric3D). A user reports that the onnx-community exports give different answers from the PyTorch model under the ORT CPU provider — [HF discussion](https://huggingface.co/onnx-community/metric3d-vit-small/discussions/1)
- I found no TFLite or HEF builds, and no published CPU latency.

### Inferences
- A 151 MB fp32 ONNX file implies about 38M parameters in total (151 MB ÷ 4 bytes) for ViT-S plus its RAFT decoder. That is larger than the "22M" encoder figure and somewhat larger than DA V2 Small's ~25M.
- Metric3D's default inference resolution (crop about 512x1088) is about 5x the pixels of 4Sight's current 252x448 input. Since ViT cost scales at least with token count, ViT-S at its native resolution is unlikely to reach 2 Hz on a laptop i7, and certainly not on a Pi 5 CPU. Running at lower resolution is possible but untested for accuracy.
- Canonical-camera depth scaling is the property 4Sight most likely needs. Passing the glasses camera's calibrated fx should remove focal-length-driven scale errors, a plausible contributor to DA V2's close-range overestimate. Even so, NYU and iBims are mostly 1-5 m scenes, so none of the reported numbers isolate 0.3-2 m accuracy.
- The CC0 tag on the onnx-community repo cannot relicense the upstream weights. Treat the weights' licence as unconfirmed and ask the authors before any commercial use.

### Gaps
- No upstream licence statement for the Metric3D weights.
- No ViT-S numbers on iBims-1, DIODE-indoor or ScanNet in metric mode, and no ConvNeXt-Tiny numbers.
- No measured CPU, Pi 5 or Hailo latency for a named Metric3D variant and resolution. The 10 s Pi figure is from one forum post.
- Exact ViT-S parameter count from an authoritative source (the paper table was garbled).

## Q2. UniDepth v1/v2 and UniK3D

### Takeaway
UniDepthV2-S (34.2M params) and UniK3D-S (35.4M params) are the strongest small metric models on indoor zero-shot benchmarks. UniDepthV2-S scores iBims-1 δ1 86.6 / ARel 13.5, against Metric3Dv2 at 68.4 / 20.7 and ZoeDepth at 49.8 / 21.5 in the same table. Both train on ScanNet, ARKitScenes and Taskonomy, and both predict the camera themselves while also accepting real intrinsics. The blocker is the licence: CC BY-NC 4.0 (non-commercial), confirmed in the LICENSE file.

### Cited Findings
**Licence**
- UniDepth: the README says "This software is released under Creatives Common BY-NC 4.0 license", and the LICENSE file is the full CC BY-NC 4.0 International Public License, which allows only noncommercial use — [UniDepth GitHub](https://github.com/lpiccinelli-eth/UniDepth), [LICENSE](https://raw.githubusercontent.com/lpiccinelli-eth/UniDepth/main/LICENSE)
- UniK3D: the README uses the same statement ("Creatives Common BY-NC 4.0") — [UniK3D GitHub](https://github.com/lpiccinelli-eth/UniK3D)
- Weights: neither HF card carries a licence tag — [HF unidepth-v2-vits14](https://huggingface.co/lpiccinelli/unidepth-v2-vits14), [HF unik3d-vits](https://huggingface.co/lpiccinelli/unik3d-vits)

**Variants and size**
- UniDepth variants: V1 ConvNeXt-L and ViT-L; V2 ViT-S, ViT-B and ViT-L — [UniDepth GitHub](https://github.com/lpiccinelli-eth/UniDepth)
- UniDepthV2 parameters (Table VIII): Small 34.18M, Base 114.4M, Large 353.8M. The HF card lists 34.2M for the ViT-S checkpoint — [UniDepthV2 paper](https://arxiv.org/html/2502.20110), [HF](https://huggingface.co/lpiccinelli/unidepth-v2-vits14)
- UniK3D variants are ViT-S, ViT-B and ViT-L. The ViT-S checkpoint has 35.4M params — [UniK3D GitHub](https://github.com/lpiccinelli-eth/UniK3D), [HF unik3d-vits](https://huggingface.co/lpiccinelli/unik3d-vits). Paper Table 7 lists the ViT-L model at 358.8M params and 88.4 ms at 518x518 — [UniK3D paper, arXiv 2503.16591](https://arxiv.org/html/2503.16591)

**Training data**
- UniDepthV2: "the combination of 23 publicly available datasets", including ScanNet, ARKitScenes and Taskonomy. Hypersim was not listed in my extraction, and NYU is used only for evaluation and fine-tuning — [UniDepthV2 paper](https://arxiv.org/html/2502.20110)
- UniK3D: the training list includes ScanNet, ScanNet++ (iPhone), ARKitScenes and Taskonomy, but not Hypersim or NYU. NYU, iBims-1 and DIODE-indoor are zero-shot test sets — [UniK3D paper](https://arxiv.org/html/2503.16591)

**Camera handling**
- UniDepthV2 has a camera module: four learnable camera tokens pass through two self-attention layers to produce pinhole parameters. These become a dense, sine-encoded azimuth/elevation map that conditions the depth decoder through cross-attention at four scales; this is the "self-prompting" camera. At inference, a known camera "can be injected from any camera model with known parameters" — [UniDepthV2 paper](https://arxiv.org/html/2502.20110)
- In code, an optional 3x3 K is converted to a Pinhole camera, other camera classes (for example `Fisheye624`) are supported, and the model also outputs its predicted intrinsics — [UniDepth GitHub](https://github.com/lpiccinelli-eth/UniDepth)
- UniK3D delivers metric 3D "without requiring any camera information". An Angular Module predicts the camera, and an optional camera JSON input supports Pinhole, OPENCV, Fisheye624, MEI and Spherical models. The README warns that input rays are ignored unless the model is in eval mode — [UniK3D paper](https://arxiv.org/html/2503.16591), [UniK3D GitHub](https://github.com/lpiccinelli-eth/UniK3D)

**Accuracy**
- UniDepthV2 Table I, indoor, all zero-shot (δ1 / ARel / F_A):

  | Model | SUN-RGBD | iBims-1 | TUM-RGBD |
  |---|---|---|---|
  | UniDepthV2-Small | 90.8 / 10.5 / 74.2 | 86.6 / 13.5 / 62.4 | 69.0 / 23.6 / 50.6 |
  | UniDepthV2-Base | 94.4 / 8.4 / 79.9 | 89.7 / 11.1 / 68.5 | 77.5 / 20.7 / 57.3 |
  | UniDepthV2-Large | 96.4 / 6.8 / 84.6 | 94.5 / 7.8 / 70.9 | 90.5 / 22.1 / 62.9 |
  | Metric3Dv2 | 81.2 / 13.3 / – | 68.4 / 20.7 / – | 63.0 / 9.3 / – |
  | ZoeDepth | 80.9 / 13.6 / – | 49.8 / 21.5 / – | 55.6 / 33.6 / – |
  | DepthPro | 83.1 / 13.3 / 71.1 | 82.3 / 17.0 / 62.8 | 56.9 / 19.9 / 48.1 |

  Metric3Dv2 needs the ground-truth camera for 2D depth inference, and both Metric3Dv2 and ZoeDepth need it for 3D; UniDepthV2 needs neither. There are no zero-shot NYU, DIODE or ScanNet rows — [UniDepthV2 paper](https://arxiv.org/html/2502.20110)
- NYU: paper Table V reports UniDepthV2-Large fine-tuned on NYU at δ1 98.8, ARel 4.68, RMS 0.180 — [UniDepthV2 paper](https://arxiv.org/html/2502.20110). The README table, headed as zero-shot δ1 "for UniDepthV1", gives NYUv2 V1 98.4 / V2 98.8, iBims-1 V1 15.7 / V2 94.5 and Diode (In) V1 77.1. The size is not stated, and its V2 NYU value matches the fine-tuned Large figure, so the README labels are unreliable — [UniDepth GitHub](https://github.com/lpiccinelli-eth/UniDepth)
- UniK3D-Small (Table 1, zero-shot). The S.FoV group (NYU, iBims-1, DIODE-indoor and others) scores δ1SSI 94.3, F_A 61.3, ρ_A 85.7. The S.FoV+distortion group scores δ1SSI 95.1, F_A 48.4. Per-dataset numbers are in Appendix C.2, which I did not extract — [UniK3D paper](https://arxiv.org/html/2503.16591). README 3D F1 for SmallFoV: UniK3D-Small 61.3, UniDepth 59.0, DepthPro 56.0 — [UniK3D GitHub](https://github.com/lpiccinelli-eth/UniK3D)

**Speed and export**
- UniDepthV2 latency on an A6000, mixed precision, 0.5 MP input (Table VIII): Small 23.0 ms, Base 35.1 ms, Large 65.4 ms — [UniDepthV2 paper](https://arxiv.org/html/2502.20110)
- The V2 README lists "ONNX support" and "Faster inference" — [UniDepth GitHub](https://github.com/lpiccinelli-eth/UniDepth). The UniK3D README does not mention ONNX — [UniK3D GitHub](https://github.com/lpiccinelli-eth/UniK3D)

### Inferences
- On accuracy and camera handling, UniDepthV2-S is the best small candidate found: it beats Metric3Dv2 (any size) on iBims-1 by about 18 δ1 points without needing ground-truth intrinsics, and it can still take the glasses' calibrated K. CC BY-NC 4.0 makes it suitable for research or a non-commercial prototype, but not for a product without a separate licence.
- With 34-35M params and DINOv2 ViT-S, CPU cost should be similar to or somewhat above DA V2 Small at the same resolution. The 0.24 s baseline suggests about 0.3 s or more on a laptop i7 at a similar size, which is borderline for 2 Hz, and much slower on a Pi 5 CPU. This is an estimate, not a measurement.
- ARKitScenes (iPad LiDAR) and ScanNet in training make UniDepth and UniK3D the most likely of these models to have seen real near-field indoor geometry. I found no published 0.3-2 m breakdown to confirm it.

### Gaps
- No CPU, Pi 5, Hailo or Jetson latency for any UniDepth or UniK3D variant.
- No zero-shot NYU, DIODE-indoor or ScanNet numbers for UniDepthV2-S, and no per-dataset numbers for UniK3D-S.
- No explicit weights licence (cards carry no tag; code is CC BY-NC 4.0).
- No HEF or TFLite builds found.

## Q3. ZoeDepth (ZoeD-N, ZoeD-K, ZoeD-NK) (older, 2023)

### Takeaway
ZoeDepth is MIT-licensed and its NYU variant was fine-tuned on real NYU Kinect data, but the released models use a BEiT-L backbone of about 345M parameters, far too heavy for a Pi or a 2 Hz CPU budget. Its zero-shot indoor generalisation is weak (iBims-1 δ1 0.658, DIODE-indoor δ1 0.376), and it takes no intrinsics. The repo is archived and unmaintained.

### Cited Findings
- Licence: MIT for code. The repo is archived and "will no longer be maintained by Intel" — [ZoeDepth GitHub](https://github.com/isl-org/ZoeDepth). The HF transformers port Intel/zoedepth-nyu-kitti is tagged "License: mit", with 0.3B params — [HF Intel/zoedepth-nyu-kitti](https://huggingface.co/Intel/zoedepth-nyu-kitti)
- Size (Tables 17 and 18), backbone params with ZoeD-M12-N NYU REL: BEiT-L 345M → 0.075; Swin2-L 214M → 0.083; BEiT-B 112M → 0.093; Swin2-B 102M → 0.090; Swin2-T 42M → 0.106 — [ZoeDepth paper, arXiv 2302.12288](https://arxiv.org/html/2302.12288v1)
- Training data: relative-depth pre-training on M12 (the 10 DPT datasets plus KITTI and NYU Depth v2), then metric fine-tuning on NYU (N), KITTI (K) or both with two heads (NK) — [ZoeDepth paper](https://arxiv.org/html/2302.12288v1)
- NYU test (Table 1), δ1 / REL / RMSE: ZoeD-X-N 0.946 / 0.082 / 0.294; ZoeD-M12-N 0.955 / 0.075 / 0.270; ZoeD-M12-NK 0.953 / 0.077 / 0.277 — [ZoeDepth paper](https://arxiv.org/html/2302.12288v1)
- Zero-shot (Table 3), δ1 / REL:

  | Model | iBims-1 | DIODE indoor | SUN RGB-D | HyperSim |
  |---|---|---|---|---|
  | ZoeD-M12-N | 0.658 / 0.169 | 0.376 / 0.327 | 0.864 / 0.119 | 0.292 / 0.410 |
  | ZoeD-M12-NK | 0.615 / 0.186 | 0.386 / 0.331 | 0.856 / 0.123 | 0.274 / 0.419 |

  Source: [ZoeDepth paper](https://arxiv.org/html/2302.12288v1)
- The UniDepthV2 re-evaluation gives ZoeDepth iBims-1 δ1 49.8 / ARel 21.5, lower than ZoeDepth's own 0.658, probably because of a different protocol — [UniDepthV2 paper](https://arxiv.org/html/2502.20110) vs [ZoeDepth paper](https://arxiv.org/html/2302.12288v1)
- Intrinsics: the README does not mention camera intrinsics, and inference takes only an image — [ZoeDepth GitHub](https://github.com/isl-org/ZoeDepth)

### Inferences
- ZoeD-N is the only model here with real NYU close-range metric supervision and a permissive licence. However, the released checkpoint (BEiT-L, about 345M) is roughly 14x DA V2 Small, so it cannot reach 2 Hz on the target hardware. The Swin2-T (42M) variant appears only as a paper ablation; I did not find a released checkpoint.
- With no intrinsics input, ZoeD-N implicitly assumes NYU's Kinect camera. A wide-angle glasses camera would likely produce the same kind of scale error seen with DA V2.

### Gaps
- Whether Swin2-T or BEiT-B ZoeDepth checkpoints were ever released.
- Any CPU or edge latency for ZoeDepth.

## Q4. Tiny NYU-trained metric indoor nets: FastDepth, GuideDepth (plus Lite-Mono, LMDepth) (mostly older)

### Takeaway
FastDepth (MIT, about 1.3M params, 224x224) and GuideDepth (5.7-5.8M params, no licence file) are true metric models trained only on NYU, so they implicitly assume NYU's Kinect camera. They are very fast (FastDepth 37 ms on a Jetson TX2 CPU and 1090 FPS on a Hailo-8L), but their accuracy is far below foundation models (NYU δ1 0.77-0.84, RMSE 0.48-0.60 m). Lite-Mono is self-supervised (KITTI) and not a metric indoor model.

### Cited Findings
**FastDepth (ICRA 2019, older)**
- Licence: MIT for code. Pretrained PyTorch and TVM-compiled models are hosted at MIT, with no separate weights licence stated — [FastDepth GitHub](https://github.com/dwofk/fast-depth)
- NYU Depth v2 at 224x224: 0.37 GMACs, RMSE 0.604, δ1 0.771. Jetson TX2 (max-N): CPU 37 ms, GPU 5.6 ms. The README header gives RMSE in [m] while the text says millimetres — [FastDepth GitHub](https://github.com/dwofk/fast-depth)
- Retrained at 240x320 by the GuideDepth authors: 3.9M params, 1.20 GMACs, RMSE 0.576, rel 0.165, δ1 0.777 — [GuideDepth paper, Table I](https://arxiv.org/pdf/2203.04206)
- Hailo Model Zoo fast_depth: 1.35M params, 0.74 GOPs, 224x224x3, NYU float RMSE 0.6 and hardware (INT8) RMSE 0.61. Throughput: Hailo-8L 1090 FPS, Hailo-8 2519 FPS, Hailo-10H 2289 FPS — [Hailo-8L table](https://github.com/hailo-ai/hailo_model_zoo/blob/master/docs/public_models/HAILO8L/HAILO8L_depth_estimation.rst), [Hailo-8 table](https://github.com/hailo-ai/hailo_model_zoo/blob/master/docs/public_models/HAILO8/HAILO8_depth_estimation.rst), [Hailo-10H table](https://github.com/hailo-ai/hailo_model_zoo/blob/master/docs/public_models/HAILO10H/HAILO10H_depth_estimation.rst)

**GuideDepth / GuideDepth-S (ICRA 2022, older)**
- Licence: none. The GitHub page shows no LICENSE file. Weights are on Google Drive (two KITTI GuideDepth-S entries are "TODO"). It was tested on Jetson Nano and Xavier NX with TensorRT 7.1.3 and torch2trt — [GuideDepth GitHub](https://github.com/mic-rud/GuidedDecoding)
- NYU Depth V2 (Table I), params / MACs / RMSE / rel / δ1:

  | Model | Input | Params | MACs | RMSE | rel | δ1 |
  |---|---|---|---|---|---|---|
  | GuideDepth | 240x320 | 5.8M | 2.63G | 0.501 | 0.138 | 0.823 |
  | GuideDepth-S | 240x320 | 5.7M | 1.52G | 0.514 | 0.144 | 0.812 |
  | GuideDepth | 480x640 | 5.8M | 10.47G | 0.478 | 0.128 | 0.840 |
  | GuideDepth-S | 480x640 | 5.7M | 6.03G | 0.491 | 0.131 | 0.830 |

  Source: [GuideDepth paper, arXiv 2203.04206](https://arxiv.org/pdf/2203.04206) (PDF Table I, text-extracted)
- Speed: "up to 35.1 fps on the NVIDIA Jetson Nano and up to 144.5 fps on the NVIDIA Xavier NX" on NYU, and 23.7 / 102.9 fps on KITTI — [arXiv abstract](https://arxiv.org/abs/2203.04206). The per-row fps columns did not extract cleanly.

**Lite-Mono (CVPR 2023, older): not metric**
- Licence MIT. Variants lite-mono 3.1M, small 2.5M, tiny 2.2M, 8m 8.7M params. Self-supervised on KITTI (Monodepth2 data prep). The README states no NYU results — [Lite-Mono GitHub](https://github.com/noahzn/Lite-Mono)

**LMDepth (May 2025)**
- A Mamba-based lightweight depth network evaluated on NYUDv2 and KITTI and deployed INT8 on an embedded platform. The abstract gives no numbers, platform or code licence — [arXiv 2505.00980](https://arxiv.org/abs/2505.00980)

### Inferences
- Lite-Mono and other self-supervised monocular-video models are scale-ambiguous; KITTI evaluation conventionally median-scales them. They cannot serve as metric close-range sensors without an external scale source.
- FastDepth and GuideDepth output metres only for an NYU-like camera (Kinect v1 at 640x480). On the glasses camera they would need fine-tuning or a focal-ratio rescale, and their NYU δ1 of 0.77-0.84 is well below Metric3D ViT-S zero-shot (0.945). They suit a Hailo-accelerated coarse obstacle layer, not precise ranging.
- GuideDepth's missing licence means all rights are reserved by default, so it is unusable in a product without permission.

### Gaps
- No published Raspberry Pi 5 CPU timings for FastDepth or GuideDepth.
- LMDepth accuracy and speed numbers, and code availability.
- FastDepth AbsRel at its original 224x224 setting (only RMSE and δ1 are given).

## Q5. Hailo Model Zoo depth models, Hailo/Pi community results, and the Raspberry Pi AI Camera

### Takeaway
As of Hailo DFC v2.20 (Hailo-8/8L) and v5.5 (Hailo-10H), the official Hailo Model Zoo still ships only two depth models: fast_depth (NYU, metric for NYU's camera, weak) and scdepthv3 (NYU, self-supervised, which Hailo staff call "mainly relative"). There is no Depth Anything, Metric3D or UniDepth HEF in the zoo. The only off-the-shelf metric-calibrated monocular depth model shown running on a Pi 5 with Hailo is Ultralytics YOLO26n-depth (see Q6). The Raspberry Pi AI Camera (IMX500) has no depth model.

### Cited Findings
**Model Zoo tables (Dataflow Compiler v2.20.0 for Hailo-8/8L)**

| Model | Dataset | Input | Params | GOPs | Float / HW RMSE | Hailo-8L FPS (b1 / b8) | Hailo-8 FPS (b1 / b8) | Hailo-10H FPS (b1 / b8) |
|---|---|---|---|---|---|---|---|---|
| fast_depth | NYU | 224x224x3 | 1.35M | 0.74 | 0.6 / 0.61 | 1090 / 1090 | 2519 / 2526 | 2289 / 2289 |
| scdepthv3 | NYU | 256x320x3 | 14.8M | 10.7 | 0.48 / 0.48 | 144 / 355 | 929 / 929 | 737 / 737 |

Sources: [Hailo-8L](https://github.com/hailo-ai/hailo_model_zoo/blob/master/docs/public_models/HAILO8L/HAILO8L_depth_estimation.rst), [Hailo-8](https://github.com/hailo-ai/hailo_model_zoo/blob/master/docs/public_models/HAILO8/HAILO8_depth_estimation.rst), [Hailo-10H (DFC v5.5.0, measured on an i5-9400 host over PCIe Gen3 x4)](https://github.com/hailo-ai/hailo_model_zoo/blob/master/docs/public_models/HAILO10H/HAILO10H_depth_estimation.rst)

- Pretrained sources: fast_depth from dwofk/fast-depth (zoo build 2021-10-18); scdepthv3 from JiawangBian/sc_depth_pl (zoo build 2023-07-20). scdepthv3 is starred as used by hailo-apps — [Hailo-8L table](https://github.com/hailo-ai/hailo_model_zoo/blob/master/docs/public_models/HAILO8L/HAILO8L_depth_estimation.rst)
- Hailo Model Zoo repo licence: MIT ("The Hailo Model Zoo is released under the MIT license"). It says nothing about the licences of pretrained weights — [hailo_model_zoo](https://github.com/hailo-ai/hailo_model_zoo)

**scdepthv3 source**
- Licence GPL-3.0. Self-supervised learning "from video". V3 uses a LeReS pseudo-depth prior (DPT can be substituted). Models were trained on KITTI, NYUv2, DDAD, BONN and TUM — [sc_depth_pl GitHub](https://github.com/JiawangBian/sc_depth_pl)
- Hailo staff (8 Apr 2025): the scdepthv3 C++ example "mainly provides relative depth information" and lacks "precise metric-scale depth". The SCDepthv3 pipeline reportedly runs at 30 FPS on a Pi 5 with Hailo-8. Staff recommended stereo (StereoNet) for metric depth — [Hailo Community](https://community.hailo.ai/t/highly-accurate-model-for-estimating-depth-and-distance-in-space/13589)
- The hailo-rpi5-examples repo (which had depth.py) now describes itself as outdated and points to hailo-apps — [hailo-rpi5-examples](https://github.com/hailo-ai/hailo-rpi5-examples) (from a search-result summary; I did not open the repo page)

**Community ports**
- MiDaS v2.1 (relative) to Hailo-8 on a Pi 5: a user aiming for 30 FPS reported a HEF of about 20 MB (Nov 2025 to May 2026). No FPS was reported and no staff answered — [Hailo Community](https://community.hailo.ai/t/midas-to-hailo8-how-to-optimize-for-30fps-current-model-larger-than-model-zoo/18167)
- Metric3D to Hailo: an ONNX was shared with staff on 3 Nov 2025, with no compile result posted — [Hailo Community](https://community.hailo.ai/t/metric3d-depth-estimation-using-raspberry-pi-5-and-hailo-ai-kit-8/17952)
- Compiling HEFs requires the Hailo DFC on x86_64 Linux, not on the Pi. A forum post says DFC 5.3.0 dropped Hailo-8 from the CLI, so Hailo-8/8L need DFC 3.x — [Ultralytics Hailo docs](https://docs.ultralytics.com/integrations/hailo) (via search summary), [Hailo Community](https://community.hailo.ai/t/raspberyy-pi-5-hailo-8/19490)

**Raspberry Pi AI Camera (IMX500)**
- Official material lists MobileNet SSD detection, PoseNet, segmentation and classification. I found no depth model in the docs or in the imx500-models zoo snippets. Its about 8 MB of on-sensor memory must hold firmware, weights and working memory — [RPi AI Camera docs](https://raspberrypi.com/documentation/accessories/ai-camera.html), [RPi AI Camera product page](https://raspberrypi.com/products/ai-camera/), [Hackster review](https://hackster.io/news/raspberry-pi-s-ai-eye-hands-on-with-the-raspberry-pi-ai-camera-module-383fb34afcf7)
- Ultralytics lists IMX500 among its export formats, with a footnote that IMX export is documented for YOLOv8n/YOLO11n. It has not been shown for depth — [Ultralytics depth task docs](https://docs.ultralytics.com/tasks/depth/)

### Inferences
- The Hailo-8L FPS figures in the zoo were measured on a desktop host. A Pi 5's single PCIe lane will reduce throughput for heavier models, but even a several-fold drop leaves fast_depth and scdepthv3 far above 2 Hz.
- Hailo's scdepthv3 RMSE of 0.48 on NYU almost certainly involves per-image scale alignment, since the model is self-supervised and scale-ambiguous. Neither of the zoo's depth models is a drop-in metric close-range sensor for a different camera.
- The IMX500's roughly 8 MB budget and lack of a published depth model make it a poor fit for dense depth.

### Gaps
- No published Pi 5 + Hailo-8L end-to-end FPS for fast_depth or scdepthv3 (only zoo numbers and one staff-quoted 30 FPS figure for Hailo-8).
- No published successful HEF compile of any ViT-based metric model (Metric3D, UniDepth) on Hailo-8/8L.
- No published NYU AbsRel or δ1 for the Hailo builds (only RMSE).

## Q6. 2025-2026 lightweight metric depth for mobile/edge (Ultralytics YOLO26-depth, Qualcomm AI Hub, Google/Apple/MediaPipe, others)

### Takeaway
The most relevant new edge model is Ultralytics YOLO26-depth (released in v8.4.104 around 21 Jul 2026; blog 29 Jul 2026). It outputs metres and comes in n/s/m/l/x sizes from 6.3M to 57M params. It exports to ONNX, TFLite, NCNN and Hailo, and runs at 29.6 ms per frame on a Pi 5 with Hailo-8. Its "metric" output is a learned relative log-depth plus a single global scale, with no intrinsics input. Its headline NYU δ1 (0.882 for n) uses TTA plus per-image log-least-squares alignment; with median scale alignment it drops to 0.783 for n. The licence is AGPL-3.0 or a paid Enterprise licence. Qualcomm AI Hub has no non-Depth-Anything metric monocular model, and I found no Google, MediaPipe or Apple small metric depth release in scope.

### Cited Findings
**Ultralytics YOLO26-depth**
- Model table (input 768, NYU Eigen test, TTA plus log-least-squares alignment):

  | Model | δ1 | AbsRel | RMSE | CPU ONNX | T4 TensorRT10 | Params | FLOPs |
  |---|---|---|---|---|---|---|---|
  | YOLO26n-depth | 0.882 | 0.109 | 0.414 m | 272.0 ms | 2.7 ms | 6.3M | 46.9B |
  | YOLO26s-depth | 0.896 | 0.104 | 0.399 m | 393.7 ms | 3.8 ms | 13.2M | 68.0B |
  | YOLO26m-depth | 0.921 | 0.089 | 0.364 m | 621.5 ms | 6.0 ms | 23.3M | 130.4B |
  | YOLO26l-depth | 0.930 | 0.083 | 0.351 m | 821.9 ms | 7.7 ms | 27.7M | 157.0B |
  | YOLO26x-depth | 0.933 | 0.080 | 0.344 m | 1240.9 ms | 13.6 ms | 57.0M | 301.7B |

  CPU timings are ONNX Runtime fp32 on a 32-core Xeon (Skylake). Without TTA and with median (scale-only) alignment, δ1 is 0.783 / 0.793 / 0.840 / 0.853 / 0.860. YOLO26x-depth cross-dataset δ1: iBims-1 0.961, ETH3D 0.959, KITTI 0.942, Make3D 0.302 (no smaller-model or AbsRel numbers) — [Ultralytics depth task docs](https://docs.ultralytics.com/tasks/depth/)
- Output and scale: a dense (H, W) map in metres. The head learns a relative log-depth and applies `exp(a·log d + b)`. Scale comes from `model.calibrate()`, fine-tuning, or "the baked-in calibration in released checkpoints", which is a single global scale fit on the pretraining validation mix. Intrinsics are not a model input — [Ultralytics depth task docs](https://docs.ultralytics.com/tasks/depth/). `model.calibrate()` "fits a single global scale ... on around 100 labeled frames, in seconds" — [Ultralytics blog, 29 Jul 2026](https://www.ultralytics.com/blog/ultralytics-yolo26-now-supports-monocular-depth-estimation)
- Training data: "a broad multi-dataset mix (indoor + outdoor, ~2.19M images)", not itemised. NYU, KITTI, Hypersim, SUN RGB-D and ARKitScenes are provided as fine-tuning and validation configs — [Ultralytics depth task docs](https://docs.ultralytics.com/tasks/depth/), [LearnOpenCV, 15 Oct 2026](https://learnopencv.com/yolo26-depth-estimation-metric-monocular-depth-and-what-you-can-build-with-it/)
- Pi 5 + Hailo: yolo26n-depth on a Raspberry Pi 5 with AI HAT+ (Hailo-8) takes 29.6 ms per image excluding pre- and post-processing, versus 2133.4 ms for PyTorch on CPU (Pi CPU per context). δ1 was 0.8241 on Hailo versus 0.8535 in PyTorch, on a 4-image smoke test. In the Hailo-8L DFC emulator, INT8 δ1 is 0.770 with NYU calibration (98.3% retained) versus 0.518 with the default 4-image `depth8.yaml`. HEF sizes are 14.4 MB (Hailo-8L) and 5.7 MB (Hailo-10H), with input fixed at 768. The dense logit is compiled at higher precision and metric depth is rebuilt on the host — [Ultralytics Hailo docs](https://docs.ultralytics.com/integrations/hailo)
- Exports include ONNX, OpenVINO, TensorRT, CoreML, TFLite/LiteRT, Edge TPU, NCNN, MNN, RKNN, Qualcomm QNN, Hailo and others — [Ultralytics depth task docs](https://docs.ultralytics.com/tasks/depth/)
- Speed versus the current baseline: Ultralytics claims YOLO26-depth is "7.7× faster than Depth Anything V2 Small" and "under 10M parameters at nano" (vendor claim) — [Ultralytics blog](https://www.ultralytics.com/blog/ultralytics-yolo26-now-supports-monocular-depth-estimation). An independent Colab test measured about 32 ms (T4, PyTorch) and about 1.1 s (CPU) for nano, and the author cautions that "monocular metric depth is an inference, not a measurement" — [LearnOpenCV](https://learnopencv.com/yolo26-depth-estimation-metric-monocular-depth-and-what-you-can-build-with-it/)
- Release: v8.4.104, published 21 Jul 2026 — [Zenodo record](https://zenodo.org/records/15024565/latest) (from search snippet)
- Licence: the repo offers AGPL-3.0 or the Ultralytics Enterprise License. The README does not separately state the licence of the pretrained weights — [ultralytics GitHub](https://github.com/ultralytics/ultralytics)

**Qualcomm AI Hub**
- The Depth Estimation category holds CREStereo, Depth-Anything, Depth-Anything-V2, Depth-Anything-V3, Midas-V2, StereoNet and WAFT-Stereo. The repo is BSD-3-Clause, with no weights licence stated — [qualcomm/ai-hub-models](https://github.com/quic/ai-hub-models)
- Depth-Anything-V2 is listed at 518x518 with 24.7M params — [HF qualcomm/Depth-Anything-V2](https://huggingface.co/qualcomm/Depth-Anything-V2) (via search summary)
- No Metric3D, UniDepth or ZoeDepth model is listed — [qualcomm/ai-hub-models](https://github.com/quic/ai-hub-models)

**Other 2026 research**
- AsyncMDE (arXiv, 11 Mar 2026; v2 28 Jun 2026) pairs a frozen 97.5M-param foundation "slow path" run periodically with a 3.83M-param "fast path". It runs at 161 FPS on a Jetson AGX Orin with TensorRT and 237 FPS on an RTX 4090, and recovers "77% of the accuracy gap". The abstract does not say whether depth is metric, and no code link was found — [arXiv 2603.10438](https://arxiv.org/abs/2603.10438)

### Inferences
- YOLO26n/s-depth is the only candidate found that is metric by design, small (6-13M), Hailo-compiled with a published Pi 5 + Hailo-8 latency, and roughly 34 FPS on the NPU. It is the most practical NPU path to at least 2 Hz.
- Its scale is a single global calibration with no focal input. 4Sight should therefore run `model.calibrate()` on about 100 frames from the actual glasses camera with ground truth (for example a phone LiDAR, an RGB-D camera, or tape-measured targets in the 0.3-2 m band). This is cheap and directly targets the close-range bias.
- The headline NYU numbers are flattered by per-image alignment. The median-aligned n-model δ1 of 0.783 is closer to the true scale-agnostic quality, comparable to the NYU-only FastDepth and GuideDepth.
- On a Pi 5 CPU without an NPU, 768x768 is too slow: the docs' 2133 ms PyTorch figure is about 0.5 Hz. Lower input sizes and NCNN or ONNX int8 might reach about 2 Hz, but this has not been measured.
- AGPL-3.0 means any networked or distributed product must release source, or Ultralytics must be paid for an Enterprise licence. This matters if 4Sight becomes a product.
- The asynchronous pattern in AsyncMDE (heavy model at low rate, light model at high rate) could be reused on a Pi: for example, Metric3D-S or UniDepthV2-S on CPU every few seconds anchoring scale for a fast NPU model every frame. This is a design idea, not a published result for this hardware.

### Gaps
- YOLO26-depth zero-shot metric accuracy without per-image alignment on NYU or iBims-1 for the n/s models, and any close-range (0.3-2 m) breakdown.
- Whether the YOLO26-depth pretraining mix includes NYU, ScanNet, ARKitScenes or Hypersim (not itemised).
- Licence of the YOLO26-depth weights specifically (repo-level AGPL-3.0 / Enterprise assumed).
- I found no Google (MediaPipe/LiteRT), Apple (besides Depth Pro, out of scope) or ONNX Model Zoo small metric depth model released through Dec 2026. Searches turned up none, which does not prove none exist.
- LMDepth and other 2025-2026 academic lightweight models lack extractable NYU numbers or code status.

## Q7. Cross-model comparison for 4Sight close range (0.3-2 m, at least 2 Hz)

### Takeaway
No model here publishes 0.3-2 m accuracy, so every choice needs a local benchmark on the glasses camera. Accuracy plus intrinsics handling favour UniDepthV2-S (non-commercial) and Metric3D v2 ViT-S (BSD-2 code, unclear weights), but both are about 35-38M-param ViT-S models with no published CPU or Pi timings and probably below 2 Hz on a Pi 5 CPU. For at least 2 Hz on Pi 5 + Hailo, the realistic options are YOLO26n/s-depth (metric after camera-specific calibration, AGPL) or fast_depth/scdepthv3 (weak, NYU-camera or relative).

### Cited Findings

| Model | Params | Code licence | Weights licence | Real indoor RGB-D in training | Intrinsics | Indoor accuracy (source) | Measured speed | Export |
|---|---|---|---|---|---|---|---|---|
| Metric3D v2 ViT-S | 22M encoder (paper), about 151 MB fp32 ONNX | BSD-2-Clause ([repo](https://github.com/YvanYin/Metric3D)) | not stated ([HF](https://huggingface.co/JUGGHM/Metric3D)) | ScanNet, Taskonomy, Matterport3D, Replica, HM3D, DIML, Hypersim (synth); NYU test-only ([paper](https://arxiv.org/html/2404.15506v4)) | canonical camera fc=1000, focal input | NYU ZS AbsRel 0.084, δ1 0.945 ([paper supp. T1](https://arxiv.org/html/2404.15506v4)) | A100 11.6 fps ([paper](https://arxiv.org/html/2404.15506v4)); Pi 5 about 10 s, variant unknown ([forum](https://community.hailo.ai/t/metric3d-depth-estimation-using-raspberry-pi-5-and-hailo-ai-kit-8/17952)) | ONNX ([HF](https://huggingface.co/onnx-community/metric3d-vit-small)) |
| Metric3D ConvNeXt-L | 198M | BSD-2 | not stated | as above | as above | NYU ZS 0.083 / 0.944; iBims AbsRel 0.160 (label) ([paper](https://arxiv.org/html/2404.15506v4)) | A100 10.5 fps | ONNX export script |
| UniDepthV2-S | 34.18M | CC BY-NC 4.0 ([LICENSE](https://raw.githubusercontent.com/lpiccinelli-eth/UniDepth/main/LICENSE)) | no tag | ScanNet, ARKitScenes, Taskonomy (23 sets) | predicts camera; optional K | iBims δ1 86.6, ARel 13.5; SUN-RGBD 90.8 / 10.5 ([paper T.I](https://arxiv.org/html/2502.20110)) | A6000 23.0 ms at 0.5 MP | ONNX (README) |
| UniK3D-S | 35.4M ([HF](https://huggingface.co/lpiccinelli/unik3d-vits)) | CC BY-NC 4.0 | no tag | ScanNet, ScanNet++, ARKitScenes, Taskonomy | predicts camera (any model); optional camera | S.FoV δ1SSI 94.3, F_A 61.3 ([paper](https://arxiv.org/html/2503.16591)) | none found | none found |
| ZoeD-M12-N | 345M (BEiT-L) | MIT | MIT (HF port) | NYU fine-tune; M12 pretrain | none | NYU 0.075 / 0.955; iBims 0.169 / 0.658 ([paper](https://arxiv.org/html/2302.12288v1)) | none found | HF transformers |
| FastDepth | 1.3-1.35M | MIT | not stated | NYU only | none (NYU camera implicit) | NYU RMSE 0.604, δ1 0.771 ([repo](https://github.com/dwofk/fast-depth)) | TX2 CPU 37 ms; Hailo-8L 1090 FPS | HEF ([Hailo](https://github.com/hailo-ai/hailo_model_zoo/blob/master/docs/public_models/HAILO8L/HAILO8L_depth_estimation.rst)) |
| GuideDepth-S | 5.7M | none (no LICENSE) | none | NYU only | none | NYU 240x320 RMSE 0.514, rel 0.144, δ1 0.812 ([paper](https://arxiv.org/pdf/2203.04206)) | up to 35.1 fps Jetson Nano | TensorRT (torch2trt) |
| scdepthv3 (Hailo) | 14.8M | GPL-3.0 ([repo](https://github.com/JiawangBian/sc_depth_pl)); zoo MIT | not stated | NYU videos (self-supervised) | none; relative per Hailo staff | NYU RMSE 0.48 (Hailo, protocol unstated) | Hailo-8L 144 FPS; Pi 5 + Hailo-8 about 30 FPS ([forum](https://community.hailo.ai/t/highly-accurate-model-for-estimating-depth-and-distance-in-space/13589)) | HEF |
| YOLO26n-depth | 6.3M | AGPL-3.0 / Enterprise ([repo](https://github.com/ultralytics/ultralytics)) | not separately stated | about 2.19M-image mix, unnamed | none; global scale `calibrate()` | NYU δ1 0.882 (TTA + log-LS), 0.783 (median scale) ([docs](https://docs.ultralytics.com/tasks/depth/)) | Pi 5 + Hailo-8 29.6 ms; Xeon ONNX 272 ms at 768 ([docs](https://docs.ultralytics.com/integrations/hailo)) | ONNX, TFLite, NCNN, HEF, etc. |

### Inferences
- The overestimate pattern (0.5 m read as 2.3 m) is more consistent with a scale or focal mismatch, or a near-field data gap, than with random noise. Two fixes address it most directly. One is a model that takes the real intrinsics (Metric3D, UniDepthV2, UniK3D). The other is calibrating scale on the actual glasses camera (YOLO26-depth `calibrate()`, or a per-camera scale/shift fit on any relative model). This is a hypothesis to test, not a published finding.
- Suggested benchmark order for 4Sight, given licences: (1) Metric3D v2 ViT-S ONNX with the glasses' fx at reduced resolution on the laptop i7, checking ONNX against PyTorch parity; (2) YOLO26n/s-depth calibrated on about 100 glasses frames, on laptop CPU and on Pi 5 + Hailo; (3) UniDepthV2-S as a research-only accuracy ceiling for small models. Measure absolute error in 0.3-0.5, 0.5-1 and 1-2 m bins.
- For a Pi 5 CPU alone at 2 Hz, nothing above about 10M params at around 256x320 is likely to fit. FastDepth/GuideDepth-class models or YOLO26n-depth at reduced input are the only plausible CPU-only options, at a large accuracy cost.

### Gaps
- No source reports any of these models' error specifically in the 0.3-2 m band.
- No published laptop-CPU or Pi 5 CPU latency for Metric3D ViT-S, UniDepthV2-S or UniK3D-S at a stated resolution.
- Exact upstream weight licences for Metric3D, UniDepth/UniK3D and YOLO26-depth checkpoints.
