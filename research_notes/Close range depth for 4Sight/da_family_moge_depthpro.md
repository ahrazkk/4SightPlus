# Small monocular METRIC depth models: Depth Anything family, MoGe, Apple Depth Pro (close-range 0.3-2 m, smart-glasses lens), as of 2 Dec 2026

Scope note: Prompt Depth Anything is deliberately excluded (covered elsewhere). Current baseline in 4Sight = Depth Anything V2 Small, metric, indoor (Hypersim). Observed: person at ~0.5 m from a webcam reads 2.3 m; rendered 1.0 m reads ~1.96 m; fine at 2-4 m.

Important caveat for all accuracy numbers: different papers use different protocols (crop, depth cap, whether GT intrinsics are given, resolution, which checkpoint). The same model on NYUv2 can score delta1 0.93 in one paper and 0.95 in another. Compare numbers only inside one table. No source found reports errors binned by distance (e.g., 0.3-1 m vs 1-2 m); NYUv2/iBims-1 are whole-image averages over mostly 0.5-10 m indoor scenes.

---

## Q1. Depth Anything V2 metric (Hypersim indoor / VKITTI outdoor; Small/Base/Large) - the current model

### Takeaway
DA V2 metric models are DINOv2 + DPT heads fine-tuned ONLY on synthetic data (Hypersim indoor, Virtual KITTI 2 outdoor), with a fixed max depth (20 m indoor) and NO camera-intrinsics input or focal handling; Small is Apache-2.0 (confirmed on the HF card), Base/Large are CC-BY-NC-4.0 per the repo README. The only third-party zero-shot NYU number found for a DA V2 metric model (MoGe-2 paper, variant not stated, 335M params so probably ViT-L) is poor: Rel 16.4 / delta1 80.9, versus 92-97 for models trained on real indoor data with focal handling. No paper reports zero-shot NYU numbers for the Hypersim Small model specifically.

### Cited Findings
**Model list / params (released June 2024, older info)**
- Six metric checkpoints: Small 24.8M, Base 97.5M, Large 335.3M, each in an indoor (Hypersim) and outdoor (Virtual KITTI 2) version; files `depth_anything_v2_metric_hypersim_vits.pth` etc. — [DA V2 metric_depth README](https://github.com/DepthAnything/Depth-Anything-V2/tree/main/metric_depth)
- "We release smaller metric depth models" based on V2-Small and Base, dated 2024-06-22 — [DA V2 README](https://github.com/DepthAnything/Depth-Anything-V2)
- Repo recommends: "We recommend to first try our larger models (if computational cost is affordable) and the indoor version." — [metric_depth README](https://github.com/DepthAnything/Depth-Anything-V2/tree/main/metric_depth)

**Licences**
- Code: repo sidebar licence label "Apache-2.0 license" — [DA V2 repo](https://github.com/DepthAnything/Depth-Anything-V2)
- Weights (README, stated for model sizes, not separately for metric): "Depth-Anything-V2-Small model is under the Apache-2.0 license." / "Depth-Anything-V2-Base/Large/Giant models are under the CC-BY-NC-4.0 license." — [DA V2 README](https://github.com/DepthAnything/Depth-Anything-V2)
- Metric Hypersim Small HF card metadata: `License: apache-2.0` — [HF Depth-Anything-V2-Metric-Hypersim-Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Hypersim-Small)
- Metric VKITTI Small HF card metadata: `License: apache-2.0` — [HF Depth-Anything-V2-Metric-VKITTI-Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-VKITTI-Small); CONFLICT: LightlyTrain docs state the VKITTI metric variants are CC-BY-NC-SA-3.0 and the Hypersim Base/Large metric variants are CC-BY-NC-4.0, while `dav2-metric-small-hypersim` is Apache-2.0 — [LightlyTrain depth docs](https://docs.lightly.ai/train/stable/depth_estimation.html)
- The metric_depth README itself contains no licence statement — [metric_depth README](https://github.com/DepthAnything/Depth-Anything-V2/tree/main/metric_depth)

**Training data**
- Metric models: "fine-tune our pre-trained encoder on synthetic Hypersim / Virtual KITTI datasets" — [metric_depth README](https://github.com/DepthAnything/Depth-Anything-V2/tree/main/metric_depth)
- Underlying relative-depth encoder: teacher (DINOv2-G) trained purely on 5 synthetic sets (~595K images: BlendedMVS, Hypersim, IRS, TartanAir, Virtual KITTI 2); students trained only on ~62M pseudo-labelled real images (BDD100K, Google Landmarks, ImageNet-21K, LSUN, Objects365, Open Images V7, Places365, SA-1B) — [DA V2 paper](https://arxiv.org/html/2406.09414)
- So: NO real close-range indoor RGB-D (NYU, ScanNet/ScanNet++, ARKitScenes, Taskonomy) is used with metric labels; Hypersim is the only indoor metric supervision (synthetic) — derived from the two sources above.

**Metric output / intrinsics**
- `infer_image` returns "HxW depth map in meters"; `max_depth` default "20 for indoor model, 80 for outdoor model" — [metric_depth README](https://github.com/DepthAnything/Depth-Anything-V2/tree/main/metric_depth); same on [HF card](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Hypersim-Small)
- No camera intrinsics / focal handling is described in the README or the card (the point-cloud script exists, but intrinsics are not an input to the network) — [metric_depth README](https://github.com/DepthAnything/Depth-Anything-V2/tree/main/metric_depth)

**Accuracy**
- DA V2 paper metric results are IN-DOMAIN fine-tunes (train and test on NYU-D or KITTI), Table 4: NYU-D ViT-S delta1 0.961 / AbsRel 0.073 / RMSE 0.261; ViT-B 0.977 / 0.063 / 0.228; ViT-L 0.984 / 0.056 / 0.206 — [DA V2 paper, Table 4](https://arxiv.org/html/2406.09414). These are NOT the released Hypersim checkpoints.
- DA V2 paper gives no zero-shot quantitative results for the Hypersim/VKITTI models (only qualitative Fig. 15 vs ZoeDepth) — [DA V2 paper](https://arxiv.org/html/2406.09414)
- Zero-shot RELATIVE (affine-aligned) NYU-D for ViT-S: AbsRel 0.053, delta1 0.973 (Table 2) — [DA V2 paper](https://arxiv.org/html/2406.09414). Shows the encoder's relative structure is good; the metric failure is about scale.
- Third-party zero-shot metric (MoGe-2 paper, Table B.4, metric depth without GT intrinsics, Rel / delta1): "DA V2" NYUv2 16.4 / 80.9, iBims-1 11.1 / 91.7; 7-dataset average (Table 2) 29.9 / 56.6 — [MoGe-2 paper](https://arxiv.org/html/2507.02546). The excerpt does not say which DA V2 checkpoint (Hypersim vs VKITTI) was used; its runtime table lists DA V2 at 335M params (consistent with ViT-L).
- Depth Pro paper zero-shot delta1 (Table 1) for "DA v2": Sun-RGBD 72.4, Middlebury 37.2, ETH3D 36.3, Booster 59.5 — [Depth Pro paper](https://arxiv.org/html/2410.02073) (checkpoint size not stated in extract; some DA results greyed as not strictly zero-shot).
- MetricAnything Table 5 (point maps, no intrinsics given, AbsRel / delta1 %): "DAv2" iBims-1 11.1 / 91.7, DIODE 41.2 / 22.1, ETH3D 36.1 / 36.3 — [MetricAnything paper](https://arxiv.org/html/2601.22054) (appears to reuse MoGe-2 protocol numbers).

**Speed / export**
- Depth Pro paper runtime table: "Depth Anything v2" 335M, 518x518 native, 91.1 ms HD runtime on V100 — [Depth Pro paper, Table 5](https://arxiv.org/html/2410.02073)
- Community ports listed in README: Apple Core ML (V2-small), TensorRT (spacewalk01/depth-anything-tensorrt, zhujiajian98/Depth-Anythingv2-TensorRT-python), ONNX (fabio-sim/Depth-Anything-ONNX), Transformers.js, Android (shubham0204/Depth-Anything-Android, ncnn-android-depth_anything) — [DA V2 README](https://github.com/DepthAnything/Depth-Anything-V2). These are mainly relative-depth ports.
- LightlyTrain hosts `dinov2/dav2-metric-small-hypersim` with `export_onnx` / `export_tensorrt` (FP16), metric scaling done outside the graph — [LightlyTrain depth docs](https://docs.lightly.ai/train/stable/depth_estimation.html)

### Inferences
- The observed 0.5 m -> 2.3 m failure is consistent with the model design: no intrinsics input means scale is inferred from image content as if seen through Hypersim's render cameras, and Hypersim (synthetic interiors) is unlikely to contain many 0.3-1 m views of people/hands. A webcam whose FOV differs from the training camera will be mis-scaled systematically; this matters most where the scene content (a face/torso filling the frame) is ambiguous.
- Because the relative structure is strong (NYU affine-aligned delta1 0.973 for ViT-S), a cheap fix that keeps the current model is per-frame scale correction from any metric anchor (known object size, IMU/SLAM, a ToF point, or a metric teacher), but that is outside this note's scope.

### Gaps
- No published zero-shot NYU/iBims numbers for the Hypersim **Small** metric checkpoint specifically. MoGe-2's "DA V2" row is probably ViT-L, unconfirmed.
- HF cards for Metric-Hypersim-Base/Large were not opened; their CC-BY-NC-4.0 status rests on the main README and LightlyTrain docs.
- VKITTI licence conflict (HF tag Apache-2.0 vs LightlyTrain's CC-BY-NC-SA-3.0) unresolved.

---

## Q2. Depth Anything 3 (ByteDance Seed, Nov 2025 onward): all sizes, metric/mono variants, licences

### Takeaway
DA3 offers only ONE official monocular metric model, DA3METRIC-LARGE (0.35B, Apache-2.0), which needs the camera focal length (canonical-camera transform: metric = focal x output / 300) and was trained on real indoor RGB-D/LiDAR (Taskonomy, ScanNet++, ARKitScenes among 14 datasets); its NYUv2 zero-shot is delta1 0.963 / AbsRel 0.070 in the DA3 paper. DA3-SMALL and DA3-BASE are Apache-2.0 but output relative depth + rays/pose, not metric; there is no official small metric DA3 as of Dec 2026. A third party (Lightly) has distilled DA3-metric into ViT-S (24.7M), ViT-T+ (7.9M) and ViT-T (6.2M) metric students with published zero-shot NYU numbers (ViT-S delta1 0.912 / AbsRel 0.099), but their weight licence is unstated.

### Cited Findings
**Official model zoo (current repo, fetched 2 Dec 2026)**
- DA3NESTED-GIANT-LARGE-1.1: 1.40B, rel. depth + pose + GS + metric depth + sky seg, CC BY-NC 4.0 — [DA3 repo](https://github.com/ByteDance-Seed/Depth-Anything-3)
- DA3-GIANT-1.1: 1.15B, CC BY-NC 4.0; DA3-LARGE-1.1: 0.35B, CC BY-NC 4.0 (no metric) — [DA3 repo](https://github.com/ByteDance-Seed/Depth-Anything-3)
- DA3-BASE: 0.12B, Apache 2.0; DA3-SMALL: 0.08B, Apache 2.0; both rel. depth + pose est. + pose cond., NO metric depth — [DA3 repo](https://github.com/ByteDance-Seed/Depth-Anything-3)
- DA3METRIC-LARGE: 0.35B, rel. depth + metric depth + sky seg, Apache 2.0 — [DA3 repo](https://github.com/ByteDance-Seed/Depth-Anything-3); HF card tag `apache-2.0`, "0.35B" (model-size section shows "0.3B params") — [HF DA3METRIC-LARGE](https://huggingface.co/depth-anything/DA3METRIC-LARGE)
- DA3MONO-LARGE: 0.35B, rel. depth + sky seg (no metric), Apache 2.0 — [DA3 repo](https://github.com/ByteDance-Seed/Depth-Anything-3)
- "-1.1" checkpoints were "retrained after fixing a training bug; prefer these refreshed checkpoints" — [DA3 repo](https://github.com/ByteDance-Seed/Depth-Anything-3)
- Timeline: code/models released 14-11-2025; "New models and DA3-Streaming" 11-12-2025 — [DA3 repo](https://github.com/ByteDance-Seed/Depth-Anything-3)
- Param-count CONFLICT: paper Table 2 gives DA3-Small 0.03B, Base 0.11B, Large 0.36B, Giant 1.10B (and Section 7.1 gives Large 0.30B) vs repo's Small 0.08B / Base 0.12B / Large 0.35B — [DA3 paper](https://arxiv.org/html/2511.10647) vs [DA3 repo](https://github.com/ByteDance-Seed/Depth-Anything-3)

**Metric handling / intrinsics**
- "metric_depth = focal * net_output / 300", where focal is "typically the average of fx and fy from the camera intrinsic matrix K"; nested model output "is already in meters" — [DA3 repo FAQ](https://github.com/ByteDance-Seed/Depth-Anything-3)
- Training follows Metric3Dv2: GT depth rescaled by fc/f with canonical focal fc = 300 — [DA3 paper](https://arxiv.org/html/2511.10647)
- HF card: "Canonical metric depth; multiplying by focal length gives metric depth" — [HF DA3METRIC-LARGE](https://huggingface.co/depth-anything/DA3METRIC-LARGE)

**Training data**
- Repo: "All models are trained exclusively on public academic datasets" (no list) — [DA3 repo](https://github.com/ByteDance-Seed/Depth-Anything-3)
- Paper: main DA3 uses ScanNet++ (230 scenes, LiDAR), ARKitScenes (4,388 scenes, LiDAR), Hypersim (344 scenes); teacher trained on synthetic only (incl. Hypersim, Structured3D); DA3-Metric trained on 14 datasets including Taskonomy, ScanNet++, ARKitScenes; NYU and original ScanNet not listed — [DA3 paper](https://arxiv.org/html/2511.10647)

**Accuracy (DA3 paper Table 11, "Comparison with state-of-the-arts on metric depth estimation", delta1 / AbsRel)**
- NYUv2: DA3-metric 0.963 / 0.070; UniDepthv1 0.980 / 0.061; UniDepthv2 0.968 / 0.064; Metric3D v2 0.971 / 0.067; DepthPro 0.932 / 0.093 — [DA3 paper](https://arxiv.org/html/2511.10647)
- SUN-RGBD: DA3-metric 0.973 / 0.105 (best AbsRel); DIODE: DA3-metric 0.838 / 0.128 vs UniDepthv2 0.856 / 0.123; ETH3D: DA3-metric 0.917 / 0.104 (best) — [DA3 paper](https://arxiv.org/html/2511.10647)
- MoGe-2 and DA V2 metric are not in Table 11 — [DA3 paper](https://arxiv.org/html/2511.10647)
- Third-party, less favourable: MetricAnything Table 5 (point maps, no intrinsics given): DA3-Metric-Large iBims-1 27.6 / 43.5 (AbsRel % / delta1 %), DIODE 24.2 / 53.7, ETH3D 11.0 / 90.1 — [MetricAnything paper](https://arxiv.org/html/2601.22054). How focal was supplied to DA3-Metric in that no-intrinsics setting is not stated in the extract; the low iBims number likely reflects focal mis-specification, not necessarily the model.
- Relative-depth NYU delta1 (Table 10): mono-student 98.0 vs DA2 97.9 — [DA3 paper](https://arxiv.org/html/2511.10647)

**Speed**
- Table 8, A100, 504x336, per-image: DA3-Small 160.5 FPS, Base 126.5, Large 78.37, Giant 37.6 — [DA3 paper](https://arxiv.org/html/2511.10647)
- No CPU/Pi/Jetson/Hailo numbers from ByteDance; repo lists a community DA3-ROS2-CPP-TensorRT node, no official ONNX — [DA3 repo](https://github.com/ByteDance-Seed/Depth-Anything-3)

**Community exports (from search-result summaries; cards not opened by me)**
- ONNX of DA3METRIC-LARGE (with fp16 variant, Apache-2.0) at [Heliosoph/da3metric-large-onnx](https://huggingface.co/Heliosoph/da3metric-large-onnx); DA3-Small int8 ONNX (~37 MB, relative, ray head dropped) at [en970/depth-anything-v3-small-onnx](https://huggingface.co/en970/depth-anything-v3-small-onnx); exporter for DA3-SMALL/BASE at [zerochocobo/DepthAnything3_ONNX](https://huggingface.co/zerochocobo/DepthAnything3_ONNX). A Qualcomm AI Hub card exists for DA V3 — [qualcomm/Depth-Anything-V3](https://huggingface.co/qualcomm/Depth-Anything-V3/blob/main/README.md) (variant and latencies not checked).

**Lightly-distilled DA3 metric students (third party, LightlyTrain)**
- Models: `dinov2/dav3-metric-small` (DINOv2 ViT-S/14, 24.7M), `dinov3/dav3-metric-tiny-plus` (DINOv3 ViT-T+/16, 7.9M), `dinov3/dav3-metric-tiny` (DINOv3 ViT-T/16, 6.2M), distilled by Lightly from the large model; `dinov2/dav3-metric-large` is an "official port" — [LightlyTrain depth docs](https://docs.lightly.ai/train/stable/depth_estimation.html); "The ViT-S, ViT-TinyPlus, and ViT-Tiny models were distilled from the ViT-L model by the LightlyTrain team" — [lightly-train repo](https://github.com/lightly-ai/lightly-train)
- Zero-shot NYUv2 test (654 imgs, eigen crop, 0.1-10 m; NYU not used in training), delta1 / aligned delta1 / AbsRel / RMSE: large 0.950 / 0.948 / 0.078 / 0.339; small 0.912 / 0.938 / 0.099 / 0.377; tiny-plus 0.846 / 0.923 / 0.123 / 0.457; tiny 0.818 / 0.915 / 0.131 / 0.506 — [LightlyTrain depth docs](https://docs.lightly.ai/train/stable/depth_estimation.html)
- Speed (FP16 TensorRT, NVIDIA T4, relative models only): dav3-relative-small 504x504 9.17 ms; tiny 576x576 5.27 ms; tiny-plus 5.49 ms — [LightlyTrain depth docs](https://docs.lightly.ai/train/stable/depth_estimation.html)
- ONNX/TensorRT export supported (FP16); graph outputs raw depth (+ sky map), "metric scaling" left to caller — [LightlyTrain depth docs](https://docs.lightly.ai/train/stable/depth_estimation.html)
- Licence: LightlyTrain itself is AGPL-3.0 / commercial / free community licence (commercial plans "$5,000 to $10,000 per year"); no licence stated for the distilled DA3 weights — [lightly-train repo](https://github.com/lightly-ai/lightly-train); docs also do not state a DAv3 weight licence — [LightlyTrain depth docs](https://docs.lightly.ai/train/stable/depth_estimation.html)

### Inferences
- For glasses with a fixed, calibratable camera, DA3METRIC-LARGE's explicit focal input is a strength (scale tied to the real focal, fixing the FOV-mismatch failure mode of DA V2 metric), but at 0.35B it is ~14x the current model. The Lightly ViT-S metric student keeps that focal interface at the current model's size (24.7M) and reports NYU delta1 0.912; for comparison, DA V2 metric (probably L) got 80.9 in MoGe-2's table (different protocol).
- The gap between Lightly ViT-S delta1 0.912 and aligned delta1 0.938 suggests global scale error is a modest share of its NYU error.

### Gaps
- No official DA3 small/base metric checkpoint found as of Dec 2026.
- Licence of Lightly's distilled DA3 metric weights is unconfirmed (the teacher DA3METRIC-LARGE is Apache-2.0; DINOv3 backbones carry Meta's DINOv3 licence, not checked here).
- No close-range (0.3-2 m) or per-distance-bin results for any DA3 model.

---

## Q3. Video Depth Anything (VDA), metric versions

### Takeaway
Metric VDA exists in Small (28.4M), Base and Large; the metric models are trained on synthetic data only (Virtual KITTI + IRS), have no intrinsics input, and the Small metric version scores NYUv2 delta1 0.850, worse than MoGe-2-L / UniDepthV2-L / DepthPro in the same table. Small metric HF card is Apache-2.0.

### Cited Findings
- Models: VDA-Small / Base / Large 28.4M / 113.1M / 381.8M (relative); Metric-VDA-Small / Base / Large 28.4M / 113.1M / 381.8M — [VDA repo](https://github.com/DepthAnything/Video-Depth-Anything)
- Dates: metric Large 2025-04-25; ViT-S/B metric models 2025-08-28; streaming mode for metric models 2025-09-12 — [VDA repo](https://github.com/DepthAnything/Video-Depth-Anything)
- Licences: "Video-Depth-Anything-Small model is under the Apache-2.0 license." / "Video-Depth-Anything-Base/Large model is under the CC-BY-NC-4.0 license."; no licence stated for metric variants in README — [VDA repo](https://github.com/DepthAnything/Video-Depth-Anything); Metric-VDA-Small HF tag `apache-2.0` (card otherwise empty) — [HF Metric-Video-Depth-Anything-Small](https://huggingface.co/depth-anything/Metric-Video-Depth-Anything-Small)
- Training data: "metric depth models trained on Virtual KITTI and IRS datasets" — [VDA repo](https://github.com/DepthAnything/Video-Depth-Anything)
- Accuracy (release-notes table, delta1): NYUv2 VDA-S-Metric 0.850, VDA-B-Metric 0.883, VDA-L-Metric 0.908, MoGe-2-L 0.967, UniDepthV2-L 0.989, DepthPro 0.953; KITTI VDA-S-Metric 0.877; ScanNet TAE VDA-S-Metric 1.48 (lower better) vs MoGe-2-L 2.56, DepthPro 2.73 — [VDA repo](https://github.com/DepthAnything/Video-Depth-Anything)
- Speed (A100, input 1 x 32 x 518 x 518, i.e., a 32-frame clip; per-frame vs per-clip not specified): Small 9.1 ms FP32 / 7.5 ms FP16, VRAM 7.3 / 6.8 GB; Large 67 / 14 ms — [VDA repo](https://github.com/DepthAnything/Video-Depth-Anything)
- Streaming mode is training-free and caches temporal attention hidden states; the README notes a performance drop vs offline (relative-model ScanNet d1 0.926 -> 0.836) — [VDA repo](https://github.com/DepthAnything/Video-Depth-Anything)
- No ONNX/TensorRT export mentioned — [VDA repo](https://github.com/DepthAnything/Video-Depth-Anything)

### Inferences
- VDA-S-Metric's main benefit is temporal consistency (best-in-class TAE), not close-range scale; with synthetic-only metric supervision and no focal input it likely shares DA V2 metric's close-range failure mode. ~7 GB VRAM for a 32-frame clip makes the offline mode unsuitable for glasses; only the streaming mode is plausible.

### Gaps
- No iBims/DIODE numbers; no CPU/edge speeds; licence for Metric Base/Large not stated.

---

## Q4. MoGe, MoGe-2, MoGe-3 (Microsoft)

### Takeaway
MoGe-2 is the strongest small-ish candidate with a clean licence: ViT-S (35M), ViT-B (104M) and ViT-L (326M/331M) all output metric-scale point maps, estimate focal/FOV themselves (or accept a known horizontal FOV), are trained on 24 datasets including real indoor ARKitScenes, ScanNet++ and Taskonomy plus Hypersim, ship under MIT (code; HF tag MIT for weights), and have official ONNX exports for all three sizes. Published accuracy exists only for ViT-L: NYUv2 metric depth Rel 7.33 / delta1 96.1 (6.46 / 96.9 with GT intrinsics), iBims-1 13.6 / 83.0 (9.92 / 92.4 with GT intrinsics). No accuracy numbers for ViT-S were found.

### Cited Findings
**Variants / params / licence**
- MoGe-1 `Ruicheng/moge-vitl` 314M, no metric scale; MoGe-2 `moge-2-vitl` 326M, `moge-2-vitl-normal` 331M, `moge-2-vitb-normal` 104M, `moge-2-vits-normal` 35M, all metric; MoGe-3 `moge-3-vitl` 370M and `moge-3-vitg` 1.25B, metric + normal — [MoGe repo](https://github.com/microsoft/MoGe)
- Code licence: "MoGe code is released under the MIT license, except for DINOv2 code in `moge/model/modules/dinov2` ... released by Meta AI under the Apache 2.0 license." README states no separate weight licence — [MoGe repo](https://github.com/microsoft/MoGe)
- Weights: `moge-2-vits-normal` HF tag "License: mit" (README empty; base model `facebook/dinov2-small`) — [HF moge-2-vits-normal](https://huggingface.co/Ruicheng/moge-2-vits-normal)
- Papers: MoGe-1 CVPR'25 Oral (arXiv 2410.19115), MoGe-2 (arXiv 2507.02546, 2025), MoGe-3 (arXiv 2607.17967, 2026); MoGe-3 released 2026-08-18 — [MoGe repo](https://github.com/microsoft/MoGe)

**Intrinsics / metric mechanism**
- CLI `--fov_x`: "If camera parameters are known, set the horizontal field of view in degrees. Otherwise, MoGe will estimate it."; outputs normalized `intrinsics` (3x3) — [MoGe repo](https://github.com/microsoft/MoGe)
- Focal and shift recovered from the affine-invariant point map by a "simple and efficient optimization"; metric scale from a two-layer MLP on the DINOv2 CLS token (exp output), trained in log space; metric point map = scale x affine-invariant point map — [MoGe-2 paper](https://arxiv.org/html/2507.02546)

**Training data (MoGe-2 Table A.1)**
- 24 datasets (16 synthetic, 3 LiDAR, 5 SfM) including ARKitScenes (~449K frames, 8.3% weight, metric), ScanNet++ (~176K, 4.6%, metric), Taskonomy (3.6M, 14.1%, metric), Hypersim (~75K, 4.8%, metric), plus Argoverse2, Waymo, BlendedMVS, MegaDepth, IRS, TartanAir, MidAir, Structured3D; NYUv2 not in training — [MoGe-2 paper](https://arxiv.org/html/2507.02546)

**Accuracy (MoGe-2 paper; "Ours" = ViT-L 326M)**
- Table 2, 7-dataset metric average (NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER), Rel / delta1: point 8.19 / 93.6; depth 15.7 / 76.8; depth w/ GT cam 13.6 / 87.4. Baselines depth: UniDepth V2 21.3 / 75.3, Depth Pro 27.6 / 54.4, DA V2 29.9 / 56.6 — [MoGe-2 paper](https://arxiv.org/html/2507.02546)
- Table B.4 per-dataset (Rel / delta1): NYUv2 metric depth 7.33 / 96.1, w/ GT intrinsics 6.46 / 96.9, metric point map 4.44 / 98.3; iBims-1 metric depth 13.6 / 83.0, w/ GT intrinsics 9.92 / 92.4, metric point map 5.63 / 97.4 — [MoGe-2 paper](https://arxiv.org/html/2507.02546) (note: values extracted from a flattened HTML table; the fetch flagged column alignment as likely but not certain; verify against PDF)
- Same table, baselines on NYUv2 / iBims-1 depth without GT intrinsics: UniDepth V2 10.6 / 92.8 and 9.52 / 93.2; Depth Pro 10.7 / 91.9 and 15.9 / 81.5; DA V1 10.5 / 94.9 and 12.9 / 81.8; DA V2 16.4 / 80.9 and 11.1 / 91.7; Metric3D V2 (GT cam) 7.16 / 96.5 and 9.96 / 94.1 — [MoGe-2 paper](https://arxiv.org/html/2507.02546)
- Independent: VDA table gives MoGe-2-L NYUv2 delta1 0.967 but KITTI 0.415 — [VDA repo](https://github.com/DepthAnything/Video-Depth-Anything); MetricAnything Table 5 gives MoGe-2 iBims-1 13.6 / 83.0, DIODE 17.5 / 66.4 — [MetricAnything paper](https://arxiv.org/html/2601.22054)
- The paper reports only the ViT-L configuration; ablations use ViT-Base but no ViT-S results — [MoGe-2 paper](https://arxiv.org/html/2507.02546)

**Speed / export**
- README: "60ms latency per image (A100 or RTX3090, FP16, ViT-L)"; "Adjustable inference resolution" — [MoGe repo](https://github.com/microsoft/MoGe)
- Paper Table B.3 (A100, ViT-L 326M): 1200 tokens (484^2) 29 ms FP16 / 82 ms FP32, 0.96 / 1.7 GB; 2500 tokens 39 / 157 ms — [MoGe-2 paper](https://arxiv.org/html/2507.02546)
- Official ONNX (opset >= 14) for MoGe-2 ViT-L/B/S (`Ruicheng/moge-2-vit{l,b,s}-normal-onnx`, FP32); outputs `points`, `normal`, `mask`, `metric_scale`; "recovering focal and shift and reprojection" must be reimplemented outside the graph; static export fixed at 518x518 / 1800 tokens — [MoGe ONNX doc](https://github.com/microsoft/MoGe/blob/main/docs/onnx.md)

**MoGe-3 (new in 2026)**
- "Fine-Detail Monocular Geometry Estimation with Self-Guided Sparse Volumetric Refinement", submitted 20 Jul 2026; lifts a coarse point map to a sparse voxel shell refined by sparse convolutions; produces "metric-scale point maps" — [MoGe-3 arXiv](https://arxiv.org/abs/2607.17967)
- Smallest MoGe-3 is ViT-L 370M; "macOS is not supported: MoGe-3 depends on FlexGEMM" — [MoGe repo](https://github.com/microsoft/MoGe)

### Inferences
- MoGe-2 ViT-S (35M) is the closest drop-in to the current 24.8M model that has (a) real indoor metric supervision, (b) FOV estimation or known-FOV input, (c) a permissive licence, (d) official ONNX. Its accuracy at ViT-S is unknown; expect it to sit below the ViT-L numbers above.
- For glasses with a calibrated camera, passing `fov_x` is worthwhile: on iBims-1 (close-range indoor) the ViT-L Rel drops from 13.6 to 9.92 with GT intrinsics.
- MoGe-3 is not an edge candidate (>=370M, sparse-conv dependency).
- The focal/shift recovery post-process runs outside the ONNX graph, so the on-device pipeline needs that solver ported (small cost, but extra engineering).

### Gaps
- No published accuracy or speed for MoGe-2 ViT-S/ViT-B (paper and HF cards give none).
- Weight licence is only a HF metadata tag (MIT); README does not separately license weights.
- No CPU/Pi/Jetson/Hailo/Snapdragon timing for any MoGe model.

---

## Q5. Apple Depth Pro

### Takeaway
Depth Pro is accurate and has strong focal (FOV) estimation, and was trained with real indoor ScanNet and ARKitScenes, but it is large (504M per its paper, 952M per a later paper) with a fixed 1536x1536 input (~341 ms on a V100), and the weights on Hugging Face are under the research-only "Apple Machine Learning Research Model License Agreement", which excludes "use in any commercial product or service". Not a practical glasses candidate.

### Cited Findings
- Licence (code): GitHub LICENSE is an untitled Apple notice ("Copyright (C) 2024 Apple Inc. All Rights Reserved."), allowing use, modification and redistribution, with no patent grant ("no other rights or licenses, express or implied, are granted by Apple herein") — [ml-depth-pro LICENSE](https://raw.githubusercontent.com/apple/ml-depth-pro/main/LICENSE); README: "The model weights are released under the LICENSE terms." — [ml-depth-pro repo](https://github.com/apple/ml-depth-pro)
- Licence (weights on HF): tag `apple-amlr`; file text = "Apple Machine Learning Research Model License Agreement", grants rights "exclusively for Research Purposes" = "non-commercial scientific research and academic development activities", excluding "any commercial exploitation, product development or use in any commercial product or service" — [HF apple/DepthPro](https://huggingface.co/apple/DepthPro), [HF LICENSE](https://huggingface.co/apple/DepthPro/blob/main/LICENSE). CONFLICT with the GitHub README wording; the conservative reading for a product is research-only.
- Params: Depth Pro 504M, 4370 GFLOPs (HD), native 1536x1536, 341.3 ms HD runtime on V100 (Table 5) — [Depth Pro paper](https://arxiv.org/html/2410.02073); CONFLICT: MetricAnything Table 13 lists DepthPro at 952M params, 8848.5 GFLOPs, 246 ms FP32 on H200 — [MetricAnything paper](https://arxiv.org/html/2601.22054) (the difference may be whether the separate FOV-network encoder is counted; not confirmed)
- Speed claim: "2.25-megapixel depth map in 0.3 seconds on a standard GPU" — [ml-depth-pro repo](https://github.com/apple/ml-depth-pro)
- Backbone: ViT-L DINOv2 for image and patch encoders (Appendix B.2 / Table 9) — [Depth Pro paper](https://arxiv.org/html/2410.02073)
- Training data (Table 15): 21 training sets incl. ARKitScenes, ScanNet, Hypersim, DIML (indoor), SmartPortraits, IRS, TartanAir, VirtualKITTI2, etc.; NYUv2 is test-only; Taskonomy not mentioned — [Depth Pro paper](https://arxiv.org/html/2410.02073)
- Intrinsics: FOV head predicts horizontal angular FOV from frozen depth features + a separate ViT; optional `f_px` input to `model.infer` — [Depth Pro paper](https://arxiv.org/html/2410.02073), [ml-depth-pro repo](https://github.com/apple/ml-depth-pro)
- Focal accuracy (Table 3, % images with focal error < 25% / < 50%): e.g., DDDP 66.9 / 85.8, FiveK 74.2 / 92.4, RAISE 84.2 / 96.4 — [Depth Pro paper](https://arxiv.org/html/2410.02073)
- Metric accuracy: Table 1 delta1 zero-shot: Sun-RGBD 89.0, Middlebury 60.5, Booster 46.6, ETH3D 41.5 — [Depth Pro paper](https://arxiv.org/html/2410.02073); NYUv2 in other papers: delta1 0.932 / AbsRel 0.093 — [DA3 paper Table 11](https://arxiv.org/html/2511.10647); Rel 10.7 / delta1 91.9, iBims-1 15.9 / 81.5 — [MoGe-2 paper Table B.4](https://arxiv.org/html/2507.02546); NYUv2 delta1 0.953 — [VDA repo](https://github.com/DepthAnything/Video-Depth-Anything); Depth Pro paper's own controlled experiment (Table 9): NYUv2 delta1 96.1, iBims delta1 91.3 — [Depth Pro paper](https://arxiv.org/html/2410.02073)
- Repo checkpoint is a retrained reference: "close to the model reported in the paper but does not match it exactly" — [ml-depth-pro repo](https://github.com/apple/ml-depth-pro)
- No ONNX/CoreML export mentioned; no CPU/mobile timing in paper — [ml-depth-pro repo](https://github.com/apple/ml-depth-pro), [Depth Pro paper](https://arxiv.org/html/2410.02073)

### Inferences
- Depth Pro is useful at most as an offline teacher / reference for evaluating close-range errors, and even that use should respect the research-only weight terms.

### Gaps
- Which licence actually governs the checkpoint fetched by `get_pretrained_models.sh` (GitHub path) vs the HF copy is not resolved by Apple's text.
- The parameter-count discrepancy (504M vs 952M) is not explained in either source.

---

## Q6. Newer (2025-2026) small metric depth models in or near this family

### Takeaway
As of Dec 2026, the only SMALL (<=35M) metric models found with published zero-shot indoor numbers are Lightly's distilled DA3-metric students (ViT-S 24.7M, ViT-T+ 7.9M, ViT-T 6.2M; licence unstated) and, without published small-size numbers, MoGe-2 ViT-S (35M, MIT) and UniDepthV2-S (CC BY-NC 4.0). The 2026 research models found (MetricAnything, MoGe-3) are all >=326M. AnyDepth and DepthART (2026) target tiny DINOv3 models but are relative (affine-invariant), not metric.

### Cited Findings
- Lightly DA3 metric students and NYU numbers: see Q2 — [LightlyTrain depth docs](https://docs.lightly.ai/train/stable/depth_estimation.html)
- UniDepthV2: ViT-S (`unidepth-v2-vits14`), ViT-B, ViT-L; released 28.02.2025; licence "Creatives Common BY-NC 4.0" (README, no separate weight licence); intrinsics optional (3x3 K or camera classes e.g. Pinhole, Fisheye624); README results table NYUv2 delta1 98.8, IBims-1 94.5 for "UniDepthV2" (size not stated); "ONNX support" stated without details — [UniDepth repo](https://github.com/lpiccinelli-eth/UniDepth)
- MetricAnything (Li Auto; arXiv 2601.22054 v2, 3 Jul 2026): teacher 993M, Student-DepthMap 877M, Student-PointMap 326M (fine-tuned from MoGe-2); ~20M image-depth pairs from >10,000 camera models; Table 5 (no intrinsics) iBims-1 11.3 / 86.6, DIODE 13.9 / 79.8, ETH3D 10.8 / 90.2 (AbsRel % / delta1 %); licence not stated in visible text; project page https://metric-anything.github.io/metric-anything-io/ — [MetricAnything paper](https://arxiv.org/html/2601.22054)
- MoGe-3 (Jul/Aug 2026): smallest 370M — [MoGe repo](https://github.com/microsoft/MoGe)
- AnyDepth (arXiv 2601.02760, Jan 2026) uses DINOv3 with a compact decoder but is relative/affine-invariant; DepthART (arXiv 2607.17099) targets tiny models, results affine-invariant — per search-result summaries of [AnyDepth](https://arxiv.org/abs/2601.02760v1) and [DepthART](https://arxiv.org/pdf/2607.17099) (papers not opened by me)

### Inferences
- If the licence of Lightly's DA3-metric-small can be clarified (or the distillation reproduced from the Apache-2.0 DA3METRIC-LARGE teacher on our own data), it is the closest architectural successor to the current model: same ViT-S size, focal-aware metric output, real indoor supervision inherited from the teacher.
- Distilling DA3METRIC-LARGE or MoGe-2-L into a ViT-S student on close-range glasses-style imagery is a plausible in-house route; both teachers are permissively licensed (Apache-2.0 / MIT).

### Gaps
- No licence found for Lightly DA3 distilled weights; DINOv3 backbone licence not checked.
- UniDepthV2-S accuracy and params not given in README.
- I did not find any 2026 ByteDance "small metric" Depth Anything release.

---

## Q7. Edge speed (CPU, Raspberry Pi 5, Jetson, Hailo, Snapdragon) and ONNX/TFLite availability

### Takeaway
Hard edge numbers exist mainly for DA V2 Small RELATIVE (same ViT-S + DPT architecture as the metric Small): ~16-31 ms on recent Snapdragon NPUs at 518x518 (Qualcomm AI Hub, TFLite float), ~66 ms on QCS8450, and ~15 FPS at 224x224 on Raspberry Pi CM5 + Hailo-8 (67 FPS on Hailo-10H). No reliable Raspberry Pi 5 CPU or Jetson numbers for any of these models were found. Official ONNX exists for MoGe-2 (S/B/L); DA3 has only community ONNX; DA V2 has community ONNX/TensorRT/Core ML; Depth Pro has none official.

### Cited Findings
- Qualcomm AI Hub, DA V2 Small (checkpoint "DepthAnything_V2_Small"; relative vs metric not stated; Qualcomm repo tag MIT), 518x518, NPU: TFLite float Snapdragon 8 Gen 3 30.652 ms, 8 Elite 20.799 ms, 8 Gen 1 66.097 ms, QCS8450 66.097 ms; ONNX w8a16 Snapdragon 8 Gen 3 19.293 ms, QCS6490 85.392 ms, Snapdragon 7 Gen 4 34.029 ms — [HF qualcomm/Depth-Anything-V2](https://huggingface.co/qualcomm/Depth-Anything-V2)
- Search summaries of AI Hub job pages describe an "XR2 Gen 2 (QCS8450 proxy)" device at 119-191 ms — not opened, unverified — e.g., [AI Hub job](https://aihub.qualcomm.com/jobs/jgnmnk6mp)
- Seeed SenseCraft: Depth-Anything-V2-ViTS (relative), 224x224, HailoRT, batch 1: 14.94 FPS on Raspberry Pi CM5 + Hailo-8, 67.39 FPS on CM5 + Hailo-10H — [Seeed SenseCraft model page](https://sensecraft.seeed.cc/ai-lab/en/models/depth_anything_v2_vits)
- DA3 paper speeds are A100 only (Small 160.5 FPS at 504x336) — [DA3 paper](https://arxiv.org/html/2511.10647); Lightly T4 TensorRT FP16 for DA3-relative small 9.17 ms at 504x504 — [LightlyTrain depth docs](https://docs.lightly.ai/train/stable/depth_estimation.html)
- MoGe-2 ONNX (S/B/L, FP32, opset 14) official — [MoGe ONNX doc](https://github.com/microsoft/MoGe/blob/main/docs/onnx.md)
- Apple Core ML DA V2 small and community ONNX/TensorRT/Android ports listed — [DA V2 README](https://github.com/DepthAnything/Depth-Anything-V2)

### Inferences
- DA3-metric-small (Lightly) and MoGe-2 ViT-S share the ViT-S backbone cost profile with DA V2 Small; MoGe-2 ViT-S adds a point-map head, normal head and the focal/shift solve, so expect somewhat higher latency, but no measurement exists.
- A Hailo-8 at 224x224 (15 FPS) implies low resolution; close-range accuracy at 224 px is untested.

### Gaps
- No Raspberry Pi 5 CPU, Jetson (Orin Nano etc.), or Snapdragon AR1 numbers found for any metric variant.
- Whether Qualcomm's DA V2 Small is the relative model (very likely, given the checkpoint name) is not stated on the card.

---

## Q8. Cross-model close-range evidence: does real indoor RGB-D data and focal handling help?

### Takeaway
Across independent tables, models trained with real indoor metric data (ARKitScenes, ScanNet/ScanNet++, Taskonomy) and with explicit focal handling (MoGe-2, DA3-metric, UniDepthV2, Depth Pro, Metric3D v2) reach NYUv2 zero-shot delta1 of ~0.92-0.97, while synthetic-only metric models without focal handling (DA V2 metric, VDA-metric) sit around 0.81-0.88 (DA V2 metric 80.9 in MoGe-2's table; VDA-S-Metric 0.850). Supplying true intrinsics consistently helps further (MoGe-2 iBims-1 Rel 13.6 -> 9.92; UniDepthV2 NYU 10.6 -> 7.81).

### Cited Findings
- MoGe-2 Table B.4, NYUv2 metric depth delta1 without GT cam: MoGe-2-L 96.1, UniDepth V1 97.6, UniDepth V2 92.8, Depth Pro 91.9, DA V1 94.9, DA V2 80.9; with GT cam: MoGe-2-L 96.9, UniDepth V2 96.0, Metric3D V2 96.5 — [MoGe-2 paper](https://arxiv.org/html/2507.02546)
- MoGe-2 Table B.4, iBims-1 metric depth delta1 without GT cam: MoGe-2-L 83.0, UniDepth V2 93.2, Depth Pro 81.5, DA V2 91.7; with GT cam: MoGe-2-L 92.4, UniDepth V2 95.5, Metric3D V2 94.1 — [MoGe-2 paper](https://arxiv.org/html/2507.02546)
- DA3 Table 11 NYUv2 delta1: DA3-metric 0.963, UniDepthv2 0.968, Metric3D v2 0.971, DepthPro 0.932 — [DA3 paper](https://arxiv.org/html/2511.10647)
- VDA release table NYUv2 delta1: VDA-S/B/L-Metric 0.850 / 0.883 / 0.908 vs MoGe-2-L 0.967, UniDepthV2-L 0.989, DepthPro 0.953 — [VDA repo](https://github.com/DepthAnything/Video-Depth-Anything)
- Lightly zero-shot NYUv2 delta1: DA3-metric large 0.950, small (24.7M) 0.912, tiny-plus 0.846, tiny 0.818 — [LightlyTrain depth docs](https://docs.lightly.ai/train/stable/depth_estimation.html)

### Inferences
- The evidence supports switching from a synthetic-only, intrinsics-blind metric model to one with real indoor training and a focal input/estimate. At small size, the candidates are MoGe-2 ViT-S (MIT, ONNX, focal estimate or fov_x input; unbenchmarked at S) and a DA3-metric ViT-S student (focal input; NYU delta1 0.912 published by Lightly; weight licence unclear).
- iBims-1 ranks models differently from NYUv2 (DA V2 does relatively well on iBims, MoGe-2-L without intrinsics relatively worse), so a single benchmark is not a reliable proxy for 0.3-2 m performance; an in-house close-range test set (webcam/glasses camera, 0.3-2 m, people and hand-held objects) is the decisive measurement.

### Gaps
- No source reports accuracy binned by distance or specifically in 0.3-2 m. NYUv2/iBims-1 averages include many 2-6 m pixels.
- No source evaluates any of these models on egocentric/head-mounted close-range imagery.
