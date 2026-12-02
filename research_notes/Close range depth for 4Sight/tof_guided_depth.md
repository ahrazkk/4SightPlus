# ToF-guided dense metric depth: RGB + very sparse / low-res ToF (8x8 VL53L5CX / VL53L8CX) for assistive smart glasses (status as of 2 Dec 2026)

Conventions used below: "REL"/"AbsRel" = mean absolute relative error (some papers report it as a fraction, e.g. 0.021, others as a percentage, e.g. 2.1; noted per row). RMSE/MAE are in metres unless the source states otherwise. Results from different papers use different protocols, so compare them only within the same table. Licences marked "GitHub API" come from the `license` field of `api.github.com/repos/<repo>`, checked 2 Dec 2026. A GitHub value of "None" means the repo has no licence file, so by default no reuse rights are granted. Older items are dated in brackets.

Sensor facts used throughout:
- VL53L5CX (datasheet DS13754 Rev 13, Sept 2024): 4x4 or 8x8 zones, "up to 400 cm" ranging (2–400 cm per zone), 940 nm VCSEL, "up to 60 Hz" sample rate; the 8x8 characterisation tables are measured at 15 Hz, 4x4 at 30 Hz — [ST VL53L5CX datasheet](https://www.st.com/resource/en/datasheet/vl53l5cx.pdf)
- Detection volume is 45° horizontal x 45° vertical, 65° diagonal; the collector exclusion zone is 55.5° x 61° (82° diagonal) — [ST VL53L5CX datasheet](https://www.st.com/resource/en/datasheet/vl53l5cx.pdf). The DELTAR paper (2022) describes it as "63° diagonal", probably from an older datasheet revision — [DELTAR](https://arxiv.org/html/2209.13362v1)
- The sensor does "multitarget detection and distance measurement in each zone" with on-chip "histogram processing", and has a per-zone motion indicator — [ST VL53L5CX datasheet](https://www.st.com/resource/en/datasheet/vl53l5cx.pdf)
- 8x8 at 15 Hz, maximum range: the table gives typical 3500 mm in the dark (white 88% target), falling to about 1100 mm or less under 5 klx ambient light. The extracted table layout is ambiguous about which value belongs to which zone/target — [ST VL53L5CX datasheet](https://www.st.com/resource/en/datasheet/vl53l5cx.pdf)
- Range accuracy, 8x8 at 15 Hz, 201–4000 mm: ±5% in the dark; ±8% (white) or ±11% (grey) under 5 klx. From 20–200 mm: ±15 mm — [ST VL53L5CX datasheet](https://www.st.com/resource/en/datasheet/vl53l5cx.pdf)
- VL53L8CX (datasheet Rev 12, July 2025, per search-result snippet; not opened in full): 64 zones, ranging up to 400 cm, multi-target per zone, better under ambient light at lower power — [ST VL53L8CX datasheet](https://www.st.com/resource/en/datasheet/vl53l8cx.pdf)
- Per DELTAR, "each zone's histogram of returned photons is fitted with a Gaussian", so only the mean and variance are output (to reduce bandwidth and energy). Power is about 200 mW, versus about 4 W for Apple's LiDAR — [DELTAR](https://arxiv.org/html/2209.13362v1)

## 1. Prompt Depth Anything (Lin et al., CVPR 2025; PromptDA++ revision Feb 2026): how it uses low-res LiDAR, size, licence, sparsity, speed

### Takeaway
PromptDA injects a dense, low-res metric depth map (iPhone LiDAR, 192x256) into Depth Anything's DPT decoder at several scales. The smallest model is ViT-S (25.1M params). Code and both published Hugging Face weight cards are Apache-2.0. It is very fast on GPU (80 FPS for ViT-S at 768x1024 on an A100). However, it was built for dense low-res prompts, not sparse points. Given 100 random points it degrades badly (NYU AbsRel ≈17% vs ≈2% for Prior Depth Anything). On the real 8x8 ZJU-L5 data it lands mid-pack, behind dedicated L5 methods. The 2026 "PromptDA++" revision adds pattern-agnostic point-token prompting, but it was only evaluated at 1,200–1,500 points.

### Cited Findings
- **Fusion design.** The low-res LiDAR map is bilinearly resized to each DPT decoder scale. Each copy passes through a shallow 2-layer 3x3 conv net and a zero-initialised conv, then is added to the decoder features. Overhead: 1.789 vs 1.691 TFLOPs at 756x1008 (the paper says "5.7%") — [PromptDA paper](https://arxiv.org/html/2412.14015)
- **Training data.** Synthetic LiDAR on HyperSim: GT downsampled to 192x256, sampled on a distorted grid (stride 7), and KNN-interpolated with RGB similarity, to avoid learning pure super-resolution. Real data: ScanNet++ with Zip-NeRF pseudo-GT and an edge-aware loss (λ = 0.5) — [PromptDA paper](https://arxiv.org/html/2412.14015)
- **Prompt resolutions tested.** Trained on 192x256 (ARKit4). The appendix reports generalisation to 240x320 (ARKit6) and 144x256. The visible text has no ablation on prompt density — [PromptDA paper](https://arxiv.org/html/2412.14015)
- **Variants.** Prompt-Depth-Anything-Large 340M; -Small 25.1M; -Small-Transparent 25.1M (fine-tuned 10K steps on the HAMMER dataset). No Base variant is listed — [PromptDA GitHub](https://github.com/DepthAnything/PromptDA)
- **Licences.** Code Apache-2.0 — [GitHub API / PromptDA repo](https://github.com/DepthAnything/PromptDA). The `prompt-depth-anything-vits` HF card says "License: apache-2.0" — [HF vits](https://huggingface.co/depth-anything/prompt-depth-anything-vits). The `prompt-depth-anything-vitl` card also says apache-2.0 — [HF vitl](https://huggingface.co/depth-anything/prompt-depth-anything-vitl). The GitHub README itself states no weight licence — [PromptDA GitHub](https://github.com/DepthAnything/PromptDA)
- **Speed (A100).** ViT-L: 20.4 FPS at 768x1024 and 2.0 FPS at 2160x3840. ViT-S: "80.0 and 10.3 FPS" at the corresponding resolutions — [PromptDA paper](https://arxiv.org/html/2412.14015)
- **Stated limitations.** Noisy iPhone LiDAR at long range, and LiDAR temporal flicker causing "flickering depth prediction" — [PromptDA paper](https://arxiv.org/html/2412.14015)
- **Sparse random points (100 pts, "Extreme", AbsRel in %).** On NYUv2, PromptDA scores 16.96 vs PriorDA 1.97, Marigold-DC 2.13 and OMNI-DC 2.63. On ScanNet: 15.18 vs 2.04 (PriorDA). The same table shows NYU SfM-pattern 18.68 and 8-line-LiDAR 17.59 — [Prior Depth Anything paper](https://arxiv.org/html/2505.10565)
- **Low-res (dense) prompts, AbsRel % at x8 / x16 downsampling.** NYUv2: PromptDA 1.61 / 1.75 vs PriorDA 1.72 / 2.73. KITTI: 3.92 / 4.95 vs 4.65 / 8.24. So PromptDA is strong when the prompt is a dense low-res grid — [Prior Depth Anything paper](https://arxiv.org/html/2505.10565)
- **500 random NYU points (MAE / RMSE).** PromptDA 0.110 / 0.233, vs Marigold-DC 0.048 / 0.124 (with ensemble) and VPP4DC 0.077 / 0.247 — [Marigold-DC paper](https://arxiv.org/html/2412.13389)
- **Sparse input needs pre-filling.** A 2026 dToF paper states "PromptDA does not natively support sparse depth", so for its evaluation they flood-fill after nearest-neighbour downsampling — [Kim et al. 2026, arXiv 2608.04737](https://arxiv.org/pdf/2608.04737)
- **ZJU-L5 (real 8x8 VL53L5CX), DEPTHOR++ protocol.** PromptDA δ1 0.885, REL 0.096, RMSE 0.444, vs DEPTHOR++ Large 0.933 / 0.075 / 0.350, CFPNet 0.883 / 0.103 / 0.431 and DELTAR 0.853 / 0.123 / 0.436 — [DEPTHOR++](https://arxiv.org/html/2509.26498v1)
- **ZJU-L5, zero-shot protocol (Rel % / δ<1.025 %).** PromptDA ViT-S 13.25 / 29.4; PromptDA ViT-L 12.8 / 30.1; Kim et al. ViT-S 11.13 / 32.3 — [Kim et al. 2026](https://arxiv.org/pdf/2608.04737). Caveat: I reconstructed this table's row alignment from scrambled PDF text, as explained in Section 4.
- **PromptDA++ (arXiv v3, Feb 2026).** Valid depth pixels become (u, v, d) tokens via an MLP and attend with the image tokens ("pattern-agnostic prompting"). Completion was tested with 1,500 random points: NYU 0.890 / 0.027 vs PriorDA 1.218 / 0.036, OMNI-DC 2.164 / 0.061 and Marigold-DC 1.250 / 0.036 (columns not clearly labelled in the extracted text). Speed in the same table: 42.02 FPS vs PriorDA 28.57, OMNI-DC 7.77 and Marigold-DC 0.05. The completion model with ViT-L runs at 18.2 FPS at 768x1024. The text has no test at 8x8 or about 100 points — [PromptDA++ v3](https://arxiv.org/html/2412.14015v3)
- **PromptDA++ release status.** The README says "PromptDA++ paper is available. Code and models will be released." — [PromptDA GitHub](https://github.com/DepthAnything/PromptDA)

### Inferences
- An 8x8 L5 grid upsampled to image size is, in form, a very-low-res dense prompt, which is closer to PromptDA's training than random points. But it is roughly 768x fewer samples than 192x256. On a 480x640 image it means about x60–x80 downsampling, versus the largest tested factor of x16. It also covers only the ToF's 45° cone, not the whole image. Off-the-shelf PromptDA should therefore be expected to perform like its ZJU-L5 numbers (REL ≈0.10, RMSE ≈0.44 m), not like its iPhone numbers.
- The ViT-S weights are Apache-2.0 and the prompt branch is only a few convs. Fine-tuning PromptDA-S on simulated 8x8 L5 prompts (the DELTAR/CFPNet NYU-sim recipe, or the DEPTHOR Hypersim recipe) is a licence-clean route to a small, fast model.

### Gaps
- No published PromptDA or PromptDA++ result at exactly 8x8 or 64 points was found.
- No CPU or Raspberry Pi timing for PromptDA was found.
- PromptDA++ weights/licence: README says "will be released"; release was not confirmed as of this check.

## 2. Zero-shot / sparsity-robust depth completion (OMNI-DC, Marigold-DC, DepthPrompting, test-time prompt tuning, SPNet, G2-MonoDepth, VPP4DC, CompletionFormer, BP-Net, 2025–2026 methods): behaviour at 5–200 points, size, speed, licence

### Takeaway
Classic NYU-trained completion networks (CompletionFormer, BP-Net) collapse below about 200 points: RMSE goes from about 0.13 m at 200 points to 0.41–0.43 m at 100 and 0.6–0.7 m at 50. Foundation-prior methods degrade gracefully. The best published zero-shot results at ≤100 points come from Prior Depth Anything (PriorDA; 100 pts NYU AbsRel ≈2.0%), OMNI-DC v1.1 (50 pts NYU REL 0.029; 5 pts 0.070), Marigold-DC, and the 2026 dToF model of Kim et al. (best average at 100 points). DepthPrompting (NYU-trained) is unusually robust at 5 points. Marigold-DC (≈1.3B params, seconds to tens of seconds per frame on an A100) and OMNI-DC (85M, 0.1–0.6 s on an A100) are GPU-only. PriorDA's ViT-S fine stage and DEPTHOR-class models are the smallest.

### Cited Findings
**NYUv2 at low sparsity, RMSE / REL (fraction), from the OMNI-DC paper's zero-shot table** — [OMNI-DC paper](https://arxiv.org/html/2411.19278)

| Method (training) | 200 pts | 100 pts | 50 pts | 5 pts |
|---|---|---|---|---|
| CompletionFormer (NYU) | 0.141 / 0.021 | 0.429 / 0.092 | 0.707 / 0.181 | 1.141 / 0.307 |
| BP-Net (NYU) | 0.132 / 0.021 | 0.414 / 0.090 | 0.609 / 0.157 | 0.869 / 0.294 |
| DepthPrompting (NYU) | 0.144 / 0.023 | 0.178 / 0.031 | 0.213 / 0.043 | 0.380 / 0.095 |
| OGNI-DC (NYU) | 0.124 / 0.018 | 0.157 / 0.025 | 0.207 / 0.038 | 0.633 / 0.171 |
| Depth Pro (zero-shot, no sparse input used) | 0.266 / 0.062 | 0.266 / 0.062 | 0.266 / 0.062 | 0.266 / 0.062 |
| DA-v2 + global scale/shift fit (zero-shot) | 0.309 / 0.061 | 0.314 / 0.062 | 0.330 / 0.063 | 0.814 / 0.136 |
| Marigold + global scale/shift fit (zero-shot) | 0.428 / 0.116 | 0.431 / 0.117 | 0.436 / 0.118 | 0.545 / 0.150 |
| G2-MonoDepth (zero-shot) | 0.169 / 0.027 | 0.222 / 0.038 | 0.286 / 0.056 | 0.744 / 0.207 |
| OMNI-DC v1.0 (zero-shot) | 0.147 / 0.021 | 0.180 / 0.029 | 0.225 / 0.041 | 0.536 / 0.142 |
| OMNI-DC v1.1 (zero-shot, README) | 0.143 / 0.019 | 0.167 / 0.024 | 0.193 / 0.029 | 0.330 / 0.070 |

(v1.1 row from [OMNI-DC GitHub](https://github.com/princeton-vl/OMNI-DC). The paper notes that at 5 points OMNI-DC v1.0 does not beat Depth Pro.)

- **OMNI-DC, other sparse results.** VOID-150 RMSE / MAE: OMNI-DC 0.650 / 0.211; G2-MD 0.691 / 0.247; DepthPrompting 0.820 / 0.398; BP-Net 0.934 / 0.470; CFormer 0.956 / 0.487; DA-v2 (LS) 0.644 / 0.230. On a synthetic 0.03% pattern averaged over 4 datasets (RMSE / REL): OMNI-DC 0.289 / 0.034; G2-MD 0.434 / 0.094; BP-Net 1.147 / 0.257; CFormer 1.755 / 0.826 — [OMNI-DC paper](https://arxiv.org/html/2411.19278)
- **OMNI-DC model.** 85M params; trained on 5 synthetic datasets with synthetic sparse patterns; predicts log-depth with median normalisation; ICCV 2025 — [OMNI-DC paper](https://arxiv.org/html/2411.19278), [OMNI-DC GitHub](https://github.com/princeton-vl/OMNI-DC)
- **OMNI-DC licence and dependency.** Code BSD-3-Clause — [OMNI-DC GitHub](https://github.com/princeton-vl/OMNI-DC). v1.1 "requires the Depth Anything V2 Large checkpoint" — [OMNI-DC GitHub](https://github.com/princeton-vl/OMNI-DC). DA-V2 Base/Large/Giant weights are CC-BY-NC-4.0; Small is Apache-2.0 — [Depth-Anything-V2 GitHub](https://github.com/DepthAnything/Depth-Anything-V2)
- **OMNI-DC runtime (all A100, mutually inconsistent across papers).** 334 ms at 480x640 — [PriorDA paper](https://arxiv.org/html/2505.10565). 7.77 FPS — [PromptDA++ v3](https://arxiv.org/html/2412.14015v3). 638 ms and 3.49 GB averaged over native resolutions — [Kim et al. 2026](https://arxiv.org/pdf/2608.04737). DEPTHOR lists OMNI-DC at 84M params / 398 GFLOPs at 480x640 — [DEPTHOR](https://arxiv.org/html/2504.01596v2)
- **Marigold-DC.** Built on the Marigold LDM, with 50 denoising steps by default, guided at test time by sparse depth; ICCV 2025; code Apache-2.0. Weights licence is not stated in the README — [Marigold-DC GitHub](https://github.com/prs-eth/Marigold-DC)
- **Marigold-DC runtime.** README on A100 for 100 NYU samples: 10.71 s/frame (bf16 default) to 3.70 s (Tiny VAE + bf16 + compile) — [Marigold-DC GitHub](https://github.com/prs-eth/Marigold-DC). Other reports: 30,634 ms and 1,290M params — [PriorDA paper](https://arxiv.org/html/2505.10565); 0.05 FPS — [PromptDA++ v3](https://arxiv.org/html/2412.14015v3); 6,470 ms and 5.71 GB — [Kim et al. 2026](https://arxiv.org/pdf/2608.04737)
- **Marigold-DC accuracy (MAE / RMSE).** The paper reports VOID-150 at 0.194 / 0.622 (with ensemble). Its NYU evaluation uses 500 points: 0.048 / 0.124 — [Marigold-DC paper](https://arxiv.org/html/2412.13389). At 100 random NYU points, AbsRel 2.13% — [PriorDA paper](https://arxiv.org/html/2505.10565)
- **Prior Depth Anything (PriorDA; arXiv May 2025, ICLR 2026).** Two stages. A training-free coarse metric alignment (per-pixel kNN local scale/shift, explained in Section 3), then a fine network initialised from DA-V2 ViT-S or ViT-B, with a frozen DA-V2 ViT-B as the depth predictor. Trained on Hypersim + vKITTI with 100–2,000 valid pixels per sample — [PriorDA paper](https://arxiv.org/html/2505.10565). The ICLR 2026 venue comes from an OpenReview PDF found via search — [OpenReview](https://openreview.net/pdf/7a95cb62fe14c0efb38ae4f830b7ac80543cf6e1.pdf)
- **PriorDA, 100 random points ("Extreme", AbsRel %).** DAv2-B + ViT-S: NYU 2.01, ScanNet 2.09, ETH3D 1.61, DIODE 3.65, KITTI 3.76. DAv2-B + ViT-B: NYU 1.97. Versus OMNI-DC 2.63 and Marigold-DC 2.13 on NYU — [PriorDA paper](https://arxiv.org/html/2505.10565)
- **PriorDA size, speed, licence.** 97M + 25M params (DAv2-B + ViT-S) at 157 ms, or 97M + 98M at 161 ms, A100, 480x640 — [PriorDA paper](https://arxiv.org/html/2505.10565). Code Apache-2.0; weights hosted on HF with no licence stated on GitHub; the coarse stage can be configured with `vits`/`vitb`/`vitl` — [PriorDA GitHub](https://github.com/SpatialVision/Prior-Depth-Anything)
- **Kim et al., "Dense Metric Depth Completion from Sparse Direct Time-of-Flight Sensors" (KAIST + Microsoft Research Asia, arXiv 5 Aug 2026).** Dual-branch ViT encoder with masked joint attention (depth tokens guide image tokens) and a lightweight MoGe-2-style decoder. Trained only on synthetic data with a dToF simulator covering flash, sub-VGA flash and rotating LiDAR. "Code and models will be open-sourced" — [Kim et al. 2026](https://arxiv.org/pdf/2608.04737)
- **Kim et al., sparsity sweep (average Rel % over DDAD/DIODE/ETH3D/iBims-1).**

  | Method | 100 pts | 250 pts | 500 pts | 1000 pts | 2500 pts |
  |---|---|---|---|---|---|
  | OMNI-DC | 5.43 | 3.05 | 2.10 | 1.53 | 1.04 |
  | PriorDA | 3.71 | 3.07 | 2.69 | 2.40 | 2.10 |
  | PromptDA | 7.51 | 4.86 | 3.64 | 2.96 | 2.45 |
  | Marigold-DC | 6.18 | 5.11 | 4.56 | 4.18 | 3.84 |
  | Kim et al. | 3.28 | 2.44 | 2.00 | 1.67 | 1.41 |

  Kim et al. ViT-S runs at 34 ms / 0.44 GB on an A100 in FP16 — [Kim et al. 2026](https://arxiv.org/pdf/2608.04737)
- **LDCM (Large Depth Completion Model, arXiv 28 May 2026).** Poisson-based coarse alignment of sparse depth with DAv2-S relative depth, then a ViT-B completion net predicting a metric point map. NYUv2 zero-shot (500 or 100 points; the table does not say which) RMSE / REL: LDCM 0.113 / 0.013; PriorDA 0.122 / 0.017; OMNI-DC 0.147 / 0.020; PromptDA 0.162 / 0.028. Code "after publication" — [LDCM](https://arxiv.org/html/2605.30115v1)
- **SPNet ("Scale Propagation Network for Generalizable Depth Completion", T-PAMI March 2025).** SP-Norm with a ConvNeXt V2 backbone; Tiny/Small/Base/Large variants; evaluated with random 0.1%, 1% and 10% valid pixels, 4–64-line LiDAR and structured-light holes. No params or speed in the README — [SPNet GitHub](https://github.com/Wang-xjtu/SPNet), [arXiv 2410.18408](https://arxiv.org/abs/2410.18408v1). Licence: None (GitHub API) — [SPNet repo](https://github.com/Wang-xjtu/SPNet)
- **G2-MonoDepth** (same group; SPNet "adopts a similar framework"). Licence: None (GitHub API) — [G2-MonoDepth repo](https://github.com/Wang-xjtu/G2-MonoDepth), [SPNet GitHub](https://github.com/Wang-xjtu/SPNet)
- **DepthPrompting (CVPR 2024).** Licence: None (GitHub API) — [DepthPrompting repo](https://github.com/JinhwiPark/DepthPrompting)
- **VPP4DC.** NYU (500 pts) MAE / RMSE 0.077 / 0.247; VOID-150 0.245 / 0.690 — [Marigold-DC paper](https://arxiv.org/html/2412.13389). Licence "NOASSERTION" (custom licence file) per GitHub API — [vppdc repo](https://github.com/bartn8/vppdc)
- **Other licences (GitHub API).** CompletionFormer MIT — [repo](https://github.com/youmi-zym/CompletionFormer). BP-Net MIT — [repo](https://github.com/kakaxi314/BP-Net). PacGDC MIT — [repo](https://github.com/Wang-xjtu/PacGDC). SparseDC Apache-2.0 — [repo](https://github.com/WHU-USI3DV/SparseDC)
- **Test-time prompt tuning (Jeong, Bae, Park, Jeon, ICCV 2025).** A zero-initialised pixel-wise visual prompt is added to the input image and tuned at test time against the sensor's sparse depth, using a monocular depth foundation model — [ICCV 2025 open access](https://openaccess.thecvf.com/content/ICCV2025/html/Jeong_Test-Time_Prompt_Tuning_for_Zero-Shot_Depth_Completion_ICCV_2025_paper.html)
- **Zero-shot depth completion via test-time alignment (AAAI 2025).** Aligns an affine-invariant depth prior to metric sparse measurements as hard constraints, in an optimisation loop at test time — [arXiv 2502.06338](https://arxiv.org/abs/2502.06338v1)
- **Further 2026 zero-shot methods** (abstract-level only, numbers not checked): CAPA, parameter-efficient test-time adaptation of a 3D foundation model — [arXiv 2602.14751](https://arxiv.org/pdf/2602.14751); OASIS-DC, output-level anchor alignment, ICRA 2026 — [arXiv 2602.01268](https://arxiv.org/abs/2602.01268); vision-language-model depth completion, CVPR 2026 — [CVPR 2026 paper](https://openaccess.thecvf.com/content/CVPR2026/papers/Yan_Zero-Shot_Depth_Completion_with_Vision-Language_Model_CVPR_2026_paper.pdf)
- **SpAgNet (WACV 2023).** Trained with 500 NYU points and tested at much lower densities. Its authors report that CSPN/NLSPN cannot handle 5 points, while SpAgNet keeps scene structure (per search summary) — [SpAgNet paper](https://openaccess.thecvf.com/content/WACV2023/papers/Conti_Sparsity_Agnostic_Depth_Completion_WACV_2023_paper.pdf)
- **SparseDC.** Trained with 5–500 random NYU points (per search summary) — [SparseDC arXiv](https://arxiv.org/pdf/2312.00097)

### Inferences
- **Halving REL.** For 50–200 random points, local or learned completion roughly halves REL compared with globally fitting a monocular model. At 50 points: DA-v2 + LS REL 0.063 vs OMNI-DC v1.1 0.029. At 5 points: 0.136 vs 0.070.
- **Pattern mismatch.** 64 L5 zones are not 64 random pixel-exact points. Each zone is a Gaussian summary over a roughly 5.6° x 5.6° solid angle (45°/8), and all zones sit in one central cone. Random-point benchmarks therefore overstate what these methods will achieve with an L5. The ZJU-L5 rows (Section 4) are the more honest proxy.
- **Licence-clean options.** For something that can ship (non-NC, permissive), the candidates are PromptDA-S (Apache), PriorDA code with an Apache DAv2-S coarse stage (but check the weights licence), CompletionFormer/BP-Net (MIT, but they collapse when sparse), and DEPTHOR's design re-trained yourself.
- **Licence traps.** OMNI-DC v1.1 needs DAv2-Large, and PriorDA's default frozen predictor is DAv2-B; both are CC-BY-NC-4.0 weights.

### Gaps
- No exact 50/100/200-point NYU numbers were retrieved for Marigold-DC (only 100-point AbsRel via PriorDA), SPNet, VPP4DC, SpAgNet, SparseDC, test-time prompt tuning, CAPA or OASIS-DC. The ICCV 2025 test-time prompt tuning PDF returned HTTP 403.
- Parameter counts were not found for SPNet, G2-MonoDepth, DepthPrompting or Kim et al. 2026.
- Weight licences for OMNI-DC, Marigold-DC and PriorDA checkpoints are not stated on their GitHub pages.
- The LDCM table does not say whether its single NYU row is 500 or 100 points.

## 3. Simple baselines: global scale+shift vs per-region / spatially varying scale fitted to sparse ToF; how much it helps and where it fails

### Takeaway
Global least-squares scale+shift of a monocular map to sparse points is consistently and substantially worse than local or learned methods. On NYU with 200 points, DA-v2 + global LS has RMSE 0.309 m against 0.147 m for OMNI-DC. With 500 points, Marigold + LS has RMSE 0.294 against 0.124 for Marigold-DC. A learned dense scale-residual map on top of global alignment (VI-Depth's ScaleMapLearner) cuts inverse AbsRel by 39% at 150 points, but only 9–14% with ≤50 noisier VIO points. PriorDA's training-free per-pixel kNN scale/shift (K = 5, distance-weighted) is a ready-made spatially varying recipe. On real 8x8 ZJU-L5 data, a robust global alignment of a strong model (MoGe + ROE, Rel 10.30%) actually matched or beat the 2026 completion networks zero-shot (11.13%). The quality of the monocular prior's relative geometry therefore matters as much as the fusion method. This is consistent with the 4Sight observation that a global rescale cannot fix a near object read about 2x too far: that error is in the relative depth, not in the global scale.

### Cited Findings
- **VI-Depth method (ICRA 2023; older).** Monocular depth (DPT-Hybrid by default) is globally aligned (GA) to sparse VIO points by least-squares scale+shift in inverse depth. A ScaleMapLearner (SML, MiDaS-small-based) then regresses a per-pixel scale residual r, and the output is ReLU(1+r)·z̃ — [VI-Depth paper](https://arxiv.org/html/2303.12134)
- **VI-Depth on VOID, 150 points.** GA-only: MAE 165.33 mm, RMSE 243.11 mm, iAbsRel 0.103. GA+SML (trained on VOID): 97.03 / 167.82 / 0.063. GA+SML zero-shot from TartanAir: iAbsRel 0.062 — [VI-Depth paper](https://arxiv.org/html/2303.12134)
- **VI-Depth with fewer, noisier points.** With VINS-Mono's ≤150 (about 104) points, GA → GA+SML iAbsRel 0.104 → 0.092 (−12%). With ≤50 (about 44) points, 0.111 → 0.095 (−14%), iRMSE −9% — [VI-Depth paper](https://arxiv.org/html/2303.12134)
- **VI-Depth on TartanAir (150 pts).** DPT-Hybrid GA-only iAbsRel 0.126 → GA+SML 0.093. MiDaS v2.0: 0.299 → 0.156 — [VI-Depth paper](https://arxiv.org/html/2303.12134)
- **VI-Depth runtime (Jetson AGX Orin, 150 pts).** MiDaS-small + SML 41.9 ms, or 18.5 ms with TensorRT. DPT-Hybrid 92.5 ms. On Jetson TX2, MiDaS-small with TensorRT takes 92.2 ms — [VI-Depth paper](https://arxiv.org/html/2303.12134). Code MIT (GitHub API) — [VI-Depth repo](https://github.com/isl-org/VI-Depth)
- **Global LS vs guided diffusion (Marigold-DC paper).** Marigold + LS gives NYU (500 pts) MAE / RMSE 0.190 / 0.294, vs 0.048 / 0.124 for Marigold-DC. The authors say the LS-aligned depths "frequently exhibit layout distortions" and struggle to place the far plane — [Marigold-DC paper](https://arxiv.org/html/2412.13389)
- **Global scale/shift at very low point counts (OMNI-DC paper).** NYU REL for DA-v2: 0.061 (200 pts), 0.063 (50 pts), 0.136 (5 pts). Marigold: 0.116 / 0.118 / 0.150. OMNI-DC: 0.021 / 0.041 / 0.142 — [OMNI-DC paper](https://arxiv.org/html/2411.19278)
- **PriorDA local alignment recipe.** For each missing pixel, take its K nearest valid prior points, fit a scale *s* and shift *t* by least squares, and output s·D_pred + t. Each residual is re-weighted by the pixel-to-support-point distance. Default K = 5; tested K = 3/5/10/20; the authors call it "non-sensitive" to K. They say global alignment loses "critical pixel metric details", but report no direct numeric comparison against it — [PriorDA paper](https://arxiv.org/html/2505.10565)
- **Alignment vs completion on real sensor data (Kim et al. 2026, Rel % / δ<1.025 %).**

  | Method | ZJU-L5 (8x8 L5) | KITTI-DC | 6-dataset avg |
  |---|---|---|---|
  | DAv2 + LS | 13.19 / 25.3 | 9.87 / 27.7 | 18.41 / 39.4 |
  | MoGe + LS | 11.39 / 26.4 | 9.19 / 19.5 | 7.68 / 42.5 |
  | MoGe + ROE (robust alignment) | 10.30 / 34.2 | 4.61 / 48.7 | 5.27 / 57.5 |
  | Kim et al. ViT-S | 11.13 / 32.3 | 2.00 / 84.0 | 3.46 / 77.9 |

  The authors conclude that encoder-stage fusion "provides substantially richer geometric guidance than post-hoc alignment" on average — [Kim et al. 2026](https://arxiv.org/pdf/2608.04737)
- **Upper bound for global alignment.** DA-V2 ViT-S with per-image least-squares alignment in disparity space, fitted to dense GT, reaches NYU AbsRel 0.0619, δ1 95.47%. With sparse ToF points the result will be worse — [Mazaya et al., SIET 2026](https://www.atlantis-press.com/article/126028687.pdf)

### Inferences
- **Why global fits fail.** A single global scale/shift cannot fix depth-dependent or object-specific errors of the monocular prior, such as a near object predicted about 2x too far relative to its surroundings. Any fix must be local: kNN / per-zone LS (PriorDA coarse stage), a learned scale-residual map (VI-Depth SML), or a completion network.
- **Per-zone fitting for 4Sight.** A cheap first step is per-zone robust fitting in inverse depth over the 8x8 grid. Compare each zone's L5 mean to the median monocular depth inside that zone's image footprint, and interpolate the per-zone scale smoothly (kNN with K≈4–9 zones, inverse-distance weights) instead of using one global scale. Reject zones with bad status or high sigma. This is a direct analogue of PriorDA's coarse stage.
- **Limit at near-object edges.** If a near object fills only part of a 5.6° zone, the L5's Gaussian summary (DELTAR) may sit between object and background. The datasheet's multi-target-per-zone output may expose a separate nearest target. Assigning that target to the image segment the monocular model places in front would be a natural refinement. This is untested; I found no paper that evaluates it.
- **Monocular prior quality matters.** The MoGe + ROE result on ZJU-L5 suggests that, at 8x8 sparsity, a geometry-accurate prior (MoGe-class) with robust alignment may be as good as heavy completion nets. On average across datasets, though, fusion networks win clearly.

### Gaps
- I found no paper that reports per-zone / per-region scale fitting specifically on an 8x8 multizone ToF against global fitting.
- MoGe and MoGe-2 licences, sizes and CPU speed were not researched here.
- The exact definition of the "ROE" alignment was not extracted from Kim et al. 2026.

## 4. Work that specifically uses multizone ToF (VL53L5CX / L8CX) with a camera: DELTAR, CFPNet, DEPTHOR / DEPTHOR++, Kim et al. 2026, SelfToF and others; zone modelling, ZJU-L5 accuracy, licences, sizes, speeds

### Takeaway
DELTAR (ECCV 2022) created this sub-field and the ZJU-L5 dataset (1,027 L5–RGB pairs, 15 indoor scenes, RealSense D435i ground truth). It models each zone as a Gaussian, samples depth hypotheses from its inverse CDF, encodes them with PointNet, and fuses them with RGB by attention (REL 0.123, RMSE 0.436 m). CFPNet (3DV 2025) adds cross-zone propagation for pixels outside the ToF cone (REL 0.103). DEPTHOR / DEPTHOR++ (2025) instead project zones to sparse points and complete them with a frozen Depth Anything V2-Small prior, reaching the best reported ZJU-L5 numbers (REL 0.075–0.080, RMSE 0.35–0.38 m, 30–36M params, 24–36 ms on an RTX 3090). In strict zero-shot tests (Kim et al. 2026), every method sits around 10–13% Rel on ZJU-L5, which suggests a floor set by ground-truth and calibration quality. DELTAR and CFPNet are GPL-3.0; DEPTHOR has no licence file; DEPTHOR++ and Kim et al. code is not yet released. No dedicated VL53L8CX + RGB dense-depth paper was found.

### Cited Findings
- **DELTAR (ECCV 2022; older) zone modelling.** Mean and variance are turned into depth hypotheses by "uniform sampling on the inverse CDF", then encoded with stacked PointNets (no T-Net). Fusion uses alternating cross-/self-attention (N = 2), with an EfficientNet-B5 image backbone and AdaBins mViT refinement. Feeding mean/variance directly was much worse: δ1 0.434 (Mean-Var PointNet) and 0.619 (five-channel input), vs 0.853 for the full model — [DELTAR paper](https://arxiv.org/html/2209.13362v1)
- **ZJU-L5 dataset.** 1,027 pairs from 15 indoor scenes: 527 test, 500 for fine-tuning. GT from an Intel RealSense D435i. Training also uses simulated L5 data from a 24K NYU subset, with per-zone GT histograms fitted to Gaussians — [DELTAR paper](https://arxiv.org/html/2209.13362v1). Kim et al. evaluated on 1,021 ZJU-L5 frames at 640x480 — [Kim et al. 2026](https://arxiv.org/pdf/2608.04737). Camera FoV is 45°x45° and the ToF FoV 55°x43° per CFPNet — [CFPNet](https://arxiv.org/html/2411.04480v3)
- **DELTAR on ZJU-L5.** δ1 0.853, REL 0.123, RMSE 0.436, log10 0.051. Baselines: AdaBins 0.770 / 0.160 / 0.494; PENet 0.807 / 0.161 / 0.498; PnP-Depth 0.805 / 0.144 / 0.560 — [DELTAR paper](https://arxiv.org/html/2209.13362v1)
- **DELTAR vs RealSense.** On a flat wall at 1–3 m, DELTAR is "similar and even better" than RealSense below about 3 m; jitter rises near the L5's range limit. The paper says it "is not fast enough for real-time performance" — [DELTAR paper](https://arxiv.org/html/2209.13362v1)
- **DELTAR cost.** 18M params / 42 GFLOPs / 44 ms on an NVIDIA 3090 — [DEPTHOR++](https://arxiv.org/html/2509.26498v1). 18.545M params for the reproduced model — [CFPNet](https://arxiv.org/html/2411.04480v3). Code GPL-3.0; NYU-trained weights provided; ZJU-L5 download linked; calibration code in a separate repo (Calib_DELTAR) — [DELTAR GitHub](https://github.com/zju3dv/deltar)
- **CFPNet (arXiv Nov 2024; 3DV 2025).** Adds a direct-attention propagation module (DAPM) and a large-kernel propagation module (LKPM) so pixels outside the ToF zone can draw on in-zone features. Samples 16 values per zone from DELTAR's Gaussian. EfficientNet-B5 RGB branch plus a PointNet-like distribution branch; 20.288M params — [CFPNet](https://arxiv.org/html/2411.04480v3), [DBLP 3DV 2025](https://dblp.org/rec/conf/3dim/DingJXH25.html)
- **CFPNet results and code.** ZJU-L5 δ1 0.883, REL 0.103, RMSE 0.431, log10 0.047 (DELTAR reproduced: 0.862 / 0.127 / 0.461). Only timing given is for a simulated 2x2 ToF case: 50.846 ms for the full model vs 37.299 ms baseline, hardware unstated — [CFPNet](https://arxiv.org/html/2411.04480v3). Code GPL-3.0 (GitHub API) — [CFPNet repo](https://github.com/denyingmxd/CFPNet)
- **DEPTHOR (arXiv Apr 2025, v2 29 Jul 2025; HUST + Honor).** Projects dToF zones into a high-res sparse depth map via calibration, turning the task into completion. Trained on Hypersim with a dToF simulator: abnormal regions, about 5% noise and 5% blank points, 0–2 dToF-pixel calibration shifts. Uses Depth Anything V2 relative-small features and inverse depth, then a two-stage network with mixed affinity propagation — [DEPTHOR](https://arxiv.org/html/2504.01596v2)
- **DEPTHOR on ZJU-L5.** Large δ1 0.933, Rel 0.075, RMSE 0.350. Small 0.921 / 0.080 / 0.379. Same table: PENet* 0.889 / 0.093 / 0.447; OMNI-DC 0.871 / 0.099 / 0.502; DAv2-RS (monocular) 0.869 / 0.109 / 0.480 — [DEPTHOR](https://arxiv.org/html/2504.01596v2)
- **DEPTHOR size and code.** Small 6M + 24M params, 26 + 13 GFLOPs; Large 12M + 24M, 64 + 47 GFLOPs, at 480x640. Limitation: "Not fast enough for real-time inference". Code at github.com/ShadowBbBb/Depthor — [DEPTHOR](https://arxiv.org/html/2504.01596v2). Repo licence None (GitHub API) — [Depthor repo](https://github.com/ShadowBbBb/Depthor)
- **DEPTHOR++ (arXiv Sept 2025).** Adds a parameter-free anomaly detector and a frozen DA-V2; no explicit histogram modelling. Its ZJU-L5 table repeats the DEPTHOR Small/Large numbers (0.921 / 0.080 / 0.379 and 0.933 / 0.075 / 0.350) and adds PromptDA 0.885 / 0.096 / 0.444 and CFormer 0.873 / 0.103 / 0.480. Runtime: Small 24 ms, Large 36 ms, DELTAR 44 ms, all on an NVIDIA 3090. "DEPTHOR++ will be released upon the publicity of the paper"; the authors say it is not yet fast enough for real-time on mobile — [DEPTHOR++](https://arxiv.org/html/2509.26498v1)
- **DEPTHOR++ on a phone dToF.** On Honor Magic6 Ultra data (40x30 dToF), DEPTHOR++ Large reaches RMSE 0.226 and Rel 0.155, vs PromptDA 0.268 / 0.166 and OMNI-DC 0.643 / 0.292 — [DEPTHOR++](https://arxiv.org/html/2509.26498v1)
- **Kim et al. 2026, zero-shot on ZJU-L5 (Rel % / δ<1.025 %).** Includes the "Extremely sparse inputs (down to 8x8)" case. OMNI-DC 12.92 / 29.8; PromptDA ViT-S 13.25 / 29.4; PromptDA ViT-L 12.8 / 30.1; PriorDA ViT-S 11.53 / 32.1; PriorDA ViT-B 11.13 / 32.2; Marigold-DC 12.77 / 29.4; Kim et al. ViT-S 11.13 / 32.3, ViT-B 10.56 / 33.5, ViT-L 9.95 / 34.7 — [Kim et al. 2026](https://arxiv.org/pdf/2608.04737). **Caveat:** the PDF text extraction shifted the table rows by one line. I re-aligned them using the "Ours" row, which matches the paper's Tables IV–VI exactly, and the row averages. The KITTI / ZJU-L5 / iBims / average columns are reliable; DIODE/ETH3D pairs were scrambled and are omitted.
- **Kim et al. 2026, cost.** Inference on an A100 (FP16 for PromptDA and Kim et al.): OMNI-DC 638 ms / 3.49 GB; PromptDA ViT-S 30 ms / 0.40 GB; PromptDA ViT-L 102 ms / 1.56 GB; PriorDA ViT-S 118 ms / 0.77 GB; PriorDA ViT-B 197 ms / 1.62 GB; Marigold-DC 6,470 ms / 5.71 GB; Kim et al. ViT-S 34 ms / 0.44 GB — [Kim et al. 2026](https://arxiv.org/pdf/2608.04737)
- **SelfToF (IROS 2025).** Self-supervised depth enhancement from a lightweight ToF plus monocular images, with no GT. Adds low-res depth input, a depth-consistency loss and scale recovery. SelfToF* adds submanifold convolution for varying ToF sparsity. Evaluated on NYU and ScanNet; code at github.com/denyingmxd/selftof — [arXiv 2506.13444](https://arxiv.org/abs/2506.13444)
- **ToF-Splatting (2025).** Calls ZJU-L5 the only public real dataset with sparse depth from a low-cost ToF, and says its depth points are often noisy (per search-result summary) — [ToF-Splatting](https://arxiv.org/pdf/2504.16545)
- **Related L5 work, not examined.** Multi-modal NeRF dense SLAM with a light-weight ToF — [arXiv 2308.14383](https://arxiv.org/pdf/2308.14383)
- **Histogram-level work on a different sensor (ams TMF8820/8828, which exposes raw histograms).** The TMF8820 gives a 3x3 grid of 128-bin transient histograms (about 1.2 cm per bin) via an official driver. Planar geometry can be recovered from a single measurement, beating the on-board distance estimates (RA-L 2023) — [Sifferman et al.](https://arxiv.org/pdf/2308.13473). 3D object reconstruction from several such sensors (CVPR 2024) — [Mu et al.](https://arxiv.org/pdf/2403.17801)

### Inferences
- **Two ways to model L5 zones.** (a) Distribution-aware: a Gaussian per zone, sampled hypotheses and a PointNet (DELTAR, CFPNet). (b) Points: project zone centres or means as sparse depth and lean on a monocular foundation prior (DEPTHOR, Kim et al.). The newer points-plus-foundation-prior approach wins on ZJU-L5 with fewer GFLOPs.
- **Accuracy ceiling at close range.** Every method's ZJU-L5 REL is in the 0.075–0.13 range, and zero-shot δ<1.025 stays around 30%. Expect roughly 7–12% depth error at 1–3 m indoors, i.e. about 7–12 cm at 1 m, from any current L5 + RGB method. The RealSense D435i ground truth itself limits what can be verified.
- **FoV mismatch.** The ToF cone (45°) is usually narrower than a glasses camera. CFPNet-style out-of-zone propagation, or cropping the camera to the ToF FoV for near-field warnings, matters for 4Sight.
- **Licence routes.** DELTAR and CFPNet are GPL-3.0 (copyleft), which is fine for a research prototype but restrictive for a closed product. DEPTHOR has no licence, so it cannot legally be reused without permission. A self-trained DEPTHOR-style model (DAv2-Small Apache backbone plus your own completion head, trained on simulated L5 data) is the cleanest route.

### Gaps
- ZJU-L5 dataset licence: not stated on the DELTAR GitHub page; unconfirmed.
- No 2025–2026 paper specifically on VL53L8CX + RGB dense depth was found.
- CFPNet and DELTAR inference speeds on CPU or edge hardware are not reported.
- Kim et al. 2026: parameter count and licence not found; code "will be open-sourced".
- I did not find whether the VL53L5CX ULD driver exposes raw per-zone histograms. DELTAR states only mean/variance are output.

## 5. Practicality on a Raspberry Pi 5 / laptop CPU at ≥ 2 Hz

### Takeaway
No published Raspberry Pi 5 CPU timings were found for any RGB+ToF completion method, or even for Depth Anything V2-Small. The closest CPU data point is a 2026 desktop-CPU benchmark: DA-V2 ViT-S under ONNX Runtime takes 285 ms with 4 threads (3.5 FPS) and 865 ms with 1 thread on an Intel i7-14700F. A Pi 5's Cortex-A76 cores are much slower, so a ViT-S monocular pass at default resolution on Pi 5 CPU is likely below 2 Hz without reducing resolution. Realistic ≥2 Hz options on a Pi 5:
- (a) a tiny CNN monocular model on a Hailo-8L accelerator (scdepthv3: 14.8M params, 144 FPS at 256x320), plus CPU-side per-zone or kNN alignment to the 8x8 ToF;
- (b) a reduced-resolution DAv2-S / PromptDA-S on CPU with the same cheap alignment.

Diffusion (Marigold-DC) and OMNI-DC-class models are GPU-only. A laptop CPU can likely reach about 2–3 Hz with a single ViT-S pass plus alignment, but probably not with two ViT passes (PriorDA, DEPTHOR).

### Cited Findings
- **Desktop CPU benchmark (Intel i7-14700F, batch 1).** DA-V2 ViT-S latency: PyTorch 1151.91 ms (1 thread) / 409.42 ms (4 threads, 2.44 FPS, 849 MB). ONNX Runtime 865.33 / 284.83 ms (3.51 FPS, 785.4 MB). NCNN 1164.89 / 688.68 ms (1.45 FPS). NCNN conversion degraded accuracy (δ1 95.5% → 47.0%) — [Mazaya et al., SIET 2026](https://www.atlantis-press.com/article/126028687.pdf) (DOI [10.2991/978-94-6239-828-3_7](https://doi.org/10.2991/978-94-6239-828-3_7))
- **Hailo-8L model zoo.** fast_depth: NYU RMSE 0.6 (0.61 on hardware), 1,090 FPS, 224x224, 1.35M params, 0.74 GOPs. scdepthv3: RMSE 0.48, 144 FPS batch 1 / 355 FPS batch 8, 256x320, 14.8M params, 10.7 GOPs — [Hailo model zoo, HAILO8L depth estimation](https://github.com/hailo-ai/hailo_model_zoo/blob/master/docs/public_models/HAILO8L/HAILO8L_depth_estimation.rst)
- **Jetson AGX Orin (older, 2023).** MiDaS-small + global alignment + ScaleMapLearner: 41.9 ms (18.5 ms TensorRT). Jetson TX2 with TensorRT: 92.2 ms — [VI-Depth paper](https://arxiv.org/html/2303.12134)
- **GPU-only reference points.** DEPTHOR++ Small (6M + 24M params, 39 GFLOPs at 480x640): 24 ms on an RTX 3090, and its authors say it is not yet real-time on mobile — [DEPTHOR++](https://arxiv.org/html/2509.26498v1). PromptDA ViT-S: 80 FPS at 768x1024 on an A100 — [PromptDA paper](https://arxiv.org/html/2412.14015). Kim et al. ViT-S: 34 ms on an A100 — [Kim et al. 2026](https://arxiv.org/pdf/2608.04737). OMNI-DC: 85M params, 334 ms on an A100 — [PriorDA paper](https://arxiv.org/html/2505.10565). Marigold-DC: 3.7–10.7 s per frame on an A100 — [Marigold-DC GitHub](https://github.com/prs-eth/Marigold-DC)
- **DA-V2 licences.** Small (24.8M) Apache-2.0; Base (97.5M), Large (335.3M) and Giant CC-BY-NC-4.0 — [Depth-Anything-V2 GitHub](https://github.com/DepthAnything/Depth-Anything-V2)
- **Sensor rate.** The VL53L5CX's 8x8 mode is characterised at 15 Hz (4x4 at 30 Hz, up to 60 Hz capability), so the ToF will not bottleneck a 2 Hz pipeline — [ST VL53L5CX datasheet](https://www.st.com/resource/en/datasheet/vl53l5cx.pdf)

**Master comparison (sources in the sections above)**

| Method (year) | Input it expects | Lowest sparsity / 8x8 evidence | Size | Speed (reported HW) | Licence (code / weights) |
|---|---|---|---|---|---|
| PromptDA-S (CVPR'25) | dense low-res depth (192x256) | 100 random pts NYU AbsRel 16.96% (fails); ZJU-L5 REL 0.096 (DEPTHOR++ protocol) | 25.1M | 80 FPS @768x1024, A100 | Apache-2.0 / Apache-2.0 (HF) |
| PromptDA++ (v3, Feb'26) | arbitrary point patterns | tested at 1,200–1,500 pts only | ViT-L main; size not stated | 42 FPS (completion, HW per paper) | code Apache; ++ models "will be released" |
| PriorDA (ICLR'26) | any prior (sparse, low-res, holes) | 100 pts NYU AbsRel 1.97–2.01%; ZJU-L5 zero-shot 11.13–11.53% Rel | 97M + 25M (or + 98M) | 157–161 ms A100 | Apache-2.0 / weights unstated; default DAv2-B frozen = CC-BY-NC |
| OMNI-DC v1.1 (ICCV'25) | any sparse pattern | NYU 5 pts REL 0.070; 50 pts 0.029; ZJU-L5 12.92% Rel (zero-shot) | 85M (+ DAv2-L) | 129–638 ms A100 | BSD-3 / weights unstated; needs DAv2-L (CC-BY-NC) |
| Marigold-DC (ICCV'25) | sparse points (test-time guidance) | 100 pts NYU AbsRel 2.13%; ZJU-L5 12.77% | ≈1.29B | 3.7–30 s A100 | Apache-2.0 / weights not verified |
| Kim et al. dToF (Aug'26) | sparse dToF (flash, sub-VGA, rotating) | best avg at 100 pts (3.28%); ZJU-L5 11.13% (ViT-S) to 9.95% (ViT-L) | ViT-S based; params not stated | 34 ms A100 FP16 | not released yet |
| LDCM (May'26) | sparse depth + DAv2-S | NYU RMSE 0.113 (500 or 100 pts) | ViT-B + DAv2-S | not extracted | not released yet |
| DEPTHOR / ++ (2025) | lightweight dToF (8x8 L5, 40x30 phone) | ZJU-L5 REL 0.075 (L) / 0.080 (S), RMSE 0.350 / 0.379 | 6M + 24M (S), 12M + 24M (L) | 24 / 36 ms RTX 3090 | DEPTHOR repo: no licence; ++ unreleased; uses DAv2-S (Apache) |
| CFPNet (3DV'25) | L5 Gaussian zones | ZJU-L5 REL 0.103, RMSE 0.431 | 20.3M | not reported (CPU/edge) | GPL-3.0 |
| DELTAR (ECCV'22) | L5 Gaussian zones | ZJU-L5 REL 0.123, RMSE 0.436 | 18.5M | 44 ms RTX 3090 | GPL-3.0 |
| VI-Depth GA+SML (ICRA'23) | ~50–150 VIO points | VOID 150 iAbsRel 0.063 (GA-only 0.103) | MiDaS-s based | 18.5–41.9 ms Jetson Orin | MIT |
| DepthPrompting (CVPR'24) | sparse points (NYU-trained) | NYU 5 pts RMSE 0.380 / REL 0.095 | not found | not found | no licence file |
| G2-MonoDepth | RGB + any sparse depth | NYU 5 pts 0.744 / 0.207; 200 pts 0.169 / 0.027 | not found | not found | no licence file |
| SPNet (T-PAMI'25) | random 0.1–10% pixels, LiDAR lines | lowest tested 0.1% of pixels | Tiny–Large ConvNeXt V2 | "faster" (no numbers) | no licence file |
| CompletionFormer / BP-Net | 500 NYU pts | collapse at ≤100 pts (RMSE ≈0.41–0.43) | not extracted | BP-Net 23.81 FPS (PromptDA++ table) | MIT / MIT |

### Inferences
- **Pi 5 estimate (no direct measurement found).** The i7-14700F's 4-thread ONNX time for DA-V2 ViT-S was 285 ms. A Pi 5's 4x Cortex-A76 at about 2.4 GHz should be several times slower, plausibly around 1 s per frame at the default 518-px input. Reaching ≥2 Hz on CPU would likely need a smaller input (e.g. ≈252–336 px on the long side, multiples of 14), int8 ONNX, or the Hailo-8L route. This needs on-device measurement.
- **Suggested tiers for 4Sight.**
  1. **Now, CPU/Hailo, ≥2 Hz:** monocular model (DAv2-S Apache, or Hailo scdepthv3) + per-zone / kNN local scale fit to the 8x8 L5 in inverse depth (PriorDA coarse-stage recipe), with zone-status/sigma rejection. Raw L5 zones (especially the nearest target per zone) stay the primary near-obstacle signal.
  2. **Next:** train a small DEPTHOR-style completion head (≈6M params) on a frozen DAv2-S, using simulated 8x8 L5 data (DELTAR NYU-sim or DEPTHOR Hypersim recipe). Export to ONNX/Hailo.
  3. **Off-device / GPU only:** PriorDA, OMNI-DC, Kim et al. 2026, Marigold-DC, e.g. as teachers for distillation or for offline evaluation.
- **Expected accuracy.** ZJU-L5 results suggest even the best methods leave about 7–12% REL indoors at 1–3 m. For safety-critical near-field warnings, the direct L5 zone readings (±5% in the dark per datasheet) are more trustworthy than any dense completion. The dense map is best used to localise *which* image region a zone's return belongs to.
- **Sunlight.** The datasheet's 5 klx ambient tests already cut the 8x8 range to about 1 m class. Outdoor sunlight is far brighter, so the ToF anchor will often be missing outdoors. Methods need to degrade gracefully to monocular-only.

### Gaps
- No direct Raspberry Pi 5 (CPU or Hailo) benchmark for DA-V2-S, PromptDA-S, PriorDA, DEPTHOR, DELTAR or CFPNet was found. An Aalborg University thesis on Pi 5 + Hailo AI HAT+ depth (https://projekter.aau.dk/projekter/files/835813981/Master_Thesis_Simao.pdf) surfaced in search, but its numbers were not extracted.
- Input resolution for the i7 DA-V2 ViT-S benchmark was not stated in the extracted text.
- No laptop-CPU timings were found for any completion method. The figures above are desktop-CPU monocular-only.
