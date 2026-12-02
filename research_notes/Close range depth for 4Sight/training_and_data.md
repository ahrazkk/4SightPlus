# Training / fine-tuning Depth Anything V2 Small (metric) for close range (0.3-2 m): datasets, data collection, recipes, compute, expected gains

Research date: 2 December 2026. Pages were fetched on this date unless noted. Older sources are marked [older].

## 1. The official Depth Anything V2 metric fine-tuning recipe (repo `metric_depth/`)

### Takeaway
The official metric models are the relative-depth DA-V2 encoder fine-tuned on synthetic Hypersim (indoor, max depth 20 m) or Virtual KITTI 2 (outdoor, 80 m). The loss is SiLog (lambda 0.5), input is 518x518, optimizer is AdamW (encoder lr 5e-6, decoder lr x10) with poly decay, and the shipped script runs 120 epochs on 8 GPUs at batch size 4 per GPU with ViT-L. The repo does not state GPU type or GPU-hours. The NYU numbers in the paper come from a separate ZoeDepth-style pipeline fine-tuned on NYU itself, not from the Hypersim checkpoints. Adding a new dataset means writing a Dataset class and a filelist; the repo has no instructions for this.

### Cited Findings
**Datasets, max depth, checkpoints, licence**
- Indoor metric models are fine-tuned on Hypersim with `max_depth = 20`. Outdoor models use Virtual KITTI 2 with `max_depth = 80`. Six checkpoints exist: Small 24.8M params (`depth_anything_v2_metric_hypersim_vits.pth`), Base 97.5M and Large 335.3M. The README recommends the larger models and the indoor version. — [DA-V2 metric_depth README](https://github.com/DepthAnything/Depth-Anything-V2/blob/main/metric_depth/README.md)
- The README gives no epochs, batch size, lr, GPU type, custom-dataset instructions, NYU/KITTI numbers or licence text. It only says to prepare Hypersim and VKITTI2 and then run `bash dist_train.sh`. — [DA-V2 metric_depth README](https://github.com/DepthAnything/Depth-Anything-V2/blob/main/metric_depth/README.md)
- The Hugging Face card for `Depth-Anything-V2-Metric-Hypersim-Small` is tagged **apache-2.0** and says "max depth of 20 meters". — [HF model card](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Hypersim-Small)
- The `Metric-Hypersim-Large` card is also tagged apache-2.0, but the relative-depth `Depth-Anything-V2-Large` is tagged cc-by-nc-4.0. These licence tags are inconsistent across the family. — [HF API: Metric-Hypersim-Large](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Hypersim-Large); [HF: DA-V2-Large](https://huggingface.co/depth-anything/Depth-Anything-V2-Large)
- The paper says: "we fine-tune our powerful encoder on Hypersim and Virtual KITTI synthetic datasets". It gives no metric fine-tuning epochs, GPU count or GPU-hours. — [DA-V2 paper, arXiv 2406.09414](https://arxiv.org/html/2406.09414)

**Hyperparameters in code**
- `train.py` defaults: encoder `vitl` (vits/vitb/vitl/vitg allowed), dataset `hypersim` (or `vkitti`), `img-size 518`, `min-depth 0.001`, `max-depth 20`, `epochs 40`, `bs 2`, `lr 0.000005`, and an optional `--pretrained-from`. — [train.py](https://github.com/DepthAnything/Depth-Anything-V2/blob/main/metric_depth/train.py)
- Optimizer: AdamW with betas (0.9, 0.999) and weight_decay 0.01. Encoder ("pretrained") parameters use `lr` and decoder parameters use `lr * 10`. LR schedule is per-iteration poly decay, `lr * (1 - iters/total_iters) ** 0.9`. The loss is masked to `min_depth <= depth <= max_depth`. The only augmentation in train.py is a random horizontal flip (p = 0.5). Validation runs on Hypersim val (or KITTI val for vkitti) and reports d1, d2, d3, abs_rel, sq_rel, rmse, rmse_log, log10 and silog. — [train.py](https://github.com/DepthAnything/Depth-Anything-V2/blob/main/metric_depth/train.py)
- The shipped launcher, `dist_train.sh`, uses `--nproc_per_node=8` on one node, `vitl`, `hypersim`, img-size 518, min 0.001, max 20, **epochs 120**, **bs 4** (per process), lr 5e-6, and initialises from `depth_anything_v2_vitl.pth`. GPU model is not stated. — [dist_train.sh](https://github.com/DepthAnything/Depth-Anything-V2/blob/main/metric_depth/dist_train.sh)
- `SiLogLoss` has a default `lambd = 0.5`. The loss is sqrt(mean(d^2) - lambd * mean(d)^2), where d = log(target) - log(pred) over valid pixels. — [util/loss.py](https://github.com/DepthAnything/Depth-Anything-V2/blob/main/metric_depth/util/loss.py)
- Hypersim Dataset class: images are resized with keep-aspect, `ensure_multiple_of=14` and lower-bound resize, then ImageNet normalisation, then a **518 crop in train mode**. Depth comes from HDF5 `distance_meters` and is converted from distance-to-camera to planar depth with a fixed `1024, 768, 886.81` (width, height, focal). NaN pixels are masked. The filelist is passed in, one "image_path depth_path" pair per line. There is no colour or scale augmentation in this file. — [dataset/hypersim.py](https://github.com/DepthAnything/Depth-Anything-V2/blob/main/metric_depth/dataset/hypersim.py)

**NYU results (reported in the paper, but from in-domain NYU training)**
- Section 7.3 / Table 4a follows the ZoeDepth pipeline, swapping the MiDaS encoder for the DA-V2 encoder and fine-tuning on NYU-D. Results on NYU-D: **ViT-S δ1 0.961, AbsRel 0.073, RMSE 0.261**; ViT-B 0.977 / 0.063 / 0.228; ViT-L 0.984 / 0.056 / 0.206; ZoeDepth 0.951 / 0.077 / 0.282. — [DA-V2 paper Table 4](https://arxiv.org/html/2406.09414)
- DA V1 [older, Jan 2024] also fine-tuned metric models with ZoeDepth on NYUv2 (indoor) or KITTI (outdoor). Its README shows the command `python train_mono.py -m zoedepth -d <nyu | kitti>` and evaluates NYUv2 zero-shot on SUN RGB-D, iBims-1 and HyperSim. — [DA V1 metric_depth README](https://github.com/LiheYoung/Depth-Anything/blob/main/metric_depth/README.md)

**Community reproduction on NYU with ViT-S**
- A HF community guide (10 Jul 2024) [older] fine-tuned DA-V2 **ViT-S** metric on a **40k-sample NYU subset** (the original raw NYU has 407k). Settings: SiLog (λ = 0.5), encoder lr 5e-6 and decoder 5e-5, weight decay 0.01, cosine schedule with 0.5 warm-up epochs, batch size 11, 9 effective epochs, 518 crop, **max_depth 10**, fp16, 2 processes on Kaggle. The author says results were close to the paper's table. No wall-clock time or numbers are given. — [HF blog, Isayoften](https://huggingface.co/blog/Isayoften/monocular-depth-estimation-guide)

### Inferences
- To add a dataset: copy `dataset/hypersim.py`, write a loader that returns planar depth in metres plus a valid mask, add it to the `--dataset` choices in `train.py`, and point `--pretrained-from` at `depth_anything_v2_metric_hypersim_vits.pth` to start from the current model. Use the relative `depth_anything_v2_vits.pth` instead to repeat the original procedure.
- `max_depth` scales the output head (the HF guide multiplies a sigmoid output by `max_depth`). For a 0.3-2 m product, lowering it from 20 to 5-10 m would focus output resolution on the near range. This is untested here. Raise `min_depth` above 0.001 to drop sensor junk below the iPhone LiDAR or ToF minimum range.
- The headline NYU ViT-S result (AbsRel 0.073) comes from **in-domain NYU training**. It is not what the shipped Hypersim checkpoint achieves zero-shot (see Q6).

### Gaps
- Official GPU type and GPU-hours for the metric fine-tune are not published in the README, code or paper.
- Number of images in the official Hypersim train filelist: not confirmed. A 2026 paper used 59.5K Hypersim pairs (see Q6). The public Hypersim release has 74,619 images.
- No official guidance exists on fine-tuning on NYU or custom data with the V2 `metric_depth` code.

## 2. Real (and synthetic) indoor RGB-D datasets: content, size and EXACT licence terms (incl. egocentric)

### Takeaway
Almost every large indoor RGB-D dataset with good depth is **non-commercial**: ScanNet, ScanNet++, Matterport3D/HM3D, Replica, Taskonomy/Omnidata, Aria Digital Twin, Aria Synthetic Environments and HOI4D. Hypersim (CC BY-SA 3.0) and DIODE (MIT) are the clearest commercial-friendly options. ARKitScenes changed its licence in Sept 2024 and now has "Commercial License terms" for licensees under 700M MAU. Its wording covers "Apple Software", so whether it covers the data should be confirmed with Apple. NYU Depth V2 has no licence stated on its official page. The egocentric, glasses-like datasets (ADT, ASE, HOI4D) are exactly the right content but research-only.

### Cited Findings
**Hypersim (synthetic; the current training set)**
- Licence: "The Hypersim Dataset is licensed under the Creative Commons Attribution-ShareAlike 3.0 Unported License." 77,400 images of 461 indoor scenes were generated. The public release has **74,619 images** because "images with people and prominent logos were manually excluded". Size is about 1.9 TB. `depth_meters` is distance-to-camera, not planar depth. Ground-truth meshes require buying the Evermotion assets. — [apple/ml-hypersim README](https://github.com/apple/ml-hypersim)

**ARKitScenes (Apple; iPad Pro LiDAR + Faro laser GT)**
- 5,047 captures of 1,661 unique scenes. High- and low-resolution depth data is available for a subset of 2,257 captures of 841 scenes. The README says "Please refer to the LICENSE file for detailed information on using the dataset" and gives the contact ARKitScenes-license@group.apple.com. — [ARKitScenes README](https://github.com/apple/ARKitScenes)
- The LICENSE was changed on 10 Sep 2024 ("Updated commercial terms") and 21 Sep 2024 ("Separated out 'commercial terms' from 'generic, non-commercial terms'"). — [ARKitScenes LICENSE commit history](https://github.com/apple/ARKitScenes/commits/main/LICENSE)
- Current text has a base grant that is "personal, non-commercial … for non-commercial purposes only". Its separate "**Commercial License terms**" section grants a licence without the non-commercial limit "If in every month prior to August, 2024, the monthly active users of the products or services made available by or for Licensee, or Licensee's affiliates, was less than 700 million". Licensees at or above 700M MAU must request a licence. The text grants rights to "this original Apple software (the 'Apple Software')" and does not mention data or model training. — [ARKitScenes LICENSE](https://github.com/apple/ARKitScenes/blob/main/LICENSE)
- Earlier mirrors and third-party code describe ARKitScenes as CC BY-NC-SA 4.0. This appears to predate the Sept 2024 change. — [Ultralytics ARKitScenes docs](https://docs.ultralytics.com/datasets/depth/arkitscenes) (search snippet; secondary)
- Paper: reference scans come from a Faro Focus S70. iPad LiDAR depth is 256x192 and the laser-derived GT depth is 1920x1440. — [ARKitScenes paper (ar5iv)](https://ar5iv.labs.arxiv.org/html/2111.08897) [older, 2021]

**ScanNet / ScanNet++**
- ScanNet: "Researcher shall use the Database only for non-commercial research and educational purposes". If the researcher works for a for-profit company, the employer is also bound. Code is MIT. Data is obtained by emailing a signed TOS. — [ScanNet GitHub](https://github.com/ScanNet/ScanNet); [ScanNet terms mirrored on HF](https://huggingface.co/datasets/Pointcept/scannet-compressed/blob/main/README.md)
- ScanNet++: "only for non-commercial research and educational purposes. Commercial use is strictly prohibited". It adds a GDPR duty to delete person-specific data on request and is governed by German law. Data includes 33 MP DSLR images, a laser scan and iPhone 13 Pro LiDAR depth at 256x192. The docs say there are "no intrinsics for Lidar depth provided by the iPhone". — [ScanNet++ terms PDF](https://scannetpp.mlsg.cit.tum.de/scannetpp/static/scannetpp-terms-of-use.pdf); [ScanNet++ docs](https://scannetpp.mlsg.cit.tum.de/scannetpp/documentation)

**NYU Depth V2**
- The official page asks users to cite the paper. No licence was found there. HF mirrors are inconsistent: the preprocessed fast-depth copy says MIT, while the card and script say Apache 2.0. — [NYU Depth V2 page](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html); [HF mirror](https://huggingface.co/datasets/sayakpaul/nyu_depth_v2)
- Raw NYU has 407k frames (cited in the HF guide). — [HF blog](https://huggingface.co/blog/Isayoften/monocular-depth-estimation-guide)

**DIODE**
- "The DIODE dataset and the code is released using the MIT license." Depth GT comes from a FARO Focus S350 survey laser scanner and covers indoor and outdoor scenes. — [diode-dataset.org](https://diode-dataset.org/); [DIODE paper](https://arxiv.org/abs/1908.00463) [older, 2019]

**Taskonomy / Omnidata**
- The Taskonomy dataset EULA (rev. 21 Oct 2021) restricts use of the data to non-commercial use. The code is MIT. The Omnidata starter-dataset EULA (rev. 21 Feb 2023) incorporates the component dataset EULAs (Taskonomy, Replica, Hypersim, GSO, Gibson, 2D3DS…). — [Taskonomy data LICENSE](https://github.com/StanfordVL/taskonomy/blob/master/data/LICENSE); [Omnidata LICENSE](https://github.com/EPFL-VILAB/omnidata-tools/blob/main/LICENSE) (via search snippets)

**Replica**
- "Researcher may use, modify, improve and/or publish the Dataset only in connection with a research or educational purpose that is non-commercial or not-for-profit in nature". For-profit employers are bound too. — [Replica LICENSE](https://github.com/facebookresearch/Replica-Dataset/blob/main/LICENSE)

**Matterport3D / HM3D**
- The Matterport academic EULA grants a licence "to use the Matterport Dataset for non-commercial academic purposes only", with flow-down obligations when redistributing. HM3D is "free and available here for academic, non-commercial research" under the same EULA. — [Matterport EULA](https://matterport.com/legal/matterport-end-user-license-agreement-academic-use-model-data); [HM3D repo](https://github.com/facebookresearch/habitat-matterport3d-dataset); [AI Habitat terms](https://aihabitat.org/terms-of-use)

**SUN RGB-D / iBims-1**
- SUN RGB-D has 10,335 RGB-D images from four sensors and includes NYU Depth v2, Berkeley B3DO and SUN3D images. No licence text was found on the page. — [SUN RGB-D](https://rgbd.cs.princeton.edu/)
- iBims-1 is a test-only benchmark for single-image depth: DSLR images with high-accuracy laser-scanner depth, low noise and sharp edges. No licence text was found on the page. — [iBims-1 (TUM)](https://www.asg.ed.tum.de/lmf/ibims1/)

**Egocentric / head-mounted (closest to smart glasses)**
- **Aria Digital Twin (ADT):** 200 sequences (about 400 min) in 2 real indoor scenes (Meta offices), recorded with Aria glasses. Depth maps and instance segmentation are derived from the full digital-twin reconstruction. It also includes 398 objects, eye gaze and body pose. — [ADT page](https://www.projectaria.com/datasets/adt/)
- ADT licence (last updated 24 Sep 2023): use only "to conduct non-commercial research"; "you may not use the Dataset to develop any product that is currently" (or intended to be) commercially available; no distribution of the Dataset or derived works without Meta's written permission. Commercial enquiries go to projectaria@meta.com. — [ADT licence](https://www.projectaria.com/datasets/adt/license/)
- **Aria Synthetic Environments (ASE):** 100,000 synthetic multi-room interiors, about 8,000 3D objects, about 2-minute trajectories, a simulated Aria RGB camera and lens, and per-frame 2D depth maps. — [ASE page](https://www.projectaria.com/datasets/ase/)
- ASE licence (last updated 7 Apr 2023): non-commercial research only, with the same no-product-development and no-distribution clauses as ADT. — [ASE licence](https://www.projectaria.com/datasets/ase/license/)
- **HOI4D:** 2.4M RGB-D egocentric video frames, 4,000 sequences, 9 participants, 800 object instances, 610 indoor rooms. This is hand-object interaction at arm's length. Licence is **CC BY-NC 4.0**. The arXiv versions report different counts; the CVPR figures are used here. — [HOI4D project page](https://hoi4d.github.io); [HOI4D CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Liu_HOI4D_A_4D_Egocentric_Dataset_for_Category-Level_Human-Object_Interaction_CVPR_2022_paper.html) [older]
- **Ego-Exo4D:** licence information conflicts. A third-party mirror of the official docs says the agreement covers "research and commercial use, with restrictions on redistribution". Vendor blogs (CloudPano, which sells commercial datasets) say CC BY-NC 4.0. — [Ego-Exo4D paper](https://arxiv.org/html/2311.18259v3); [Meta blog](https://ai.meta.com/blog/ego-exo4d-video-learning-perception/) (search snippets; unverified)

### Inferences
- **Near-field content:** HOI4D (hands and objects at arm's length, egocentric) and ADT (egocentric, people and objects in rooms, glasses camera) are the best match for 0.3-2 m glasses viewpoints. Both are non-commercial. NYU and SUN RGB-D (Kinect-era, handheld, room-scale) and ARKitScenes and ScanNet++ (handheld scanning) include furniture at 0.5-2 m. They are not dominated by hands or people at arm's length. Hypersim **deliberately excluded images with people**, so the current checkpoint has had little or no supervised exposure to people at conversational distance. This is a likely weakness for an assistive device.
- **Commercial-safe pool for a product:** Hypersim (CC BY-SA 3.0; share-alike may attach to redistributed data, though whether it reaches trained weights is a legal question), DIODE (MIT), ARKitScenes (only if Apple confirms the 2024 commercial terms cover the data) and the team's own captures. Everything else should be used only for research and evaluation unless licensed.
- For a student or research prototype that will not be productised, the non-commercial datasets are usable. Switching to a commercial product later would mean retraining without them.

### Gaps
- Whether the ARKitScenes "Commercial License terms" apply to the dataset (data) and to models trained on it is not stated. Email ARKitScenes-license@group.apple.com.
- No licence was found for NYU Depth V2 (official), SUN RGB-D or iBims-1.
- Ego-Exo4D: authoritative licence text and whether per-frame depth GT exists were not confirmed.
- Per-dataset distance histograms (fraction of pixels in 0.3-2 m) were not found for any dataset.
- No source found for a public dataset called "EgoDepth". Not verified.

## 3. Collecting our own data: iPhone/iPad LiDAR apps, RealSense, 8x8 ToF, and how many images

### Takeaway
iPhone/iPad Pro LiDAR gives 256x192 depth plus a 3-level confidence map, aligned to RGB with per-frame intrinsics and poses, at a range of up to 5 m. Stray Scanner (free, MIT, documented format) is the most training-friendly exporter. Record3D is cheap but its RGBD-video export caps depth at 3 m. Accuracy is around ±1 cm for small objects. Apple warns confidence drops on highly reflective or light-absorbing surfaces, and transparent objects are missed. A RealSense D405 is ideal at 7-50 cm (hands and near objects). The VL53L5CX 8x8 ToF (64 zones, up to 4 m) is too sparse for dense supervision but useful for scale. Published fine-tunes use roughly 1K-60K real frames. No paper was found that measures DA-V2-S metric gains from only a few hundred frames.

### Cited Findings
**Capture apps and export formats**
- **Stray Scanner** (free on the App Store, MIT licence) exports `rgb.mp4` (HEVC), `depth/` as **16-bit PNG, 256x192, depth in millimetres**, and `confidence/` PNGs with values 0, 1 or 2. `odometry.csv` holds per-frame pose (x, y, z, quaternion) and per-frame **fx, fy, cx, cy**. It also exports `camera_matrix.csv`, `imu.csv` and optional distortion data. — [Stray Scanner repo](https://github.com/strayrobots/scanner); [format.md](https://github.com/strayrobots/scanner/blob/main/docs/format.md)
- **Record3D:** free to record 3 videos. US App Store prices are Full $4.99, Basic $3.99, and the "Wi-Fi Streaming & RGBD Videos" pack $2.99. Exports are FBX, glTF, PLY sequence, OBJ and Alembic. In the RGBD-mp4 format, depth is encoded as colour **mapped 0-3 m**. A Python/C++ library streams RGBD from LiDAR or TrueDepth devices. Whether exports include intrinsics was not confirmed. — [App Store](https://apps.apple.com/us/app/id1477716895); [record3d streaming demo](https://github.com/marek-simonik/record3d-simple-wifi-streaming-demo); [PyPI record3d](https://pypi.org/project/record3d/)
- **Polycam:** raw-data export needs **Developer Mode** enabled before capture and must be done on the capturing device. The help article says to use confidence images to filter or weight depth. — [Polycam help: raw data](https://learn.poly.cam/hc/en-us/articles/38276871185044-How-to-Extract-Raw-Data-and-What-Is-Included). A third-party write-up says depth is a 16-bit PNG in mm with low/medium/high confidence. — [polyform write-up (mirror)](https://www.gitlink.org.cn/dnrops/polyform) (secondary)
- **MultiScan** (open-source research scanner app): iOS depth is 16-bit float in metres, confidence is 0-2, and streams are zlib-compressed. — [MultiScan docs](https://3dlg-hcvc.github.io/multiscan/read-the-docs/dataset/files/acquired.html)
- **3D Scanner App:** export contents (depth and confidence per frame) not confirmed.

**LiDAR range and accuracy**
- Apple: the LiDAR Scanner "measures the distance to surrounding objects up to 5 meters away, works both indoors and outdoors". — [Apple Newsroom, Mar 2020](https://www.apple.com/newsroom/2020/03/apple-unveils-new-ipad-pro-with-lidar-scanner-and-trackpad-support-in-ipados/) [older]
- ARKit `ARDepthData.depthMap` gives each pixel's "distance from the plane of the camera in meters" (planar depth). `confidenceMap` lets apps filter lower-accuracy values. ARKit "is less confident about the accuracy of the LiDAR Scanner's depth measurements for surfaces that are highly reflective, or that have high light absorption". — [Apple ARDepthData](https://developer.apple.com/documentation/arkit/ardepthdata); [Apple confidenceMap](https://developer.apple.com/documentation/arkit/ardepthdata/confidencemap)
- iPhone 12 Pro LiDAR gives "an absolute accuracy of ± 1 cm" for small objects with side length > 10 cm, and about ±10 cm for 130 m-scale cliff models. — [Luetzenburg et al., Sci Rep 2021](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8593014/) [older]
- A thesis on the 2020 iPad Pro reports measurement standard deviation "less than half a centimetre within the effective range, 0.2–5 m". — [Aalto thesis (search snippet; not read in full)](https://aaltodoc.aalto.fi/server/api/core/bitstreams/3e6fc65b-6e0e-4471-9e25-6b27c8f31d72/content)
- Prompt Depth Anything (CVPR 2025) calls iPhone LiDAR "low-resolution and noisy". It says it is very noisy for far objects, flickers over time and cannot perceive transparent objects. Because real LiDAR has imprecise edges, the authors built pseudo-GT from reconstruction and FARO scans and used an edge-aware loss. — [PromptDA, arXiv 2412.14015](https://arxiv.org/html/2412.14015)

**Other supervision sensors**
- Intel RealSense D405: "ideal range of 7 cm to 50 cm". Min-Z is 70 mm at 848x480 and 100 mm at 1280x720. — [Intel D405 page](https://intelrealsense.com/depth-camera-d405/); [Intel post on Digi-Key forum](https://forum.digikey.com/t/the-intel-realsense-depth-camera-d405/50822)
- ST VL53L5CX: 4x4 (default) or 8x8 zones, ranging "up to 400 cm", up to 60 Hz. Diagonal FoV is 63° (UM2884) or 65° (datasheet rev 13); the sources conflict. — [ST VL53L5CX](https://www.st.com/en/imaging-and-photonics-solutions/vl53l5cx.html); [UM2884](https://st.com/resource/en/user_manual/um2884-a-guide-to-using-the-vl53l5cx-multizone-timeofflight-ranging-sensor-with-a-wide-field-of-view-ultra-lite-driver-uld-stmicroelectronics.pdf)

**How many frames do published fine-tunes use?**
- Sensors 2026 curriculum (DA-V2 metric, ViT-S/B/L): Hypersim 59.5K, then ScanNet 19.5K, then NYU 43.2K, then **SUN RGB-D 4.8K pairs**. The last stage alone cut ViT-S per-object MAE by 30.5% (details in Q6). — [Ali & Jun, Sensors 26(16):5013, Aug 2026](https://www.mdpi.com/1424-8220/26/16/5013)
- FocusDepth (2026) fine-tuned DA2 and DA3 for 5 epochs on 4×A100-80GB. The pool was NYU 0.8K, YCB-Video 1.2K, TUM RGB-D 12.5K, RLBench 1.7K and RoboTwin 4.3K train images (20.5K total). — [FocusDepth, arXiv 2605.11756](https://arxiv.org/html/2605.11756)
- PromptDA trained on ARKitScenes (40K images) and ScanNet++ (about 60K images from 230 scenes) plus Hypersim. — [PromptDA](https://arxiv.org/html/2412.14015)
- HF community ViT-S fine-tune: 40K NYU frames. — [HF blog](https://huggingface.co/blog/Isayoften/monocular-depth-estimation-guide)

### Inferences
- **Recommended capture stack:** an iPhone or iPad Pro with Stray Scanner (free, documented, per-frame intrinsics and confidence). Keep only confidence = 2 pixels as labels. Upsample LiDAR depth to the training resolution with nearest-neighbour or masked resizing and keep a validity mask. Do not interpolate across edges.
- **Record3D's 0-3 m depth cap** in the RGBD-mp4 export is fine for 0.3-2 m targets, but it clips background. Prefer formats with raw metric depth.
- **Camera mismatch:** an iPhone wide camera is not the glasses camera. To learn the glasses' intrinsics, collect at least some frames with the actual glasses camera rigidly mounted next to a depth sensor (D405 for under 0.5 m; LiDAR phone or D435-class for 0.5-2 m). Calibrate extrinsics and reproject depth into the glasses image. Otherwise apply a canonical-focal correction (Q7).
- **The 8x8 ToF** gives 64 depth values per frame, which is too sparse to supervise a dense head. It is better used (a) at runtime as a scale anchor (Q6 shows most metric failures are scale errors) or (b) as a cheap sanity label for global-scale losses.
- **Order of magnitude:** published adaptations used about 1K-60K frames. One phone video at 10 fps gives 600 frames per minute, but consecutive frames are highly redundant. A few thousand diverse frames from dozens of rooms is a reasonable first target. This is an inference, not a published threshold.

### Gaps
- No controlled study was found that reports iPhone LiDAR RMSE binned at 0.3 / 0.5 / 1 / 2 m against a calibrated reference.
- No paper found measuring DA-V2-Small metric gains from **a few hundred** custom frames.
- 3D Scanner App exports and current Polycam pricing were not confirmed. Record3D intrinsics in exports were not confirmed.
- Current RealSense D435 or D455 specs were not fetched.

## 4. Distillation / pseudo-labels from a large teacher, and licence implications

### Takeaway
Pseudo-labelling unlabeled frames with a big teacher is how DA-V2 itself was built (62M pseudo-labelled real images). It works for relative depth, and Distill Any Depth shows modest further gains. For metric pseudo-labels, licence matters. **DA3METRIC-LARGE (Apache-2.0)**, **MoGe-2 (MIT)** and Metric3D code (BSD-2) are commercially usable teachers. **Depth Pro weights (Apple AMLR licence) are research-only**, and their definition of derivatives includes retraining and fine-tuning. DA3-LARGE, DA3-GIANT and DA-V2-Large relative weights are CC BY-NC 4.0.

### Cited Findings
- DA-V2's own pipeline: the teacher is DINOv2-G trained only on synthetic data (5 datasets, 595K images, bs 64, 160K iters). It pseudo-labels **62M unlabeled real images** from 8 datasets. Students (S/B/L/G) train only on pseudo-labelled real images (bs 192, 480K iters, Adam, lr 5e-6 encoder and 5e-5 decoder). The top 10% largest-loss regions are ignored, and a feature-alignment loss is added. — [DA-V2 paper](https://arxiv.org/html/2406.09414)
- **Distill Any Depth** (Feb 2025, rev. Apr 2025): the primary teacher is DA-V2-Large, with GenPercept as a diffusion "assistant" teacher sampled 7:3. Distillation uses **200K unlabeled SA-1B images**, 20K iterations, batch size 8, on a **single V100**. On NYUv2 (relative, scale-and-shift aligned), AbsRel goes from **0.045 to 0.043** and δ1 from 0.979 to 0.981 versus DA-V2. There is no NYU number for ViT-S. On ETH3D, a DA-S student improves AbsRel from 0.110 to 0.098. The output is relative depth only. — [Distill Any Depth, arXiv 2502.19204v2](https://arxiv.org/html/2502.19204v2). Code is MIT and HF weights are tagged apache-2.0. — [LICENSE](https://github.com/Westlake-AGI-Lab/Distill-Any-Depth/blob/main/LICENSE); [HF](https://huggingface.co/xingyang1/Distill-Any-Depth)
- **DepthART** (Jul 2026) distils DA-V2-Large into tiny TinyViM+DPT students (6.0M, 11.4M and 32.6M params). It warns that "fully fine-tuning tiny models on a single metric dataset might easily overwrite the transferable depth cues". After full NYU fine-tuning, zero-shot iBims-1 affine-invariant RMSE worsens from 0.333 to 0.421. Freezing the encoder and adding camera and scale modules gives iBims δ1 0.713, versus 0.572 without freezing. Hardware was one A800; total hours are not reported. — [DepthART, arXiv 2607.17099](https://arxiv.org/html/2607.17099v1)
- **Teacher licences** (Hugging Face licence tags and repo licences checked 2 Dec 2026):
  - Depth Pro weights are `apple-amlr`. They may be used "exclusively for Research Purposes", which "does not include any commercial exploitation, product development or use in any commercial product or service". "Model Derivatives" means any models or other artifacts created by modifying the model or its training, or "by any retraining, fine-tuning". — [apple/DepthPro LICENSE](https://huggingface.co/apple/DepthPro/blob/main/LICENSE)
  - The Depth Pro code repo has a separate Apple software licence. — [ml-depth-pro LICENSE](https://github.com/apple/ml-depth-pro/blob/main/LICENSE)
  - DA3 model zoo: DA3METRIC-LARGE (0.35B) **Apache 2.0**, DA3MONO-LARGE Apache 2.0, DA3-SMALL and DA3-BASE Apache 2.0. DA3-LARGE, DA3-GIANT and DA3NESTED-GIANT-LARGE (including the -1.1 versions) are **CC BY-NC 4.0**. DA3METRIC output converts to metres as `focal * net_output / 300`. — [Depth-Anything-3 README](https://github.com/ByteDance-Seed/Depth-Anything-3); [HF DA3METRIC-LARGE](https://huggingface.co/depth-anything/DA3METRIC-LARGE)
  - MoGe: code MIT, `moge-2-vitl-normal` and `moge-2-vits-normal` tagged MIT. — [MoGe LICENSE](https://github.com/microsoft/MoGe/blob/main/LICENSE); [HF moge-2-vitl-normal](https://huggingface.co/Ruicheng/moge-2-vitl-normal)
  - Metric3D code: BSD 2-Clause. — [Metric3D LICENSE](https://github.com/YvanYin/Metric3D/blob/main/LICENSE)
- PromptDA used scene reconstructions (ZipNeRF) plus FARO scans as pseudo-GT for real iPhone data, because raw LiDAR edges are poor. — [PromptDA](https://arxiv.org/html/2412.14015)

### Inferences
- **Practical recipe for 4Sight:** capture unlabeled glasses-camera video, ideally with the target camera. Label it with DA3METRIC-LARGE (Apache-2.0, needs focal length) or MoGe-2 (MIT). Where LiDAR, ToF or D405 data exists, rescale the teacher's output per frame to the sensor (median or RANSAC scale fit on high-confidence pixels). Then train ViT-S on a mix of real-sensor labels, scale-corrected teacher labels and some Hypersim to limit forgetting. Ignore the highest-loss 10% of pixels, as DA-V2 does.
- Distilling from Depth Pro into a product model is high-risk under the AMLR licence: its derivative definition explicitly covers "artifacts" created through training. Use it only for research and evaluation.
- Because relative-depth distillation gains on NYU are small (AbsRel 0.045 to 0.043), the bigger lever for close-range **metric** accuracy is likely correct scale and camera adaptation, not better relative structure. See Q6, where failures are mostly scale.

### Gaps
- Metric3D v2 **weights** licence was not confirmed (HF card not found). DA3METRIC and MoGe-2 accuracy specifically at 0.3-2 m was not found.
- No paper found that distils a metric teacher into DA-V2-Small for an indoor or egocentric target and reports near-range gains.
- Whether training on outputs (pseudo-labels) of a CC BY-NC model creates an "Adapted Material" or derivative is a legal question with no authoritative answer found.

## 5. Compute: GPU-hours, free tiers (Colab/Kaggle), rented GPU prices, laptop CPU

### Takeaway
Fine-tuning ViT-S (about 25M params) at 518x518 on 10K-50K images is a single-GPU job. Rough estimate: a few to about 10 GPU-hours on a 24 GB card, which is under US$10 at RunPod community 4090 rates ($0.34/h as of 1 Dec 2026). It also fits in Kaggle's free weekly GPU quota (about 30 h/week, from secondary sources). Laptop-CPU training is impractical except for tiny head-only experiments. No source publishes an official GPU-hour figure for DA-V2 metric fine-tuning, so measure throughput on your own hardware.

### Cited Findings
- Official launcher: **8 GPUs × bs 4, 120 epochs, ViT-L** at 518. GPU type and hours are not stated. — [dist_train.sh](https://github.com/DepthAnything/Depth-Anything-V2/blob/main/metric_depth/dist_train.sh)
- Other reported setups:
  - PromptDA (ViT-L): 200K steps, bs 2, 8 GPUs; no hours given. — [PromptDA](https://arxiv.org/html/2412.14015)
  - FocusDepth: 4×A100-80GB, 5 epochs, 1008x1008 input. — [FocusDepth](https://arxiv.org/html/2605.11756)
  - Distill Any Depth: 1×V100, 20K iters, bs 8. — [Distill Any Depth](https://arxiv.org/html/2502.19204v2)
  - Underwater DA-V2 ViT-S fine-tune: 20 epochs, bs 4, "constrained by GPU memory". — [arXiv 2507.02148](https://arxiv.org/html/2507.02148)
- Throughput reference: the DA-V2 ViT-S depth branch runs at **40.17 ms (FP32) / 10.79 ms (FP16) at 518x518** on an NVIDIA A40, for inference. — [Sensors 2026](https://www.mdpi.com/1424-8220/26/16/5013)
- **RunPod** (page states "Updated December 1, 2026"), on-demand per hour, Community / Secure:
  - RTX 4090 24GB: $0.34 / $0.89
  - RTX 5090: $0.69 / $1.39
  - L4: $0.44 / $0.69
  - L40S: $0.79 / $1.09
  - A100 PCIe 80GB: $1.19 / $2.09
  - A100 SXM 80GB: $1.39 / $2.19
  - H100 PCIe: $1.99 / $2.89
  - H100 SXM: $2.69 / $4.39
  - Source: [RunPod pricing](https://www.runpod.io/pricing)
- **Lambda** (fetched 2 Dec 2026; no "updated" date on the page), 1x on-demand per GPU-hour:
  - A6000 48GB: $1.09
  - A10 24GB: $1.29
  - A100 40GB (PCIe or SXM): $1.99
  - GH200: $2.59
  - H100 PCIe: $3.79
  - H100 SXM: $4.89
  - B200: $7.99
  - Prices exclude tax. — [Lambda pricing](https://lambda.com/pricing)
- **Vast.ai:** the pricing page showed no numeric prices when fetched (live widget). — [Vast.ai pricing](https://vast.ai/pricing)
- **Google Colab:** Pro includes 100 compute units/month and Pro+ 500 (Workspace post, Jun 2024) [older]. A blog table gives about $10 per 100 units and about 5.40 units/h for A100 40GB and 7.52 units/h for A100 80GB. — [Google Workspace Updates](https://workspaceupdates.googleblog.com/2024/06/google-workspace-colab-pro-and-colab-pro-plus.html); [McCormick, Colab GPUs features & pricing](https://mccormickml.com/2024/04/23/colab-gpus-features-and-pricing/) (secondary; current official Pro price not confirmed)
- **Kaggle:** secondary sources report about **30 GPU-hours/week** (resets Saturday 00:00 UTC). Session caps are reported as 9 h or 12 h (sources conflict). GPUs are listed as P100 16GB or 2×T4. One 2026 source claims P100 was retired on 15 Sep 2026 (unverified). Phone verification is required. — [NVIDIA blog on Kaggle GPUs](https://developer.nvidia.com/blog/how-kaggle-makes-gpus-accessible-to-5-million-data-scientists/) [older]; [aicreditmart Kaggle 2026 guide](https://aicreditmart.com/ai-credits-providers/kaggle-free-gpu-tpu-30-hours-week-access-guide-2026/) (secondary)
- The HF community guide recommends Kaggle over Colab for this fine-tune and ran ViT-S on 40K NYU frames with 2 processes (2 GPUs). — [HF blog](https://huggingface.co/blog/Isayoften/monocular-depth-estimation-guide)

### Inferences
These are back-of-envelope estimates, not published numbers.
- **Per-step cost:** a training step costs roughly 3x a forward pass. With FP16 inference at about 11 ms per 518² image on an A40, ViT-S training should manage very roughly 30-90 images/s on a 4090, A40 or A100-class GPU with batching and AMP.
- **10K images × 20 epochs** (200K image-steps) is about 0.6-2 GPU-hours. **50K × 20 epochs** (1M image-steps) is about 3-10 GPU-hours.
- **Cost:** at $0.34/h (RunPod community 4090) that is under about $4. At $1.19/h (A100 80GB PCIe community) it is under about $12.
- **Free tiers:** a full run fits in one or two Kaggle sessions (T4s are slower; expect maybe 2-4x longer than a 4090) and within the weekly 30 h. Colab Pro's 100 units cover about 18 h of A100-40GB at 5.4 units/h.
- **Laptop CPU:** ViT-S forward at 518² on a laptop CPU is likely hundreds of ms to over 1 s per image, so training is about 1-3 s per image-step. 200K image-steps would take days to over a week. This is feasible only for a few hundred images at reduced resolution, or for training just the DPT head on cached encoder features.
- **Fit check:** the official 24 GB-class recipe uses bs 4 per GPU for ViT-L. ViT-S at bs 8-16 should fit on a 16 GB T4 with AMP. Verify by running.

### Gaps
- No published GPU-hours exist for DA-V2 metric (any size). A search snippet cited "roughly 20 hours on a single A100" for a ViT-L DA-V2 fine-tune (80K steps, bs 2 for L and bs 8 for S/B) but the source paper could not be verified (PDF too large), so it is excluded as unconfirmed.
- Official Colab Pro monthly price and official Kaggle quota page were not retrieved (pages render client-side). Vast.ai prices were not available.

## 6. Expected gains: zero-shot vs fine-tuned (NYU AbsRel/δ1), near-range error

### Takeaway
On NYU, the shipped **DA-V2 Metric-Hypersim ViT-S scores δ1 0.818 / AbsRel 0.143 / RMSE 0.515 m zero-shot**. ViT-S **fine-tuned on NYU** scores δ1 0.961 / AbsRel 0.073 / RMSE 0.261 m. So in-domain metric fine-tuning roughly halves AbsRel and RMSE. Small real-data adaptations of a few thousand frames (SUN RGB-D, 4.8K) cut object-distance MAE by about 30%. A November 2026 study finds most remaining metric failures are scale errors: 98.3% stop failing after scale correction. No paper found reports errors binned to 0.3-2 m for these models.

### Cited Findings
- **Zero-shot on NYU Depth V2 (654 test images), no median scaling:**

  | Model (DA-V2 metric Hypersim) | δ1 | AbsRel | RMSE |
  |---|---|---|---|
  | ViT-S | 0.8175 | 0.1432 | 0.5146 |
  | ViT-B | 0.8585 | 0.1317 | 0.4760 |
  | ViT-L | 0.8815 | 0.1262 | 0.4741 |

  — [Ali & Jun, Sensors 2026, Table A1](https://www.mdpi.com/1424-8220/26/16/5013)
- **In-domain NYU fine-tuned** (ZoeDepth pipeline + DA-V2 encoder), δ1 / AbsRel / RMSE:

  | Model | δ1 | AbsRel | RMSE |
  |---|---|---|---|
  | ViT-S | 0.961 | 0.073 | 0.261 |
  | ViT-B | 0.977 | 0.063 | 0.228 |
  | ViT-L | 0.984 | 0.056 | 0.206 |

  — [DA-V2 paper Table 4a](https://arxiv.org/html/2406.09414)
- **Same Sensors paper, 4-stage curriculum** (Hypersim, then ScanNet, then NYU, then SUN RGB-D):
  - ViT-S on NYU reaches δ1 0.9286 and AbsRel 0.0922.
  - ViT-S on SUN RGB-D dense depth reaches δ1 0.881, versus 0.839 for a SUN-only baseline. AbsRel goes 0.318 to 0.149 and RMSE 1.110 m to 0.370 m.
  - SUN RGB-D adaptation (4.8K pairs) cuts per-object distance MAE: ViT-S 0.1851 m to 0.1286 m (−30.5%), ViT-B 0.1676 to 0.1087 m, ViT-L 0.1732 to 0.1059 m (−38.6%).
  - A distance-binned figure exists, but its numbers are not in the text. It states "MAE and δ1 remain highly accurate for distances up to 4 m". The training cap was 0.1-10 m for NYU and ScanNet and 0.1-8 m for SUN RGB-D.
  - Source: [Sensors 2026](https://www.mdpi.com/1424-8220/26/16/5013)
- **FocusDepth** (relative depth, scale-and-shift aligned; box-prompt medians):
  - RLBench foreground AbsRel: DA2 zero-shot 0.097, DA2 fine-tuned 0.066. DA3 zero-shot 0.147, DA3 fine-tuned 0.095.
  - RLBench global, DA3: 0.134 to 0.042.
  - The authors say strong image-level depth "does not by itself ensure reliable focusable depth estimation on manipulation-oriented and object-centric scenes".
  - Source: [FocusDepth](https://arxiv.org/html/2605.11756)
- **Fine-tuning on mismatched data can hurt.** A DA-V2 ViT-S fine-tune on synthetic underwater data (from Hypersim, SiLog, 20 epochs) improved SQUID AbsRel from 0.5242 to 0.4465 and FLSea-Red Sea from 0.2569 to 0.2266. FLSea-Canyon got worse, 0.3576 to 0.3620. — [arXiv 2507.02148](https://arxiv.org/html/2507.02148)
- **PromptDA on ScanNet++:** DA-V2 zero-shot with LiDAR alignment AbsRel 0.0402 versus a fine-tuned DA-V2 0.0371. The LiDAR-prompted model reaches 0.0175. The extracted table was garbled, so the row mapping is uncertain. — [PromptDA Table 2](https://arxiv.org/html/2412.14015)
- **Failures are mostly scale** ("What the Averages Hide", Nov 2026; 11 architectures, 7 everyday-scene benchmarks, 4,406 images): the best evaluation still fails (metric δ1 < 0.5) on 7.7% of images. 78.8% of failures have intact structure, and "after scale correction 98.3% no longer fail". — [arXiv 2611.20518](https://arxiv.org/abs/2611.20518)
- DepthART: tiny-model full fine-tuning on NYU hurts zero-shot generalization (iBims affine RMSE 0.333 to 0.421). — [DepthART](https://arxiv.org/html/2607.17099v1)

### Inferences
- Moving from zero-shot to in-domain fine-tuning should reduce AbsRel by about 2x (0.143 to 0.073 on NYU) **if** the training data matches the deployment camera and scenes. Expect smaller but meaningful gains (−20% to −40% distance MAE) from a few thousand frames, as with SUN RGB-D 4.8K.
- Since most metric failures are global-scale errors, a runtime scale correction from the onboard 8x8 ToF may capture much of the near-range gain even without fine-tuning. For example, fit a per-frame scale on the 64 zones with outlier rejection. Fine-tuning plus ToF scale anchoring should stack. This is a hypothesis to test.
- Near-range (0.3-2 m) error is not measured anywhere found. Build an in-house test set of glasses-camera frames with D405 and LiDAR GT, and report AbsRel and δ1 per bin (0.3-0.5, 0.5-1, 1-2 m).

### Gaps
- No published distance-binned (0.3-2 m) errors for DA-V2-S metric, zero-shot or fine-tuned.
- No published numbers for DA-V2-S metric fine-tuned on egocentric/glasses data or on ARKitScenes alone.
- A claim from a mobile-AR paper (DA-V2 on iPhone median AbsRel 0.77 vs MoGe-2 0.23, arXiv 2611.18679) was seen only in a search summary. The model variant was unclear, so it is not used.

## 7. Pitfalls: camera overfitting, focal mismatch, LiDAR noise, depth conventions, privacy

### Takeaway
The main risks are:
- Learning one camera's focal length implicitly. DA-V2 metric has no intrinsics input and was trained on Hypersim's fixed focal length.
- Mixing distance-to-camera with planar depth.
- Trusting LiDAR on reflective, dark or transparent surfaces and at edges.
- Over-fitting a tiny model to a narrow dataset.
- Collecting identifiable faces.

Mitigations: canonical-focal label scaling, a confidence mask, mixed-data training with a frozen or low-lr encoder, and on-device face blurring (EgoBlur, Apache-2.0) before anything is saved.

### Cited Findings
- **Focal ambiguity:** Metric3D maps training images into a canonical camera, either by transforming images or by transforming depth labels by focal ratio. This resolves metric ambiguity from varying focal lengths. Only the focal length is needed at test time. — [Metric3D, arXiv 2307.10984](https://arxiv.org/abs/2307.10984); [Metric3D v2, arXiv 2404.15506](https://arxiv.org/abs/2404.15506)
- DA3METRIC requires focal length at inference (`focal * net_output / 300`). — [DA3 README](https://github.com/ByteDance-Seed/Depth-Anything-3)
- DA-V2's Hypersim loader assumes **1024x768 with focal 886.81 px** when converting distance to depth. — [hypersim.py](https://github.com/DepthAnything/Depth-Anything-V2/blob/main/metric_depth/dataset/hypersim.py)
- In the "averages hide" study, ground-truth intrinsics reduce failures but do not remove them. — [arXiv 2611.20518](https://arxiv.org/abs/2611.20518)
- **Depth convention:** Hypersim `depth_meters` is distance-to-camera, not planar. — [ml-hypersim](https://github.com/apple/ml-hypersim). ARKit `depthMap` is distance from the camera plane (planar). — [Apple ARDepthData](https://developer.apple.com/documentation/arkit/ardepthdata)
- **LiDAR noise:** lower confidence on "highly reflective" or "high light absorption" surfaces. — [Apple confidenceMap](https://developer.apple.com/documentation/arkit/ardepthdata/confidencemap). Transparent objects are missed, far range is noisy, there is temporal flicker, and edges are imprecise. — [PromptDA](https://arxiv.org/html/2412.14015). Native LiDAR is 256x192, and ScanNet++ notes there are no separate LiDAR intrinsics. — [ScanNet++ docs](https://scannetpp.mlsg.cit.tum.de/scannetpp/documentation)
- **Overfitting:** tiny models fully fine-tuned on one metric dataset lose transferable cues (DepthART). Domain fine-tuning can regress on some subsets (underwater FLSea-Canyon). — [DepthART](https://arxiv.org/html/2607.17099v1); [arXiv 2507.02148](https://arxiv.org/html/2507.02148)
- **Privacy tooling:** EgoBlur (Meta) detects faces and licence plates. It is Apache-2.0 and "available for use for both research and industry applications". It uses FasterRCNN models (about 104M params each) trained on 23M images and 790M boxes, outputs rectangular boxes, and reports over 90% recall on benchmarks. — [Project Aria EgoBlur](https://projectaria.com/tools/egoblur); [HF projectaria/EgoBlur](https://huggingface.co/projectaria/EgoBlur); [EgoBlur paper](https://arxiv.org/abs/2308.13093)
- Hypersim removed images with people from its public release. ScanNet++ terms impose a GDPR duty to delete person-specific data on request. These are examples of dataset-level privacy handling. — [ml-hypersim](https://github.com/apple/ml-hypersim); [ScanNet++ terms](https://scannetpp.mlsg.cit.tum.de/scannetpp/static/scannetpp-terms-of-use.pdf)

### Inferences
- **Camera.** For the glasses camera, either fine-tune on frames from that camera, or rescale all labels to a canonical focal before training (depth × f_canonical / f_actual) and invert at inference. If the glasses camera is wider than Hypersim's (about 60° horizontal FoV from 1024 px at f = 886.81), the shipped model will show a systematic scale bias.
- **Depth convention.** Convert every source to planar depth in metres before training (ARKit is already planar). Fisheye Aria data needs undistortion or a ray-depth convention.
- **LiDAR labels.** Mask confidence < 2, mask dark, glossy or glass regions where possible, and erode depth-edge pixels by 1-2 LiDAR pixels before upsampling.
- **Overfitting.** Mix 20-50% Hypersim (or other prior data) into each batch, keep encoder lr 10x lower than the decoder (as in the official recipe), and consider freezing early encoder blocks. Hold out entire rooms and capture sessions for validation, not random frames.
- **Privacy.** Run EgoBlur on-device or at ingestion before any frame touches disk. Its 90%+ recall is not 100%, so add a manual review pass or a conservative threshold. Store only blurred RGB plus depth, record consent from people filmed, and keep a deletion procedure.

### Gaps
- No quantitative study was found of iPhone LiDAR error on dark or black surfaces versus distance.
- EgoBlur recall on the target glasses camera at close range (faces at 0.5-2 m, partially cropped) is not measured.
- Legal advice on GDPR or other jurisdictions for egocentric capture was not researched here.
