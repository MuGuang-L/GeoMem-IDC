<div align="center">

# GeoMem-IDC: Geometry-Aware Memory & Closed-Loop Inverse Dynamics Control for Frozen World Models

**Unlocking 497-Frame Spatial, Object, and Human Memory in Distilled Interactive World Models Without Mutating DiT Weights**

[![Technical Report PDF](https://img.shields.io/badge/Technical%20Report-PDF-b31b1b.svg)](docs/technical_report.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Backbone](https://img.shields.io/badge/Backbone-Matrix--Game%203.0%20(INT8)-blue.svg)](https://huggingface.co/Skywork/Matrix-Game-3.0)
[![Benchmark](https://img.shields.io/badge/Benchmark-WorldMemBench%20497f-orange.svg)](https://github.com/WorldMemBench)
[![Peak VRAM](https://img.shields.io/badge/VRAM%20Overhead-+0.00%20GB%20(22.22%20GB)-brightgreen.svg)](patches/stage1_geometric_memory.patch)

**English** | [简体中文](README_zh.md)

</div>

---

## Visual Teaser: Single-Shot Blind `heldout_LOCKED` Rollouts (497 Frames)

> Both examples below are **strictly zero-peek blind test scenes** (`heldout_LOCKED`, never seen during Stage 1 design or Stage 2 calibration). Left: Official `Matrix-Game 3.0` (`B0`). Right: **`GeoMem-IDC` (Stage 1 + Frozen-DiT `Hindsight-IDC v3`)**.

| Blind Environment Revisit (`hold_04_env_lrud`: `Rot RPE -61%`, `Env Rec +45.6%`) | Blind Human Identity Revisit (`hold_10_hum_lrlrlr`: `HumID 0.000 → 0.538`, `HumApp 0.000 → 0.849`) |
| :---: | :---: |
| ![Blind Environment Teaser](assets/teasers/teaser_blind_hold04_lrud.gif) | ![Blind Human Portrait Teaser](assets/teasers/teaser_blind_hold10_human.gif) |

<details>
<summary><b>Click to view 3-column ablation GIF on <code>dev_04_env_lrud</code> (<code>B0</code> | <code>Stage 1 + PitchFix</code> | <code>GeoMem-IDC Full</code>)</b></summary>
<p align="center">
  <img src="assets/teasers/teaser_dev04_3col_lrud.gif" alt="Dev 3-column ablation teaser" width="95%" />
</p>
</details>

---

## Key Highlights

- **Dual-Bottleneck Discovery (*Memory-Drag Dam-Burst*)**: Repairing long-horizon memory supply alone (**Stage 1**) saturates internal retrieval metrics (`100%` unique slots, `84.03%` union FOV coverage, `max RoPE Δt = 18`), yet unexpectedly *lowers* end-to-end $Q_{30}$-gated recall (`16/27 → 14/27`) because sharper memory frames exert stronger cross-attention **Memory Drag** against an under-actuated, biased INT8 camera plant. Pairing Stage 1 with closed-loop inverse dynamics control (**Stage 2**) unlocks massive gains across **all 7 official $Q_{30}$ memory metrics**.
- **Two Empirical Laws Grounded in 4-Generation Falsification**:
  1. **Law 1 — AdaLN Deep-Block Visual Leakage**: Implementing and falsifying `EAM` (99.8% gradient contraction), `Hindsight-DiffusionNFT` (curved-flow blur), `Hindsight-OVD v1`, and output-gate-frozen `SL-OVD` reveals that adapting *any* content-blind camera AdaLN parameter on small scene sets concentrates `3×` drift in deep DiT blocks `15..29`, dissolving OOD human portraits into gray-green fog (`dev_10 ImgQ = 0.312`).
  2. **Law 2 — INT8 Affine Camera-Dynamics**: The frozen INT8 distilled backbone obeys an affine angular velocity plant $\dot{\omega}_{\text{real},a} = 15(\alpha_{\text{ctx},a} m_a + \beta_{\text{ctx},a})$ with intrinsic drift intercepts ($\beta_y \approx +0.015, \beta_p \approx +0.008$) and BF16-vs-INT8 gain mismatch.
- **Principled Minimalism (`Hindsight-IDC v3`)**: Calibrates a **10-parameter** INT8-native 2-round closed-loop affine + bounded `tanh(drag)` inverse dynamics controller on **10 clean `demo_images`** (~22 min on 1× RTX 4090) while keeping **100% of DiT weights frozen** → **`0%` OOD visual fog**, exact **`0.0` zero-action identity**, **`< 0.05 ms`** inference overhead, and **`+0.00 GB`** peak VRAM (`22.22 GB`).
- **Statistically Significant & Zero Overfitting**: On $N=20$ independent paired rotation scenes (`dev` + strictly blind `heldout_LOCKED`), Primary Memory $Q_{30}$ improves by $\bar{\Delta} = +0.1958$ (95% Bootstrap CI `[+0.1038, +0.3093]`, **16W–2T–2L**, one-sided Wilcoxon **$p = 0.000193$**). Independent blind visual audit doubles full `PASS` (`4/12 → 8/12`) and eliminates catastrophic `FAIL` (`2/12 → 0/12`).

---

## System Architecture

```mermaid
flowchart LR
    U["User Mouse/Pose Cmd m_cmd"] --> IDC["Stage 2: Hindsight-IDC v3<br/>(Frozen-DiT, 10-Param INT8 Affine + tanh Drag)<br/>< 0.05 ms | Exact 0.0 Idle"]
    IDC -->|"Calibrated m_eff"| DIT["Frozen INT8 Matrix-Game 3.0 DiT<br/>(3-Step DMD + MG-LightVAE_v2)"]
    MEM["Historical Latent Pool"] --> S1["Stage 1: Training-Free Geometric Memory<br/>Block-NMS -> Submodular FOV -> Virtual-Anchor RoPE<br/>(+0.00 GB VRAM | 100% Unique | Max dt = 18)"]
    S1 -->|"5 Complementarity-Maximized Slots"| DIT
    S1 -.->|"Memory Pose Discrepancy (drag)"| IDC
    DIT --> VID["497-Frame Consistent World Video"]
    VID -.->|"Offline Calibration Only (10 demo_images, ~22 min)"| DA3["Depth-Anything-3 Hindsight Pose Estimator"]
    DA3 -.->|"2-Round Closed-Loop Fit"| IDC
```

---

## Headline Results: `dev`-12 & Single-Shot Blind `heldout_LOCKED`-12

Evaluated on the full 497-frame `WorldMemBench` suite (`DA3-Giant`, `ViPE`, `SAM2`, `Grounding-DINO`, `DINOv2`, `ArcFace`, `MUSIQ/CLIP`, `seed=42`, Clean-RGB). See [results/dev_ablation.csv](results/dev_ablation.csv), [results/heldout_blind.csv](results/heldout_blind.csv), and the full [Technical Report PDF](docs/technical_report.pdf).

| Official Metric ($Q_{30}$-Gated) | `dev B0` (Official) | `dev Stage 1+PF` | **`dev GeoMem-IDC`** | **Blind `heldout B0`** | **Blind `GeoMem-IDC`** | **Blind Gain** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Unique Memory Slot Ratio** ↑ | 77.1% | 100.0% | **100.0%** | 77.1% | **100.0%** | **+29.7%** |
| **Union FOV Coverage** ↑ | 80.79% | 84.03% | **84.03%** | 80.79% | **84.03%** | **+4.0%** |
| **Max RoPE Temporal $\Delta t$** ↓ | 123 | 18 | **18** | 123 | **18** | **-85.4%** |
| **`Env. Visible Q30`** ↑ | 0.6479 | 0.6465 | **0.7476** | 0.7128 | **0.8193** | **+14.9%** |
| **`Env. Depth Q30`** ↑ | 0.4609 | 0.5269 | **0.5758** | 0.3441 | **0.5997** | **+74.3%** |
| **`Env. Recon Q30`** ↑ | 0.3665 | 0.3563 | **0.4956** | 0.3106 | **0.4315** | **+38.9%** |
| **`Obj. Appearance Q30`** ↑ | 0.4154 | 0.2300 | **0.5198** | 0.2080 | **0.6185** | **+197.3% (3.0×)** |
| **`Obj. Geometry Q30`** ↑ | 0.4225 | 0.2286 | **0.5266** | 0.2069 | **0.5914** | **+185.7% (2.9×)** |
| **`Human Identity Q30`** ↑ | 0.3161 | 0.2668 | **0.5195** | 0.5115 | **0.7134** | **+39.5%** |
| **`Human Appearance Q30`** ↑ | 0.2679 | 0.3922 | **0.5558** | 0.2096 | **0.7615** | **+263.3% (3.6×)** |
| **Total $Q_{30}$ Qualified Slots** ↑ | 16/27 (59.3%) | 14/27 (51.9%) | **22/27 (81.5%)** | 16/27 (59.3%) | **24/27 (88.9%)** | **+50.0%** |
| **`Cam Rot RPE`** ↓ | 0.5855 | 0.4587 | **0.4923** (`0.4009` excl. `dev_08`) | 0.5893 | **0.4461** | **-24.3%** |
| **`Imaging Quality`** ↑ | 0.6837 | 0.6910 | **0.6929** | 0.7317 | **0.7187** | **0/60 fog** |

---

## Publication Figures

<p align="center">
  <img src="assets/figures/fig1_dev_and_blind_heldout_bars.png" alt="Dev and Blind Heldout Metrics" width="96%" />
  <br/><em>Figure 1: Full development ablation and strictly blind heldout sweep showing the Memory-Drag dam-burst effect.</em>
</p>

<p align="center">
  <img src="assets/figures/fig2_trajectory_3d_control.png" alt="497-Frame 3D Camera Trajectory Control" width="96%" />
  <br/><em>Figure 2: DA3-reconstructed 497-frame yaw/pitch trajectory tracking on dev_04 and blind hold_04.</em>
</p>

<p align="center">
  <img src="assets/figures/fig3_adaln_leakage_and_affine_plant.png" alt="Empirical Laws 1 and 2" width="96%" />
  <br/><em>Figure 3: Law 1 (AdaLN deep-block 3× norm concentration in SL-OVD) and Law 2 (INT8 affine camera-dynamics plant).</em>
</p>

<p align="center">
  <img src="assets/figures/fig4_paired_case_deltas_and_paradigm_ablation.png" alt="Paired Deltas and Stage 2 Pareto Front" width="96%" />
  <br/><em>Figure 4: Scene-level paired deltas (N=20, Wilcoxon p=0.000193) and Stage 2 accuracy-vs-OOD fidelity Pareto front.</em>
</p>

---

## Repository Structure

```text
GeoMem-IDC/
├── docs/
│   ├── technical_report.pdf                # Typeset academic technical report (with 300-DPI figures & tables)
│   ├── technical_report.tex                # LaTeX source
│   └── technical_report.md                 # Markdown edition
├── patches/
│   └── stage1_geometric_memory.patch       # Training-free Stage 1 patch (Block-NMS + Submodular FOV + Virtual-Anchor RoPE)
├── weights/
│   └── hindsight_idc_v3_controller.json    # Frozen flagship 10-parameter INT8 inverse dynamics controller (2 KB)
├── src/
│   ├── eval_worldmem_runner.py             # Unified 497-frame evaluation runner with Stage 1/2 hooks & blind-split guard
│   ├── train_mg3_idc.py                    # Stage 2 flagship: 2-round closed-loop INT8 affine Hindsight-IDC v3
│   ├── train_mg3_ovd.py                    # Falsification baseline: Hindsight-OVD v1 & output-gate-frozen SL-OVD
│   ├── train_mg3_nft.py                    # Falsification baseline: Hindsight-DiffusionNFT
│   └── train_mg3_eam.py                    # Falsification baseline: First-order EAM adjoint backprop
├── scripts/
│   ├── build_publication_figures.py        # Reproduces all 4 300-DPI figures & Wilcoxon / Bootstrap statistics
│   └── build_showcase_demos.py             # Reproduces synchronized side-by-side comparison MP4s via ffmpeg
├── data/splits/                            # Balanced 12-case dev & 12-case heldout_LOCKED manifests + audit metadata
├── results/                                # Verified dev ablation CSV, blind heldout CSV, Wilcoxon stats & raw summaries
└── assets/                                 # Audited 300-DPI PNG figures & lightweight README teaser GIFs
```

---

## Weights, Pretrained Backbones & Full MP4 Showcase

| Artifact | Size | Where to Get |
| :--- | :---: | :--- |
| **Flagship Stage 1 Patch** (`stage1_geometric_memory.patch`) | `23 KB` | Included directly in [`patches/`](patches/stage1_geometric_memory.patch) |
| **Flagship Stage 2 Controller** (`hindsight_idc_v3_controller.json`) | `2 KB` | Included directly in [`weights/`](weights/hindsight_idc_v3_controller.json) |
| **4 Stage 2 Falsification LoRAs** (`EAM`, `DiffusionNFT`, `OVD v1`, `SL-OVD`) | `~321 MB` | Available in [**GitHub Releases (`v1.0.0`)**](https://github.com/MuGuang-L/GeoMem-IDC/releases/tag/v1.0.0) (`SHA256SUMS.txt` verified) |
| **6 Full-Resolution Side-by-Side Comparison MP4s** (`dev` 3-col + `blind` 2-col) | `~82.7 MB` | Available in [**GitHub Releases (`v1.0.0`)**](https://github.com/MuGuang-L/GeoMem-IDC/releases/tag/v1.0.0) |
| **Base Backbone** (`Matrix-Game 3.0`) | Official HF | Download from `Skywork/Matrix-Game-3.0` into `./checkpoints/Matrix-Game-3.0` |
| **Benchmark & Evaluators** (`WorldMemBench` + `DA3-Giant`) | Official HF | Follow upstream `WorldMemBench` setup into `./third_party/WorldMemBench` |

---

## Quickstart & Reproduction

### 1. Environment Setup
```bash
# Install PyTorch >= 2.5 with matching CUDA wheel first, then:
pip install -r requirements.txt

# Clone upstream repositories into ./third_party/
git clone https://github.com/SkyworkAI/Matrix-Game.git third_party/Matrix-Game
git clone https://github.com/WorldMemBench/WorldMemBench.git third_party/WorldMemBench

# Apply Stage 1 training-free geometric memory patch (+0.00 GB VRAM)
git -C third_party/Matrix-Game/Matrix-Game-3 apply ../../../patches/stage1_geometric_memory.patch
```

### 2. Calibrate `Hindsight-IDC v3` from Scratch (~22 min, 1× RTX 4090, 0 DiT Weights Mutated)
```bash
python src/train_mg3_idc.py \
  --ckpt_dir ./checkpoints/Matrix-Game-3.0 \
  --mg3_repo_dir ./third_party/Matrix-Game/Matrix-Game-3 \
  --da3_src_dir ./third_party/WorldMemBench/third_party/Depth-Anything-3/src \
  --da3_weights_dir ./checkpoints/DA3NESTED-GIANT-LARGE-1.1 \
  --dinov2_dir ./third_party/WorldMemBench/third_party/dinov2 \
  --demo_images_dir ./third_party/Matrix-Game/Matrix-Game-3/demo_images \
  --output_dir ./outputs/hindsight_idc_v3 \
  --use_int8 --affine --rounds 2
```

### 3. Run Unified 497-Frame Evaluation
```bash
# Development split (12 cases)
python src/eval_worldmem_runner.py \
  --cases_jsonl data/splits/cases_dev.jsonl \
  --ckpt_dir ./checkpoints/Matrix-Game-3.0 \
  --output_dir ./outputs/eval_dev_ours \
  --memory_mode submodular_fov --rope_mode virtual_anchor --fix_pitch_mouse_sign \
  --idc_controller_json weights/hindsight_idc_v3_controller.json \
  --use_int8 --t5_cpu --vae_type mg_lightvae_v2 --lightvae_pruning_rate 0.75

# Single-shot blind held-out split (requires explicit --unlock_blind_heldout guard)
python src/eval_worldmem_runner.py \
  --cases_jsonl data/splits/cases_heldout_LOCKED.jsonl \
  --unlock_blind_heldout \
  --ckpt_dir ./checkpoints/Matrix-Game-3.0 \
  --output_dir ./outputs/eval_heldout_ours \
  --memory_mode submodular_fov --rope_mode virtual_anchor --fix_pitch_mouse_sign \
  --idc_controller_json weights/hindsight_idc_v3_controller.json \
  --use_int8 --t5_cpu --vae_type mg_lightvae_v2 --lightvae_pruning_rate 0.75
```

---

## Known Limitations

We transparently report current system boundaries (details in [docs/technical_report.pdf](docs/technical_report.pdf)):
1. **Featureless Overcast-Sky Pitch Collapse (`dev_08_obj_lrud`)**: Extreme upward pitch into nearly textureless grey sky causes loss of spatial anchors (`Rot RPE = 1.315`), motivating a future texture-aware pitch gain guard.
2. **Rotation-Only Calibration**: `Hindsight-IDC v3` calibrates pitch/yaw angular dynamics; keyboard translation (`translate_square`) remains uncalibrated for monocular scale drift.
3. **Orthogonality to `Matrix-Game 3.5`**: `Matrix-Game 3.5` (`arXiv:2608.29910`) retrains a 5B backbone with `Patch Memory + Warped PRoPE` (~40 GB VRAM), validating our diagnosis; our backbone-frozen Stage 1 & Stage 2 calibration paradigms are orthogonal and transferable to distilled next-generation world models.

---

## Acknowledgements & Citation

This work builds directly upon the open-source releases of [Matrix-Game 3.0](https://huggingface.co/Skywork/Matrix-Game-3.0), [WorldMemBench](https://github.com/WorldMemBench), and [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3). Released under the [MIT License](LICENSE).

```bibtex
@misc{geomem_idc_2026,
  title  = {GeoMem-IDC: Geometry-Aware Memory and Closed-Loop Inverse Dynamics Control for Frozen World Models},
  year   = {2026},
  note   = {Technical Report and Open-Source Implementation on Matrix-Game 3.0 x WorldMemBench}
}
```
