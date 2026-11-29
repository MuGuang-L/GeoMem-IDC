# GeoMem-IDC: Geometry-Aware Memory and Closed-Loop Inverse Dynamics Control for Frozen World Models

> **Technical Report** | Backbone: `Matrix-Game 3.0` (INT8 3-step DMD + `MG-LightVAE_v2`) | Benchmark: `WorldMemBench` (497-Frame Horizon, `dev`-12 + Single-Shot Blind `heldout_LOCKED`-12) | Printable PDF: [technical_report.pdf](technical_report.pdf)

---

## Abstract

Interactive video world models frequently suffer from long-horizon spatial forgetting and cumulative camera-control drift when revisiting viewpoints over hundreds of frames. Through source-level instrumentation and 3D camera trajectory diagnostics on `Matrix-Game 3.0` under the full 497-frame `WorldMemBench` suite, we identify a tightly coupled **memory-supply × control-execution** dual bottleneck. First, the baseline FOV memory retriever suffers from **56.1% latent-block slot collisions** (77.1% unique slot utilization) and unbounded temporal RoPE extrapolation ($\max \Delta t = 123$). Second, repairing memory supply alone (**Stage 1**: training-free `Block-NMS` + `Submodular FOV` + `Virtual-Anchor RoPE`, `+0.00 GB` VRAM) unexpectedly *degrades* end-to-end $Q_{30}$-gated memory recall (`16/27 → 14/27` qualified slots) because sharper retrieved memory frames exert stronger cross-attention lock-on (**Memory Drag**) against an under-actuated, biased INT8 camera plant.

To resolve control execution without sacrificing open-domain fidelity, we implement and systematically falsify four diffusion post-training paradigms (`EAM`, `Hindsight-DiffusionNFT`, `Hindsight-OVD v1`, and output-gate-frozen `SL-OVD`), establishing two empirical laws:
1. **Empirical Law 1 — AdaLN Deep-Block Visual Leakage**: Adapting *any* content-blind camera AdaLN parameter on small outdoor scene sets ($N=10$) concentrates $3\times$ weight drift in deep DiT blocks `15..29`, dissolving out-of-distribution (OOD) human portraits into gray-green fog.
2. **Empirical Law 2 — INT8 Affine Camera-Dynamics**: The frozen INT8 distilled backbone obeys an affine angular velocity plant $\dot{\omega}_{\text{real},a} = 15(\alpha_{\text{ctx},a} m_a + \beta_{\text{ctx},a})$ with non-zero intrinsic drift intercepts and BF16-vs-INT8 gain mismatch.

Grounded in these laws, we introduce **`Hindsight-IDC v3`**, a backbone-frozen 2-round closed-loop affine inverse dynamics controller (10 parameters, calibrated in ~22 minutes on 10 clean `demo_images` via `Depth-Anything-3` hindsight pose measurements, `< 0.05 ms` overhead, exact `0.0` zero-action identity). Combined with Stage 1, **`GeoMem-IDC`** achieves large, simultaneous gains across all 7 official $Q_{30}$ memory metrics on both `dev` (`16/27 → 22/27`) and a strictly zero-peek single-shot blind `heldout_LOCKED` split (`16/27 → 24/27` [88.9%], `Env Rec +38.9%`, `Obj App +197.3%`, `Hum ID +39.5%`, `Hum App +263.3%`, `Cam Rot RPE -24.3%`, `0/60` frames OOD fog; $N=20$ paired scenes Wilcoxon $p = 1.93 \times 10^{-4}$).

---

## 1. Dual-Bottleneck Problem Diagnosis

1. **Memory-Supply Bottleneck**: Across 132 retrieval calls on `dev`, `select_memory_idx_fov` exhibits `56.06%` (74/132) latent-block collisions, reducing 5-slot utilization to `77.12%` (`45.45%` on `translate_square`, with `8/22` steps collapsing to `1/5` unique slots) while temporal RoPE spans grow to `max Δt = 123`.
2. **Control-Execution Bottleneck & Memory Drag**: Fixing memory supply alone saturates internal probes (`100%` unique slots, `84.03%` union FOV coverage, `max Δt = 18`), yet end-to-end $Q_{30}$ slots drop (`16/27 → 14/27`, `Obj App Q30: 0.4154 → 0.2300`). Three root causes compound: (a) pitch sign convention inversion between `WorldMemBench` and `Matrix-Game 3.0`, (b) intrinsic INT8 affine drift/under-actuation, and (c) **Memory Drag**—sharper Stage 1 memory frames anchor cross-attention more strongly, resisting camera rotation so trajectories miss the $30^\circ$ $Q_{30}$ return gate.

---

## 2. Stage 1: Training-Free Geometric Memory Reconstruction (`+0.00 GB` VRAM)

Implemented in [`patches/stage1_geometric_memory.patch`](../patches/stage1_geometric_memory.patch):
- **Block-NMS (`A1`)**: Enforces at most one retrieved memory frame per compressed VAE latent block (`77.12% → 100.0%` unique slots).
- **Submodular FOV Maximization (`A2`)**: Greedily maximizes marginal newly covered 3D frustum voxels, lifting union FOV coverage from `80.79% → 84.03%` (`69.89% → 79.12%` on `translate_square`).
- **Virtual-Anchor RoPE (`A3`)**: Remaps retrieved long-range latent timestamps onto fixed virtual temporal anchors adjacent to the active window (`max RoPE Δt: 123 → 18`).

---

## 3. Stage 2: Paradigm Falsification, Empirical Laws & `Hindsight-IDC v3`

### 3.1 Systematic Falsification of Weight-Mutating Post-Training

| Generation / Method | Mechanism | `dev_04` `Rot RPE` ↓ | `dev_10` OOD `ImgQ` ↑ | Falsification / Scientific Verdict |
| :--- | :--- | :---: | :---: | :--- |
| **`EAM`** (`src/train_mg3_eam.py`) | 1st-order adjoint backprop through 3-step FlowUniPC | Diverged / Flat | — | **99.8% gradient contraction** through 3-step ODE sampler |
| **`Hindsight-DiffusionNFT`** (`src/train_mg3_nft.py`) | DA3 hindsight relabeling + straight-line Rectified Flow | Responsive | Severe blur | Straight-line supervision conflicts with curved 3-step DMD manifold |
| **`Hindsight-OVD v1`** (`src/train_mg3_ovd.py`) | On-manifold 3-step velocity distillation on AdaLN LoRA | `0.3871` | `0.3978` (fog) | Sharp outdoor rotation, severe OOD portrait gray-green fog |
| **`SL-OVD`** (`src/train_mg3_ovd.py`) | 100% frozen output gates (`scale/shift/proj_mouse`), 77 pre-gate `cam_injector` layers | `0.5471` | `0.3124` (dense fog, ID 0/3) | **Establishes Law 1**: `3×` norm explosion in deep blocks `15..29` (`||ΔW||₂ = 14.11`) leaks mean scene bias |
| **`Hindsight-IDC v1`** | Frozen DiT, multiplicative scaling | `0.4415` | `0.6273` (0% fog) | Eliminates OOD fog; exposes yaw drift & pitch flip (`133.8°`) |
| **`Hindsight-IDC v2`** | Frozen DiT, bounded `tanh(drag)` 2-round multiplicative | `0.4568` | `0.6231` (0% fog) | Eliminates flip; exposes non-zero intercept & BF16/INT8 mismatch |
| **`Hindsight-IDC v3` (Proposed)** | **Frozen DiT, INT8-native 2-round closed-loop affine + bounded drag** | **`0.3380` (Best)** | **`0.6286` (0% fog)** | **Establishes Law 2**: Pareto-optimal on both control accuracy and OOD visual fidelity |

### 3.2 `Hindsight-IDC v3` Formulation & Frozen Parameters

Calibrated natively under `--use_int8` via 2 closed-loop rounds (24 open-loop + 16 closed-loop rollouts on 10 clean `demo_images`, ~22 min on 1× RTX 4090, [`weights/hindsight_idc_v3_controller.json`](../weights/hindsight_idc_v3_controller.json)):

$$m_{\text{eff},a} = \begin{cases} 0.0, & m_{\text{cmd},a} = 0, \\ \operatorname{clip}\!\left(\gamma_{\text{ctx},a}\, m_{\text{cmd},a} + \delta_{\text{ctx},a} + \kappa_a\, |m_{\text{cmd},a}| \tanh(\text{drag}_a),\; [0.65, 2.15]\, m_{\text{cmd},a}\right), & m_{\text{cmd},a} \neq 0. \end{cases}$$

| Axis | $\gamma_{\text{c0}}$ | $\delta_{\text{c0}}$ | $\gamma_{\text{mem}}$ | $\delta_{\text{mem}}$ | $\kappa$ (Drag) | R2 Residual MAE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pitch** | `1.622973` | `-0.010454` | `1.251450` | `-0.002055` | `-0.013814` | `0.00844` |
| **Yaw**   | `1.128878` | `-0.006303` | `1.174264` | `-0.005359` | `+0.002796` | `0.00498` |

---

## 4. Quantitative Results & Statistical Significance

### 4.1 Full `dev`-12 Ablation & Single-Shot Blind `heldout_LOCKED`-12 Sweep

| Official Metric ($Q_{30}$-Gated) | `dev B0` | `dev Stage 1+PF` | **`dev Ours`** | **`Blind B0`** | **`Blind Ours`** | **Blind Relative Gain** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Unique Slot Ratio` ↑ | 77.1% | 100.0% | **100.0%** | 77.1% | **100.0%** | **+29.7%** |
| `Max RoPE Δt` ↓ | 123 | 18 | **18** | 123 | **18** | **-85.4%** |
| `Env. Visible Q30` ↑ | 0.6479 | 0.6465 | **0.7476** | 0.7128 | **0.8193** | **+14.9%** |
| `Env. Depth Q30` ↑ | 0.4609 | 0.5269 | **0.5758** | 0.3441 | **0.5997** | **+74.3%** |
| `Env. Recon Q30` ↑ | 0.3665 | 0.3563 | **0.4956** | 0.3106 | **0.4315** | **+38.9%** |
| `Obj. Appearance Q30` ↑ | 0.4154 | 0.2300 | **0.5198** | 0.2080 | **0.6185** | **+197.3% (3.0×)** |
| `Obj. Geometry Q30` ↑ | 0.4225 | 0.2286 | **0.5266** | 0.2069 | **0.5914** | **+185.7% (2.9×)** |
| `Human Identity Q30` ↑ | 0.3161 | 0.2668 | **0.5195** | 0.5115 | **0.7134** | **+39.5%** |
| `Human Appearance Q30` ↑ | 0.2679 | 0.3922 | **0.5558** | 0.2096 | **0.7615** | **+263.3% (3.6×)** |
| **Total $Q_{30}$ Qualified Slots** ↑ | 16/27 (59.3%) | 14/27 (51.9%) | **22/27 (81.5%)** | 16/27 (59.3%) | **24/27 (88.9%)** | **+50.0%** |
| `Cam Rot RPE` ↓ | 0.5855 | 0.4587 | **0.4923** (`0.4009` excl. `dev_08`) | 0.5893 | **0.4461** | **-24.3%** |
| `Imaging Quality` ↑ | 0.6837 | 0.6910 | **0.6929** | 0.7317 | **0.7187** | **0/60 frames fog** |

- **Paired Statistical Significance ($N=20$ independent rotation scenes across `dev` + `heldout`)**: Primary Memory $Q_{30}$ $\bar{\Delta} = +0.1958$, median `+0.1092`, 95% Bootstrap CI `[+0.1038, +0.3093]`, **16W–2T–2L**, one-sided Wilcoxon **$p = 0.000193$** ([`results/stats_summary.json`](../results/stats_summary.json)).
- **Independent Visual Audit**: Blind `heldout_LOCKED` full `PASS` doubled (`4/12 → 8/12`), `FAIL` eliminated (`2/12 → 0/12`), `0/60` frames with OOD fog or grid collapse, head-to-head **9W–2T–1L**.

![Dev and Blind Heldout Comparison](../assets/figures/fig1_dev_and_blind_heldout_bars.png)
![497-Frame 3D Camera Trajectory Tracking](../assets/figures/fig2_trajectory_3d_control.png)
![Empirical Laws: AdaLN Visual Leakage and INT8 Affine Plant](../assets/figures/fig3_adaln_leakage_and_affine_plant.png)
![Paired 20-Scene Deltas and Stage 2 Pareto Front](../assets/figures/fig4_paired_case_deltas_and_paradigm_ablation.png)

---

## 5. Honest Limitations & Relation to `Matrix-Game 3.5`

1. **Featureless Overcast-Sky Pitch Collapse (`dev_08_obj_lrud`)**: When upward pitch rotates into nearly textureless overcast sky, spatial anchors and visual odometry lose reference (`Rot RPE = 1.315`, terminal grid artifact)—the sole notable regression on `dev`.
2. **Uncalibrated Translation (`translate_square`)**: `Hindsight-IDC v3` calibrates rotational velocity (pitch/yaw) only; keyboard-driven translation still exhibits monocular scale drift (`Cam Trans RPE`: `0.326 → 0.367` on `dev`, `0.513 → 0.561` on `heldout`).
3. **Minor Blind Framing / Small-Object Quirks**: `hold_11` introduces a backlit rectangular framing artifact despite `+48%` `Hum ID Q30` (`0.451 → 0.667`); minor terminal omissions occur on `hold_07 f496` (suitcase) and `hold_08 f496` (bridge).
4. **Orthogonality to `Matrix-Game 3.5` (`arXiv:2608.29910`)**: `Matrix-Game 3.5` (5B `Wan2.2-TI2V-5B`, ~40 GB VRAM, `Patch Memory + Warped PRoPE`) validates our architectural diagnosis via full retraining; our Stage 1 (`+0.00 GB` VRAM) and Stage 2 (`Hindsight-IDC`, backbone-frozen INT8 inverse dynamics calibration) are orthogonal and directly transferable to distilled next-generation world models.
