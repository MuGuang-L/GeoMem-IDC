<div align="center">

# GeoMem-IDC：冻结底座下的长程交互世界模型几何记忆重构与闭环逆动力学控制

**不修改 DiT 主干权重，以 `+0.00 GB` 显存增量与 `< 0.05 ms` 开销全面解封 497 帧长程 3D 记忆**

[![技术报告 PDF](https://img.shields.io/badge/技术报告-PDF-b31b1b.svg)](docs/technical_report.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![底座模型](https://img.shields.io/badge/底座-Matrix--Game%203.0%20(INT8)-blue.svg)](https://huggingface.co/Skywork/Matrix-Game-3.0)
[![基准评测](https://img.shields.io/badge/基准-WorldMemBench%20497帧-orange.svg)](https://github.com/WorldMemBench)
[![显存开销](https://img.shields.io/badge/显存增量-+0.00%20GB%20(22.22%20GB)-brightgreen.svg)](patches/stage1_geometric_memory.patch)

[English](README.md) | **简体中文**

</div>

---

## 盲测实效动图：一次性零偷看 `heldout_LOCKED` 497 帧对比

> 以下两条视频均来自**全程物理封存、一次性盲测的 `heldout_LOCKED` 留出集**（Stage 1 设计与 Stage 2 校准均 0 接触）。左栏为官方 `Matrix-Game 3.0` (`B0`)，右栏为 **`GeoMem-IDC`（Stage 1 + 冻结主干 `Hindsight-IDC v3`）**。

| 盲测场景回望（`hold_04_env_lrud`：`Rot RPE -61%`，`Env Rec +45.6%`） | 盲测人物身份保持（`hold_10_hum_lrlrlr`：`HumID 0.000 → 0.538`，`HumApp 0.000 → 0.849`） |
| :---: | :---: |
| ![盲测环境对比动图](assets/teasers/teaser_blind_hold04_lrud.gif) | ![盲测人物对比动图](assets/teasers/teaser_blind_hold10_human.gif) |

<details>
<summary><b>展开查看 <code>dev_04_env_lrud</code> 三栏消融对比动图（<code>B0</code> | <code>Stage 1 + PitchFix</code> | <code>GeoMem-IDC Full</code>）</b></summary>
<p align="center">
  <img src="assets/teasers/teaser_dev04_3col_lrud.gif" alt="Dev 三栏消融动图" width="95%" />
</p>
</details>

---

## 核心贡献与机制发现

1. **揭示“记忆供给 × 控制执行”双瓶颈与记忆拖拽（Memory-Drag）大坝效应**：
   - 原版 `Matrix-Game 3.0` 的 FOV 记忆检索存在 **`56.1%` 同潜块重复碰撞**（5 槽唯一利用率仅 `77.1%`）与 **`max RoPE Δt = 123`** 越界；
   - 仅用免训练 **Stage 1**（`Block-NMS` + `Submodular FOV` + `Virtual-Anchor RoPE`，`+0.00 GB` 显存）修好记忆供给后，端到端 $Q_{30}$ 合格槽位反从 `16/27` 降至 `14/27`——原因在于更清晰的记忆帧通过交叉注意力产生了更强的视角锁死拖拽（**Memory Drag**），把本身欠转的 INT8 相机进一步拉停在 $30^\circ$ 归位门控之外；
   - 叠加 **Stage 2 闭环逆动力学控制**后，大坝瞬间决堤，全部 7 项官方 $Q_{30}$ 记忆指标同步跃升。
2. **四代后训练范式证伪与两大实证定律**：
   - 我们完整实现并真机证伪了 `EAM`（3 步 UniPC 伴随反传 **`99.8%` 梯度收缩**）、`Hindsight-DiffusionNFT`（直线流匹配破坏 3 步弯曲轨迹导致画面发糊）、`Hindsight-OVD v1` 与全输出门锁死的 `SL-OVD`：
   - **定律 ①（AdaLN 深层视觉泄漏定律）**：即便 100% 锁死全部 3 个输出门控（`cam_scale_layer`、`cam_shift_layer`、`proj_mouse`），仅在小样本室外场景（`N=10`）微调内容无关的 `cam_injector`，更新范数也会在深层 `blocks 15..29` 集中放大 `3×`（`||ΔW||₂ = 14.11`），将训练集平均风景偏置焊入特征，导致 OOD 人像崩塌为灰绿浓雾（`dev_10 ImgQ = 0.312`）；
   - **定律 ②（INT8 仿射相机动力学定律）**：冻结的 INT8 蒸馏底座服从带固有偏置的仿射速度场 $\dot{\omega}_{\text{real},a} = 15(\alpha_{\text{ctx},a} m_a + \beta_{\text{ctx},a})$（固有右偏 $\beta_y \approx +0.015$、上漂 $\beta_p \approx +0.008$），且存在 BF16 与 INT8 量化增益失配。
3. **冻结底座的极简反杀 — `Hindsight-IDC v3`**：
   - 保持 DiT 主干 100% 冻结，仅用 10 张干净官方 `demo_images` 在 INT8 原生推理态下跑 **2 轮闭环自标定**（40 条短 rollout，单卡 RTX 4090 约 22 分钟，由 `Depth-Anything-3` 事后量测角速度），拟合出 10 参数仿射 + 有界 `tanh(drag)` 逆动力学控制器（[`weights/hindsight_idc_v3_controller.json`](weights/hindsight_idc_v3_controller.json)）；
   - 实现 **0% OOD 视觉发雾**、**零动作精确恒等 `0.0`**、**`< 0.05 ms` 延迟**、**`+0.00 GB` 峰值显存（`22.22 GB`）**。
4. **严格盲测零过拟合与统计显著性**：
   - $N=20$ 独立旋转场景（`dev` + 盲测 `heldout_LOCKED`）配对检验：主记忆 $Q_{30}$ 均值提升 $\bar{\Delta} = +0.1958$，95% Bootstrap CI `[+0.1038, +0.3093]`，**16 胜 2 平 2 负**，Wilcoxon 单侧 **$p = 0.000193$**；
   - 独立隔离视觉审计：盲测集完全 `PASS` 率翻倍（`4/12 → 8/12`），`FAIL` 归零（`2/12 → 0/12`），全 60 帧零 OOD 浓雾，逐例对决 **9 胜 2 平 1 负**。

---

## 核心定量结果（`dev`-12 与一次性盲测 `heldout_LOCKED`-12）

完整数据见 [results/dev_ablation.csv](results/dev_ablation.csv)、[results/heldout_blind.csv](results/heldout_blind.csv) 及学术排版报告 [docs/technical_report.pdf](docs/technical_report.pdf)。

| 官方指标（$Q_{30}$ 归位门控） | `dev B0`（官方） | `dev Stage 1+PF` | **`dev GeoMem-IDC`** | **盲测 `B0`** | **盲测 `GeoMem-IDC`** | **盲测相对增幅** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **5 槽唯一利用率** ↑ | 77.1% | 100.0% | **100.0%** | 77.1% | **100.0%** | **+29.7%** |
| **联合视锥 FOV 覆盖率** ↑ | 80.79% | 84.03% | **84.03%** | 80.79% | **84.03%** | **+4.0%** |
| **最大 RoPE 时间跨度 $\Delta t$** ↓ | 123 | 18 | **18** | 123 | **18** | **-85.4%** |
| **`Env. Visible Q30`** ↑ | 0.6479 | 0.6465 | **0.7476** | 0.7128 | **0.8193** | **+14.9%** |
| **`Env. Depth Q30`** ↑ | 0.4609 | 0.5269 | **0.5758** | 0.3441 | **0.5997** | **+74.3%** |
| **`Env. Recon Q30`** ↑ | 0.3665 | 0.3563 | **0.4956** | 0.3106 | **0.4315** | **+38.9%** |
| **`Obj. Appearance Q30`** ↑ | 0.4154 | 0.2300 | **0.5198** | 0.2080 | **0.6185** | **+197.3% (3.0×)** |
| **`Obj. Geometry Q30`** ↑ | 0.4225 | 0.2286 | **0.5266** | 0.2069 | **0.5914** | **+185.7% (2.9×)** |
| **`Human Identity Q30`** ↑ | 0.3161 | 0.2668 | **0.5195** | 0.5115 | **0.7134** | **+39.5%** |
| **`Human Appearance Q30`** ↑ | 0.2679 | 0.3922 | **0.5558** | 0.2096 | **0.7615** | **+263.3% (3.6×)** |
| **$Q_{30}$ 归位合格总槽位** ↑ | 16/27 (59.3%) | 14/27 (51.9%) | **22/27 (81.5%)** | 16/27 (59.3%) | **24/27 (88.9%)** | **+50.0%** |
| **`Cam Rot RPE`** ↓ | 0.5855 | 0.4587 | **0.4923**（剔除 `dev_08` 为 `0.4009`） | 0.5893 | **0.4461** | **-24.3%** |
| **`Imaging Quality`** ↑ | 0.6837 | 0.6910 | **0.6929** | 0.7317 | **0.7187** | **0/60 帧发雾** |

---

## 机制与实验图表

- ![开发集与盲测集主指标对比](assets/figures/fig1_dev_and_blind_heldout_bars.png)
- ![497 帧 3D 相机轨迹追踪](assets/figures/fig2_trajectory_3d_control.png)
- ![两大实证定律：AdaLN 深层视觉泄漏与 INT8 仿射动力学](assets/figures/fig3_adaln_leakage_and_affine_plant.png)
- ![20 场景配对增益与 Stage 2 范式帕累托前沿](assets/figures/fig4_paired_case_deltas_and_paradigm_ablation.png)

---

## 权重、视频资产与快速复现

- **旗舰主方案产物已直接内置于本仓库**：[`patches/stage1_geometric_memory.patch`](patches/stage1_geometric_memory.patch)（`23 KB`）与 [`weights/hindsight_idc_v3_controller.json`](weights/hindsight_idc_v3_controller.json)（`2 KB`）。
- **Stage 2 四代证伪对比 LoRA 权重（`~321 MB`，含 `EAM` / `DiffusionNFT` / `OVD v1` / `SL-OVD`）与 6 条高清同屏对比视频（`~82.7 MB`）**：统一发布于 [**GitHub Releases (`v1.0.0`)**](https://github.com/MuGuang-L/GeoMem-IDC/releases/tag/v1.0.0)（附 `SHA256SUMS.txt` 校验指纹）。
- 完整安装、从零自标定与 497 帧评测命令请见英文版 [README.md](README.md#quickstart--reproduction) 与技术报告 [docs/technical_report.pdf](docs/technical_report.pdf)。
