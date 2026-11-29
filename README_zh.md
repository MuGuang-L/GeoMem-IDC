<div align="center">

# GeoMem-IDC：冻结底座下的长程交互世界模型几何记忆重构与闭环逆动力学控制

在保持 DiT 主干权重冻结、不增加峰值显存（`+0.00 GB`）的前提下，改善 497 帧长程交互中的 3D 几何记忆与相机控制精度。

[![技术报告](https://img.shields.io/badge/技术报告-PDF-b31b1b.svg)](docs/technical_report.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![底座模型](https://img.shields.io/badge/底座-Matrix--Game%203.0%20(INT8)-blue.svg)](https://huggingface.co/Skywork/Matrix-Game-3.0)
[![评测基准](https://img.shields.io/badge/基准-WorldMemBench%20497帧-orange.svg)](https://github.com/WorldMemBench)

[English](README.md) | **简体中文**

</div>

---

## 定性对比（497 帧盲测 `heldout_LOCKED` 留出集）

以下两组样本均来自一次性盲测的 `heldout_LOCKED` 留出集（未参与 Stage 1 设计与 Stage 2 校准）。左栏为官方 `Matrix-Game 3.0` 基线（`B0`），右栏为 `GeoMem-IDC`（Stage 1 + `Hindsight-IDC v3`）。

| 环境回望（`hold_04_env_lrud`：`Rot RPE -61%`，`Env Rec +45.6%`） | 人物身份保持（`hold_10_hum_lrlrlr`：`HumID 0.000 → 0.538`，`HumApp 0.000 → 0.849`） |
| :---: | :---: |
| ![盲测环境对比](assets/teasers/teaser_blind_hold04_lrud.gif) | ![盲测人物对比](assets/teasers/teaser_blind_hold10_human.gif) |

<details>
<summary>查看 <code>dev_04_env_lrud</code> 三栏消融对比（<code>B0</code> | <code>Stage 1 + PitchFix</code> | <code>GeoMem-IDC</code>）</summary>
<p align="center">
  <img src="assets/teasers/teaser_dev04_3col_lrud.gif" alt="Dev 三栏消融对比" width="95%" />
</p>
</details>

---

## 方法概述与实验观察

我们在 `Matrix-Game 3.0`（INT8 3-step DMD + `MG-LightVAE_v2`）× `WorldMemBench`（497 帧）上定位了两个相互耦合的性能瓶颈：

1. **记忆供给与相机控制的耦合效应（Memory Drag）**
   - 基线检索函数 `select_memory_idx_fov` 存在 `56.1%` 同潜块重复碰撞（5 槽唯一利用率 `77.1%`），且长程时间 RoPE 跨度膨胀至 `max Δt = 123`。
   - 仅引入免训练的 **Stage 1**（`Block-NMS` + `Submodular FOV` + `Virtual-Anchor RoPE`，`+0.00 GB` 显存）可将唯一槽率提升至 `100%`、联合视锥覆盖率提升至 `84.03%`、并将 `max Δt` 限制在 `18`。但端到端 $Q_{30}$ 合格槽位反而从 `16/27` 降至 `14/27`——原因是更清晰的记忆帧通过交叉注意力增强了视角锁定（Memory Drag），使原本欠转且存在偏置的 INT8 相机更难回到 $30^\circ$ 归位阈值内。
   - 在此基础上叠加 **Stage 2 闭环逆动力学控制**补偿控制误差后，Stage 1 的记忆供给收益在全部 7 项 $Q_{30}$ 记忆指标上得到兑现。

2. **权重微调路线的对照分析**
   在 10 张官方 `demo_images` 上，我们实现并测试了四条主流扩散后训练路线（`EAM`、`Hindsight-DiffusionNFT`、`Hindsight-OVD v1` 与输出门全冻结的 `SL-OVD`），观察到两项稳定现象：
   - **AdaLN 深层视觉泄漏**：`EAM` 在 3 步 UniPC 采样链反传中发生 `99.8%` 梯度收缩；`DiffusionNFT` 的直线速度场监督与弯曲的 3 步蒸馏轨迹冲突导致画面模糊；`OVD v1` 与全冻结 3 个输出门控（`cam_scale_layer`、`cam_shift_layer`、`proj_mouse`）的 `SL-OVD` 在小样本室外场景（`N=10`）微调内容无关的 `cam_injector` 时，更新范数在深层 `blocks 15..29` 集中放大 `3×`（`||ΔW||₂ = 14.11`），将训练分布的外观偏置注入全局特征，导致分布外（OOD）人像出现灰绿起雾（`dev_10 ImgQ = 0.312`）。
   - **INT8 仿射相机动力学与量化增益偏移**：冻结的 INT8 蒸馏模型服从带非零固有漂移截距的仿射角速度响应 $\dot{\omega}_{\text{real},a} = 15(\alpha_{\text{ctx},a} m_a + \beta_{\text{ctx},a})$（$\beta_y \approx +0.015, \beta_p \approx +0.008$），且与 BF16 存在系统增益差异。

3. **冻结主干的闭环逆动力学控制器（`Hindsight-IDC v3`）**
   - 保持 DiT 主干全部权重冻结，直接在 `--use_int8` 推理态下利用 10 张干净 `demo_images` 执行 2 轮闭环采样（共 40 条短 rollout，单卡 RTX 4090 约 22 分钟），通过 `Depth-Anything-3` 事后估计真实角速度，拟合出 10 参数仿射 + 有界 `tanh(drag)` 逆动力学控制器（[`weights/hindsight_idc_v3_controller.json`](weights/hindsight_idc_v3_controller.json)）。
   - 推理特性：不修改 DiT 权重（盲测 60 帧中 `0` 帧 OOD 起雾）、零动作输入严格保持 `0.0` 恒等、控制计算耗时 `< 0.05 ms`、峰值显存增量 `+0.00 GB`（`22.22 GB`）。

4. **统计显著性与盲测验证**
   - 在 $N=20$ 个独立旋转场景（`dev` + 盲测 `heldout_LOCKED`）的配对检验中，主记忆指标 $Q_{30}$ 均值提升 $\bar{\Delta} = +0.1958$（95% Bootstrap CI `[+0.1038, +0.3093]`，`16 胜 2 平 2 负`，Wilcoxon 单侧 $p = 0.000193$）。
   - 独立关键帧视觉评估中，盲测集 `PASS` 率由 `4/12` 升至 `8/12`，`FAIL` 由 `2/12` 降至 `0/12`，逐例对比 `9 胜 2 平 1 负`。

---

## 主要定量结果（`dev`-12 与盲测 `heldout_LOCKED`-12）

完整数据见 [results/dev_ablation.csv](results/dev_ablation.csv)、[results/heldout_blind.csv](results/heldout_blind.csv) 与技术报告 [docs/technical_report.pdf](docs/technical_report.pdf)。

| 官方指标（$Q_{30}$ 归位门控） | `dev B0` | `dev Stage 1+PF` | **`dev GeoMem-IDC`** | **盲测 `B0`** | **盲测 `GeoMem-IDC`** | **盲测相对变化** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **5 槽唯一利用率** ↑ | 77.1% | 100.0% | **100.0%** | 77.1% | **100.0%** | +29.7% |
| **联合视锥 FOV 覆盖率** ↑ | 80.79% | 84.03% | **84.03%** | 80.79% | **84.03%** | +4.0% |
| **最大 RoPE 时间跨度 $\Delta t$** ↓ | 123 | 18 | **18** | 123 | **18** | -85.4% |
| `Env. Visible Q30` ↑ | 0.6479 | 0.6465 | **0.7476** | 0.7128 | **0.8193** | +14.9% |
| `Env. Depth Q30` ↑ | 0.4609 | 0.5269 | **0.5758** | 0.3441 | **0.5997** | +74.3% |
| `Env. Recon Q30` ↑ | 0.3665 | 0.3563 | **0.4956** | 0.3106 | **0.4315** | +38.9% |
| `Obj. Appearance Q30` ↑ | 0.4154 | 0.2300 | **0.5198** | 0.2080 | **0.6185** | +197.3% |
| `Obj. Geometry Q30` ↑ | 0.4225 | 0.2286 | **0.5266** | 0.2069 | **0.5914** | +185.7% |
| `Human Identity Q30` ↑ | 0.3161 | 0.2668 | **0.5195** | 0.5115 | **0.7134** | +39.5% |
| `Human Appearance Q30` ↑ | 0.2679 | 0.3922 | **0.5558** | 0.2096 | **0.7615** | +263.3% |
| **$Q_{30}$ 归位合格总槽位** ↑ | 16/27 (59.3%) | 14/27 (51.9%) | **22/27 (81.5%)** | 16/27 (59.3%) | **24/27 (88.9%)** | +50.0% |
| `Cam Rot RPE` ↓ | 0.5855 | 0.4587 | **0.4923**（剔除 `dev_08` 为 `0.4009`） | 0.5893 | **0.4461** | -24.3% |
| `Imaging Quality` ↑ | 0.6837 | 0.6910 | **0.6929** | 0.7317 | **0.7187** | 0/60 帧起雾 |

---

## 实验图表

- ![开发集与盲测集主指标对比](assets/figures/fig1_dev_and_blind_heldout_bars.png)
- ![497 帧 3D 相机轨迹追踪](assets/figures/fig2_trajectory_3d_control.png)
- ![AdaLN 深层权重漂移与 INT8 仿射相机动力学](assets/figures/fig3_adaln_leakage_and_affine_plant.png)
- ![20 场景配对变化与 Stage 2 方法对比](assets/figures/fig4_paired_case_deltas_and_paradigm_ablation.png)

---

## 权重、视频资产与复现说明

- **主方案产物已直接包含在本仓库内**：[`patches/stage1_geometric_memory.patch`](patches/stage1_geometric_memory.patch)（`23 KB`）与 [`weights/hindsight_idc_v3_controller.json`](weights/hindsight_idc_v3_controller.json)（`2 KB`）。
- **Stage 2 对照组 LoRA 权重（`~321 MB`，含 `EAM` / `DiffusionNFT` / `OVD v1` / `SL-OVD`）与 6 条全分辨率同屏对比视频（`~82.7 MB`）**：发布于 [**GitHub Releases (`v1.0.0`)**](https://github.com/MuGuang-L/GeoMem-IDC/releases/tag/v1.0.0)（附 `SHA256SUMS.txt` 校验和）。
- 环境配置、自标定与 497 帧评测命令请见 [README.md](README.md#quickstart--reproduction) 与 [docs/technical_report.pdf](docs/technical_report.pdf)。
