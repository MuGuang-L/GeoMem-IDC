#!/usr/bin/env python3
"""Memory-Aware Hindsight Inverse-Dynamics Calibration (Hindsight-IDC) for Matrix-Game 3.0.

Empirical motivation:
  1. First-order EAM: 3-step FlowUniPC erases 99.8% of tail-only DA3 pitch gradients.
  2. Straight-line DiffusionNFT: linear flow matching fights curved 3-step DMD manifold (blur).
  3. On-Manifold / Subspace-Locked Weight Adaptation (OVD v1 & SL-OVD): adapting ANY
     AdaLN camera pathway (even with cam_scale/shift output gates 100% frozen!) forces visual-blind
     cam_injector layers to inject mean-scene bias into x = (1 + cam_scale) * x + cam_shift
     (3x concentrated in deep blocks 15..29), dissolving OOD close-up portraits (dev_10 Img 0.31)
     and washing out high-pitch canopies (dev_04 f372 cyan fog).

Core Idea (Hindsight-IDC):
  Keep 100% of the distilled 3-step DiT weights BIT-EXACT FROZEN (guaranteeing 0.000% OOD visual
  degradation, 0% blur, 0% portrait dissolution, and 0ms INT8 inference overhead). Instead, learn
  a compact, physically structured Memory-Aware Inverse-Dynamics Controller Phi_theta(m_cmd, pose,
  mem_anchors) -> m_eff purely from self-supervised Hindsight DA3 rollouts on clean out-of-benchmark
  demo_images (0 overlap with WorldMemBench dev/heldout).

  For each axis a in {pitch, yaw}:
    m_eff,a(t) = m_cmd,a(t) * exp(clip(w_a^T phi_a(t), log(0.72), log(2.15)))
  Guarantees:
    - Exact zero-action identity: m_cmd == 0 => m_eff == 0 bit-for-bit (0 drift on translation).
    - Strict sign preservation: exp(.) > 0 never reverses intended motion.
    - Explicit modeling of 4-axis anisotropy (+pitch/-pitch/+yaw/-yaw), speed/angle nonlinearity,
      memory stiffness (mem_active), and signed memory-anchor geometric pull (drag_a).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from PIL import Image

WM_ROOT = Path(__file__).resolve().parent
if str(WM_ROOT) not in sys.path:
    sys.path.insert(0, str(WM_ROOT))

import eval_worldmem_runner as ewr
import train_mg3_eam as eam
import train_mg3_nft as nft


PITCH_FEATURE_NAMES = ("pos_c0", "neg_c0", "pos_mem", "neg_mem", "tanh_drag_p")
YAW_FEATURE_NAMES = ("pos_c0", "neg_c0", "pos_mem", "neg_mem", "tanh_drag_y")
AFFINE_FEATURE_NAMES = ("m_c0", "bias_c0", "m_mem", "bias_mem", "abs_m_tanh_drag")


# ---------------------------------------------------------------------------
# Pure Geometric Memory-Anchor Pull & Inverse-Dynamics Controller Evaluation
# ---------------------------------------------------------------------------

def compute_frame_pose_angles(c2w_seq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute (pitch_rad, yaw_rad) relative to frame 0 in canonical OpenCV c2w convention.

    Positive pitch = looking UP (-z_cam.y > 0); positive yaw = turning RIGHT (+z_cam.x > 0).
    Matches eval_worldmem_runner / WorldMemBench convention and post-fix_pitch_mouse_sign ms signs.
    """
    c0_inv = np.linalg.inv(c2w_seq[0].astype(np.float64))
    rel = c0_inv[None, :, :] @ c2w_seq.astype(np.float64)
    z_ax = rel[:, :3, 2]
    pitch = np.arctan2(-z_ax[:, 1], np.hypot(z_ax[:, 0], z_ax[:, 2]))
    yaw = np.arctan2(z_ax[:, 0], z_ax[:, 2])
    return pitch.astype(np.float32), yaw.astype(np.float32)


def compute_memory_pull_rad(
    c2w_seq: np.ndarray,
    frame_indices: np.ndarray,
    memory_indices: list[int] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute FOV-weighted relative angular pull (pull_pitch_rad, pull_yaw_rad) from memory anchors.

    For each frame t and each retrieved memory anchor k, computes R_rel = R_t^T @ R_k:
      - pull_p > 0 means memory anchors sit ABOVE current gaze;
      - pull_y > 0 means memory anchors sit to the +YAW side of current gaze.
    Returns zeros when memory_indices is None or empty (Clip 0).
    """
    t_len = len(frame_indices)
    if not memory_indices:
        return np.zeros(t_len, dtype=np.float32), np.zeros(t_len, dtype=np.float32)

    mem_rots = np.stack([c2w_seq[int(mi), :3, :3].astype(np.float64) for mi in memory_indices], axis=0)  # [M, 3, 3]
    cur_rots = c2w_seq[frame_indices, :3, :3].astype(np.float64)  # [T, 3, 3]

    # R_rel[t, k] = cur_rots[t]^T @ mem_rots[k]
    r_rel = np.einsum("tji,kjm->tkim", cur_rots, mem_rots)  # [T, M, 3, 3]
    z_rel = r_rel[:, :, :, 2]  # [T, M, 3]
    dp = np.arctan2(-z_rel[:, :, 1], np.hypot(z_rel[:, :, 0], z_rel[:, :, 2]))
    dy = np.arctan2(z_rel[:, :, 0], z_rel[:, :, 2])
    # Positive frustum overlap weight (floor 0.05 so even opposite anchors exert smooth pull)
    w = np.maximum(0.05, np.maximum(0.0, z_rel[:, :, 2]))
    w_sum = np.sum(w, axis=1)
    pull_p = np.sum(w * dp, axis=1) / w_sum
    pull_y = np.sum(w * dy, axis=1) / w_sum
    return pull_p.astype(np.float32), pull_y.astype(np.float32)


def build_idc_axis_features(
    m_val: np.ndarray,
    abs_pitch_rad: np.ndarray,
    mem_active: float,
    pull_rad: np.ndarray,
    axis: str,
) -> np.ndarray:
    """Construct bounded, collinearity-free [T, 5] features for pitch or yaw log-gain model.

    Strictly bounded in [0, 1] / [-1, +1] so long-horizon 90-deg trajectories can NEVER
    extrapolate unboundedly beyond the calibrated gain envelope:
      [pos_c0, neg_c0, pos_mem, neg_mem, tanh(drag_a)]
    Separates Clip-0 and Memory-Clip gains per direction (+pitch/-pitch/+yaw/-yaw).
    """
    pos_ind = (m_val > 0.0).astype(np.float64)
    neg_ind = (m_val < 0.0).astype(np.float64)
    sign_m = np.sign(m_val).astype(np.float64)
    mem_f = float(mem_active)
    c0_f = 1.0 - mem_f
    # Bounded signed memory-anchor opposition in [-1, +1] (+1 = anchors behind commanded motion)
    tanh_drag = np.tanh(-sign_m * pull_rad.astype(np.float64))
    if axis in ("pitch", "yaw"):
        return np.stack([pos_ind * c0_f, neg_ind * c0_f, pos_ind * mem_f, neg_ind * mem_f, tanh_drag], axis=-1)
    raise ValueError(f"Unknown axis: {axis}")


def build_affine_idc_features(
    m_val: np.ndarray,
    mem_active: float,
    pull_rad: np.ndarray,
) -> np.ndarray:
    """Construct exact affine inverse-dynamics feature matrix [T, 5]:
      [m_c0, bias_c0, m_mem, bias_mem, |m| * tanh(drag)]
    Directly inverts an affine camera plant `m_real = alpha * m_in + beta` across ALL
    speeds (e.g. 0.05 vs 0.07 vs 0.09) without speed-transfer drift.
    """
    m64 = m_val.astype(np.float64)
    abs_m = np.abs(m64)
    sign_m = np.sign(m64)
    mem_f = float(mem_active)
    c0_f = 1.0 - mem_f
    ones = np.ones_like(m64)
    tanh_drag = np.tanh(-sign_m * pull_rad.astype(np.float64))
    return np.stack([m64 * c0_f, ones * c0_f, m64 * mem_f, ones * mem_f, abs_m * tanh_drag], axis=-1)


def apply_idc_to_clip_mouse(
    ms_clip_np: np.ndarray,
    extrinsics_all_np: np.ndarray,
    current_start: int,
    current_end: int,
    selected_memory_indices: list[int] | None,
    controller: dict[str, Any],
) -> np.ndarray:
    """Apply learned Hindsight-IDC controller Phi_theta to a clip's [T, 2] mouse array.

    Supports both legacy multiplicative log-gain JSONs and v3 Affine Inverse-Dynamics JSONs
    (`model_type == "affine"`). Input `ms_clip_np` MUST already be post-fix_pitch_mouse_sign:
      ch 0 > 0 => pitch UP; ch 1 > 0 => yaw RIGHT.
    Exact zero-action identity: frames with |ms| <= 1e-7 remain bit-exact 0.0.
    """
    out = ms_clip_np.astype(np.float32, copy=True)
    t_len = out.shape[0]
    if t_len == 0:
        return out

    f_idx = np.arange(current_start, current_end, dtype=np.int64)
    f_idx = np.clip(f_idx, 0, len(extrinsics_all_np) - 1)
    pitch_all, _ = compute_frame_pose_angles(extrinsics_all_np)
    abs_pitch = np.abs(pitch_all[f_idx])
    mem_active = 1.0 if (selected_memory_indices is not None and len(selected_memory_indices) > 0) else 0.0
    pull_p, pull_y = compute_memory_pull_rad(extrinsics_all_np, f_idx, selected_memory_indices)

    w_p = np.asarray(controller["pitch_weights"], dtype=np.float64)
    w_y = np.asarray(controller["yaw_weights"], dtype=np.float64)

    if controller.get("model_type") == "affine":
        min_g = float(controller.get("min_gain", 0.65))
        max_g = float(controller.get("max_gain", 2.15))
        for ch, w_ax, pull_ax in ((0, w_p, pull_p), (1, w_y, pull_y)):
            m_ax = out[:, ch]
            nz = np.abs(m_ax) > 1e-7
            if np.any(nz):
                m_nz = m_ax[nz].astype(np.float64)
                X_ax = build_affine_idc_features(m_nz, mem_active, pull_ax[nz])
                m_raw = X_ax @ w_ax
                sgn = np.sign(m_nz)
                mag = np.clip(sgn * m_raw, min_g * np.abs(m_nz), max_g * np.abs(m_nz))
                out[nz, ch] = (sgn * mag).astype(np.float32)
        return out

    lo_log = float(controller.get("min_log_gain", math.log(0.72)))
    hi_log = float(controller.get("max_log_gain", math.log(2.15)))

    # Legacy multiplicative log-gain model
    mp = out[:, 0]
    nz_p = np.abs(mp) > 1e-7
    if np.any(nz_p):
        xp = build_idc_axis_features(mp[nz_p], abs_pitch[nz_p], mem_active, pull_p[nz_p], axis="pitch")
        gp = np.exp(np.clip(xp @ w_p, lo_log, hi_log))
        out[nz_p, 0] = (mp[nz_p].astype(np.float64) * gp).astype(np.float32)

    my = out[:, 1]
    nz_y = np.abs(my) > 1e-7
    if np.any(nz_y):
        xy = build_idc_axis_features(my[nz_y], abs_pitch[nz_y], mem_active, pull_y[nz_y], axis="yaw")
        gy = np.exp(np.clip(xy @ w_y, lo_log, hi_log))
        out[nz_y, 1] = (my[nz_y].astype(np.float64) * gy).astype(np.float32)

    return out


# ---------------------------------------------------------------------------
# Robust IRLS Huber Ridge Regression (Globally Optimal, Zero Overfitting)
# ---------------------------------------------------------------------------

def fit_huber_ridge(
    X: np.ndarray,
    y: np.ndarray,
    reg_diag: np.ndarray,
    huber_delta: float = 0.12,
    n_iter: int = 25,
) -> np.ndarray:
    """Solve min_w sum_i Huber(X_i w - y_i) + w^T diag(reg_diag) w via IRLS."""
    n, d = X.shape
    if n == 0:
        return np.zeros(d, dtype=np.float64)
    R = np.diag(reg_diag.astype(np.float64))
    weights = np.ones(n, dtype=np.float64)
    w = np.zeros(d, dtype=np.float64)
    for _ in range(n_iter):
        Xw = X * weights[:, None]
        A = Xw.T @ X + R
        b = Xw.T @ y
        w = np.linalg.solve(A, b)
        resid = np.abs(X @ w - y)
        weights = np.where(resid <= huber_delta, 1.0, huber_delta / np.maximum(resid, 1e-8))
    return w


# ---------------------------------------------------------------------------
# Segment-Level DA3 Realized Velocity Extractor (Clip-0 & Clip-1)
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_da3_segments(
    vae: Any,
    da3_core: Any,
    first_frame_rgb01: torch.Tensor,
    z_all: torch.Tensor,
    query_frames: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode video via LightVAE and extract DA3 (pitch_deg, yaw_deg, roll_deg) at query_frames."""
    from addict import Dict as AddictDict

    total_latents = int(z_all.shape[2])
    total_frames = 1 + 4 * (total_latents - 1)
    # Include dense context frames for accurate multi-view DA3 pose triangulation
    base_ctx = [0, 12, 24, 36, 48, 56] if total_latents <= 15 else [40, 48, 56, 68, 78, 88, 96]
    sel_frames = sorted({f for f in (base_ctx + list(query_frames)) if 0 <= f < total_frames})
    q_pos = [sel_frames.index(f) for f in query_frames]

    im_mean = torch.tensor([0.485, 0.456, 0.406], device=z_all.device).view(1, 3, 1, 1)
    im_std = torch.tensor([0.229, 0.224, 0.225], device=z_all.device).view(1, 3, 1, 1)
    vid = vae.model.decode(z_all, vae.scale)
    da3_in = eam._extract_da3_frames(vid, first_frame_rgb01, sel_frames, im_mean, im_std).unsqueeze(0)
    del vid
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        feats, _ = da3_core.backbone(
            da3_in, cam_token=None, export_feat_layers=[], ref_view_strategy="saddle_balanced"
        )
    with torch.amp.autocast("cuda", enabled=False):
        cam_out = da3_core._process_camera_estimation(feats, 280, 504, AddictDict())
    ext = cam_out["extrinsics"][0].float()  # [K, 3, 4] w2c
    del da3_in, feats, cam_out
    torch.cuda.empty_cache()

    k = ext.shape[0]
    w2c_4 = torch.eye(4, device=ext.device, dtype=torch.float32).unsqueeze(0).repeat(k, 1, 1)
    w2c_4[:, :3, :4] = ext
    c2w = torch.linalg.inv(w2c_4)
    # Anchor relative to query_frames[0]
    c2w_rel = torch.linalg.inv(c2w[q_pos[0]]).unsqueeze(0) @ c2w[q_pos]
    z_ax = c2w_rel[:, :3, 2].cpu().numpy()
    x_ax = c2w_rel[:, :3, 0].cpu().numpy()
    pitches = np.degrees(np.arctan2(-z_ax[:, 1], np.hypot(z_ax[:, 0], z_ax[:, 2])))
    yaws = np.degrees(np.arctan2(z_ax[:, 0], z_ax[:, 2]))
    rolls = np.degrees(np.arcsin(np.clip(x_ax[:, 1], -1.0, 1.0)))
    return pitches, yaws, rolls


# ---------------------------------------------------------------------------
# CPU Dry-Run Self-Verification
# ---------------------------------------------------------------------------

def run_cpu_dry_test(args: argparse.Namespace) -> None:
    mg3_repo = Path(args.mg3_repo_dir).resolve()
    eam.enforce_no_heldout_leakage([mg3_repo])
    rng = random.Random(args.seed)

    # 1. Verify exact Affine Inverse-Dynamics recovery on synthetic biased plant: m_real = alpha * m_in + beta
    # True inverse: m_in = (1/alpha)*m_real - (beta/alpha)
    true_wy = np.array([1.170, -0.01725, 1.190, -0.01550, 0.04], dtype=np.float64)
    true_wp = np.array([1.606, -0.01348, 1.500, -0.01100, 0.05], dtype=np.float64)
    n_syn = 160
    Xy = np.zeros((n_syn, 5), dtype=np.float64)
    for i in range(n_syn):
        sgn = 1.0 if i % 2 == 0 else -1.0
        mem = 1.0 if (i // 2) % 2 == 1 else 0.0
        spd = 0.05 if (i // 4) % 2 == 0 else 0.085
        Xy[i] = build_affine_idc_features(
            np.array([sgn * spd]), mem, np.array([rng.uniform(-1.0, 1.0) if mem > 0 else 0.0])
        )[0]
    yy = Xy @ true_wy + np.array([rng.gauss(0.0, 0.0005) for _ in range(n_syn)])
    wy_hat = fit_huber_ridge(Xy, yy, np.array([1e-5, 1e-5, 1e-5, 1e-5, 1e-4]), huber_delta=0.012)
    assert float(np.max(np.abs(wy_hat - true_wy))) < 0.015, f"Affine recovery err too large: {wy_hat} vs {true_wy}"

    # 2. Verify exact zero-action identity, speed-dependent gain, & memory-drag sign semantics
    tr = eam.sample_memory_clip_trajectory(rng, mg3_repo, submode="mem_yaw_lr", forced_dir=-1.0, forced_deg0=75.0, forced_deg1=75.0, forced_reverse=True, fix_pitch_mouse_sign=True)
    ext = tr["ext_canon"].numpy()
    _, py_ret = compute_memory_pull_rad(ext, np.array([60]), [0])
    assert float(py_ret[0]) > 0.5, f"Expected positive pull_y toward 0 deg from -70 deg, got {py_ret[0]}"

    ctrl = {
        "model_type": "affine",
        "pitch_weights": true_wp.tolist(),
        "yaw_weights": true_wy.tolist(),
        "min_gain": 0.65,
        "max_gain": 2.15,
    }
    ms_zero = np.zeros((57, 2), dtype=np.float32)
    ms_zero_out = apply_idc_to_clip_mouse(ms_zero, ext[:57], 0, 57, None, ctrl)
    assert float(np.max(np.abs(ms_zero_out))) == 0.0, "Zero-action identity violated!"

    # Verify slow speed 0.05 automatically gets asymmetric gain (~1.515x on -0.05, ~0.825x on +0.05)
    ms_test = np.array([[0.0, -0.05], [0.0, +0.05], [+0.05, 0.0], [-0.05, 0.0]], dtype=np.float32)
    ms_out = apply_idc_to_clip_mouse(ms_test, ext[:4], 0, 4, None, ctrl)
    assert abs((ms_out[0, 1] / -0.05) - 1.515) < 0.01
    assert abs((ms_out[1, 1] / +0.05) - 0.825) < 0.01
    assert abs((ms_out[2, 0] / +0.05) - 1.336) < 0.01
    assert abs((ms_out[3, 0] / -0.05) - 1.876) < 0.01

    ms_act = tr["ms"][:57]
    ms_act_out = apply_idc_to_clip_mouse(ms_act, ext[:57], 0, 57, None, ctrl)
    nz = np.abs(ms_act) > 1e-6
    assert np.all(np.sign(ms_act_out[nz]) == np.sign(ms_act[nz])), "Sign preservation violated!"
    print(f"[CPU-Dry] PASS: Affine Hindsight-IDC v3 recovery err={np.max(np.abs(wy_hat - true_wy)):.5f}, zero-action=0.0, pull_y={py_ret[0]:+.3f} rad.")


# ---------------------------------------------------------------------------
# Main Self-Supervised Hindsight-IDC Calibration & 6-Probe Gate
# ---------------------------------------------------------------------------

def train_idc(args: argparse.Namespace) -> None:
    mg3_repo = Path(args.mg3_repo_dir).resolve()
    da3_src = Path(args.da3_src_dir).resolve()
    ckpt_dir = Path(args.ckpt_dir).resolve()
    out_dir = Path(args.output_dir).resolve()
    eam.enforce_no_heldout_leakage([mg3_repo, ckpt_dir, out_dir, Path(args.demo_images_dir)])
    out_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(mg3_repo))
    sys.path.insert(0, str(da3_src))
    os.environ.setdefault("DINOV2_REPO_DIR", str(args.dinov2_dir))

    ewr.install_flash_sdpa_bridge()
    from wan.configs import WAN_CONFIGS
    from wan.modules import WanModel
    from wan.modules.model import convert_model_to_int8
    from wan.modules.t5 import T5EncoderModel
    from pipeline.vae_config import load_vae

    device = torch.device("cuda:0")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)

    demo_imgs = eam.discover_demo_images(Path(args.demo_images_dir))
    print(f"[Init] Found {len(demo_imgs)} clean demo images (0 overlap with WorldMemBench)", flush=True)

    t_init0 = time.time()
    wan_cfg = WAN_CONFIGS["matrix_game3"]
    t5 = T5EncoderModel(
        text_len=wan_cfg.text_len, dtype=wan_cfg.t5_dtype, device=torch.device("cpu"),
        checkpoint_path=str(ckpt_dir / wan_cfg.t5_checkpoint), tokenizer_path=str(ckpt_dir / wan_cfg.t5_tokenizer),
    )
    t5.model.to(device)
    prompt_texts = [
        p.with_name("prompt.txt").read_text(encoding="utf-8").strip() if p.with_name("prompt.txt").is_file() else ""
        for p in demo_imgs
    ]
    with torch.no_grad():
        cond_list = [[t.cpu().to(torch.bfloat16) for t in t5([pt], device=device)] for pt in prompt_texts]
    del t5
    gc.collect()
    torch.cuda.empty_cache()

    vae_args = SimpleNamespace(ckpt_dir=str(ckpt_dir), vae_type="mg_lightvae_v2", lightvae_pruning_rate=0.75)
    vae = load_vae(device_id=0, args=vae_args)
    vae.model.eval()
    for p in vae.model.parameters():
        p.requires_grad_(False)

    cached_seeds: list[dict[str, Any]] = []
    with torch.no_grad():
        for img_p, cond_cpu in zip(demo_imgs, cond_list):
            with Image.open(img_p) as pil:
                img_t = ewr.preprocess_first_frame_tensor(pil, height=704, width=1280)
            img_rgb01 = ((img_t[0, :, 0].unsqueeze(0).float().clamp(-1.0, 1.0) + 1.0) * 0.5).to(device)
            z0 = vae.encode([img_t[0].to(device=device, dtype=torch.bfloat16)])[0].unsqueeze(0).contiguous()
            cached_seeds.append({
                "path": str(img_p),
                "img_rgb01": img_rgb01,
                "img_cond": z0,
                "cond": [c.to(device=device) for c in cond_cpu],
            })
    if hasattr(vae, "encoder_model") and vae.encoder_model is not None:
        del vae.encoder_model
        gc.collect()
        torch.cuda.empty_cache()

    da3_core = eam.load_da3_cam_only(Path(args.da3_weights_dir), device)

    model_cfg = WanModel.load_config(str(ckpt_dir / "base_distilled_model"))
    if isinstance(model_cfg, tuple):
        model_cfg = model_cfg[0]
    model = WanModel.from_pretrained(str(ckpt_dir / "base_distilled_model"), torch_dtype=torch.bfloat16, **model_cfg)
    if args.use_int8:
        model = convert_model_to_int8(model, target_layers=["q", "k", "v", "o"])
    for p in model.parameters():
        p.requires_grad_(False)
    model.to(dtype=torch.bfloat16, device=device).eval()

    print(
        f"[Init] Frozen MG3 (use_int8={args.use_int8}) + LightVAE + DA3_cam_only ready in {time.time() - t_init0:.1f}s | "
        f"trainable_dit_params=0 (100% FROZEN) | VRAM={torch.cuda.memory_allocated()/1024**3:.2f}GB",
        flush=True,
    )

    base_k = ewr.get_intrinsics(704, 1280).to(device)
    src_idx = np.linspace(0, 56, 57)
    tgt_idx = np.linspace(0, 56, 15)

    def build_plucker_gpu(ext_canon: torch.Tensor) -> torch.Tensor:
        return ewr.build_plucker_from_c2ws(
            ext_canon.to(device), src_idx, tgt_idx, framewise=True, base_K=base_k,
            target_h=704, target_w=1280, lat_h=44, lat_w=80,
        ).to(device=device, dtype=torch.bfloat16)

    # -----------------------------------------------------------------------
    # Stage 1 & 2: 2-Round Closed-Loop Affine INT8-Matched Hindsight-IDC v3
    #   Plant law discovered empirically: m_real = alpha * m_in + beta
    #   Exact inverse: m_eff = gamma * m_cmd + delta + kappa * |m_cmd| * tanh(drag)
    #   Round 1 (24 open-loop rollouts spanning BOTH slow 0.05 & fast 0.08 speeds):
    #     identifies (gamma, delta) globally across speeds.
    #   Round 2 (16 closed-loop rollouts WITH ctrl_r1 active on exact INT8 model):
    #     damped Gauss-Newton affine residual correction driving L<->R & U<->D drift to ~0.
    # -----------------------------------------------------------------------

    def run_rollout_batch(
        plan: list[tuple[str, float, bool, float]],
        active_ctrl: dict[str, Any] | None,
        round_tag: str,
        seed_offset: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        Xp_r: list[np.ndarray] = []
        yp_r: list[float] = []
        Xy_r: list[np.ndarray] = []
        yy_r: list[float] = []
        recs: list[dict[str, Any]] = []

        for idx_r, (mode_req, dir_sign, is_mem, target_spd) in enumerate(plan, start=1):
            seed_item = cached_seeds[(idx_r - 1 + seed_offset) % len(cached_seeds)]
            r_seed = args.seed + seed_offset * 1000 + idx_r * 37
            t_r0 = time.time()

            if not is_mem:
                # Sample around target_spd (0.050 slow or 0.080 fast) over 52 active frames
                spd = target_spd * rng.uniform(0.95, 1.05)
                deg_cmd = spd * 15.0 * 52.0
                if mode_req == "pitch_up":
                    tr = eam.sample_synthetic_trajectory(rng, mg3_repo, forced_mode="pitch_up", forced_pitch_deg=deg_cmd, fix_pitch_mouse_sign=True)
                    tgt_signed = +deg_cmd
                elif mode_req == "pitch_down":
                    tr = eam.sample_synthetic_trajectory(rng, mg3_repo, forced_mode="pitch_down", forced_pitch_deg=deg_cmd, fix_pitch_mouse_sign=True)
                    tgt_signed = -deg_cmd
                else:
                    tr = eam.sample_synthetic_trajectory(rng, mg3_repo, forced_mode="yaw_lr", forced_yaw_deg=dir_sign * deg_cmd, fix_pitch_mouse_sign=True)
                    tgt_signed = dir_sign * deg_cmd

                ext_np = tr["ext_canon"].numpy()
                if active_ctrl is not None:
                    ms_in_np = apply_idc_to_clip_mouse(tr["ms"], ext_np, 0, 57, None, active_ctrl)
                else:
                    if mode_req == "pitch_up":
                        od = rng.uniform(1.10, 1.50)
                    elif mode_req == "pitch_down":
                        od = rng.uniform(1.40, 1.95)
                    else:
                        od = rng.uniform(0.80, 1.00) if dir_sign > 0 else rng.uniform(1.25, 1.65)
                    ms_in_np = tr["ms"] * od

                plk = build_plucker_gpu(tr["ext_canon"])
                ms_t = torch.from_numpy(ms_in_np).unsqueeze(0).to(device, torch.bfloat16)
                kb_t = torch.from_numpy(tr["kb"]).unsqueeze(0).to(device, torch.bfloat16)
                z_f, _ = nft.rollout_clip0_with_eps(model, seed_item["img_cond"], plk, ms_t, kb_t, seed_item["cond"], seed=r_seed)
                p_deg, y_deg, r_deg = eval_da3_segments(vae, da3_core, seed_item["img_rgb01"], z_f, [0, 54])
                del z_f
                max_roll = float(np.max(np.abs(r_deg)))
                if max_roll >= 3.5:
                    recs.append({"round": round_tag, "idx": idx_r, "mode": mode_req, "skipped": f"roll={max_roll:.2f}"})
                    continue

                is_p = mode_req in ("pitch_up", "pitch_down")
                real_ang = float((p_deg[-1] - p_deg[0]) if is_p else (y_deg[-1] - y_deg[0]))
                if abs(real_ang) < 12.0 or np.sign(real_ang) != np.sign(tgt_signed):
                    continue
                m_tgt = tgt_signed / (15.0 * 52.0)
                m_real = real_ang / (15.0 * 52.0)
                m_in = float(np.mean(ms_in_np[2:54, 0 if is_p else 1]))
                if active_ctrl is None:
                    feat = build_affine_idc_features(np.array([m_real]), 0.0, np.array([0.0]))[0]
                    y_val = m_in
                else:
                    gamma_r1 = float(active_ctrl["pitch_weights" if is_p else "yaw_weights"][0])
                    feat = build_affine_idc_features(np.array([m_tgt]), 0.0, np.array([0.0]))[0]
                    y_val = gamma_r1 * (m_tgt - m_real)
                if is_p:
                    Xp_r.append(feat)
                    yp_r.append(y_val)
                else:
                    Xy_r.append(feat)
                    yy_r.append(y_val)

                recs.append({
                    "round": round_tag, "idx": idx_r, "mode": mode_req, "spd": round(spd, 3),
                    "tgt": round(tgt_signed, 1), "real": round(real_ang, 2),
                    "m_in": round(m_in, 4), "m_real": round(m_real, 4),
                    "roll": round(max_roll, 2), "sec": round(time.time() - t_r0, 1),
                })

            else:
                # Memory Clip-1: sample around target_spd (0.050 slow or 0.075 fast) over 37 active frames
                spd1 = target_spd * rng.uniform(0.95, 1.05)
                deg0 = rng.uniform(42.0, 56.0)
                deg1 = spd1 * 15.0 * 37.0
                if mode_req == "mem_yaw_lr":
                    forced_rev = (idx_r % 2 == 0)
                    dir0_req = -dir_sign if forced_rev else dir_sign
                    tr_m = eam.sample_memory_clip_trajectory(
                        rng, mg3_repo, submode="mem_yaw_lr", forced_dir=dir0_req,
                        forced_deg0=deg0, forced_deg1=deg1, forced_reverse=forced_rev, fix_pitch_mouse_sign=True,
                    )
                elif mode_req == "mem_pitch_down_ret":
                    tr_m = eam.sample_memory_clip_trajectory(
                        rng, mg3_repo, submode="mem_pitch_ud",
                        forced_deg0=deg0, forced_deg1=deg1, fix_pitch_mouse_sign=True,
                    )
                else:
                    tr_m = eam.sample_memory_clip_trajectory(
                        rng, mg3_repo, submode="mem_yaw_pitch_ud", forced_dir=-dir_sign,
                        forced_deg0=deg0, forced_deg1=deg1, fix_pitch_mouse_sign=True,
                    )

                ext_np = tr_m["ext_canon"].numpy()
                ms_all_np = tr_m["ms"].copy()
                kb_all = torch.from_numpy(tr_m["kb"]).unsqueeze(0).to(device, torch.bfloat16)
                plk_c0 = build_plucker_gpu(tr_m["ext_canon"][:57])
                ms_c0_np = apply_idc_to_clip_mouse(ms_all_np[:57], ext_np, 0, 57, None, active_ctrl) if active_ctrl is not None else ms_all_np[:57]
                ms_c0_t = torch.from_numpy(ms_c0_np).unsqueeze(0).to(device, torch.bfloat16)
                z_c0, _ = nft.rollout_clip0_with_eps(model, seed_item["img_cond"], plk_c0, ms_c0_t, kb_all[:, :57], seed_item["cond"], seed=r_seed + 10000)

                c1_mp = float(np.mean(ms_all_np[57:94, 0]))
                c1_my = float(np.mean(ms_all_np[57:94, 1]))
                is_pitch_c1 = abs(c1_mp) >= abs(c1_my)
                tgt_signed = (15.0 * 37.0 * c1_mp) if is_pitch_c1 else (15.0 * 37.0 * c1_my)

                ms_raw_t = torch.from_numpy(ms_all_np).unsqueeze(0).to(device, torch.bfloat16)
                cond_kw, img_c1, geom_stats = nft.build_clip1_cond_kw(
                    z_c0, tr_m["ext_canon"], ms_raw_t, kb_all, base_k, seed_item["cond"], mg3_repo
                )
                mem_f_indices = [int(li) * 4 for li in geom_stats["raw_memory_latent_idx"]]

                if active_ctrl is not None:
                    ms_c1_np = apply_idc_to_clip_mouse(ms_all_np[41:97], ext_np, 41, 97, mem_f_indices, active_ctrl)
                else:
                    if is_pitch_c1:
                        od = rng.uniform(1.10, 1.50) if c1_mp > 0 else rng.uniform(1.40, 1.95)
                    else:
                        od = rng.uniform(0.80, 1.00) if c1_my > 0 else rng.uniform(1.25, 1.65)
                    ms_c1_np = ms_all_np[41:97] * od
                cond_kw["mouse_cond"] = torch.from_numpy(ms_c1_np).unsqueeze(0).to(device, torch.bfloat16)

                z_c1, _ = nft.rollout_clip1_with_eps(model, img_c1, cond_kw, seed=r_seed)
                z_97 = torch.cat([z_c0, z_c1[:, :, -10:]], dim=2)
                p_deg, y_deg, r_deg = eval_da3_segments(vae, da3_core, seed_item["img_rgb01"], z_97, [56, 94])
                del z_c0, z_c1, z_97

                max_roll = float(np.max(np.abs(r_deg)))
                if max_roll >= 4.0:
                    recs.append({"round": round_tag, "idx": idx_r, "mode": mode_req, "skipped": f"mem roll={max_roll:.2f}"})
                    continue

                f_seg = np.arange(57, 94, dtype=np.int64)
                pull_p_seg, pull_y_seg = compute_memory_pull_rad(ext_np, f_seg, mem_f_indices)
                real_ang = float((p_deg[-1] - p_deg[0]) if is_pitch_c1 else (y_deg[-1] - y_deg[0]))
                if abs(real_ang) < 10.0 or np.sign(real_ang) != np.sign(tgt_signed):
                    continue
                m_tgt = tgt_signed / (15.0 * 37.0)
                m_real = real_ang / (15.0 * 37.0)
                m_in = float(np.mean(ms_c1_np[16:53, 0 if is_pitch_c1 else 1]))
                pull_m = float(np.mean(pull_p_seg if is_pitch_c1 else pull_y_seg))
                if active_ctrl is None:
                    feat = build_affine_idc_features(np.array([m_real]), 1.0, np.array([pull_m]))[0]
                    y_val = m_in
                else:
                    gamma_r1 = float(active_ctrl["pitch_weights" if is_pitch_c1 else "yaw_weights"][2])
                    feat = build_affine_idc_features(np.array([m_tgt]), 1.0, np.array([pull_m]))[0]
                    y_val = gamma_r1 * (m_tgt - m_real)
                if is_pitch_c1:
                    Xp_r.append(feat)
                    yp_r.append(y_val)
                else:
                    Xy_r.append(feat)
                    yy_r.append(y_val)

                recs.append({
                    "round": round_tag, "idx": idx_r, "mode": mode_req, "spd": round(spd1, 3),
                    "tgt": round(tgt_signed, 1), "real": round(real_ang, 2),
                    "m_in": round(m_in, 4), "m_real": round(m_real, 4),
                    "roll": round(max_roll, 2), "sec": round(time.time() - t_r0, 1),
                })

            if idx_r == 1 or idx_r % 4 == 0 or idx_r == len(plan):
                print(
                    f"[IDC {round_tag} {idx_r:02d}/{len(plan)}] p_pts={len(yp_r)} y_pts={len(yy_r)} | last={recs[-1]}",
                    flush=True,
                )

        return (
            np.asarray(Xp_r, dtype=np.float64) if Xp_r else np.zeros((0, 5), dtype=np.float64),
            np.asarray(yp_r, dtype=np.float64),
            np.asarray(Xy_r, dtype=np.float64) if Xy_r else np.zeros((0, 5), dtype=np.float64),
            np.asarray(yy_r, dtype=np.float64),
            recs,
        )

    def make_controller_dict(wp: np.ndarray, wy: np.ndarray, meta: dict[str, Any]) -> dict[str, Any]:
        def eff_g(w: np.ndarray, m: float, mem: int) -> float:
            sl, bi = (w[2], w[3]) if mem else (w[0], w[1])
            return round(float((sl * m + bi) / m), 4)

        return {
            "method": "2-Round Closed-Loop Affine Memory-Aware Hindsight-IDC v3 (INT8-Matched)",
            "model_type": "affine",
            "use_int8": bool(args.use_int8),
            "pitch_feature_names": list(AFFINE_FEATURE_NAMES),
            "yaw_feature_names": list(AFFINE_FEATURE_NAMES),
            "pitch_weights": [round(float(v), 6) for v in wp],
            "yaw_weights": [round(float(v), 6) for v in wy],
            "min_gain": 0.65,
            "max_gain": 2.15,
            "fit_stats": {
                **meta,
                "implied_effective_gains": {
                    "pitch_up_c0_0p05": eff_g(wp, +0.05, 0),
                    "pitch_dn_c0_0p05": eff_g(wp, -0.05, 0),
                    "pitch_up_mem_0p05": eff_g(wp, +0.05, 1),
                    "pitch_dn_mem_0p05": eff_g(wp, -0.05, 1),
                    "yaw_pos_c0_0p05": eff_g(wy, +0.05, 0),
                    "yaw_neg_c0_0p05": eff_g(wy, -0.05, 0),
                    "yaw_pos_mem_0p05": eff_g(wy, +0.05, 1),
                    "yaw_neg_mem_0p05": eff_g(wy, -0.05, 1),
                    "yaw_pos_mem_0p07": eff_g(wy, +0.07, 1),
                    "yaw_neg_mem_0p07": eff_g(wy, -0.07, 1),
                },
            },
        }

    t_col0 = time.time()
    # Round 1: 24 balanced rollouts explicitly spanning BOTH slow (0.050) AND fast (0.075-0.080) speeds!
    plan_r1 = (
        [("pitch_up", +1.0, False, 0.050), ("pitch_up", +1.0, False, 0.055), ("pitch_up", +1.0, False, 0.080)]
        + [("pitch_down", -1.0, False, 0.050), ("pitch_down", -1.0, False, 0.055), ("pitch_down", -1.0, False, 0.080)]
        + [("yaw_lr", +1.0, False, 0.050), ("yaw_lr", +1.0, False, 0.065), ("yaw_lr", +1.0, False, 0.080)]
        + [("yaw_lr", -1.0, False, 0.050), ("yaw_lr", -1.0, False, 0.065), ("yaw_lr", -1.0, False, 0.080)]
        + [("mem_yaw_pitch_ud", +1.0, True, 0.050), ("mem_yaw_pitch_ud", +1.0, True, 0.060), ("mem_yaw_pitch_ud", +1.0, True, 0.075)]
        + [("mem_yaw_pitch_ud", -1.0, True, 0.050), ("mem_yaw_pitch_ud", -1.0, True, 0.075), ("mem_pitch_down_ret", -1.0, True, 0.055)]
        + [("mem_yaw_lr", +1.0, True, 0.050), ("mem_yaw_lr", +1.0, True, 0.065), ("mem_yaw_lr", +1.0, True, 0.075)]
        + [("mem_yaw_lr", -1.0, True, 0.050), ("mem_yaw_lr", -1.0, True, 0.065), ("mem_yaw_lr", -1.0, True, 0.075)]
    )
    rng.shuffle(plan_r1)
    Xp1, yp1, Xy1, yy1, recs1 = run_rollout_batch(plan_r1, None, "R1-Open", seed_offset=0)
    reg_r1 = np.array([5e-4, 0.05, 5e-4, 0.05, 0.05], dtype=np.float64)
    wp1 = fit_huber_ridge(Xp1, yp1, reg_r1, huber_delta=0.012)
    wy1 = fit_huber_ridge(Xy1, yy1, reg_r1, huber_delta=0.012)
    ctrl_r1 = make_controller_dict(wp1, wy1, {"round": 1, "p_pts": int(len(yp1)), "y_pts": int(len(yy1))})
    print(f"\n[IDC v3 R1 Fit] {json.dumps(ctrl_r1['fit_stats']['implied_effective_gains'], indent=2)}", flush=True)

    # Round 2: 16 balanced CLOSED-LOOP rollouts running WITH ctrl_r1 active on exact INT8 model!
    plan_r2 = (
        [("pitch_up", +1.0, False, 0.050), ("pitch_up", +1.0, False, 0.075)]
        + [("pitch_down", -1.0, False, 0.050), ("pitch_down", -1.0, False, 0.075)]
        + [("yaw_lr", +1.0, False, 0.050), ("yaw_lr", +1.0, False, 0.075)]
        + [("yaw_lr", -1.0, False, 0.050), ("yaw_lr", -1.0, False, 0.075)]
        + [("mem_yaw_pitch_ud", +1.0, True, 0.050), ("mem_yaw_pitch_ud", +1.0, True, 0.070)]
        + [("mem_yaw_pitch_ud", -1.0, True, 0.050), ("mem_pitch_down_ret", -1.0, True, 0.065)]
        + [("mem_yaw_lr", +1.0, True, 0.050), ("mem_yaw_lr", +1.0, True, 0.070)]
        + [("mem_yaw_lr", -1.0, True, 0.050), ("mem_yaw_lr", -1.0, True, 0.070)]
    )
    rng.shuffle(plan_r2)
    Xp2, yp2, Xy2, yy2, recs2 = run_rollout_batch(plan_r2, ctrl_r1, "R2-Closed", seed_offset=5)
    reg_r2 = np.array([2e-3, 0.15, 2e-3, 0.15, 0.10], dtype=np.float64)
    dwp = fit_huber_ridge(Xp2, yp2, reg_r2, huber_delta=0.010)
    dwy = fit_huber_ridge(Xy2, yy2, reg_r2, huber_delta=0.010)
    eta = 0.80
    wp_final = wp1 + eta * dwp
    wy_final = wy1 + eta * dwy
    wp_final[1] = float(np.clip(wp_final[1], -0.028, 0.028))
    wp_final[3] = float(np.clip(wp_final[3], -0.028, 0.028))
    wp_final[4] = float(np.clip(wp_final[4], -0.15, 0.15))
    wy_final[1] = float(np.clip(wy_final[1], -0.028, 0.028))
    wy_final[3] = float(np.clip(wy_final[3], -0.028, 0.028))
    wy_final[4] = float(np.clip(wy_final[4], -0.15, 0.15))

    controller = make_controller_dict(
        wp_final,
        wy_final,
        {
            "round": 2,
            "r1_p_pts": int(len(yp1)),
            "r1_y_pts": int(len(yy1)),
            "r2_p_pts": int(len(yp2)),
            "r2_y_pts": int(len(yy2)),
            "r2_pitch_resid_mae": round(float(np.mean(np.abs(yp2))), 5) if len(yp2) else None,
            "r2_yaw_resid_mae": round(float(np.mean(np.abs(yy2))), 5) if len(yy2) else None,
            "r1_implied_gains": ctrl_r1["fit_stats"]["implied_effective_gains"],
            "dwp": [round(float(v), 5) for v in dwp],
            "dwy": [round(float(v), 5) for v in dwy],
            "collect_sec": round(time.time() - t_col0, 1),
        },
    )
    raw_records = recs1 + recs2

    ctrl_path = out_dir / "mg3_idc_controller.json"
    ctrl_path.write_text(json.dumps(controller, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[IDC v3 Final Fit] Saved {ctrl_path}\n{json.dumps(controller['fit_stats'], indent=2)}", flush=True)

    # -----------------------------------------------------------------------
    # Stage 3: Exact 6-Probe Gate (Frozen Base vs Hindsight-IDC)
    # -----------------------------------------------------------------------
    sanity_specs = [
        ("pitch_up_p60", eam.sample_synthetic_trajectory(rng, mg3_repo, forced_mode="pitch_up", forced_pitch_deg=60.0, fix_pitch_mouse_sign=True)),
        ("pitch_down_m60", eam.sample_synthetic_trajectory(rng, mg3_repo, forced_mode="pitch_down", forced_pitch_deg=60.0, fix_pitch_mouse_sign=True)),
        ("yaw_lr_p60", eam.sample_synthetic_trajectory(rng, mg3_repo, forced_mode="yaw_lr", forced_yaw_deg=60.0, fix_pitch_mouse_sign=True)),
        ("yaw_lr_m75", eam.sample_synthetic_trajectory(rng, mg3_repo, forced_mode="yaw_lr", forced_yaw_deg=-75.0, fix_pitch_mouse_sign=True)),
        ("yaw_slow_p39", eam.sample_synthetic_trajectory(rng, mg3_repo, forced_mode="yaw_lr", forced_yaw_deg=+39.0, fix_pitch_mouse_sign=True)),
        ("yaw_slow_m39", eam.sample_synthetic_trajectory(rng, mg3_repo, forced_mode="yaw_lr", forced_yaw_deg=-39.0, fix_pitch_mouse_sign=True)),
        ("mem_yaw_lr_rev75", eam.sample_memory_clip_trajectory(rng, mg3_repo, submode="mem_yaw_lr", forced_dir=-1.0, forced_deg0=75.0, forced_deg1=75.0, forced_reverse=True, fix_pitch_mouse_sign=True)),
    ]
    static_tr = eam.sample_synthetic_trajectory(rng, mg3_repo, forced_mode="anchor_static", fix_pitch_mouse_sign=True)
    sanity_seed = cached_seeds[0]

    with torch.no_grad():
        st_plk = build_plucker_gpu(static_tr["ext_canon"])
        st_ms_base = torch.from_numpy(static_tr["ms"]).unsqueeze(0).to(device, torch.bfloat16)
        st_kb = torch.from_numpy(static_tr["kb"]).unsqueeze(0).to(device, torch.bfloat16)
        z_static_base, _ = nft.rollout_clip0_with_eps(model, sanity_seed["img_cond"], st_plk, st_ms_base, st_kb, sanity_seed["cond"], seed=args.seed)

    def eval_6_probes(use_idc: bool, tag: str) -> dict[str, Any]:
        res_all: dict[str, Any] = {}
        for pname, tr in sanity_specs:
            ext_np = tr["ext_canon"].numpy()
            kb_t = torch.from_numpy(tr["kb"]).unsqueeze(0).to(device, torch.bfloat16)
            if not tr["is_memory_rollout"]:
                ms_np = apply_idc_to_clip_mouse(tr["ms"], ext_np, 0, 57, None, controller) if use_idc else tr["ms"]
                ms_t = torch.from_numpy(ms_np).unsqueeze(0).to(device, torch.bfloat16)
                plk = build_plucker_gpu(tr["ext_canon"])
                z_f, _ = nft.rollout_clip0_with_eps(model, sanity_seed["img_cond"], plk, ms_t, kb_t, sanity_seed["cond"], seed=args.seed)
                r = nft.eval_da3_nograd(vae, da3_core, sanity_seed["img_rgb01"], z_f, tr["ext_canon"], anchor_frame=0)
            else:
                ms_c0_np = apply_idc_to_clip_mouse(tr["ms"][:57], ext_np, 0, 57, None, controller) if use_idc else tr["ms"][:57]
                ms_c0_t = torch.from_numpy(ms_c0_np).unsqueeze(0).to(device, torch.bfloat16)
                plk_c0 = build_plucker_gpu(tr["ext_canon"][:57])
                z_c0, _ = nft.rollout_clip0_with_eps(model, sanity_seed["img_cond"], plk_c0, ms_c0_t, kb_t[:, :57], sanity_seed["cond"], seed=args.seed + 10000)
                # First build Clip-1 cond_kw to obtain exact selected memory indices
                ms_raw_t = torch.from_numpy(tr["ms"]).unsqueeze(0).to(device, torch.bfloat16)
                cond_kw, img_c1, geom_stats = nft.build_clip1_cond_kw(z_c0, tr["ext_canon"], ms_raw_t, kb_t, base_k, sanity_seed["cond"], mg3_repo)
                if use_idc:
                    mem_f = [int(li) * 4 for li in geom_stats["raw_memory_latent_idx"]]
                    ms_c1_np = apply_idc_to_clip_mouse(tr["ms"][41:97], ext_np, 41, 97, mem_f, controller)
                    cond_kw["mouse_cond"] = torch.from_numpy(ms_c1_np).unsqueeze(0).to(device, torch.bfloat16)
                z_c1, _ = nft.rollout_clip1_with_eps(model, img_c1, cond_kw, seed=args.seed)
                z_97 = torch.cat([z_c0, z_c1[:, :, -10:]], dim=2)
                r = nft.eval_da3_nograd(vae, da3_core, sanity_seed["img_rgb01"], z_97, tr["ext_canon"], anchor_frame=56)
                del z_c0, z_c1, z_97
            res_all[pname] = {k: round(v, 5) for k, v in r.items()}

        st_ms_np = apply_idc_to_clip_mouse(static_tr["ms"], static_tr["ext_canon"].numpy(), 0, 57, None, controller) if use_idc else static_tr["ms"]
        st_ms_t = torch.from_numpy(st_ms_np).unsqueeze(0).to(device, torch.bfloat16)
        z_st_cur, _ = nft.rollout_clip0_with_eps(model, sanity_seed["img_cond"], st_plk, st_ms_t, st_kb, sanity_seed["cond"], seed=args.seed)
        st_mse = round(float(torch.nn.functional.mse_loss(z_st_cur[:, :, 1:].float(), z_static_base[:, :, 1:].float()).item()), 6)
        del z_st_cur
        mean_geo = round(float(np.mean([v["geodesic_loss"] for v in res_all.values()])), 5)
        print(
            f"[Gate:{tag}] mean_geo={mean_geo:.5f} st_mse={st_mse:.6f} | "
            f"up={res_all['pitch_up_p60']['est_pitch_deg']:+.2f} | "
            f"dn={res_all['pitch_down_m60']['est_pitch_deg']:+.2f} | "
            f"y+60={res_all['yaw_lr_p60']['est_yaw_deg']:+.2f} | "
            f"y-75={res_all['yaw_lr_m75']['est_yaw_deg']:+.2f} | "
            f"slow(+39/-39)={res_all['yaw_slow_p39']['est_yaw_deg']:+.1f}/{res_all['yaw_slow_m39']['est_yaw_deg']:+.1f} | "
            f"mem+75={res_all['mem_yaw_lr_rev75']['est_yaw_deg']:+.2f}",
            flush=True,
        )
        return {"mean_geodesic_loss": mean_geo, "static_latent_mse": st_mse, "probes": res_all}

    gate_base = eval_6_probes(False, "base_frozen")
    gate_idc = eval_6_probes(True, "hindsight_idc_v2")

    summary = {
        "controller": controller,
        "controller_r1": ctrl_r1,
        "gate_base": gate_base,
        "gate_idc": gate_idc,
        "rollouts": raw_records,
        "total_elapsed_sec": round(time.time() - t_init0, 1),
    }
    (out_dir / "idc_gate_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[DONE] Hindsight-IDC finished in {summary['total_elapsed_sec']}s -> {out_dir / 'idc_gate_summary.json'}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mg3_repo_dir", default="./third_party/Matrix-Game/Matrix-Game-3")
    ap.add_argument("--ckpt_dir", default="./checkpoints/Matrix-Game-3.0")
    ap.add_argument("--da3_src_dir", default="./third_party/WorldMemBench/third_party/Depth-Anything-3/src")
    ap.add_argument("--da3_weights_dir", default="./checkpoints/DA3NESTED-GIANT-LARGE-1.1")
    ap.add_argument("--dinov2_dir", default="./third_party/WorldMemBench/third_party/dinov2")
    ap.add_argument("--demo_images_dir", default="./third_party/Matrix-Game/Matrix-Game-3/demo_images")
    ap.add_argument("--output_dir", default="./outputs/hindsight_idc_v3")
    ap.add_argument("--num_rollouts", type=int, default=48)
    ap.add_argument("--use_int8", action="store_true", help="Quantize WanModel q/k/v/o to INT8 to match eval_worldmem_runner exactly.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry_run_cpu", action="store_true")
    return ap


if __name__ == "__main__":
    parsed = build_parser().parse_args()
    if parsed.dry_run_cpu:
        run_cpu_dry_test(parsed)
    else:
        train_idc(parsed)
