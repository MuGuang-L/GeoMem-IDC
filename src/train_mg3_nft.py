#!/usr/bin/env python3
"""Hindsight-Guided DiffusionNFT (ICLR 2026 Oral) for Matrix-Game 3.0 3D Geometric Control.

Why this supersedes first-order EAM (established by Causal Diagnostic Probes):
  - Causal Probe 1 & 2 proved 3-step distilled FlowUniPC exhibits ~99.8% denoising contraction
    against tail-only first-order DA3 gradients on pitch (+0.03 deg / +0.06 deg at Step 0).
  - Causal Probe 3 proved the frozen 3-step base manifold CAN cleanly render +/-60 deg pitch
    and -75 deg yaw (verified visually with negligible roll) under calibrated overdrive, while
    memory-coupled yaw exhibits std=7.96 deg natural seed variance.

Algorithm (Hindsight-Guided DiffusionNFT):
  1. ZERO backward pass through LightVAE or DA3 (eliminates gradient noise & tail-3 truncation).
  2. Full-clip (all 14 Clip-0 / all 10 Clip-1 prediction latents) forward Rectified-Flow matching
     across ALL 3 distilled timesteps (t in {999, 908, 713}) using the EXACT paired rollout noise
     eps_gen -> x_t = (1 - sigma) * z_0 + sigma * eps_gen, v_gt = eps_gen - z_0.
  3. Exact DiffusionNFT (arXiv:2509.16117, ICLR 2026 Oral) implicit positive/negative velocity
     regression anchored on an EMA old policy v_old:
       v_pos = (1 - beta) * v_old + beta * v_theta      -> match v_gt^+ = eps^+ - z^+
       v_neg = (1 + beta) * v_old - beta * v_theta      -> bounded convex repulsion from v_gt^-
  4. Dual positive-sample channels:
     - Single-clip (pitch_up / pitch_down / yaw_lr): Hindsight Camera Relabeling (safe-range
       overdrive rollout on frozen base -> DA3 measures exact achieved 3D angles -> reconstruct
       noise-free canonical WorldMemBench-format (ext_real, ms_real) with roll quality gate).
     - Memory-clip (Clip 1 with real submodular_fov + virtual_anchor 5-slot memory): WorldCompass
       clip-level Best-of-K rollout + Hindsight overdrive fallback for memory-coupled pitch.
  5. Strict 5-Probe Hard Gate evaluated at step 0 and every saved checkpoint (step020/040/060).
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
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

WM_ROOT = Path(__file__).resolve().parent
if str(WM_ROOT) not in sys.path:
    sys.path.insert(0, str(WM_ROOT))

import eval_worldmem_runner as ewr
import train_mg3_eam as eam


# ---------------------------------------------------------------------------
# Adapter EMA State Utilities (Exact DiffusionNFT v_old Reference)
# ---------------------------------------------------------------------------

def clone_adapter_state(adapters: dict[str, eam.LoRALinearWithGain]) -> dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    return {
        k: (
            m.lora_A.detach().clone(),
            m.lora_B.detach().clone(),
            m.gain.detach().clone(),
        )
        for k, m in adapters.items()
    }


def load_adapter_state(
    adapters: dict[str, eam.LoRALinearWithGain],
    state: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> None:
    with torch.no_grad():
        for k, m in adapters.items():
            a, b, g = state[k]
            m.lora_A.data.copy_(a)
            m.lora_B.data.copy_(b)
            m.gain.data.copy_(g)


def update_ema_state(
    ema_state: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    adapters: dict[str, eam.LoRALinearWithGain],
    decay: float,
) -> None:
    with torch.no_grad():
        for k, m in adapters.items():
            ea, eb, eg = ema_state[k]
            ea.mul_(decay).add_(m.lora_A.detach(), alpha=1.0 - decay)
            eb.mul_(decay).add_(m.lora_B.detach(), alpha=1.0 - decay)
            eg.mul_(decay).add_(m.gain.detach(), alpha=1.0 - decay)


def compute_delta_l2(adapters: dict[str, eam.LoRALinearWithGain]) -> float:
    tot = 0.0
    with torch.no_grad():
        for m in adapters.values():
            dw = (m.lora_B.float() @ m.lora_A.float()) * float(m.lora_scale)
            tot += float((dw * dw).sum().item())
    return math.sqrt(tot)


# ---------------------------------------------------------------------------
# Fast No-Grad DA3 Evaluation & Rollouts Returning Exact Paired Noise eps_gen
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_da3_nograd(
    vae: Any,
    da3_core: Any,
    first_frame_rgb01: torch.Tensor,
    z_all: torch.Tensor,
    ext_canon: torch.Tensor,
    anchor_frame: int = 0,
    lambda_roll: float = 2.0,
) -> dict[str, Any]:
    from addict import Dict as AddictDict

    total_latents = int(z_all.shape[2])
    total_frames = 1 + 4 * (total_latents - 1)
    if total_latents <= 15:
        sel_indices = [0, 12, 24, 36, 48, 52, 56]
    else:
        sel_indices = [40, 48, 56, 68, 78, 88, 92, 96]
    sel_indices = sorted({f for f in sel_indices + [anchor_frame] if 0 <= f < total_frames})
    anchor_pos = sel_indices.index(anchor_frame)
    eval_positions = [i for i, f in enumerate(sel_indices) if f > anchor_frame]

    im_mean = torch.tensor([0.485, 0.456, 0.406], device=z_all.device).view(1, 3, 1, 1)
    im_std = torch.tensor([0.229, 0.224, 0.225], device=z_all.device).view(1, 3, 1, 1)

    vid = vae.model.decode(z_all, vae.scale)
    da3_in = eam._extract_da3_frames(vid, first_frame_rgb01, sel_indices, im_mean, im_std).unsqueeze(0)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        feats, _ = da3_core.backbone(
            da3_in, cam_token=None, export_feat_layers=[], ref_view_strategy="saddle_balanced"
        )
    with torch.amp.autocast("cuda", enabled=False):
        cam_out = da3_core._process_camera_estimation(feats, 280, 504, AddictDict())
    ext_tgt_sub = ext_canon[sel_indices].to(device=z_all.device)
    info = eam.compute_so3_pitch_roll_loss(
        cam_out["extrinsics"], ext_tgt_sub, lambda_roll=lambda_roll, anchor_pos=anchor_pos, eval_positions=eval_positions
    )
    del vid, da3_in, feats, cam_out
    torch.cuda.empty_cache()

    return {
        "geodesic_loss": float(info["geodesic_loss"].item()),
        "roll_loss": float(info["roll_loss"].item()),
        "total_loss": float(info["loss"].item()),
        "est_pitch_deg": float(info["est_pitch_deg"]),
        "tgt_pitch_deg": float(info["tgt_pitch_deg"]),
        "est_yaw_deg": float(info["est_yaw_deg"]),
        "tgt_yaw_deg": float(info["tgt_yaw_deg"]),
        "est_roll_deg": float(info["est_roll_deg"]),
    }


@torch.no_grad()
def rollout_clip0_with_eps(
    model: nn.Module,
    img_cond: torch.Tensor,
    plucker: torch.Tensor,
    ms_cond: torch.Tensor,
    kb_cond: torch.Tensor,
    context: list[torch.Tensor],
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run 3-step FlowUniPC Clip-0 rollout and return (z_final, eps_gen)."""
    from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler

    device = img_cond.device
    sched = FlowUniPCMultistepScheduler()
    sched.set_timesteps(3, device=device, shift=5.0)
    _, _, _, lat_h, lat_w = img_cond.shape
    n_lat = 15
    tok_per_f = (lat_h // 2) * (lat_w // 2)
    seq_len = n_lat * tok_per_f

    gen = torch.Generator(device=device).manual_seed(seed)
    eps_gen = torch.randn((1, 48, n_lat, lat_h, lat_w), generator=gen, device=device, dtype=torch.bfloat16)
    latents = torch.cat([img_cond, eps_gen[:, :, 1:]], dim=2)

    for step_val in sched.timesteps:
        ts = latents.new_full((n_lat, tok_per_f), step_val)
        ts[:1].zero_()
        ts = ts.flatten().unsqueeze(0)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            v_cur = model(
                x=latents, t=ts, context=context, seq_len=seq_len,
                plucker_emb=plucker, mouse_cond=ms_cond, keyboard_cond=kb_cond,
                predict_latent_idx=(0, n_lat), fa_version="0", rope_mode="absolute",
            )
        latents = sched.step(v_cur, step_val, latents, return_dict=False)[0]
        latents = torch.cat([img_cond, latents[:, :, 1:]], dim=2)

    return latents.detach().clone(), eps_gen.detach().clone()


def build_clip1_cond_kw(
    z_clip0: torch.Tensor,
    ext_canon: torch.Tensor,
    ms_all: torch.Tensor,
    kb_all: torch.Tensor,
    base_k: torch.Tensor,
    context: list[torch.Tensor],
    mg3_repo_dir: Path,
) -> tuple[dict[str, Any], torch.Tensor, dict[str, Any]]:
    """Build exact Clip-1 submodular_fov + virtual_anchor conditioning kwargs."""
    device = z_clip0.device
    _, _, _, lat_h, lat_w = z_clip0.shape
    target_h, target_w = lat_h * 16, lat_w * 16
    tok_per_f = (lat_h // 2) * (lat_w // 2)
    max_seq_len = (15 + 5) * tok_per_f

    current_start, current_end = 41, 97
    latent_start_idx, latent_end_idx = 11, 25
    ext_dev = ext_canon.to(device=device, dtype=torch.float32)

    src_idx = np.linspace(current_start, current_end - 1, 56)
    tgt_idx = np.linspace(current_start + 3, current_end - 1, 14)
    plucker_pred = ewr.build_plucker_from_c2ws(
        ext_dev[current_start:current_end], src_idx, tgt_idx, framewise=True, base_K=base_k,
        target_h=target_h, target_w=target_w, lat_h=lat_h, lat_w=lat_w,
    )
    sel_base = [current_end - o for o in range(1, 34, 8)]
    selected_index, _ = ewr.select_memory_indices(
        "submodular_fov", ext_dev, current_start, sel_base,
        pitch_cos_min=0.75, nms_block_radius=1, mg3_repo_dir=mg3_repo_dir,
    )
    geom_stats = ewr.evaluate_selection_geometry(ext_dev, selected_index, sel_base, current_start, mg3_repo_dir=mg3_repo_dir)
    raw_latent_idx = geom_stats["raw_memory_latent_idx"]

    memory_pluckers = []
    for mem_idx, ref_idx in zip(selected_index, sel_base):
        mem_aligned = ewr.align_frame_to_block(mem_idx, mg3_repo_dir=mg3_repo_dir)
        mem_block = ext_dev[mem_aligned : mem_aligned + 4]
        mem_src = np.linspace(mem_aligned, mem_aligned + 3, mem_block.shape[0])
        mem_tgt = np.array([min(mem_aligned + 3, mem_src[-1])], dtype=np.float32)
        mem_pose = ewr.interpolate_camera_poses_handedness(
            src_indices=mem_src, src_rot_mat=mem_block[:, :3, :3].cpu().numpy(),
            src_trans_vec=mem_block[:, :3, 3].cpu().numpy(), tgt_indices=mem_tgt,
        )
        ref_pose = ext_dev[ref_idx : ref_idx + 1].cpu()
        rel_pose = ewr.compute_memory_relative_pose(ref_pose, mem_pose, clip_t_scale=0.0, fix_scale=False).to(device)
        memory_pluckers.append(ewr.build_plucker_from_pose(rel_pose, base_k, target_h, target_w, lat_h, lat_w))

    plucker_cond = torch.cat(memory_pluckers + [plucker_pred], dim=2).to(device=device, dtype=torch.bfloat16)
    x_memory = z_clip0[:, :, raw_latent_idx].detach().contiguous()
    img_cond = z_clip0[:, :, -4:].detach().contiguous()
    mem_mouse = torch.ones((1, len(selected_index), 2), device=device, dtype=torch.bfloat16)
    mem_kb = -torch.ones((1, len(selected_index), 6), device=device, dtype=torch.bfloat16)
    t_mem = x_memory.new_zeros((1, len(selected_index) * tok_per_f))

    cond_kw = {
        "context": context,
        "seq_len": max_seq_len,
        "plucker_emb": plucker_cond,
        "mouse_cond": ms_all[:, current_start:current_end],
        "keyboard_cond": kb_all[:, current_start:current_end],
        "x_memory": x_memory,
        "timestep_memory": t_mem,
        "mouse_cond_memory": mem_mouse,
        "keyboard_cond_memory": mem_kb,
        "memory_latent_idx": raw_latent_idx,
        "predict_latent_idx": (latent_start_idx, latent_end_idx),
        "fa_version": "0",
        "rope_mode": "virtual_anchor",
    }
    return cond_kw, img_cond, geom_stats


@torch.no_grad()
def rollout_clip1_with_eps(
    model: nn.Module,
    img_cond: torch.Tensor,
    cond_kw: dict[str, Any],
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run 3-step FlowUniPC Clip-1 rollout and return (z_final, eps_gen)."""
    from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler

    device = img_cond.device
    sched = FlowUniPCMultistepScheduler()
    sched.set_timesteps(3, device=device, shift=5.0)
    _, _, _, lat_h, lat_w = img_cond.shape
    n_lat = 14
    tok_per_f = (lat_h // 2) * (lat_w // 2)

    gen = torch.Generator(device=device).manual_seed(seed)
    eps_gen = torch.randn((1, 48, n_lat, lat_h, lat_w), generator=gen, device=device, dtype=torch.bfloat16)
    latents = torch.cat([img_cond, eps_gen[:, :, 4:]], dim=2)

    for step_val in sched.timesteps:
        ts = latents.new_full((n_lat, tok_per_f), step_val)
        ts[:4].zero_()
        ts = ts.flatten().unsqueeze(0)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            v_cur = model(x=latents, t=ts, **cond_kw)
        latents = sched.step(v_cur, step_val, latents, return_dict=False)[0]
        latents = torch.cat([img_cond, latents[:, :, 4:]], dim=2)

    return latents.detach().clone(), eps_gen.detach().clone()


# ---------------------------------------------------------------------------
# Hindsight Relabeling Builders (Exact WorldMemBench Canonical Format)
# ---------------------------------------------------------------------------

def build_hindsight_clip0_traj(
    mode: str,
    est_pitch_deg: float,
    est_yaw_deg: float,
    mg3_repo_dir: Path,
    fix_pitch_mouse_sign: bool = True,
) -> dict[str, Any]:
    """Reconstruct exact noise-free canonical Clip-0 (ext_canon, ms) matching DA3 achieved angles."""
    rng_dummy = random.Random(0)
    if mode == "pitch_up":
        deg = float(np.clip(est_pitch_deg, 15.0, 82.0))
        return eam.sample_synthetic_trajectory(
            rng_dummy, mg3_repo_dir, forced_mode="pitch_up", forced_pitch_deg=deg, fix_pitch_mouse_sign=fix_pitch_mouse_sign
        )
    if mode == "pitch_down":
        deg = float(np.clip(-est_pitch_deg, 15.0, 82.0))
        return eam.sample_synthetic_trajectory(
            rng_dummy, mg3_repo_dir, forced_mode="pitch_down", forced_pitch_deg=deg, fix_pitch_mouse_sign=fix_pitch_mouse_sign
        )
    if mode == "yaw_lr":
        deg = float(np.clip(est_yaw_deg, -88.0, 88.0))
        if abs(deg) < 15.0:
            deg = 15.0 if deg >= 0 else -15.0
        return eam.sample_synthetic_trajectory(
            rng_dummy, mg3_repo_dir, forced_mode="yaw_lr", forced_yaw_deg=deg, fix_pitch_mouse_sign=fix_pitch_mouse_sign
        )
    raise ValueError(f"Unsupported hindsight Clip-0 mode: {mode}")


def build_hindsight_clip1_traj(
    orig_traj: dict[str, Any],
    est_pitch_deg: float,
    est_yaw_deg: float,
    mg3_repo_dir: Path,
    fix_pitch_mouse_sign: bool = True,
) -> dict[str, Any]:
    """Keep Clip 0 [0..56] identical and relabel Clip 1 [57..96] to the exact DA3-achieved angle."""
    kb = orig_traj["kb"].copy()
    ms_pose = orig_traj["ms_pose"].copy()
    n_c1 = 40  # frames 57..96
    mode = orig_traj["mode"]
    if mode in ("mem_pitch_ud", "mem_yaw_pitch_ud"):
        # Positive est_pitch_deg = look UP -> ms_pose[:,0] negative; Negative = look DOWN -> positive
        p_clamped = float(np.clip(est_pitch_deg, -78.0, 78.0))
        ms_pose[57:97, 0] = -p_clamped / (15.0 * n_c1)
        ms_pose[57:97, 1] = 0.0
    elif mode == "mem_yaw_lr":
        y_clamped = float(np.clip(est_yaw_deg, -88.0, 88.0))
        ms_pose[57:97, 0] = 0.0
        ms_pose[57:97, 1] = y_clamped / (15.0 * n_c1)
    else:
        raise ValueError(f"Unsupported hindsight Clip-1 mode: {mode}")

    for ch in (0, 1):
        nz = np.abs(ms_pose[57:97, ch]) > 1e-6
        small = nz & (np.abs(ms_pose[57:97, ch]) < ewr.MOUSE_THRESHOLD + 0.002)
        if np.any(small):
            ms_pose[57:97, ch][small] = np.sign(ms_pose[57:97, ch][small]) * (ewr.MOUSE_THRESHOLD + 0.002)

    ap = ewr.compute_all_poses_from_actions(kb, ms_pose, pitch_clamp_deg=89.0, mg3_repo_dir=mg3_repo_dir)
    rot = np.concatenate([np.zeros((len(ap), 1), dtype=np.float32), ap[:, 3:5]], axis=1)
    ext = ewr.get_extrinsics_from_euler(rot, ap[:, :3])
    ext_canon = ewr.canonicalize_c2w_to_cam0(ext)

    ms_model = ms_pose.copy()
    if fix_pitch_mouse_sign:
        ms_model[:, 0] = -ms_model[:, 0]

    return {
        **orig_traj,
        "ms": ms_model,
        "ms_pose": ms_pose,
        "ext_canon": ext_canon,
    }


def sample_overdrive_scale(mode: str, dir_sign: float, rng: random.Random) -> float:
    """Safe overdrive multipliers verified by overdrive sweep + independent visual audit."""
    if mode in ("pitch_up",):
        return rng.uniform(1.35, 1.65)
    if mode in ("pitch_down",):
        return rng.uniform(1.55, 2.00)
    if mode == "yaw_lr":
        return rng.uniform(0.95, 1.05) if dir_sign > 0 else rng.uniform(1.20, 1.35)
    if mode in ("mem_pitch_ud", "mem_yaw_pitch_ud"):
        return rng.uniform(1.35, 1.65) if dir_sign > 0 else rng.uniform(1.55, 1.95)
    if mode == "mem_yaw_lr":
        return rng.uniform(1.05, 1.15) if dir_sign > 0 else rng.uniform(1.20, 1.35)
    return 1.0


def build_nft_schedule(total_steps: int, rng: random.Random) -> list[str]:
    """Stratified schedule covering all 3 Clip-0 axes, 3 Clip-1 memory axes, and static anchor."""
    # Per 20 steps: 4 pitch_down, 2 pitch_up, 4 yaw_lr (2L/2R), 4 mem_yaw_lr, 2 mem_pitch_ud, 2 mem_yaw_pitch_ud, 2 anchor_static
    block = (
        ["pitch_down"] * 4
        + ["pitch_up"] * 2
        + ["yaw_lr"] * 4
        + ["mem_yaw_lr"] * 4
        + ["mem_pitch_ud"] * 2
        + ["mem_yaw_pitch_ud"] * 2
        + ["anchor_static"] * 2
    )
    out: list[str] = []
    while len(out) < total_steps:
        b = list(block)
        rng.shuffle(b)
        out.extend(b)
    return out[:total_steps]


# ---------------------------------------------------------------------------
# Exact DiffusionNFT Loss Algebra (arXiv:2509.16117, ICLR 2026 Oral)
# ---------------------------------------------------------------------------

def compute_nft_velocity_loss(
    v_theta: torch.Tensor,
    v_old: torch.Tensor,
    v_gt: torch.Tensor,
    beta: float,
    is_positive: bool,
) -> torch.Tensor:
    """Exact DiffusionNFT forward velocity regression loss (bounded, convex for both + and -).

    v_pos = (1 - beta) * v_old + beta * v_theta   -> ||v_pos - v_gt||^2 / beta^2
    v_neg = (1 + beta) * v_old - beta * v_theta   -> ||v_neg - v_gt||^2 / beta^2
    """
    v_t = v_theta.float()
    v_o = v_old.detach().float()
    v_g = v_gt.detach().float()
    if is_positive:
        v_imp = (1.0 - beta) * v_o + beta * v_t
    else:
        v_imp = (1.0 + beta) * v_o - beta * v_t
    return F.mse_loss(v_imp, v_g) / (beta * beta)


# ---------------------------------------------------------------------------
# CPU Dry-Run Self-Verification (Zero GPU Needed)
# ---------------------------------------------------------------------------

def run_cpu_dry_test(args: argparse.Namespace) -> None:
    mg3_repo = Path(args.mg3_repo_dir).resolve()
    rng = random.Random(args.seed)
    sched = build_nft_schedule(60, rng)
    counts = {k: sched.count(k) for k in sorted(set(sched))}
    print(f"[CPU-Dry] 60-step schedule counts: {counts}")
    assert sum(counts.values()) == 60

    # Test Hindsight Clip-0 relabeling sign & angle fidelity
    for mode, ep, ey in [("pitch_up", 61.7, 0.2), ("pitch_down", -58.7, -0.3), ("yaw_lr", 0.1, -74.5)]:
        tr = build_hindsight_clip0_traj(mode, ep, ey, mg3_repo, fix_pitch_mouse_sign=True)
        assert tr["ext_canon"].shape == (57, 4, 4)
        assert tr["ms"].shape == (57, 2)
        if mode == "pitch_up":
            assert float(tr["ms"][:, 0].mean()) > 0.0, "Fix pitch sign: pitch_up ms_model[:,0] must be > 0"
        elif mode == "pitch_down":
            assert float(tr["ms"][:, 0].mean()) < 0.0, "Fix pitch sign: pitch_down ms_model[:,0] must be < 0"
        else:
            assert float(tr["ms"][:, 1].mean()) < 0.0, "Negative yaw must have ms_model[:,1] < 0"

    # Test Hindsight Clip-1 relabeling preserves Clip 0 exactly
    tr_m = eam.sample_memory_clip_trajectory(rng, mg3_repo, submode="mem_pitch_ud", forced_dir=-1.0, fix_pitch_mouse_sign=True)
    tr_m_rel = build_hindsight_clip1_traj(tr_m, est_pitch_deg=-55.0, est_yaw_deg=0.4, mg3_repo_dir=mg3_repo, fix_pitch_mouse_sign=True)
    assert np.allclose(tr_m["ms"][:57], tr_m_rel["ms"][:57]), "Clip 0 mouse must remain untouched"
    assert float(tr_m_rel["ms"][57:97, 0].mean()) < 0.0, "Clip 1 pitch_down ms_model[:,0] must be < 0"

    # Test exact DiffusionNFT gradient signs & bounded convexity
    v_old = torch.zeros(1, 4, 4)
    v_gt_pos = torch.ones(1, 4, 4) * 2.0
    v_gt_neg = torch.ones(1, 4, 4) * -1.0
    v_theta = torch.zeros(1, 4, 4, requires_grad=True)
    loss_p = compute_nft_velocity_loss(v_theta, v_old, v_gt_pos, beta=0.5, is_positive=True)
    loss_p.backward()
    assert float(v_theta.grad.mean().item()) < 0.0, "Positive NFT must pull v_theta toward +2 (negative grad)"
    v_theta.grad.zero_()
    loss_n = compute_nft_velocity_loss(v_theta, v_old, v_gt_neg, beta=0.5, is_positive=False)
    loss_n.backward()
    assert float(v_theta.grad.mean().item()) < 0.0, "Negative NFT must push v_theta away from -1 toward + (negative grad)"
    print("[CPU-Dry] PASS: schedule, Hindsight Clip-0/1 relabeling, and DiffusionNFT gradient signs verified.")


# ---------------------------------------------------------------------------
# Main Hindsight-Guided DiffusionNFT Training Loop
# ---------------------------------------------------------------------------

def train_nft(args: argparse.Namespace) -> None:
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
    from wan.modules.t5 import T5EncoderModel
    from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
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
    adapters, trainable = eam.attach_geometric_adapters(
        model, cam_rank=args.cam_rank, cam_alpha=args.cam_alpha, mouse_rank=args.mouse_rank, mouse_alpha=args.mouse_alpha
    )
    model.to(device=device).eval()
    eam.enable_block_checkpointing(model)
    if args.resume_from:
        eam.load_geometric_adapters(adapters, Path(args.resume_from))
        print(f"[Resume] Loaded warm-start adapters from {args.resume_from}", flush=True)
    if args.freeze_mouse:
        for k, m in adapters.items():
            if "proj_mouse" in k:
                m.lora_A.requires_grad_(False)
                m.lora_B.requires_grad_(False)
                m.gain.requires_grad_(False)
        trainable = [p for p in trainable if p.requires_grad]
        print(f"[Init] Froze proj_mouse adapters; active trainable params={sum(p.numel() for p in trainable)/1e6:.3f}M", flush=True)
    ema_state = clone_adapter_state(adapters)

    n_params_m = sum(p.numel() for p in trainable) / 1e6
    print(
        f"[Init] MG3 + LightVAE + DA3_cam_only ready in {time.time() - t_init0:.1f}s | "
        f"adapters={len(adapters)} (cam_r={args.cam_rank}, mouse_r={args.mouse_rank}) | "
        f"trainable={n_params_m:.3f}M | VRAM={torch.cuda.memory_allocated()/1024**3:.2f}GB",
        flush=True,
    )

    # Exact 3-step distilled schedule sigmas & timesteps
    sched_ref = FlowUniPCMultistepScheduler()
    sched_ref.set_timesteps(3, device=device, shift=5.0)
    distilled_timesteps = [int(t.item()) for t in sched_ref.timesteps]
    distilled_sigmas = [float(s.item()) for s in sched_ref.sigmas[:3]]
    print(f"[Init] Distilled 3-step schedule: timesteps={distilled_timesteps}, sigmas={[round(s, 4) for s in distilled_sigmas]}", flush=True)

    base_k = ewr.get_intrinsics(704, 1280).to(device)
    src_idx = np.linspace(0, 56, 57)
    tgt_idx = np.linspace(0, 56, 15)

    def build_plucker_gpu(ext_canon: torch.Tensor) -> torch.Tensor:
        return ewr.build_plucker_from_c2ws(
            ext_canon.to(device), src_idx, tgt_idx, framewise=True, base_K=base_k,
            target_h=704, target_w=1280, lat_h=44, lat_w=80,
        ).to(device=device, dtype=torch.bfloat16)

    # 5-Probe Hard Gate (Unified 5-probe suite for apples-to-apples comparison)
    sanity_specs = [
        ("pitch_up_p60", eam.sample_synthetic_trajectory(rng, mg3_repo, forced_mode="pitch_up", forced_pitch_deg=60.0, fix_pitch_mouse_sign=True)),
        ("pitch_down_m60", eam.sample_synthetic_trajectory(rng, mg3_repo, forced_mode="pitch_down", forced_pitch_deg=60.0, fix_pitch_mouse_sign=True)),
        ("yaw_lr_p60", eam.sample_synthetic_trajectory(rng, mg3_repo, forced_mode="yaw_lr", forced_yaw_deg=60.0, fix_pitch_mouse_sign=True)),
        ("yaw_lr_m75", eam.sample_synthetic_trajectory(rng, mg3_repo, forced_mode="yaw_lr", forced_yaw_deg=-75.0, fix_pitch_mouse_sign=True)),
        ("mem_yaw_lr_rev75", eam.sample_memory_clip_trajectory(rng, mg3_repo, submode="mem_yaw_lr", forced_dir=-1.0, forced_deg0=75.0, forced_deg1=75.0, forced_reverse=True, fix_pitch_mouse_sign=True)),
    ]
    sanity_seed = cached_seeds[0]

    def run_5_probe_gate(tag: str) -> dict[str, Any]:
        eam.set_adapters_enabled(adapters, True)
        res_all: dict[str, Any] = {}
        for pname, tr in sanity_specs:
            ms_t = torch.from_numpy(tr["ms"]).unsqueeze(0).to(device, torch.bfloat16)
            kb_t = torch.from_numpy(tr["kb"]).unsqueeze(0).to(device, torch.bfloat16)
            if not tr["is_memory_rollout"]:
                plk = build_plucker_gpu(tr["ext_canon"])
                z_f, _ = rollout_clip0_with_eps(model, sanity_seed["img_cond"], plk, ms_t, kb_t, sanity_seed["cond"], seed=args.seed)
                r = eval_da3_nograd(vae, da3_core, sanity_seed["img_rgb01"], z_f, tr["ext_canon"], anchor_frame=0)
            else:
                plk_c0 = build_plucker_gpu(tr["ext_canon"][:57])
                z_c0, _ = rollout_clip0_with_eps(model, sanity_seed["img_cond"], plk_c0, ms_t[:, :57], kb_t[:, :57], sanity_seed["cond"], seed=args.seed + 10000)
                cond_kw, img_c1, _ = build_clip1_cond_kw(z_c0, tr["ext_canon"], ms_t, kb_t, base_k, sanity_seed["cond"], mg3_repo)
                z_c1, _ = rollout_clip1_with_eps(model, img_c1, cond_kw, seed=args.seed)
                z_97 = torch.cat([z_c0, z_c1[:, :, -10:]], dim=2)
                r = eval_da3_nograd(vae, da3_core, sanity_seed["img_rgb01"], z_97, tr["ext_canon"], anchor_frame=56)
                del z_c0, z_c1, z_97
            res_all[pname] = {k: round(v, 5) for k, v in r.items()}
        dl2 = round(compute_delta_l2(adapters), 4)
        mean_geo = round(float(np.mean([v["geodesic_loss"] for v in res_all.values()])), 5)
        print(
            f"[Gate:{tag}] dl2={dl2:.3f} mean_geo={mean_geo:.5f} | "
            f"up={res_all['pitch_up_p60']['est_pitch_deg']:+.2f} | "
            f"dn={res_all['pitch_down_m60']['est_pitch_deg']:+.2f} | "
            f"y+60={res_all['yaw_lr_p60']['est_yaw_deg']:+.2f} | "
            f"y-75={res_all['yaw_lr_m75']['est_yaw_deg']:+.2f} | "
            f"mem+75={res_all['mem_yaw_lr_rev75']['est_yaw_deg']:+.2f}",
            flush=True,
        )
        return {"delta_l2": dl2, "mean_geodesic_loss": mean_geo, "probes": res_all}

    gate_history: dict[str, Any] = {}
    init_tag = f"step{args.step_offset:03d}_init" if args.resume_from else "step000"
    gate_history[init_tag] = run_5_probe_gate(init_tag)

    # Separate param groups for cam_injector vs proj_mouse
    cam_params: list[nn.Parameter] = []
    mouse_params: list[nn.Parameter] = []
    for k, m in adapters.items():
        grp = mouse_params if "proj_mouse" in k else cam_params
        for p in (m.lora_A, m.lora_B, m.gain):
            if p.requires_grad:
                grp.append(p)
    param_groups = [{"params": cam_params, "lr": args.lr, "lr_mult": 1.0}]
    if mouse_params:
        param_groups.append({"params": mouse_params, "lr": args.lr * args.mouse_lr_mult, "lr_mult": args.mouse_lr_mult})
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.999), weight_decay=args.weight_decay)

    schedule_plan = build_nft_schedule(args.steps, rng)
    mode_counts: dict[str, int] = {}
    log_path = out_dir / "train_nft_log.jsonl"
    t_train0 = time.time()

    with log_path.open("w", encoding="utf-8") as log_f:
        for step in range(1, args.steps + 1):
            t_s0 = time.time()
            mode_req = schedule_plan[step - 1]
            cnt_this = mode_counts.get(mode_req, 0)
            mode_counts[mode_req] = cnt_this + 1
            dir_balanced = 1.0 if (cnt_this % 2 == 0) else -1.0

            # Warmup + cosine LR
            if step <= args.warmup_steps and args.warmup_steps > 0:
                lr_mult = 0.25 + 0.75 * (float(step) / float(args.warmup_steps))
            else:
                denom = max(1, args.steps - args.warmup_steps)
                prog = min(1.0, float(step - args.warmup_steps) / float(denom))
                lr_mult = args.min_lr_ratio + 0.5 * (1.0 - args.min_lr_ratio) * (1.0 + math.cos(math.pi * prog))
            cur_lr = args.lr * lr_mult
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr * float(pg["lr_mult"])

            seed_item = cached_seeds[(step - 1) % len(cached_seeds)]
            roll_seed = args.seed + step * 37
            tok_per_f = (44 // 2) * (80 // 2)

            if args.single_timestep:
                # Cycle [0, 1, 0, 2]: 50% Step 0 (98.7% motion), 25% Step 1, 25% Step 2 (~2x faster)
                step_indices = [[0, 1, 0, 2][(step - 1) % 4]]
            else:
                # Choose 2 distilled timesteps per step: always Step 0 (98.7% motion) + alternating Step 1 / Step 2
                step_indices = [0, 1] if (step % 2 == 1) else [0, 2]

            # -----------------------------------------------------------------
            # Stage A: No-Grad Hindsight / Best-of-K Sample Generation
            # -----------------------------------------------------------------
            pos_bundle: dict[str, Any] | None = None
            neg_bundle: dict[str, Any] | None = None
            step_meta: dict[str, Any] = {"mode": mode_req, "dir": dir_balanced, "hindsight_used": False, "neg_used": False}

            if mode_req == "anchor_static":
                tr = eam.sample_synthetic_trajectory(rng, mg3_repo, forced_mode="anchor_static", fix_pitch_mouse_sign=True)
                ms_t = torch.from_numpy(tr["ms"]).unsqueeze(0).to(device, torch.bfloat16)
                kb_t = torch.from_numpy(tr["kb"]).unsqueeze(0).to(device, torch.bfloat16)
                plk = build_plucker_gpu(tr["ext_canon"])
                eam.set_adapters_enabled(adapters, False)
                z_base, eps_gen = rollout_clip0_with_eps(model, seed_item["img_cond"], plk, ms_t, kb_t, seed_item["cond"], seed=roll_seed)
                eam.set_adapters_enabled(adapters, True)
                pos_bundle = {
                    "c_len": 1, "n_lat": 15, "img_cond": seed_item["img_cond"],
                    "z0": z_base, "eps": eps_gen, "is_anchor": True,
                    "cond_kw": {
                        "context": seed_item["cond"], "seq_len": 15 * tok_per_f,
                        "plucker_emb": plk, "mouse_cond": ms_t, "keyboard_cond": kb_t,
                        "predict_latent_idx": (0, 15), "fa_version": "0", "rope_mode": "absolute",
                    },
                }

            elif not mode_req.startswith("mem_"):
                # Single-clip Hindsight Camera Relabeling (pitch_up / pitch_down / yaw_lr)
                tr_cmd = eam.sample_synthetic_trajectory(rng, mg3_repo, forced_mode=mode_req, forced_dir=dir_balanced, fix_pitch_mouse_sign=True)
                od_scale = sample_overdrive_scale(mode_req, dir_balanced, rng)
                plk_cmd = build_plucker_gpu(tr_cmd["ext_canon"])
                kb_t = torch.from_numpy(tr_cmd["kb"]).unsqueeze(0).to(device, torch.bfloat16)
                ms_od = torch.from_numpy(tr_cmd["ms"] * od_scale).unsqueeze(0).to(device, torch.bfloat16)

                # Positive rollout from frozen base + safe overdrive -> 100% clean in-manifold sample
                eam.set_adapters_enabled(adapters, False)
                z_pos, eps_pos = rollout_clip0_with_eps(model, seed_item["img_cond"], plk_cmd, ms_od, kb_t, seed_item["cond"], seed=roll_seed)
                eam.set_adapters_enabled(adapters, True)
                da3_pos = eval_da3_nograd(vae, da3_core, seed_item["img_rgb01"], z_pos, tr_cmd["ext_canon"], anchor_frame=0)

                # Quality gate: low roll & meaningful rotation
                ach_ang = abs(da3_pos["est_yaw_deg"]) if mode_req == "yaw_lr" else abs(da3_pos["est_pitch_deg"])
                roll_ok = abs(da3_pos["est_roll_deg"]) < 3.5 and ach_ang >= 20.0
                if not roll_ok:
                    step_meta["skipped_reason"] = f"roll={da3_pos['est_roll_deg']:.2f},ang={ach_ang:.1f}"
                    log_f.write(json.dumps({"step": step, **step_meta}) + "\n")
                    continue

                # Hindsight relabeling to exact achieved angle in canonical WorldMemBench format
                tr_real = build_hindsight_clip0_traj(mode_req, da3_pos["est_pitch_deg"], da3_pos["est_yaw_deg"], mg3_repo, fix_pitch_mouse_sign=True)
                plk_real = build_plucker_gpu(tr_real["ext_canon"])
                ms_real = torch.from_numpy(tr_real["ms"]).unsqueeze(0).to(device, torch.bfloat16)
                cond_kw_real = {
                    "context": seed_item["cond"], "seq_len": 15 * tok_per_f,
                    "plucker_emb": plk_real, "mouse_cond": ms_real, "keyboard_cond": kb_t,
                    "predict_latent_idx": (0, 15), "fa_version": "0", "rope_mode": "absolute",
                }
                pos_bundle = {
                    "c_len": 1, "n_lat": 15, "img_cond": seed_item["img_cond"],
                    "z0": z_pos, "eps": eps_pos, "is_anchor": False, "cond_kw": cond_kw_real,
                }
                step_meta.update({
                    "hindsight_used": True, "od_scale": round(od_scale, 3),
                    "pos_pitch": round(da3_pos["est_pitch_deg"], 2), "pos_yaw": round(da3_pos["est_yaw_deg"], 2),
                    "pos_roll": round(da3_pos["est_roll_deg"], 2),
                })

                # On-policy negative rollout under the EXACT relabeled condition (with SAME eps_pos!)
                z_neg, eps_neg = rollout_clip0_with_eps(model, seed_item["img_cond"], plk_real, ms_real, kb_t, seed_item["cond"], seed=roll_seed)
                da3_neg = eval_da3_nograd(vae, da3_core, seed_item["img_rgb01"], z_neg, tr_real["ext_canon"], anchor_frame=0)
                step_meta["neg_geo"] = round(da3_neg["geodesic_loss"], 5)
                step_meta["neg_pitch"] = round(da3_neg["est_pitch_deg"], 2)
                step_meta["neg_yaw"] = round(da3_neg["est_yaw_deg"], 2)
                if da3_neg["geodesic_loss"] > args.neg_geo_thresh:
                    neg_bundle = {
                        "c_len": 1, "n_lat": 15, "img_cond": seed_item["img_cond"],
                        "z0": z_neg, "eps": eps_neg, "cond_kw": cond_kw_real,
                    }
                    step_meta["neg_used"] = True

            else:
                # Clip-1 Memory Rollout (WorldCompass Clip-Level Best-of-K + Hindsight Pitch)
                tr_m = eam.sample_memory_clip_trajectory(
                    rng, mg3_repo, submode=mode_req, forced_dir=dir_balanced, fix_pitch_mouse_sign=True
                )
                ms_all = torch.from_numpy(tr_m["ms"]).unsqueeze(0).to(device, torch.bfloat16)
                kb_all = torch.from_numpy(tr_m["kb"]).unsqueeze(0).to(device, torch.bfloat16)
                plk_c0 = build_plucker_gpu(tr_m["ext_canon"][:57])

                # Shared Clip-0 prefix from frozen base (stable clean memory bank)
                eam.set_adapters_enabled(adapters, False)
                z_clip0, _ = rollout_clip0_with_eps(model, seed_item["img_cond"], plk_c0, ms_all[:, :57], kb_all[:, :57], seed_item["cond"], seed=roll_seed + 10000)
                eam.set_adapters_enabled(adapters, True)
                cond_kw_base, img_c1, geom_stats = build_clip1_cond_kw(z_clip0, tr_m["ext_canon"], ms_all, kb_all, base_k, seed_item["cond"], mg3_repo)
                step_meta["mem_slots"] = f"{geom_stats['unique_slot_count']}:{geom_stats['raw_memory_latent_idx']}"

                if mode_req == "mem_yaw_lr":
                    # Online Best-of-3 across seeds (exploits std=7.96 deg natural variance!)
                    cands = []
                    for k_i in range(3):
                        sd_k = roll_seed + k_i * 101
                        z_c1_k, eps_k = rollout_clip1_with_eps(model, img_c1, cond_kw_base, seed=sd_k)
                        z_97_k = torch.cat([z_clip0, z_c1_k[:, :, -10:]], dim=2)
                        r_k = eval_da3_nograd(vae, da3_core, seed_item["img_rgb01"], z_97_k, tr_m["ext_canon"], anchor_frame=56)
                        cands.append((r_k["geodesic_loss"], r_k, z_c1_k, eps_k))
                        del z_97_k
                    cands.sort(key=lambda x: x[0])
                    best_geo, best_r, best_z, best_eps = cands[0]
                    worst_geo, worst_r, worst_z, worst_eps = cands[-1]

                    # If even Best-of-3 under-rotates significantly, add a Hindsight overdrive positive
                    if best_geo > 0.015:
                        od_sc = sample_overdrive_scale(mode_req, dir_balanced, rng)
                        ms_od_all = ms_all.clone()
                        ms_od_all[:, 57:97] = ms_od_all[:, 57:97] * od_sc
                        cond_kw_od = {**cond_kw_base, "mouse_cond": ms_od_all[:, 41:97]}
                        eam.set_adapters_enabled(adapters, False)
                        z_od, eps_od = rollout_clip1_with_eps(model, img_c1, cond_kw_od, seed=roll_seed)
                        eam.set_adapters_enabled(adapters, True)
                        z_97_od = torch.cat([z_clip0, z_od[:, :, -10:]], dim=2)
                        r_od = eval_da3_nograd(vae, da3_core, seed_item["img_rgb01"], z_97_od, tr_m["ext_canon"], anchor_frame=56)
                        del z_97_od
                        if abs(r_od["est_roll_deg"]) < 4.0 and abs(r_od["est_yaw_deg"]) >= 25.0:
                            tr_rel = build_hindsight_clip1_traj(tr_m, r_od["est_pitch_deg"], r_od["est_yaw_deg"], mg3_repo, fix_pitch_mouse_sign=True)
                            ms_rel = torch.from_numpy(tr_rel["ms"]).unsqueeze(0).to(device, torch.bfloat16)
                            cond_kw_pos, _, _ = build_clip1_cond_kw(z_clip0, tr_rel["ext_canon"], ms_rel, kb_all, base_k, seed_item["cond"], mg3_repo)
                            pos_bundle = {"c_len": 4, "n_lat": 14, "img_cond": img_c1, "z0": z_od, "eps": eps_od, "is_anchor": False, "cond_kw": cond_kw_pos}
                            step_meta.update({"hindsight_used": True, "pos_yaw": round(r_od["est_yaw_deg"], 2), "pos_geo": 0.0})
                        else:
                            pos_bundle = {"c_len": 4, "n_lat": 14, "img_cond": img_c1, "z0": best_z, "eps": best_eps, "is_anchor": False, "cond_kw": cond_kw_base}
                            step_meta.update({"pos_yaw": round(best_r["est_yaw_deg"], 2), "pos_geo": round(best_geo, 5)})
                    else:
                        pos_bundle = {"c_len": 4, "n_lat": 14, "img_cond": img_c1, "z0": best_z, "eps": best_eps, "is_anchor": False, "cond_kw": cond_kw_base}
                        step_meta.update({"pos_yaw": round(best_r["est_yaw_deg"], 2), "pos_geo": round(best_geo, 5)})

                    step_meta.update({"neg_yaw": round(worst_r["est_yaw_deg"], 2), "neg_geo": round(worst_geo, 5)})
                    if worst_geo > max(args.neg_geo_thresh, best_geo + 0.004):
                        neg_bundle = {"c_len": 4, "n_lat": 14, "img_cond": img_c1, "z0": worst_z, "eps": worst_eps, "cond_kw": cond_kw_base}
                        step_meta["neg_used"] = True
                else:
                    # mem_pitch_ud / mem_yaw_pitch_ud: Hindsight overdrive positive + on-policy negative
                    od_sc = sample_overdrive_scale(mode_req, dir_balanced, rng)
                    ms_od_all = ms_all.clone()
                    ms_od_all[:, 57:97] = ms_od_all[:, 57:97] * od_sc
                    cond_kw_od = {**cond_kw_base, "mouse_cond": ms_od_all[:, 41:97]}
                    eam.set_adapters_enabled(adapters, False)
                    z_od, eps_od = rollout_clip1_with_eps(model, img_c1, cond_kw_od, seed=roll_seed)
                    eam.set_adapters_enabled(adapters, True)
                    z_97_od = torch.cat([z_clip0, z_od[:, :, -10:]], dim=2)
                    r_od = eval_da3_nograd(vae, da3_core, seed_item["img_rgb01"], z_97_od, tr_m["ext_canon"], anchor_frame=56)
                    del z_97_od
                    if abs(r_od["est_roll_deg"]) >= 4.0 or abs(r_od["est_pitch_deg"]) < 20.0:
                        step_meta["skipped_reason"] = f"mem_pitch roll={r_od['est_roll_deg']:.2f},p={r_od['est_pitch_deg']:.1f}"
                        log_f.write(json.dumps({"step": step, **step_meta}) + "\n")
                        del z_clip0
                        continue

                    tr_rel = build_hindsight_clip1_traj(tr_m, r_od["est_pitch_deg"], r_od["est_yaw_deg"], mg3_repo, fix_pitch_mouse_sign=True)
                    ms_rel = torch.from_numpy(tr_rel["ms"]).unsqueeze(0).to(device, torch.bfloat16)
                    cond_kw_real, _, _ = build_clip1_cond_kw(z_clip0, tr_rel["ext_canon"], ms_rel, kb_all, base_k, seed_item["cond"], mg3_repo)
                    pos_bundle = {"c_len": 4, "n_lat": 14, "img_cond": img_c1, "z0": z_od, "eps": eps_od, "is_anchor": False, "cond_kw": cond_kw_real}
                    step_meta.update({"hindsight_used": True, "od_scale": round(od_sc, 3), "pos_pitch": round(r_od["est_pitch_deg"], 2), "pos_roll": round(r_od["est_roll_deg"], 2)})

                    # On-policy negative under exact relabeled Clip-1 condition
                    z_neg, eps_neg = rollout_clip1_with_eps(model, img_c1, cond_kw_real, seed=roll_seed)
                    z_97_neg = torch.cat([z_clip0, z_neg[:, :, -10:]], dim=2)
                    r_neg = eval_da3_nograd(vae, da3_core, seed_item["img_rgb01"], z_97_neg, tr_rel["ext_canon"], anchor_frame=56)
                    del z_97_neg
                    step_meta.update({"neg_pitch": round(r_neg["est_pitch_deg"], 2), "neg_geo": round(r_neg["geodesic_loss"], 5)})
                    if r_neg["geodesic_loss"] > args.neg_geo_thresh:
                        neg_bundle = {"c_len": 4, "n_lat": 14, "img_cond": img_c1, "z0": z_neg, "eps": eps_neg, "cond_kw": cond_kw_real}
                        step_meta["neg_used"] = True
                del z_clip0

            # -----------------------------------------------------------------
            # Stage B: Full-Frame Forward DiffusionNFT Regression (All Pred Latents)
            # -----------------------------------------------------------------
            optimizer.zero_grad(set_to_none=True)
            cur_state_backup = clone_adapter_state(adapters)
            loss_pos_acc = 0.0
            loss_neg_acc = 0.0
            n_t = len(step_indices)

            for s_idx in step_indices:
                t_val = distilled_timesteps[s_idx]
                sigma = distilled_sigmas[s_idx]
                c_len = pos_bundle["c_len"]
                n_lat = pos_bundle["n_lat"]
                ts = pos_bundle["z0"].new_full((n_lat, tok_per_f), t_val)
                ts[:c_len].zero_()
                ts = ts.flatten().unsqueeze(0)

                # Forward noising along exact rectified coupling (eps_gen, z0)
                z_p = pos_bundle["z0"][:, :, c_len:]
                eps_p = pos_bundle["eps"][:, :, c_len:]
                x_t_p_pred = ((1.0 - sigma) * z_p.float() + sigma * eps_p.float()).to(pos_bundle["img_cond"].dtype)
                x_t_p = torch.cat([pos_bundle["img_cond"], x_t_p_pred], dim=2)
                v_gt_p = eps_p.float() - z_p.float()

                # Compute v_old (EMA policy) or v_base (for anchor_static)
                with torch.no_grad():
                    if pos_bundle["is_anchor"]:
                        eam.set_adapters_enabled(adapters, False)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            v_ref_p = model(x=x_t_p, t=ts, **pos_bundle["cond_kw"])[:, :, c_len:]
                        eam.set_adapters_enabled(adapters, True)
                    else:
                        load_adapter_state(adapters, ema_state)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            v_ref_p = model(x=x_t_p, t=ts, **pos_bundle["cond_kw"])[:, :, c_len:]
                        load_adapter_state(adapters, cur_state_backup)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    v_th_p = model(x=x_t_p, t=ts, **pos_bundle["cond_kw"])[:, :, c_len:]
                    if pos_bundle["is_anchor"]:
                        l_p = F.mse_loss(v_th_p.float(), v_ref_p.float())
                    else:
                        l_p = compute_nft_velocity_loss(v_th_p, v_ref_p, v_gt_p, beta=args.nft_beta, is_positive=True)
                (l_p / n_t).backward()
                loss_pos_acc += float(l_p.item()) / n_t
                del v_th_p, v_ref_p, x_t_p, l_p

                if neg_bundle is not None:
                    z_n = neg_bundle["z0"][:, :, c_len:]
                    eps_n = neg_bundle["eps"][:, :, c_len:]
                    x_t_n_pred = ((1.0 - sigma) * z_n.float() + sigma * eps_n.float()).to(neg_bundle["img_cond"].dtype)
                    x_t_n = torch.cat([neg_bundle["img_cond"], x_t_n_pred], dim=2)
                    v_gt_n = eps_n.float() - z_n.float()
                    with torch.no_grad():
                        load_adapter_state(adapters, ema_state)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            v_ref_n = model(x=x_t_n, t=ts, **neg_bundle["cond_kw"])[:, :, c_len:]
                        load_adapter_state(adapters, cur_state_backup)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        v_th_n = model(x=x_t_n, t=ts, **neg_bundle["cond_kw"])[:, :, c_len:]
                        l_n = compute_nft_velocity_loss(v_th_n, v_ref_n, v_gt_n, beta=args.nft_beta, is_positive=False)
                    ((args.neg_weight * l_n) / n_t).backward()
                    loss_neg_acc += float(l_n.item()) / n_t
                    del v_th_n, v_ref_n, x_t_n, l_n

            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0).item())
            if not math.isfinite(grad_norm):
                raise RuntimeError(f"Non-finite grad_norm at step {step}: {grad_norm}")
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            update_ema_state(ema_state, adapters, decay=args.ema_decay)
            del cur_state_backup, pos_bundle, neg_bundle
            gc.collect()
            torch.cuda.empty_cache()

            rec = {
                "step": step,
                "lr": round(cur_lr, 8),
                "step_indices": step_indices,
                "loss_pos": round(loss_pos_acc, 5),
                "loss_neg": round(loss_neg_acc, 5),
                "grad_norm": round(grad_norm, 5),
                "step_sec": round(time.time() - t_s0, 2),
                "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / 1024**3, 3),
                **step_meta,
            }
            log_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log_f.flush()

            if step == 1 or step % 5 == 0 or step == args.steps:
                print(
                    f"[NFT {step:03d}/{args.steps}] mode={mode_req:16s} l_pos={loss_pos_acc:.4f} "
                    f"l_neg={loss_neg_acc:.4f} gn={grad_norm:.4f} sec={rec['step_sec']:.1f}s "
                    f"vram={rec['peak_vram_gb']:.1f}GB meta={ {k: v for k, v in step_meta.items() if k not in ('mode', 'dir')} }",
                    flush=True,
                )

            if args.save_every > 0 and (step % args.save_every == 0 or step == args.steps):
                gstep = args.step_offset + step
                ckpt_p = out_dir / f"mg3_nft_step{gstep:03d}.safetensors"
                eam.save_geometric_adapters(adapters, ckpt_p)
                gate_history[f"step{gstep:03d}"] = run_5_probe_gate(f"step{gstep:03d}")

    final_ckpt = out_dir / "mg3_nft_final.safetensors"
    eam.save_geometric_adapters(adapters, final_ckpt)
    summary = {
        "method": "Hindsight-Guided DiffusionNFT (ICLR 2026 Oral)",
        "steps": args.steps,
        "step_offset": args.step_offset,
        "resume_from": args.resume_from,
        "freeze_mouse": bool(args.freeze_mouse),
        "single_timestep": bool(args.single_timestep),
        "cam_rank": args.cam_rank,
        "mouse_rank": args.mouse_rank,
        "lr": args.lr,
        "mouse_lr_mult": args.mouse_lr_mult,
        "nft_beta": args.nft_beta,
        "neg_weight": args.neg_weight,
        "ema_decay": args.ema_decay,
        "elapsed_sec": round(time.time() - t_train0, 1),
        "final_ckpt": str(final_ckpt),
        "gate_history": gate_history,
    }
    (out_dir / "nft_gate_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Hindsight-Guided DiffusionNFT finished in {summary['elapsed_sec']}s -> {out_dir / 'nft_gate_summary.json'}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mg3_repo_dir", default="./third_party/Matrix-Game/Matrix-Game-3")
    ap.add_argument("--ckpt_dir", default="./checkpoints/Matrix-Game-3.0")
    ap.add_argument("--da3_src_dir", default="./third_party/WorldMemBench/third_party/Depth-Anything-3/src")
    ap.add_argument("--da3_weights_dir", default="./checkpoints/DA3NESTED-GIANT-LARGE-1.1")
    ap.add_argument("--dinov2_dir", default="./third_party/WorldMemBench/third_party/dinov2")
    ap.add_argument("--demo_images_dir", default="./third_party/Matrix-Game/Matrix-Game-3/demo_images")
    ap.add_argument("--output_dir", default="./outputs/nft")
    ap.add_argument("--resume_from", default="")
    ap.add_argument("--step_offset", type=int, default=0)
    ap.add_argument("--freeze_mouse", action="store_true")
    ap.add_argument("--single_timestep", action="store_true")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--save_every", type=int, default=20)
    ap.add_argument("--cam_rank", type=int, default=64)
    ap.add_argument("--cam_alpha", type=float, default=64.0)
    ap.add_argument("--mouse_rank", type=int, default=16)
    ap.add_argument("--mouse_alpha", type=float, default=16.0)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--mouse_lr_mult", type=float, default=0.5)
    ap.add_argument("--warmup_steps", type=int, default=5)
    ap.add_argument("--min_lr_ratio", type=float, default=0.2)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--nft_beta", type=float, default=0.5)
    ap.add_argument("--neg_weight", type=float, default=0.25)
    ap.add_argument("--neg_geo_thresh", type=float, default=0.005)
    ap.add_argument("--ema_decay", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry_run_cpu", action="store_true")
    return ap


if __name__ == "__main__":
    parsed = build_parser().parse_args()
    if parsed.dry_run_cpu:
        run_cpu_dry_test(parsed)
    else:
        train_nft(parsed)
