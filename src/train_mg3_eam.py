#!/usr/bin/env python3
"""SO(3)-Guided Memory-Aware Efficient Adjoint Matching (EAM) for Matrix-Game 3.0.

Phase 2 flagship configuration defaults to freezing ActionModule proj_mouse (mouse_rank=0)
and adapting ONLY the starved 3D cam_injector + cam_scale/cam_shift layers (30 blocks = 120
layers, LoRA r=64 + learnable scalar gain), while 100% freezing all visual backbone, memory
attention, FFN, VAE, and DA3 weights. Supports both 57-frame Clip-0 and 97-frame 2-Clip
Memory-Aware Self-Rollout (with real x_memory + submodular_fov + virtual_anchor) supervision.

Zero external 90-degree labeled videos required; zero contact with WorldMemBench dev/heldout sets.
"""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import gc
import json
import math
import random
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_MG3_REPO = REPO_ROOT / "repos" / "Matrix-Game" / "Matrix-Game-3"
DEFAULT_DA3_SRC = REPO_ROOT / "repos" / "WorldMemBench" / "third_party" / "Depth-Anything-3" / "src"
DEFAULT_DINOV2_DIR = REPO_ROOT / "repos" / "WorldMemBench" / "third_party" / "dinov2"
DEFAULT_DA3_WEIGHTS = REPO_ROOT / "repos" / "WorldMemBench" / "weights" / "models" / "DA3NESTED-GIANT-LARGE-1.1"
DEFAULT_CKPT_DIR = Path("./checkpoints/Matrix-Game-3.0")

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import eval_worldmem_runner as ewr


# ---------------------------------------------------------------------------
# Security & Zero-Leakage Guard
# ---------------------------------------------------------------------------

def enforce_no_heldout_leakage(paths: list[Path]) -> None:
    """Reject any path referencing heldout splits to strictly protect single-shot blind evaluation."""
    for p in paths:
        norm = str(p).replace("\\", "/").lower()
        if "heldout" in norm:
            raise PermissionError(f"Zero-leakage guard blocked heldout path during training: {p}")


def discover_demo_images(demo_dir: Path) -> list[Path]:
    """Collect clean out-of-benchmark first frames from Matrix-Game-3 demo_images."""
    enforce_no_heldout_leakage([demo_dir])
    imgs = sorted(demo_dir.glob("*/image.png"))
    if not imgs:
        imgs = sorted(demo_dir.rglob("*.png")) + sorted(demo_dir.rglob("*.jpg"))
    if not imgs:
        raise FileNotFoundError(f"No training seed images found under {demo_dir}")
    enforce_no_heldout_leakage(imgs)
    return imgs


# ---------------------------------------------------------------------------
# Geometric LoRA + Gain Wrapper (100% Exact Folding into Linear Before INT8)
# ---------------------------------------------------------------------------

class LoRALinearWithGain(nn.Module):
    """Zero-initialized low-rank adapter with learnable scalar base gain."""

    def __init__(self, base: nn.Linear, r: int = 64, alpha: float = 64.0) -> None:
        super().__init__()
        self.base = base
        self.r = int(r)
        self.lora_scale = float(alpha) / float(r)
        self.adapter_enabled = True
        dev = base.weight.device
        self.lora_A = nn.Parameter(
            torch.randn(r, base.in_features, device=dev, dtype=torch.bfloat16) / math.sqrt(base.in_features)
        )
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=torch.bfloat16))
        self.gain = nn.Parameter(torch.ones(1, device=dev, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        if not self.adapter_enabled:
            return base_out
        delta = (x.to(torch.bfloat16) @ self.lora_A.t() @ self.lora_B.t()) * self.lora_scale
        return base_out * self.gain.to(base_out.dtype) + delta.to(base_out.dtype)


def attach_geometric_adapters(
    model: nn.Module,
    cam_rank: int = 64,
    cam_alpha: float = 64.0,
    mouse_rank: int = 0,
    mouse_alpha: float = 0.0,
) -> tuple[dict[str, LoRALinearWithGain], list[nn.Parameter]]:
    """Wrap all 30 cam_injector/scale/shift layers (120 layers) and optionally 15 proj_mouse layers, freezing everything else."""
    for p in model.parameters():
        p.requires_grad_(False)

    adapters: dict[str, LoRALinearWithGain] = {}
    trainable: list[nn.Parameter] = []
    cam_attrs = ("cam_injector_layer1", "cam_injector_layer2", "cam_scale_layer", "cam_shift_layer")

    for l_idx, blk in enumerate(model.blocks):
        for attr in cam_attrs:
            if hasattr(blk, attr):
                wrapped = LoRALinearWithGain(getattr(blk, attr), r=cam_rank, alpha=cam_alpha)
                setattr(blk, attr, wrapped)
                key = f"blocks.{l_idx}.{attr}"
                adapters[key] = wrapped
                trainable.extend([wrapped.lora_A, wrapped.lora_B, wrapped.gain])
        if mouse_rank > 0 and getattr(blk, "action_model", None) is not None and hasattr(blk.action_model, "proj_mouse"):
            wrapped_m = LoRALinearWithGain(blk.action_model.proj_mouse, r=mouse_rank, alpha=mouse_alpha)
            blk.action_model.proj_mouse = wrapped_m
            key = f"blocks.{l_idx}.action_model.proj_mouse"
            adapters[key] = wrapped_m
            trainable.extend([wrapped_m.lora_A, wrapped_m.lora_B, wrapped_m.gain])

    return adapters, trainable


def set_adapters_enabled(adapters: dict[str, LoRALinearWithGain], enabled: bool) -> None:
    for mod in adapters.values():
        mod.adapter_enabled = enabled


def save_geometric_adapters(adapters: dict[str, LoRALinearWithGain], out_path: Path) -> None:
    """Export LoRA A/B/gain/scale tensors cleanly for eval_worldmem_runner.apply_lora_merge."""
    from safetensors.torch import save_file

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    for prefix, mod in adapters.items():
        tensors[f"{prefix}.lora_A"] = mod.lora_A.detach().cpu().to(torch.bfloat16).contiguous()
        tensors[f"{prefix}.lora_B"] = mod.lora_B.detach().cpu().to(torch.bfloat16).contiguous()
        tensors[f"{prefix}.gain"] = mod.gain.detach().cpu().to(torch.float32).contiguous()
        tensors[f"{prefix}.lora_scale"] = torch.tensor(mod.lora_scale, dtype=torch.float32)
    save_file(tensors, str(out_path))


def load_geometric_adapters(adapters: dict[str, LoRALinearWithGain], ckpt_path: Path) -> None:
    """Restore LoRA A/B/gain tensors into attached adapters from safetensors."""
    from safetensors.torch import load_file

    tensors = load_file(str(ckpt_path), device="cpu")
    loaded = 0
    for prefix, mod in adapters.items():
        k_a, k_b, k_g = f"{prefix}.lora_A", f"{prefix}.lora_B", f"{prefix}.gain"
        if k_a not in tensors or k_b not in tensors or k_g not in tensors:
            raise KeyError(f"Missing adapter keys for {prefix} in {ckpt_path}")
        with torch.no_grad():
            mod.lora_A.data.copy_(tensors[k_a].to(device=mod.lora_A.device, dtype=mod.lora_A.dtype))
            mod.lora_B.data.copy_(tensors[k_b].to(device=mod.lora_B.device, dtype=mod.lora_B.dtype))
            mod.gain.data.copy_(tensors[k_g].to(device=mod.gain.device, dtype=mod.gain.dtype))
        loaded += 1
    if loaded != len(adapters):
        raise RuntimeError(f"Expected {len(adapters)} adapters in {ckpt_path}, loaded {loaded}")


# ---------------------------------------------------------------------------
# Synthetic 57-Frame SO(3) Action & Pose Trajectory Generator (Zero Leakage)
# ---------------------------------------------------------------------------

def sample_synthetic_trajectory(
    rng: random.Random,
    mg3_repo_dir: Path,
    forced_mode: str | None = None,
    forced_pitch_deg: float | None = None,
    forced_yaw_deg: float | None = None,
    forced_dir: float | None = None,
    fix_pitch_mouse_sign: bool = False,
) -> dict[str, Any]:
    """Generate 57-frame (15-latent) actions + exact cam0-canonical c2w poses.

    In Matrix-Game 3.0 utils/cam_utils.py (WorldMemBench convention):
      delta_pitch = 15.0 * mouse_x  (|mouse_x| >= 0.02)
      negative ap[:,3] (mouse_x < 0) pitches camera UP (OpenCV z_cam.y < 0).
    When fix_pitch_mouse_sign=True, ms[:, 0] fed to ActionModule is negated to align
    with pretrained ActionModule conditions.py (+0.1 -> UP) while keeping ext_canon exact.
    """
    num_frames = 57
    kb = np.zeros((num_frames, 6), dtype=np.float32)
    ms_pose = np.zeros((num_frames, 2), dtype=np.float32)

    if forced_mode is not None:
        mode = forced_mode
    else:
        u = rng.random()
        if u < 0.35:
            mode = "pitch_up"
        elif u < 0.60:
            mode = "pitch_down"
        elif u < 0.85:
            mode = "yaw_lr"
        else:
            mode = "anchor_static"

    # Active rotation over frames [2..53] (52 steps), keeping start/end frames crisp.
    t_start, t_end = 2, 54
    n_act = t_end - t_start

    if mode == "pitch_up":
        total_up_deg = forced_pitch_deg if forced_pitch_deg is not None else rng.uniform(35.0, 82.0)
        ms_pose[t_start:t_end, 0] = -(total_up_deg / (15.0 * n_act))
    elif mode == "pitch_down":
        total_dn_deg = forced_pitch_deg if forced_pitch_deg is not None else rng.uniform(35.0, 82.0)
        ms_pose[t_start:t_end, 0] = +(total_dn_deg / (15.0 * n_act))
    elif mode == "yaw_lr":
        dir_sign = forced_dir if forced_dir is not None else rng.choice([-1.0, 1.0])
        total_yaw_deg = forced_yaw_deg if forced_yaw_deg is not None else dir_sign * rng.uniform(40.0, 85.0)
        ms_pose[t_start:t_end, 1] = total_yaw_deg / (15.0 * n_act)
    elif mode == "anchor_static":
        pass
    else:
        raise ValueError(f"Unsupported trajectory mode: {mode}")

    # Respect upstream deadzone threshold (0.02); clip to minimum effective speed when active.
    for ch in (0, 1):
        nz = np.abs(ms_pose[:, ch]) > 1e-6
        small = nz & (np.abs(ms_pose[:, ch]) < ewr.MOUSE_THRESHOLD + 0.002)
        if np.any(small):
            ms_pose[small, ch] = np.sign(ms_pose[small, ch]) * (ewr.MOUSE_THRESHOLD + 0.002)

    ap = ewr.compute_all_poses_from_actions(kb, ms_pose, pitch_clamp_deg=89.0, mg3_repo_dir=mg3_repo_dir)
    rot = np.concatenate([np.zeros((len(ap), 1), dtype=np.float32), ap[:, 3:5]], axis=1)
    ext = ewr.get_extrinsics_from_euler(rot, ap[:, :3])
    ext_canon = ewr.canonicalize_c2w_to_cam0(ext)  # [57, 4, 4] OpenCV c2w

    ms_model = ms_pose.copy()
    if fix_pitch_mouse_sign:
        ms_model[:, 0] = -ms_model[:, 0]

    return {
        "mode": mode,
        "is_anchor": mode == "anchor_static",
        "is_memory_rollout": False,
        "kb": kb,
        "ms": ms_model,
        "ms_pose": ms_pose,
        "ext_canon": ext_canon,
    }


def sample_memory_clip_trajectory(
    rng: random.Random,
    mg3_repo_dir: Path,
    submode: str = "mem_yaw_lr",
    forced_dir: float | None = None,
    forced_deg0: float | None = None,
    forced_deg1: float | None = None,
    forced_reverse: bool | None = None,
    fix_pitch_mouse_sign: bool = False,
) -> dict[str, Any]:
    """Generate 97-frame (2-clip) actions + cam0-canonical c2w extrinsics for memory-drag training.

    Clip 0 covers frames [0..56] (active over [2..52]); Clip 1 overlaps [41..56] and predicts
    [57..96] (active over [57..94]) while attending to Clip 0 history [0..40] via x_memory.
    """
    num_frames = 97
    kb = np.zeros((num_frames, 6), dtype=np.float32)
    ms_pose = np.zeros((num_frames, 2), dtype=np.float32)

    c0_s, c0_e = 2, 52   # 50 active frames in Clip 0
    c1_s, c1_e = 57, 94  # 37 active frames strictly in Clip 1 new zone [57..96]
    n0 = c0_e - c0_s
    n1 = c1_e - c1_s

    if submode == "mem_yaw_lr":
        deg0 = forced_deg0 if forced_deg0 is not None else rng.uniform(42.0, 82.0)
        deg1 = forced_deg1 if forced_deg1 is not None else rng.uniform(42.0, 78.0)
        if forced_reverse is not None:
            dir0 = forced_dir if forced_dir is not None else rng.choice([-1.0, 1.0])
            rev = forced_reverse
            dir1 = -dir0 if rev else dir0
        else:
            # Control Clip-1's supervised target direction deterministically via forced_dir.
            rev = rng.random() < 0.75
            dir1 = forced_dir if forced_dir is not None else rng.choice([-1.0, 1.0])
            dir0 = -dir1 if rev else dir1
        ms_pose[c0_s:c0_e, 1] = (dir0 * deg0) / (15.0 * n0)
        ms_pose[c1_s:c1_e, 1] = (dir1 * deg1) / (15.0 * n1)
    elif submode == "mem_pitch_ud":
        deg0 = forced_deg0 if forced_deg0 is not None else rng.uniform(40.0, 75.0)
        deg1 = forced_deg1 if forced_deg1 is not None else rng.uniform(40.0, 75.0)
        ms_pose[c0_s:c0_e, 0] = -(deg0 / (15.0 * n0))  # Clip 0 pitch UP
        ms_pose[c1_s:c1_e, 0] = +(deg1 / (15.0 * n1))  # Clip 1 pitch DOWN under Clip 0 memory
    elif submode == "mem_yaw_pitch_ud":
        dir0 = rng.choice([-1.0, 1.0])
        deg0 = forced_deg0 if forced_deg0 is not None else rng.uniform(40.0, 72.0)
        ms_pose[c0_s:c0_e, 1] = (dir0 * deg0) / (15.0 * n0)
        pitch_dir = forced_dir if forced_dir is not None else rng.choice([-1.0, 1.0])  # -1 = UP, +1 = DOWN
        deg1 = forced_deg1 if forced_deg1 is not None else rng.uniform(40.0, 72.0)
        ms_pose[c1_s:c1_e, 0] = (pitch_dir * deg1) / (15.0 * n1)
    else:
        raise ValueError(f"Unsupported memory trajectory submode: {submode}")

    for ch in (0, 1):
        nz = np.abs(ms_pose[:, ch]) > 1e-6
        small = nz & (np.abs(ms_pose[:, ch]) < ewr.MOUSE_THRESHOLD + 0.002)
        if np.any(small):
            ms_pose[small, ch] = np.sign(ms_pose[small, ch]) * (ewr.MOUSE_THRESHOLD + 0.002)

    ap = ewr.compute_all_poses_from_actions(kb, ms_pose, pitch_clamp_deg=89.0, mg3_repo_dir=mg3_repo_dir)
    rot = np.concatenate([np.zeros((len(ap), 1), dtype=np.float32), ap[:, 3:5]], axis=1)
    ext = ewr.get_extrinsics_from_euler(rot, ap[:, :3])
    ext_canon = ewr.canonicalize_c2w_to_cam0(ext)  # [97, 4, 4]

    ms_model = ms_pose.copy()
    if fix_pitch_mouse_sign:
        ms_model[:, 0] = -ms_model[:, 0]

    return {
        "mode": submode,
        "is_anchor": False,
        "is_memory_rollout": True,
        "kb": kb,
        "ms": ms_model,
        "ms_pose": ms_pose,
        "ext_canon": ext_canon,
    }


# ---------------------------------------------------------------------------
# Differentiable WorldMemBench-Aligned SO(3) Pitch + Zero-Roll Loss
# ---------------------------------------------------------------------------

def compute_so3_pitch_roll_loss(
    da3_extrinsics: torch.Tensor,
    target_c2w_sub: torch.Tensor,
    lambda_roll: float = 2.0,
    anchor_pos: int = 0,
    eval_positions: list[int] | None = None,
) -> dict[str, torch.Tensor | float]:
    """Compute geodesic SO(3) + roll penalty aligned with WorldMemBench pose_io/rpe.py.

    da3_extrinsics: [1, K, 3, 4] w2c from DA3 (_process_camera_estimation).
    target_c2w_sub: [K, 4, 4] canonical c2w matching the same K frame indices.
    """
    w2c_est = da3_extrinsics[0, :, :3, :3].float()  # [K, 3, 3]
    c2w_est = w2c_est.transpose(-1, -2)             # c2w = w2c^T
    c2w_tgt = target_c2w_sub[:, :3, :3].float()     # [K, 3, 3]

    if eval_positions is None:
        eval_positions = [i for i in range(c2w_est.shape[0]) if i != anchor_pos]
    idx_t = torch.tensor(eval_positions, device=c2w_est.device, dtype=torch.long)

    # Relative rotations from anchor frame -> eval frames (exact match to rpe.py:L92-106)
    r_est_anc = c2w_est[anchor_pos : anchor_pos + 1].expand(len(eval_positions), -1, -1).transpose(-1, -2)
    r_tgt_anc = c2w_tgt[anchor_pos : anchor_pos + 1].expand(len(eval_positions), -1, -1).transpose(-1, -2)
    R_est_rel = torch.bmm(r_est_anc, c2w_est[idx_t])
    R_tgt_rel = torch.bmm(r_tgt_anc, c2w_tgt[idx_t])

    R_err = torch.bmm(R_tgt_rel.transpose(-1, -2), R_est_rel)
    traces = R_err[:, 0, 0] + R_err[:, 1, 1] + R_err[:, 2, 2]
    geodesic_loss = (1.0 - (traces - 1.0) * 0.5).mean()

    # Exact roll residual penalty relative to anchor: R_est_rel[:, 1, 0] matches R_tgt_rel[:, 1, 0]
    roll_sin = R_est_rel[:, 1, 0]
    roll_err = roll_sin - R_tgt_rel[:, 1, 0]
    roll_loss = (roll_err * roll_err).mean()
    total_loss = geodesic_loss + lambda_roll * roll_loss

    with torch.no_grad():
        # Signed look-up pitch in degrees at the final frame (-z_cam.y > 0 means looking UP)
        R_last_est = R_est_rel[-1]
        R_last_tgt = R_tgt_rel[-1]
        est_pitch_deg = float(
            torch.rad2deg(torch.atan2(-R_last_est[1, 2], torch.hypot(R_last_est[0, 2], R_last_est[2, 2]))).item()
        )
        tgt_pitch_deg = float(
            torch.rad2deg(torch.atan2(-R_last_tgt[1, 2], torch.hypot(R_last_tgt[0, 2], R_last_tgt[2, 2]))).item()
        )
        est_yaw_deg = float(torch.rad2deg(torch.atan2(R_last_est[0, 2], R_last_est[2, 2])).item())
        tgt_yaw_deg = float(torch.rad2deg(torch.atan2(R_last_tgt[0, 2], R_last_tgt[2, 2])).item())
        est_roll_deg = float(torch.rad2deg(torch.asin(roll_sin[-1].clamp(-1.0, 1.0))).item())

    return {
        "loss": total_loss,
        "geodesic_loss": geodesic_loss.detach(),
        "roll_loss": roll_loss.detach(),
        "est_pitch_deg": est_pitch_deg,
        "tgt_pitch_deg": tgt_pitch_deg,
        "est_yaw_deg": est_yaw_deg,
        "tgt_yaw_deg": tgt_yaw_deg,
        "est_roll_deg": est_roll_deg,
    }


# ---------------------------------------------------------------------------
# Causal LightVAE Partial-Grad Decode + Differentiable DA3 Cam-Only Forward
# ---------------------------------------------------------------------------

def causal_partial_grad_decode(
    vae: Any,
    z_all: torch.Tensor,
    grad_start_idx: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Causally decode 15 latents while holding autograd ONLY on latents [grad_start_idx .. 14].

    Returns:
      frames_all: [1, 3, 57, H, W] in [-1, 1], with differentiable sub-slice on frames >= 1 + 4*(grad_start-1)
      z_tail_leaf: leaf tensor [1, 48, 15 - grad_start_idx, H_l, W_l] whose .grad receives dL/dz_tail.
    """
    vae_m = vae.model
    vae_m.clear_cache()
    z_head = z_all[:, :, :grad_start_idx].detach()
    z_tail_leaf = z_all[:, :, grad_start_idx:].detach().clone().requires_grad_(True)

    mean = vae.scale[0].to(device=z_all.device, dtype=z_all.dtype).view(1, vae_m.z_dim, 1, 1, 1)
    inv_std = vae.scale[1].to(device=z_all.device, dtype=z_all.dtype).view(1, vae_m.z_dim, 1, 1, 1)

    chunks = []
    with torch.no_grad():
        zh = z_head / inv_std + mean
        xh = vae_m.conv2(zh)
        for i in range(zh.shape[2]):
            vae_m._conv_idx = [0]
            out_i = vae_m.decoder(
                xh[:, :, i : i + 1, :, :],
                feat_cache=vae_m._feat_map,
                feat_idx=vae_m._conv_idx,
                first_chunk=(i == 0),
            )
            chunks.append(out_i.detach())
        # Keep causal feature cache valid for tail without retaining early graph
        vae_m._feat_map = [t.detach() if t is not None else None for t in vae_m._feat_map]

    zt = z_tail_leaf / inv_std + mean
    xt = vae_m.conv2(zt)
    for j in range(zt.shape[2]):
        vae_m._conv_idx = [0]
        out_j = vae_m.decoder(
            xt[:, :, j : j + 1, :, :],
            feat_cache=vae_m._feat_map,
            feat_idx=vae_m._conv_idx,
            first_chunk=False,
        )
        chunks.append(out_j)

    # unpatchify matches wan/modules/vae2_2.py:L995 (patch_size=2)
    from wan.modules.vae2_2 import unpatchify

    vid = unpatchify(torch.cat(chunks, dim=2), patch_size=2)
    vae_m.clear_cache()
    return vid, z_tail_leaf


def _extract_da3_frames(
    vid: torch.Tensor,
    first_frame_rgb01: torch.Tensor,
    sel_indices: list[int],
    im_mean: torch.Tensor,
    im_std: torch.Tensor,
) -> torch.Tensor:
    """Slice selected frame indices from [1, 3, 57, H, W] video in [-1, 1] and normalize for DA3 (280x504)."""
    frames_sel = []
    for fi in sel_indices:
        if fi == 0:
            fr = first_frame_rgb01  # [1, 3, H, W] in [0, 1]
        else:
            fr = (vid[0, :, fi, :, :].unsqueeze(0).float().clamp(-1.0, 1.0) + 1.0) * 0.5
        fr_resized = F.interpolate(fr, size=(280, 504), mode="bilinear", align_corners=False)
        frames_sel.append((fr_resized - im_mean) / im_std)
    return torch.cat(frames_sel, dim=0)  # [K, 3, 280, 504]


def estimate_so3_grad_da3(
    vae: Any,
    da3_core: Any,
    first_frame_rgb01: torch.Tensor,
    z_all: torch.Tensor,
    ext_canon: torch.Tensor,
    grad_start_idx: int,
    lambda_roll: float,
    sel_indices: list[int] | None = None,
    anchor_frame: int = 0,
) -> dict[str, Any]:
    """Compute exact dL_SO3/dz_tail by chain-rule decoupling DA3 backward and LightVAE tail VJP.

    Supports both 15-latent (57-frame Clip 0) and 25-latent (97-frame Clip 0+1) trajectories.
    Avoids holding both LightVAE (~15GB) and DA3 (~11GB) autograd graphs in 48GB VRAM at once.
    """
    from addict import Dict as AddictDict

    total_latents = int(z_all.shape[2])
    total_frames = 1 + 4 * (total_latents - 1)
    tail_first_f = 1 + 4 * (grad_start_idx - 1)
    last_f = total_frames - 1

    if sel_indices is None:
        if total_latents <= 15:
            bridge = [f for f in (0, 12, 24, 36) if f < tail_first_f]
        else:
            bridge = [f for f in (40, 48, 56, 68, 78) if f < tail_first_f]
        tail_f = sorted({min(tail_first_f + 3, last_f), min(tail_first_f + 7, last_f), last_f})
        sel_indices = sorted({f for f in bridge + tail_f if 0 <= f < total_frames})

    if anchor_frame not in sel_indices:
        sel_indices = sorted(set(sel_indices + [anchor_frame]))
    anchor_pos = sel_indices.index(anchor_frame)
    eval_positions = [i for i, f in enumerate(sel_indices) if f > anchor_frame]
    if not eval_positions:
        raise ValueError(f"No evaluation frames after anchor_frame={anchor_frame} in sel_indices={sel_indices}")

    im_mean = torch.tensor([0.485, 0.456, 0.406], device=z_all.device).view(1, 3, 1, 1)
    im_std = torch.tensor([0.229, 0.224, 0.225], device=z_all.device).view(1, 3, 1, 1)

    # Step A1: No-grad VAE decode to build DA3 input leaf [1, K, 3, 280, 504]
    with torch.no_grad():
        vid_ng = vae.model.decode(z_all, vae.scale)
        da3_in_leaf = (
            _extract_da3_frames(vid_ng, first_frame_rgb01, sel_indices, im_mean, im_std)
            .unsqueeze(0)
            .detach()
            .clone()
            .requires_grad_(True)
        )
    del vid_ng
    torch.cuda.empty_cache()

    # Step A2: DA3-only forward & backward -> capture g_img = dL/d(da3_in_leaf)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        feats, _ = da3_core.backbone(
            da3_in_leaf, cam_token=None, export_feat_layers=[], ref_view_strategy="saddle_balanced"
        )
    with torch.amp.autocast("cuda", enabled=False):
        cam_out = da3_core._process_camera_estimation(feats, 280, 504, AddictDict())

    ext_tgt_sub = ext_canon[sel_indices].to(device=z_all.device)
    so3_info = compute_so3_pitch_roll_loss(
        cam_out["extrinsics"],
        ext_tgt_sub,
        lambda_roll=lambda_roll,
        anchor_pos=anchor_pos,
        eval_positions=eval_positions,
    )
    so3_info["loss"].backward()

    g_img = da3_in_leaf.grad.detach().clone()
    out = {
        "geodesic_loss": float(so3_info["geodesic_loss"].item()),
        "roll_loss": float(so3_info["roll_loss"].item()),
        "total_loss": float(so3_info["loss"].detach().item()),
        "est_pitch_deg": so3_info["est_pitch_deg"],
        "tgt_pitch_deg": so3_info["tgt_pitch_deg"],
        "est_yaw_deg": so3_info["est_yaw_deg"],
        "tgt_yaw_deg": so3_info["tgt_yaw_deg"],
        "est_roll_deg": so3_info["est_roll_deg"],
        "sel_frames": sel_indices,
    }
    del da3_in_leaf, feats, cam_out, so3_info
    gc.collect()
    torch.cuda.empty_cache()

    # Step A3: LightVAE tail-only causal decode & exact VJP into z_tail_leaf
    vid, z_tail_leaf = causal_partial_grad_decode(vae, z_all, grad_start_idx=grad_start_idx)
    tail_positions = [i for i, f in enumerate(sel_indices) if f >= tail_first_f and f > 0]
    if not tail_positions:
        raise RuntimeError(f"No differentiable tail frames in sel_indices={sel_indices} for tail_first_f={tail_first_f}")
    tail_frames = [sel_indices[i] for i in tail_positions]
    tail_live = _extract_da3_frames(vid, first_frame_rgb01, tail_frames, im_mean, im_std)
    torch.autograd.backward(tail_live, grad_tensors=g_img[0, tail_positions])

    out["g_tail"] = z_tail_leaf.grad.detach().clone()
    del vid, z_tail_leaf, tail_live, g_img
    gc.collect()
    torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------------------
# Efficient Adjoint Matching Rollout & Staged Update
# ---------------------------------------------------------------------------

def enable_block_checkpointing(model: nn.Module) -> None:
    """Wrap each WanAttentionBlock with activation checkpointing for <24GB training VRAM."""
    for blk in model.blocks:
        orig_fwd = blk.forward

        def make_ckpt(fn):
            def ckpt_fwd(x, **kw):
                def run(x_in, pl_in):
                    kw2 = dict(kw)
                    kw2["plucker_emb"] = pl_in
                    return fn(x_in, **kw2)

                return torch.utils.checkpoint.checkpoint(run, x, kw["plucker_emb"], use_reentrant=False)

            return ckpt_fwd

        blk.forward = make_ckpt(orig_fwd)


@torch.no_grad()
def rollout_first_clip_with_capture(
    model: nn.Module,
    adapters: dict[str, LoRALinearWithGain],
    img_cond: torch.Tensor,
    plucker: torch.Tensor,
    ms_cond: torch.Tensor,
    kb_cond: torch.Tensor,
    context: list[torch.Tensor],
    seed_gen: torch.Generator,
    sample_step_idx: int,
    use_base_capture: bool = True,
) -> dict[str, Any]:
    """Run 3-step Rectified Flow rollout for 15-latent first clip and capture state at sample_step_idx."""
    from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler

    sched = FlowUniPCMultistepScheduler()
    sched.set_timesteps(3, device=img_cond.device, shift=5.0)
    _, _, _, lat_h, lat_w = img_cond.shape
    n_lat = 15
    tok_per_f = (lat_h // 2) * (lat_w // 2)
    seq_len = n_lat * tok_per_f

    latents = torch.randn((1, 48, n_lat, lat_h, lat_w), generator=seed_gen, device=img_cond.device, dtype=torch.bfloat16)
    latents = torch.cat([img_cond, latents[:, :, 1:]], dim=2)

    captured: dict[str, Any] = {}
    for s_idx, step_val in enumerate(sched.timesteps):
        ts = latents.new_full((n_lat, tok_per_f), step_val)
        ts[:1].zero_()
        ts = ts.flatten().unsqueeze(0)
        sigma = float(sched.sigmas[s_idx].item())

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            v_cur = model(
                x=latents, t=ts, context=context, seq_len=seq_len,
                plucker_emb=plucker, mouse_cond=ms_cond, keyboard_cond=kb_cond,
                predict_latent_idx=(0, n_lat), fa_version="0", rope_mode="absolute",
            )
        if s_idx == sample_step_idx:
            if use_base_capture:
                set_adapters_enabled(adapters, False)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    v_base = model(
                        x=latents, t=ts, context=context, seq_len=seq_len,
                        plucker_emb=plucker, mouse_cond=ms_cond, keyboard_cond=kb_cond,
                        predict_latent_idx=(0, n_lat), fa_version="0", rope_mode="absolute",
                    )
                set_adapters_enabled(adapters, True)
            else:
                v_base = v_cur.clone()
            captured = {
                "latents_in": latents.detach().clone(),
                "ts": ts.detach().clone(),
                "sigma": sigma,
                "v_cur": v_cur.detach().clone(),
                "v_base": v_base.detach().clone(),
            }
        latents = sched.step(v_cur, step_val, latents, return_dict=False)[0]
        latents = torch.cat([img_cond, latents[:, :, 1:]], dim=2)

    captured["z_final"] = latents.detach().clone()
    return captured


@torch.no_grad()
def rollout_memory_clip_with_capture(
    model: nn.Module,
    adapters: dict[str, LoRALinearWithGain],
    z_clip0: torch.Tensor,
    ext_canon: torch.Tensor,
    ms_all: torch.Tensor,
    kb_all: torch.Tensor,
    base_k: torch.Tensor,
    context: list[torch.Tensor],
    mg3_repo_dir: Path,
    seed_gen: torch.Generator,
    sample_step_idx: int,
) -> dict[str, Any]:
    """Run Clip 1 (frames 41..96, 14 latents) with real submodular_fov + virtual_anchor memory from Clip 0."""
    from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler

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
        ext_dev[current_start:current_end],
        src_idx,
        tgt_idx,
        framewise=True,
        base_K=base_k,
        target_h=target_h,
        target_w=target_w,
        lat_h=lat_h,
        lat_w=lat_w,
    )

    sel_base = [current_end - o for o in range(1, 34, 8)]  # [96, 88, 80, 72, 64]
    selected_index, _ = ewr.select_memory_indices(
        "submodular_fov",
        ext_dev,
        current_start,
        sel_base,
        pitch_cos_min=0.75,
        nms_block_radius=1,
        mg3_repo_dir=mg3_repo_dir,
    )
    geom_stats = ewr.evaluate_selection_geometry(
        ext_dev,
        selected_index,
        sel_base,
        current_start,
        mg3_repo_dir=mg3_repo_dir,
    )
    raw_latent_idx = geom_stats["raw_memory_latent_idx"]

    memory_pluckers = []
    for mem_idx, ref_idx in zip(selected_index, sel_base):
        mem_aligned = ewr.align_frame_to_block(mem_idx, mg3_repo_dir=mg3_repo_dir)
        mem_block = ext_dev[mem_aligned : mem_aligned + 4]
        mem_src = np.linspace(mem_aligned, mem_aligned + 3, mem_block.shape[0])
        mem_tgt = np.array([min(mem_aligned + 3, mem_src[-1])], dtype=np.float32)
        mem_pose = ewr.interpolate_camera_poses_handedness(
            src_indices=mem_src,
            src_rot_mat=mem_block[:, :3, :3].cpu().numpy(),
            src_trans_vec=mem_block[:, :3, 3].cpu().numpy(),
            tgt_indices=mem_tgt,
        )
        ref_pose = ext_dev[ref_idx : ref_idx + 1].cpu()
        rel_pose = ewr.compute_memory_relative_pose(ref_pose, mem_pose, clip_t_scale=0.0, fix_scale=False).to(device)
        memory_pluckers.append(
            ewr.build_plucker_from_pose(rel_pose, base_k, target_h, target_w, lat_h, lat_w)
        )

    plucker_cond = torch.cat(memory_pluckers + [plucker_pred], dim=2).to(device=device, dtype=torch.bfloat16)
    x_memory = z_clip0[:, :, raw_latent_idx].detach().contiguous()
    img_cond = z_clip0[:, :, -4:].detach().contiguous()
    mem_mouse = torch.ones((1, len(selected_index), 2), device=device, dtype=torch.bfloat16)
    mem_kb = -torch.ones((1, len(selected_index), 6), device=device, dtype=torch.bfloat16)
    t_mem = x_memory.new_zeros((1, len(selected_index) * tok_per_f))
    ms_c1 = ms_all[:, current_start:current_end]
    kb_c1 = kb_all[:, current_start:current_end]

    sched = FlowUniPCMultistepScheduler()
    sched.set_timesteps(3, device=device, shift=5.0)

    n_lat = 14
    latents = torch.randn((1, 48, n_lat, lat_h, lat_w), generator=seed_gen, device=device, dtype=torch.bfloat16)
    latents = torch.cat([img_cond, latents[:, :, 4:]], dim=2)

    cond_kw = {
        "context": context,
        "seq_len": max_seq_len,
        "plucker_emb": plucker_cond,
        "mouse_cond": ms_c1,
        "keyboard_cond": kb_c1,
        "x_memory": x_memory,
        "timestep_memory": t_mem,
        "mouse_cond_memory": mem_mouse,
        "keyboard_cond_memory": mem_kb,
        "memory_latent_idx": raw_latent_idx,
        "predict_latent_idx": (latent_start_idx, latent_end_idx),
        "fa_version": "0",
        "rope_mode": "virtual_anchor",
    }

    captured: dict[str, Any] = {}
    for s_idx, step_val in enumerate(sched.timesteps):
        ts = latents.new_full((n_lat, tok_per_f), step_val)
        ts[:4].zero_()
        ts = ts.flatten().unsqueeze(0)
        sigma = float(sched.sigmas[s_idx].item())

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            v_cur = model(x=latents, t=ts, **cond_kw)
        if s_idx == sample_step_idx:
            set_adapters_enabled(adapters, False)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v_base = model(x=latents, t=ts, **cond_kw)
            set_adapters_enabled(adapters, True)
            captured = {
                "latents_in": latents.detach().clone(),
                "ts": ts.detach().clone(),
                "sigma": sigma,
                "v_cur": v_cur.detach().clone(),
                "v_base": v_base.detach().clone(),
                "cond_kw": cond_kw,
            }
        latents = sched.step(v_cur, step_val, latents, return_dict=False)[0]
        latents = torch.cat([img_cond, latents[:, :, 4:]], dim=2)

    captured["z_final"] = latents.detach().clone()
    captured["raw_latent_idx"] = list(raw_latent_idx)
    captured["unique_slots"] = int(geom_stats["unique_slot_count"])
    return captured


# ---------------------------------------------------------------------------
# CPU Dry-Run Self-Verification (Zero GPU Needed)
# ---------------------------------------------------------------------------

def run_cpu_dry_test(args: argparse.Namespace) -> None:
    demo_dir = Path(args.demo_images_dir)
    imgs = discover_demo_images(demo_dir)
    rng = random.Random(args.seed)
    mg3_repo = Path(args.mg3_repo_dir)

    print(f"[DRY-RUN] Discovered {len(imgs)} clean demo seed images under {demo_dir}")
    # 1. Verify synthetic trajectory signs against compute_all_poses_from_actions (both raw & PitchSignFix)
    for forced_mode, f_pitch, f_yaw, exp_pitch, exp_yaw in [
        ("pitch_up", 60.0, None, +1.0, 0.0),
        ("pitch_down", 60.0, None, -1.0, 0.0),
        ("yaw_lr", None, 60.0, 0.0, +1.0),
        ("anchor_static", None, None, 0.0, 0.0),
    ]:
        traj = sample_synthetic_trajectory(
            rng, mg3_repo, forced_mode=forced_mode, forced_pitch_deg=f_pitch, forced_yaw_deg=f_yaw, fix_pitch_mouse_sign=True
        )
        ext = traj["ext_canon"]
        # Fake zero-error DA3 extrinsics = ext^-1[:, :3, :4]
        w2c = ewr.SE3_inverse(ext)[:, :3, :4].unsqueeze(0)
        sel = [0, 12, 24, 36, 48, 52, 56]
        res = compute_so3_pitch_roll_loss(w2c[:, sel], ext[sel], lambda_roll=2.0)
        assert res["loss"].item() < 1e-4, f"Zero-error SO(3) loss not near 0: {res['loss'].item()}"
        assert abs(res["est_roll_deg"]) < 1e-2, f"Expected zero roll, got {res['est_roll_deg']}"
        if exp_pitch > 0:
            assert traj["ms_pose"][10, 0] < 0 and traj["ms"][10, 0] > 0, "pitch_up PitchSignFix mismatch"
            assert res["tgt_pitch_deg"] > 50.0, f"Expected +pitch > 50, got {res['tgt_pitch_deg']}"
        elif exp_pitch < 0:
            assert traj["ms_pose"][10, 0] > 0 and traj["ms"][10, 0] < 0, "pitch_down PitchSignFix mismatch"
            assert res["tgt_pitch_deg"] < -50.0, f"Expected -pitch < -50, got {res['tgt_pitch_deg']}"
        elif exp_yaw > 0:
            assert traj["ms"][10, 1] > 0 and abs(float(traj["ms"][10, 1] - traj["ms_pose"][10, 1])) < 1e-6
            assert res["tgt_yaw_deg"] > 50.0 and abs(res["tgt_pitch_deg"]) < 1e-2, f"yaw_lr mismatch: {res}"
        else:
            assert traj["is_anchor"] is True, "anchor_static must mark is_anchor=True"
        print(
            f"[DRY-RUN] Trajectory '{forced_mode}': tgt_pitch={res['tgt_pitch_deg']:+.2f}deg, "
            f"tgt_yaw={res['tgt_yaw_deg']:+.2f}deg, roll={res['est_roll_deg']:+.4f}deg, exact_zero_loss={res['loss'].item():.2e}"
        )

    # 2. Verify LoRALinearWithGain round-trip equivalence with eval_worldmem_runner.apply_lora_merge
    base_lin = nn.Linear(32, 48).to(dtype=torch.bfloat16)
    base_clone = nn.Linear(32, 48).to(dtype=torch.bfloat16)
    base_clone.weight.data.copy_(base_lin.weight.data)
    base_clone.bias.data.copy_(base_lin.bias.data)

    wrapped = LoRALinearWithGain(base_lin, r=8, alpha=16.0)
    with torch.no_grad():
        wrapped.lora_B.normal_(std=0.05)
        wrapped.gain.fill_(1.35)
    x_test = torch.randn(2, 32, dtype=torch.bfloat16)
    y_lora = wrapped(x_test).float()

    class MockRoot(nn.Module):
        def __init__(self, lin: nn.Linear) -> None:
            super().__init__()
            self.proj = lin

    mock_root = MockRoot(base_clone)
    with tempfile.TemporaryDirectory() as tmpd:
        ckpt_p = Path(tmpd) / "test_lora.safetensors"
        save_geometric_adapters({"proj": wrapped}, ckpt_p)
        info = ewr.apply_lora_merge(mock_root, ckpt_p)
    y_merged = mock_root.proj(x_test).float()
    max_diff = float((y_lora - y_merged).abs().max().item())
    assert max_diff < 5e-2, f"Merge mismatch: {max_diff}"
    print(f"[DRY-RUN] LoRA save + apply_lora_merge round-trip OK: merged={info['num_merged_layers']}, max_diff={max_diff:.4e}")

    # 3. Verify decoupled chain-rule VJP matches direct end-to-end backward within 1e-6
    x_e2e = torch.randn(2, 5, requires_grad=True)
    x_dec = x_e2e.detach().clone().requires_grad_(True)
    loss_e2e = ((torch.sin(x_e2e @ torch.linspace(0.5, 1.5, 5)) + 0.3) ** 2).sum()
    loss_e2e.backward()
    with torch.no_grad():
        y_leaf = torch.sin(x_dec @ torch.linspace(0.5, 1.5, 5)).detach().clone().requires_grad_(True)
    ((y_leaf + 0.3) ** 2).sum().backward()
    g_y = y_leaf.grad.detach().clone()
    y_live = torch.sin(x_dec @ torch.linspace(0.5, 1.5, 5))
    y_live.backward(g_y)
    vjp_diff = float((x_e2e.grad - x_dec.grad).abs().max().item())
    assert vjp_diff < 1e-6, f"Decoupled VJP mismatch: {vjp_diff}"
    print(f"[DRY-RUN] Decoupled VJP equivalence OK: max_diff={vjp_diff:.2e}")

    # 4. Verify 97-frame 2-clip memory rollout trajectories & Clip-1 anchor SO(3) loss
    for submode in ("mem_yaw_lr", "mem_pitch_ud", "mem_yaw_pitch_ud"):
        mtraj = sample_memory_clip_trajectory(rng, mg3_repo, submode=submode, fix_pitch_mouse_sign=True)
        mext = mtraj["ext_canon"]
        assert mext.shape == (97, 4, 4), f"Expected (97,4,4), got {mext.shape}"
        mw2c = ewr.SE3_inverse(mext)[:, :3, :4].unsqueeze(0)
        msel = [40, 48, 56, 68, 78, 88, 92, 96]
        mres = compute_so3_pitch_roll_loss(
            mw2c[:, msel], mext[msel], lambda_roll=2.0, anchor_pos=2, eval_positions=[3, 4, 5, 6, 7]
        )
        assert mres["loss"].item() < 1e-4, f"Zero-error mem SO(3) loss not near 0 for {submode}: {mres['loss'].item()}"
        print(
            f"[DRY-RUN] Mem Trajectory '{submode}': tgt_pitch_c1={mres['tgt_pitch_deg']:+.2f}deg, "
            f"tgt_yaw_c1={mres['tgt_yaw_deg']:+.2f}deg, loss={mres['loss'].item():.2e}"
        )

    # 5. Verify attach_geometric_adapters mouse_rank=0 freezes proj_mouse cleanly & check stratified schedule
    class DummyAction(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj_mouse = nn.Linear(16, 16)

    class DummyBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cam_injector_layer1 = nn.Linear(16, 16)
            self.cam_injector_layer2 = nn.Linear(16, 16)
            self.cam_scale_layer = nn.Linear(16, 16)
            self.cam_shift_layer = nn.Linear(16, 16)
            self.action_model = DummyAction()

    class DummyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([DummyBlock() for _ in range(30)])

    dmod = DummyModel()
    dadapters, _ = attach_geometric_adapters(dmod, cam_rank=64, cam_alpha=64.0, mouse_rank=0, mouse_alpha=0.0)
    assert len(dadapters) == 120, f"Expected 120 cam-only adapters, got {len(dadapters)}"
    assert not any("proj_mouse" in k for k in dadapters), "proj_mouse must not be adapted when mouse_rank=0"
    # Verify mem_yaw_lr Clip-1 target sign obeys forced_dir when forced_reverse is None
    for fdir in (-1.0, 1.0):
        t_bal = sample_memory_clip_trajectory(
            rng, mg3_repo, submode="mem_yaw_lr", forced_dir=fdir, fix_pitch_mouse_sign=True
        )
        assert np.sign(t_bal["ms_pose"][70, 1]) == np.sign(fdir), f"mem_yaw_lr Clip-1 dir mismatch for {fdir}"

    sched_modes = build_stratified_schedule(100, random.Random(42), mem_prob=0.40)
    assert len(sched_modes) == 100
    print(f"[DRY-RUN] cam_only=120 verified; 100-step schedule counts={ {m: sched_modes.count(m) for m in sorted(set(sched_modes))} }")
    print("[DRY-RUN] ALL CHECKS PASSED.")


def build_stratified_schedule(steps: int, rng: random.Random, mem_prob: float = 0.40) -> list[str]:
    """Build exact 20-step block-balanced mode schedule (zero random starvation)."""
    if mem_prob <= 0.0:
        block_template = (
            ["pitch_up"] * 6
            + ["pitch_down"] * 6
            + ["yaw_lr"] * 6
            + ["anchor_static"] * 2
        )
    else:
        n_mem = max(2, min(12, int(round(20.0 * mem_prob))))
        mem_cycle = ["mem_yaw_lr", "mem_pitch_ud", "mem_yaw_lr", "mem_yaw_pitch_ud"]
        mem_slots = [mem_cycle[i % len(mem_cycle)] for i in range(n_mem)]
        n_single = 20 - n_mem
        # 12 single slots -> 3 pitch_up, 5 pitch_down, 3 yaw_lr, 1 anchor_static
        # (non-tail KL anchor already regularizes all active steps; extra pitch_down counters MG3 attenuation)
        single_slots = (
            ["pitch_up"] * 3
            + ["pitch_down"] * 5
            + ["yaw_lr"] * 3
            + ["anchor_static"] * 1
        )
        while len(single_slots) < n_single:
            single_slots.append("yaw_lr")
        block_template = single_slots[:n_single] + mem_slots

    plan: list[str] = []
    while len(plan) < steps:
        blk = list(block_template)
        rng.shuffle(blk)
        plan.extend(blk)
    return plan[:steps]


# ---------------------------------------------------------------------------
# Main Cloud 4090 Training Loop
# ---------------------------------------------------------------------------

def _resolve_da3_cfg(da3_weights_dir: Path, load_config_fn: Any, model_registry: dict[str, Any]) -> Any:
    """Resolve DA3 OmegaConf config from weights config.json or MODEL_REGISTRY without importing api.py."""
    from omegaconf import OmegaConf

    cfg_json = da3_weights_dir / "config.json"
    meta = json.loads(cfg_json.read_text(encoding="utf-8")) if cfg_json.is_file() else {}
    if isinstance(meta.get("config"), dict):
        return OmegaConf.create(meta["config"])
    if "__object__" in meta:
        return OmegaConf.create(meta)
    reg_ci = {str(k).lower(): v for k, v in model_registry.items()}
    candidates: list[str] = []
    for k in ("model_name", "name", "preset"):
        if isinstance(meta.get(k), str) and meta[k]:
            candidates.append(meta[k].lower())
    dname = da3_weights_dir.name.lower()
    candidates.extend([dname, dname.removesuffix("-1.1")])
    for cand in candidates:
        if cand in reg_ci:
            return load_config_fn(reg_ci[cand])
    for yml in ("config.yaml", "model_config.yaml"):
        if (da3_weights_dir / yml).is_file():
            return load_config_fn(str(da3_weights_dir / yml))
    raise KeyError(
        f"Cannot resolve DA3 config from {cfg_json} (keys={list(meta.keys())}) "
        f"or MODEL_REGISTRY keys={sorted(model_registry.keys())}"
    )


def load_da3_cam_only(da3_weights_dir: Path, device: torch.device) -> nn.Module:
    """Load frozen DA3 backbone + cam_dec directly via cfg/registry + safetensors (no api.py export deps)."""
    from omegaconf import OmegaConf
    from safetensors.torch import load_file
    from depth_anything_3.cfg import create_object, load_config
    from depth_anything_3.registry import MODEL_REGISTRY

    cfg = _resolve_da3_cfg(da3_weights_dir, load_config, MODEL_REGISTRY)
    cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    is_nested = isinstance(cfg_dict, dict) and ("anyview" in cfg_dict)
    core_dict = dict(cfg_dict["anyview"]) if is_nested else dict(cfg_dict)
    core_dict.pop("gs_adapter", None)
    core_dict.pop("gs_head", None)

    da3_core = create_object(OmegaConf.create(core_dict))
    if hasattr(da3_core, "head"):
        del da3_core.head

    raw_sd = load_file(str(da3_weights_dir / "model.safetensors"), device="cpu")
    core_sd: dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        k_clean = k[len("model."):] if k.startswith("model.") else k
        if is_nested:
            if not k_clean.startswith("da3."):
                continue
            k_clean = k_clean[len("da3."):]
        if k_clean.startswith(("head.", "gs_head.", "gs_adapter.")):
            continue
        core_sd[k_clean] = v
    del raw_sd

    res = da3_core.load_state_dict(core_sd, strict=False)
    n_tensors = len(core_sd)
    del core_sd
    if res.missing_keys:
        raise RuntimeError(f"DA3 cam_only missing keys ({len(res.missing_keys)}): {res.missing_keys[:10]}")
    print(
        f"[Init] Loaded DA3 cam_only directly (nested={is_nested}, tensors={n_tensors}, unexpected={len(res.unexpected_keys)})",
        flush=True,
    )

    da3_core = da3_core.to(device).eval()
    for p in da3_core.parameters():
        p.requires_grad_(False)
    gc.collect()
    torch.cuda.empty_cache()
    return da3_core


def train_eam(args: argparse.Namespace) -> None:
    mg3_repo = Path(args.mg3_repo_dir).resolve()
    da3_src = Path(args.da3_src_dir).resolve()
    ckpt_dir = Path(args.ckpt_dir).resolve()
    out_dir = Path(args.output_dir).resolve()
    enforce_no_heldout_leakage([mg3_repo, ckpt_dir, out_dir, Path(args.demo_images_dir)])
    out_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(mg3_repo))
    sys.path.insert(0, str(da3_src))
    os.environ.setdefault("DINOV2_REPO_DIR", str(args.dinov2_dir))

    ewr.install_flash_sdpa_bridge()
    from wan.configs import WAN_CONFIGS
    from wan.modules import WanModel
    from wan.modules.t5 import T5EncoderModel
    from pipeline.vae_config import load_vae

    device = torch.device("cuda:0")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)

    demo_imgs = discover_demo_images(Path(args.demo_images_dir))
    print(f"[Init] Found {len(demo_imgs)} clean demo images (0 overlap with WorldMemBench)")

    # Encode each demo image's companion prompt.txt on GPU (fast ~5s), then free 100% VRAM before loading VAE/DA3/MG3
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
    print(f"[Init] T5 encoded {len(cond_list)} prompts on GPU in {time.time() - t_init0:.1f}s", flush=True)

    t_vae0 = time.time()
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
    print(f"[Init] LightVAE + {len(cached_seeds)} seed latents ready in {time.time() - t_vae0:.1f}s | VRAM={torch.cuda.memory_allocated()/1024**3:.2f}GB", flush=True)

    # Load DA3 (backbone + cam_dec ONLY: skip unused da3_metric + DualDPT + api.py!)
    t_da3_0 = time.time()
    da3_core = load_da3_cam_only(Path(args.da3_weights_dir), device)
    print(f"[Init] DA3_cam_only ready in {time.time() - t_da3_0:.1f}s | VRAM={torch.cuda.memory_allocated()/1024**3:.2f}GB", flush=True)

    # Load MG3 BF16 & wrap geometric parameters
    t_mg3_0 = time.time()
    model_cfg = WanModel.load_config(str(ckpt_dir / "base_distilled_model"))
    if isinstance(model_cfg, tuple):
        model_cfg = model_cfg[0]
    model = WanModel.from_pretrained(str(ckpt_dir / "base_distilled_model"), torch_dtype=torch.bfloat16, **model_cfg)
    adapters, trainable = attach_geometric_adapters(
        model, cam_rank=args.cam_rank, cam_alpha=args.cam_alpha, mouse_rank=args.mouse_rank, mouse_alpha=args.mouse_alpha
    )
    model.to(device=device).eval()
    enable_block_checkpointing(model)

    final_ckpt_check = out_dir / "mg3_geo_adjoint.safetensors"
    sanity_cmp_check = out_dir / "eam_sanity_compare.json"
    if args.auto_resume and final_ckpt_check.exists() and sanity_cmp_check.exists():
        print(f"[Resume] Found completed {final_ckpt_check} and {sanity_cmp_check}; skipping training.", flush=True)
        return
    if args.resume_from:
        load_geometric_adapters(adapters, Path(args.resume_from))
        print(f"[Resume] Loaded initial adapter weights from {args.resume_from}", flush=True)

    n_params_m = sum(p.numel() for p in trainable) / 1e6
    print(
        f"[Init] MG3 + LightVAE + DA3_cam_only loaded in {time.time() - t_mg3_0:.1f}s | "
        f"adapters={len(adapters)} (mouse_rank={args.mouse_rank}) | trainable={n_params_m:.3f}M | "
        f"VRAM={torch.cuda.memory_allocated()/1024**3:.2f}GB",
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

    # Step-0 5-Probe Sanity Gate (4 Clip-0 probes + 1 Clip-1 real memory-drag probe)
    sanity_specs = [
        ("pitch_up_p60", sample_synthetic_trajectory(rng, mg3_repo, forced_mode="pitch_up", forced_pitch_deg=60.0, fix_pitch_mouse_sign=args.fix_pitch_mouse_sign)),
        ("pitch_down_m60", sample_synthetic_trajectory(rng, mg3_repo, forced_mode="pitch_down", forced_pitch_deg=60.0, fix_pitch_mouse_sign=args.fix_pitch_mouse_sign)),
        ("yaw_lr_p60", sample_synthetic_trajectory(rng, mg3_repo, forced_mode="yaw_lr", forced_yaw_deg=60.0, fix_pitch_mouse_sign=args.fix_pitch_mouse_sign)),
        ("yaw_lr_m75", sample_synthetic_trajectory(rng, mg3_repo, forced_mode="yaw_lr", forced_yaw_deg=-75.0, fix_pitch_mouse_sign=args.fix_pitch_mouse_sign)),
        ("mem_yaw_lr_rev75", sample_memory_clip_trajectory(rng, mg3_repo, submode="mem_yaw_lr", forced_dir=-1.0, forced_deg0=75.0, forced_deg1=75.0, forced_reverse=True, fix_pitch_mouse_sign=args.fix_pitch_mouse_sign)),
    ]
    sanity_seed = cached_seeds[0]

    def run_sanity_probe(tag: str, probe_name: str, traj_san: dict[str, Any]) -> dict[str, Any]:
        san_ms = torch.from_numpy(traj_san["ms"]).unsqueeze(0).to(device, torch.bfloat16)
        san_kb = torch.from_numpy(traj_san["kb"]).unsqueeze(0).to(device, torch.bfloat16)
        g_san = torch.Generator(device=device).manual_seed(args.seed)
        if not traj_san["is_memory_rollout"]:
            san_plucker = build_plucker_gpu(traj_san["ext_canon"])
            cap_san = rollout_first_clip_with_capture(
                model, adapters, sanity_seed["img_cond"], san_plucker, san_ms, san_kb,
                sanity_seed["cond"], g_san, sample_step_idx=0, use_base_capture=False,
            )
            san_da3 = estimate_so3_grad_da3(
                vae, da3_core, sanity_seed["img_rgb01"], cap_san["z_final"], traj_san["ext_canon"],
                grad_start_idx=15 - args.grad_latents, lambda_roll=args.lambda_roll, anchor_frame=0,
            )
            del san_plucker, cap_san
        else:
            san_plucker0 = build_plucker_gpu(traj_san["ext_canon"][:57])
            g_san0 = torch.Generator(device=device).manual_seed(args.seed + 10000)
            cap_c0 = rollout_first_clip_with_capture(
                model, adapters, sanity_seed["img_cond"], san_plucker0, san_ms[:, :57], san_kb[:, :57],
                sanity_seed["cond"], g_san0, sample_step_idx=0, use_base_capture=False,
            )
            z_c0 = cap_c0["z_final"]
            del san_plucker0, cap_c0
            cap_c1 = rollout_memory_clip_with_capture(
                model, adapters, z_c0, traj_san["ext_canon"], san_ms, san_kb, base_k,
                sanity_seed["cond"], mg3_repo, g_san, sample_step_idx=0,
            )
            z_97_san = torch.cat([z_c0, cap_c1["z_final"][:, :, -10:]], dim=2)
            san_da3 = estimate_so3_grad_da3(
                vae, da3_core, sanity_seed["img_rgb01"], z_97_san, traj_san["ext_canon"],
                grad_start_idx=25 - args.grad_latents, lambda_roll=args.lambda_roll, anchor_frame=56,
            )
            del z_c0, cap_c1, z_97_san
        g_norm_san = float(san_da3["g_tail"].float().norm().item())
        res_san = {
            "probe": probe_name,
            "mode": traj_san["mode"],
            "is_memory_rollout": bool(traj_san["is_memory_rollout"]),
            "tgt_pitch_deg": round(float(san_da3["tgt_pitch_deg"]), 4),
            "est_pitch_deg": round(float(san_da3["est_pitch_deg"]), 4),
            "tgt_yaw_deg": round(float(san_da3["tgt_yaw_deg"]), 4),
            "est_yaw_deg": round(float(san_da3["est_yaw_deg"]), 4),
            "est_roll_deg": round(float(san_da3["est_roll_deg"]), 4),
            "geodesic_loss": round(float(san_da3["geodesic_loss"]), 6),
            "roll_loss": round(float(san_da3["roll_loss"]), 6),
            "total_loss": round(float(san_da3["total_loss"]), 6),
            "g_tail_norm": round(g_norm_san, 5),
        }
        print(
            f"[{tag} | {probe_name}] pitch={res_san['est_pitch_deg']:+.2f}/tgt={res_san['tgt_pitch_deg']:+.2f} | "
            f"yaw={res_san['est_yaw_deg']:+.2f}/tgt={res_san['tgt_yaw_deg']:+.2f} | "
            f"roll={res_san['est_roll_deg']:+.2f} | geo={res_san['geodesic_loss']:.4f} | g_tail={res_san['g_tail_norm']:.4f}",
            flush=True,
        )
        del san_ms, san_kb, san_da3
        gc.collect()
        torch.cuda.empty_cache()
        return res_san

    step0_cache_path = out_dir / "eam_step0_probes.json"
    resume_state_path = out_dir / "eam_resume_state.pt"
    resume_state = None
    if args.auto_resume and resume_state_path.exists() and step0_cache_path.exists():
        resume_state = torch.load(str(resume_state_path), map_location="cpu", weights_only=False)
        ckpt_res = Path(resume_state["ckpt_path"])
        if ckpt_res.exists():
            load_geometric_adapters(adapters, ckpt_res)
            step0_probes = json.loads(step0_cache_path.read_text(encoding="utf-8"))
            print(
                f"[Resume] Loaded checkpoint step={resume_state['step']} from {ckpt_res} + cached Step-0 probes.",
                flush=True,
            )
        else:
            resume_state = None

    if resume_state is None:
        step0_probes = {name: run_sanity_probe("Step-0 Sanity Gate", name, tspec) for name, tspec in sanity_specs}
        if step0_probes["pitch_up_p60"]["est_pitch_deg"] * step0_probes["pitch_up_p60"]["tgt_pitch_deg"] <= 5.0:
            raise RuntimeError(f"Pitch-up sign mismatch in Step-0 sanity gate: {step0_probes['pitch_up_p60']}")
        if step0_probes["pitch_down_m60"]["est_pitch_deg"] * step0_probes["pitch_down_m60"]["tgt_pitch_deg"] <= 5.0:
            raise RuntimeError(f"Pitch-down sign mismatch in Step-0 sanity gate: {step0_probes['pitch_down_m60']}")
        if step0_probes["yaw_lr_p60"]["est_yaw_deg"] * step0_probes["yaw_lr_p60"]["tgt_yaw_deg"] <= 5.0:
            raise RuntimeError(f"Yaw+ sign mismatch in Step-0 sanity gate: {step0_probes['yaw_lr_p60']}")
        if step0_probes["yaw_lr_m75"]["est_yaw_deg"] * step0_probes["yaw_lr_m75"]["tgt_yaw_deg"] <= 5.0:
            raise RuntimeError(f"Yaw- sign mismatch in Step-0 sanity gate: {step0_probes['yaw_lr_m75']}")
        if step0_probes["mem_yaw_lr_rev75"]["est_yaw_deg"] * step0_probes["mem_yaw_lr_rev75"]["tgt_yaw_deg"] <= 5.0:
            raise RuntimeError(f"Clip-1 memory yaw sign mismatch in Step-0 sanity gate: {step0_probes['mem_yaw_lr_rev75']}")
        step0_cache_path.write_text(json.dumps(step0_probes, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    inj_params = [
        p
        for k, mod in adapters.items()
        if "cam_injector" in k
        for p in (mod.lora_A, mod.lora_B, mod.gain)
        if p.requires_grad
    ]
    inj_ids = {id(p) for p in inj_params}
    other_params = [p for p in trainable if id(p) not in inj_ids]
    param_groups: list[dict[str, Any]] = []
    if inj_params:
        param_groups.append({"params": inj_params, "lr": args.lr * args.cam_injector_lr_mult, "lr_mult": float(args.cam_injector_lr_mult)})
    if other_params:
        param_groups.append({"params": other_params, "lr": args.lr, "lr_mult": 1.0})
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, weight_decay=1e-4)
    log_path = out_dir / "train_eam_log.jsonl"
    if resume_state is not None:
        optimizer.load_state_dict(resume_state["optimizer"])
        rng.setstate(resume_state["py_rng_state"])
        schedule_plan = list(resume_state["schedule_plan"])
        mode_counts = dict(resume_state["mode_counts"])
        start_step = int(resume_state["step"]) + 1
        if log_path.exists():
            kept = [
                ln for ln in log_path.read_text(encoding="utf-8").splitlines()
                if ln.strip() and int(json.loads(ln)["step"]) < start_step
            ]
            log_path.write_text(("\n".join(kept) + "\n") if kept else "", encoding="utf-8")
        log_mode = "a"
    else:
        schedule_plan = build_stratified_schedule(args.steps, rng, mem_prob=args.mem_rollout_prob)
        mode_counts = {}
        start_step = 1
        log_mode = "w"
    t_train0 = time.time()

    with log_path.open(log_mode, encoding="utf-8") as log_f:
        for step in range(start_step, args.steps + 1):
            t_s0 = time.time()
            mode_req = schedule_plan[step - 1]
            cnt_this = mode_counts.get(mode_req, 0)
            mode_counts[mode_req] = cnt_this + 1
            # Cycle (flow_step, direction_sign) 1:1:1:1 within every mode
            s_idx = cnt_this % 2
            dir_balanced = 1.0 if ((cnt_this // 2) % 2 == 0) else -1.0

            # Warmup + cosine LR schedule
            if step <= args.warmup_steps and args.warmup_steps > 0:
                lr_mult = 0.2 + 0.8 * (float(step) / float(args.warmup_steps))
            else:
                denom = max(1, args.steps - args.warmup_steps)
                prog = min(1.0, float(step - args.warmup_steps) / float(denom))
                lr_mult = args.min_lr_ratio + 0.5 * (1.0 - args.min_lr_ratio) * (1.0 + math.cos(math.pi * prog))
            cur_lr = args.lr * lr_mult
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr * float(pg.get("lr_mult", 1.0))

            seed_item = cached_seeds[(step - 1) % len(cached_seeds)]
            if mode_req.startswith("mem_"):
                traj = sample_memory_clip_trajectory(
                    rng, mg3_repo, submode=mode_req, forced_dir=dir_balanced, fix_pitch_mouse_sign=args.fix_pitch_mouse_sign
                )
            else:
                traj = sample_synthetic_trajectory(
                    rng, mg3_repo, forced_mode=mode_req, forced_dir=dir_balanced, fix_pitch_mouse_sign=args.fix_pitch_mouse_sign
                )

            ms_all_t = torch.from_numpy(traj["ms"]).unsqueeze(0).to(device, torch.bfloat16)
            kb_all_t = torch.from_numpy(traj["kb"]).unsqueeze(0).to(device, torch.bfloat16)
            step_gen = torch.Generator(device=device).manual_seed(args.seed + step)

            da3_info: dict[str, Any] = {}
            target_delta_norm = 0.0
            mem_slots_str = "-"

            if not traj["is_memory_rollout"]:
                c_len = 1
                n_pred_lat = 15
                grad_start_local = n_pred_lat - args.grad_latents
                plucker_c0 = build_plucker_gpu(traj["ext_canon"])
                cap = rollout_first_clip_with_capture(
                    model, adapters, seed_item["img_cond"], plucker_c0, ms_all_t, kb_all_t, seed_item["cond"],
                    step_gen, sample_step_idx=s_idx, use_base_capture=True,
                )
                v_cur_f32 = cap["v_cur"].float()
                v_base_f32 = cap["v_base"].float()
                if not traj["is_anchor"]:
                    da3_info = estimate_so3_grad_da3(
                        vae, da3_core, seed_item["img_rgb01"], cap["z_final"], traj["ext_canon"],
                        grad_start_idx=grad_start_local, lambda_roll=args.lambda_roll, anchor_frame=0,
                    )
                    g_tail = da3_info.pop("g_tail")
                    g_norm = float(g_tail.float().norm().item())
                    if g_norm > args.grad_clip_norm and g_norm > 0:
                        g_tail = g_tail * (args.grad_clip_norm / g_norm)
                        g_norm = float(g_tail.float().norm().item())
                    err_rad = min(math.sqrt(2.0 * max(da3_info["geodesic_loss"], 0.0)), 1.0)
                    v_tail_norm = float(v_cur_f32[:, :, grad_start_local:].norm().item())
                    target_delta_norm = args.adjoint_eta * err_rad * v_tail_norm
                    delta_v_tail = g_tail.float() * (target_delta_norm / (g_norm + 1e-8))
                    v_target = v_cur_f32.clone()
                    v_target[:, :, grad_start_local:] += delta_v_tail
                else:
                    v_target = v_base_f32
                    g_norm = 0.0
                stage_b_kw = {
                    "x": cap["latents_in"],
                    "t": cap["ts"],
                    "context": seed_item["cond"],
                    "seq_len": 15 * 44 * 80 // 4,
                    "plucker_emb": plucker_c0,
                    "mouse_cond": ms_all_t,
                    "keyboard_cond": kb_all_t,
                    "predict_latent_idx": (0, 15),
                    "fa_version": "0",
                    "rope_mode": "absolute",
                }
            else:
                c_len = 4
                n_pred_lat = 14
                grad_start_local = n_pred_lat - args.grad_latents  # 11 -> global [22, 23, 24]
                plucker_c0 = build_plucker_gpu(traj["ext_canon"][:57])
                gen_c0 = torch.Generator(device=device).manual_seed(args.seed + 10000 + step)
                cap_c0 = rollout_first_clip_with_capture(
                    model, adapters, seed_item["img_cond"], plucker_c0, ms_all_t[:, :57], kb_all_t[:, :57],
                    seed_item["cond"], gen_c0, sample_step_idx=0, use_base_capture=False,
                )
                z_clip0 = cap_c0["z_final"]
                del plucker_c0, cap_c0
                cap = rollout_memory_clip_with_capture(
                    model, adapters, z_clip0, traj["ext_canon"], ms_all_t, kb_all_t, base_k,
                    seed_item["cond"], mg3_repo, step_gen, sample_step_idx=s_idx,
                )
                mem_slots_str = f"{cap['unique_slots']}:{cap['raw_latent_idx']}"
                z_97 = torch.cat([z_clip0, cap["z_final"][:, :, -10:]], dim=2)
                del z_clip0
                v_cur_f32 = cap["v_cur"].float()
                v_base_f32 = cap["v_base"].float()

                da3_info = estimate_so3_grad_da3(
                    vae, da3_core, seed_item["img_rgb01"], z_97, traj["ext_canon"],
                    grad_start_idx=25 - args.grad_latents, lambda_roll=args.lambda_roll, anchor_frame=56,
                )
                del z_97
                g_tail = da3_info.pop("g_tail")
                g_norm = float(g_tail.float().norm().item())
                if g_norm > args.grad_clip_norm and g_norm > 0:
                    g_tail = g_tail * (args.grad_clip_norm / g_norm)
                    g_norm = float(g_tail.float().norm().item())
                err_rad = min(math.sqrt(2.0 * max(da3_info["geodesic_loss"], 0.0)), 1.0)
                v_tail_norm = float(v_cur_f32[:, :, grad_start_local:].norm().item())
                target_delta_norm = args.adjoint_eta * err_rad * v_tail_norm
                delta_v_tail = g_tail.float() * (target_delta_norm / (g_norm + 1e-8))
                v_target = v_cur_f32.clone()
                v_target[:, :, grad_start_local:] += delta_v_tail
                stage_b_kw = {
                    "x": cap["latents_in"],
                    "t": cap["ts"],
                    **cap["cond_kw"],
                }

            gc.collect()
            torch.cuda.empty_cache()

            # Stage B: Tail-exclusive Adjoint Matching loss + step-balanced non-tail KL anchor
            kl_w = float(args.lambda_kl_step0 if s_idx == 0 else args.lambda_kl_step1)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v_theta = model(**stage_b_kw)
                if not traj["is_anchor"]:
                    loss_match = F.mse_loss(v_theta[:, :, grad_start_local:].float(), v_target[:, :, grad_start_local:])
                    loss_kl = F.mse_loss(v_theta[:, :, c_len:grad_start_local].float(), v_base_f32[:, :, c_len:grad_start_local])
                    loss_eam = loss_match + kl_w * loss_kl
                else:
                    loss_match = F.mse_loss(v_theta[:, :, c_len:].float(), v_base_f32[:, :, c_len:])
                    loss_kl = loss_match
                    loss_eam = loss_match

            if not math.isfinite(float(loss_eam.item())):
                raise RuntimeError(f"Non-finite loss_eam at step {step}: {loss_eam.item()}")

            loss_scale = float(args.fs1_loss_scale) if (s_idx == 1 and not traj["is_anchor"]) else 1.0
            (loss_eam * loss_scale).backward()
            grad_norm_total = float(torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0).item())
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            cam_gains = [float(m.gain.item()) for k, m in adapters.items() if "cam_" in k]
            mouse_gains = [float(m.gain.item()) for k, m in adapters.items() if "proj_mouse" in k]
            mean_cam_gain = float(np.mean(cam_gains)) if cam_gains else 1.0
            mean_mouse_gain = float(np.mean(mouse_gains)) if mouse_gains else 1.0
            rec = {
                "step": step,
                "mode": traj["mode"],
                "is_memory_rollout": bool(traj["is_memory_rollout"]),
                "flow_step": s_idx,
                "sigma": round(cap["sigma"], 4),
                "lr": round(cur_lr, 8),
                "kl_w": kl_w,
                "grad_start_local": grad_start_local,
                "loss_eam": round(float(loss_eam.item()), 6),
                "loss_match": round(float(loss_match.item()), 6),
                "loss_kl": round(float(loss_kl.item()), 6),
                "grad_norm_total": round(grad_norm_total, 5),
                "g_tail_norm": round(g_norm, 5),
                "target_delta_norm": round(float(target_delta_norm), 5),
                "mean_cam_gain": round(mean_cam_gain, 5),
                "mean_mouse_gain": round(mean_mouse_gain, 5),
                "mem_slots": mem_slots_str,
                "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / 1024**3, 3),
                "step_sec": round(time.time() - t_s0, 2),
                **da3_info,
            }
            log_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log_f.flush()

            if step == 1 or step % 5 == 0 or step == args.steps:
                p_str = (
                    f"p={rec.get('est_pitch_deg', 0):+.1f}/{rec.get('tgt_pitch_deg', 0):+.1f} "
                    f"y={rec.get('est_yaw_deg', 0):+.1f}/{rec.get('tgt_yaw_deg', 0):+.1f} r={rec.get('est_roll_deg', 0):+.1f}"
                    if da3_info else "anchor_reg"
                )
                print(
                    f"[Step {step:03d}/{args.steps}] {traj['mode']:16s} fs={s_idx} | "
                    f"match={rec['loss_match']:.5f} kl={rec['loss_kl']:.5f} gn={rec['grad_norm_total']:.4f} | "
                    f"{p_str} | cam_g={mean_cam_gain:.3f} | vram={rec['peak_vram_gb']:.2f}G | {rec['step_sec']:.1f}s",
                    flush=True,
                )

            if step % args.save_every == 0:
                step_ckpt = out_dir / f"mg3_geo_adjoint_step{step:03d}.safetensors"
                save_geometric_adapters(adapters, step_ckpt)
                tmp_res = out_dir / "eam_resume_state.pt.tmp"
                torch.save(
                    {
                        "step": step,
                        "ckpt_path": str(step_ckpt),
                        "optimizer": optimizer.state_dict(),
                        "py_rng_state": rng.getstate(),
                        "schedule_plan": schedule_plan,
                        "mode_counts": mode_counts,
                    },
                    str(tmp_res),
                )
                tmp_res.replace(resume_state_path)

            del cap, stage_b_kw, v_cur_f32, v_base_f32, v_theta, v_target, loss_eam, loss_match, loss_kl, ms_all_t, kb_all_t
            torch.cuda.empty_cache()

    final_ckpt = out_dir / "mg3_geo_adjoint.safetensors"
    save_geometric_adapters(adapters, final_ckpt)
    train_elapsed = time.time() - t_train0
    print(f"[Done] Saved final weights to {final_ckpt} in {train_elapsed:.1f}s", flush=True)

    del optimizer
    gc.collect()
    torch.cuda.empty_cache()
    post_probes = {name: run_sanity_probe("Post-Train Sanity Gate", name, tspec) for name, tspec in sanity_specs}
    for name in step0_probes:
        s0p, psp = step0_probes[name], post_probes[name]
        print(
            f"[Sanity Compare | {name}] pitch {s0p['est_pitch_deg']:+.2f}->{psp['est_pitch_deg']:+.2f} | "
            f"yaw {s0p['est_yaw_deg']:+.2f}->{psp['est_yaw_deg']:+.2f} | "
            f"roll {s0p['est_roll_deg']:+.2f}->{psp['est_roll_deg']:+.2f} | "
            f"geo {s0p['geodesic_loss']:.4f}->{psp['geodesic_loss']:.4f}",
            flush=True,
        )
    cmp_doc = {
        "steps": args.steps,
        "mouse_rank": args.mouse_rank,
        "num_adapters": len(adapters),
        "mem_rollout_prob": args.mem_rollout_prob,
        "fix_pitch_mouse_sign": bool(args.fix_pitch_mouse_sign),
        "elapsed_sec": round(float(train_elapsed), 2),
        "final_ckpt": str(final_ckpt),
        "step0_probes": step0_probes,
        "post_probes": post_probes,
    }
    (out_dir / "eam_sanity_compare.json").write_text(
        json.dumps(cmp_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="SO(3)-Guided Memory-Aware Efficient Adjoint Matching Trainer for Matrix-Game 3.0")
    p.add_argument("--mg3_repo_dir", type=str, default=str(DEFAULT_MG3_REPO))
    p.add_argument("--ckpt_dir", type=str, default=str(DEFAULT_CKPT_DIR))
    p.add_argument("--da3_src_dir", type=str, default=str(DEFAULT_DA3_SRC))
    p.add_argument("--dinov2_dir", type=str, default=str(DEFAULT_DINOV2_DIR))
    p.add_argument("--da3_weights_dir", type=str, default=str(DEFAULT_DA3_WEIGHTS))
    p.add_argument("--demo_images_dir", type=str, default=str(DEFAULT_MG3_REPO / "demo_images"))
    p.add_argument("--output_dir", type=str, default=str(REPO_ROOT / "outputs/eam"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--lr", type=float, default=1.8e-4)
    p.add_argument("--cam_injector_lr_mult", type=float, default=1.0)
    p.add_argument("--warmup_steps", type=int, default=5)
    p.add_argument("--min_lr_ratio", type=float, default=0.11)
    p.add_argument("--cam_rank", type=int, default=64)
    p.add_argument("--cam_alpha", type=float, default=64.0)
    p.add_argument("--mouse_rank", type=int, default=0, help="0 freezes ActionModule proj_mouse (Phase 1 proved optimal).")
    p.add_argument("--mouse_alpha", type=float, default=0.0)
    p.add_argument("--adjoint_eta", type=float, default=0.30)
    p.add_argument("--fs1_loss_scale", type=float, default=1.0, help="Multiply fs=1 loss before backward so AdamW variance does not damp fs=1 steps.")
    p.add_argument("--lambda_kl", type=float, default=0.05, help="Fallback KL weight for step1.")
    p.add_argument("--lambda_kl_step0", type=float, default=0.002)
    p.add_argument("--lambda_kl_step1", type=float, default=0.05)
    p.add_argument("--mem_rollout_prob", type=float, default=0.40)
    p.add_argument("--grad_clip_norm", type=float, default=2.0)
    p.add_argument("--lambda_roll", type=float, default=2.0)
    p.add_argument("--grad_latents", type=int, default=3, help="Number of causal tail latents retaining VAE grad (2=~29GB, 3=~35GB).")
    p.add_argument("--save_every", type=int, default=20)
    p.add_argument("--auto_resume", action="store_true", default=False)
    p.add_argument("--resume_from", type=str, default="")
    p.add_argument("--fix_pitch_mouse_sign", action="store_true", default=False)
    p.add_argument("--dry_run_cpu", action="store_true", default=False)
    return p


def main() -> int:
    args = build_parser().parse_args()
    if args.dry_run_cpu:
        run_cpu_dry_test(args)
        return 0
    train_eam(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
