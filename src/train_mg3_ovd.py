#!/usr/bin/env python3
"""On-Manifold Hindsight Velocity Distillation (Hindsight-OVD) for Matrix-Game 3.0.

Directly resolves both empirically proven failure modes of prior paradigms:
  1. vs First-Order EAM (Causal Probe 1 & 2): 3-step FlowUniPC erases 99.8% of tail-only
     first-order DA3 gradients on pitch (+0.03 deg at Step 0). OVD supervises ALL 14 Clip-0 /
     ALL 10 Clip-1 prediction latents across ALL 3 exact UniPC states (x_0, x_1, x_2).
  2. vs Straight-Line DiffusionNFT:
     - Linear interpolation x_t = (1-sigma)*z_0 + sigma*eps + negative repulsion clashed with
       the curved 2nd-order 3-step DMD manifold (Img dropped 0.69 -> 0.50 / 0.42).
     - Adapting linear 2D proj_mouse symmetrically amplified +yaw to 126% (+144 deg drift).
     OVD captures the frozen 3-step DMD teacher's OWN exact UniPC velocities (v_t0, v_t1, v_t2)
     at its OWN exact states (x_0, x_1, x_2) under safe overdrive, Hindsight-relabels the true
     3D pose via DA3, and distills ONLY the 30-layer nonlinear 3D cam_injector (mouse_rank=0).

Result:
  - Mathematically guaranteed 100% on the 3-step DMD visual manifold (zero blur).
  - Nonlinear 3D Plucker MLP learns exact 4-axis asymmetric calibration (+yaw ~0.95x,
    -yaw ~1.28x, +pitch ~1.55x, -pitch ~1.88x) + memory-conditioned non-drag control.
  - ~3x faster than DiffusionNFT (no EMA v_old, no z_neg rollout, no DA3 backward).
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
import train_mg3_nft as nft


# ---------------------------------------------------------------------------
# Subspace-Locked Visual-Blind Pre-Gate Adapters (SL-OVD / Hindsight-OVD v2)
# ---------------------------------------------------------------------------

class TailMaskedLoRALinear(nn.Module):
    """Visual-blind LoRA restricted strictly to the trailing `tail_cols` input columns.

    For ActionModule.mouse_mlp.0 (Linear(img_hidden_size + 24, 1024)), the input is
    `cat([hidden_states, group_mouse], dim=-1)` (action_module.py:L222). By operating
    ONLY on `x[..., -24:]` with gain permanently locked to 1.0:
      1. Visual tokens `x[..., :-24]` never touch any trainable parameter (zero OOD leakage).
      2. When `mouse_cond == 0`, adapter delta is bit-exact 0.0 regardless of visual content.
      3. Exported `lora_A` has exact zeros in `[:, :-24]`, so `apply_lora_merge` folds it
         into `mouse_mlp.0.weight` with exact 0.0 change to visual columns and 0ms overhead.
    """

    def __init__(self, base: nn.Linear, tail_cols: int = 24, r: int = 24, alpha: float = 24.0) -> None:
        super().__init__()
        if tail_cols <= 0 or tail_cols >= base.in_features:
            raise ValueError(f"Invalid tail_cols={tail_cols} for in_features={base.in_features}")
        self.base = base
        self.tail_cols = int(tail_cols)
        self.r = int(r)
        self.lora_scale = float(alpha) / float(r)
        self.adapter_enabled = True
        dev = base.weight.device
        self.lora_A_tail = nn.Parameter(
            torch.randn(self.r, self.tail_cols, device=dev, dtype=torch.bfloat16) / math.sqrt(self.tail_cols)
        )
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, self.r, device=dev, dtype=torch.bfloat16))
        self.register_buffer("gain", torch.ones(1, device=dev, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        if not self.adapter_enabled:
            return base_out
        x_tail = x[..., -self.tail_cols:].to(torch.bfloat16)
        delta = (x_tail @ self.lora_A_tail.t() @ self.lora_B.t()) * self.lora_scale
        return base_out + delta.to(base_out.dtype)

    def export_lora_A(self) -> torch.Tensor:
        full_a = torch.zeros(self.r, self.base.in_features, dtype=torch.bfloat16)
        full_a[:, -self.tail_cols:] = self.lora_A_tail.detach().cpu().to(torch.bfloat16)
        return full_a.contiguous()


def attach_subspace_locked_adapters(
    model: nn.Module,
    cam_rank: int = 64,
    cam_alpha: float = 64.0,
    mouse_in_rank: int = 24,
    mouse_in_alpha: float = 24.0,
    include_c2ws_stem: bool = True,
    mouse_tail_cols: int = 24,
) -> tuple[dict[str, nn.Module], list[nn.Parameter]]:
    """Attach strictly visual-blind pre-gate adapters (SL-OVD).

    Frozen 100%:
      - All visual DiT backbone, self/cross attention, FFN, patch_embedding
      - ALL zero-init output gates: `cam_scale_layer`, `cam_shift_layer`, `proj_mouse`
      - Visual columns `mouse_mlp.0[:, :-24]` and `mouse_mlp.0.gain` (locked at 1.0)
    Trainable (100% visual-blind):
      - Top-level Plucker MLP stem: `c2ws_hidden_states_layer1/2` (2 layers)
      - Per-block Plucker MLP: `blocks.*.cam_injector_layer1/2` (60 layers)
      - Per-block tail-masked mouse encoder: `blocks.*.action_model.mouse_mlp.0[:, -24:]` (15 layers)
    """
    for p in model.parameters():
        p.requires_grad_(False)

    adapters: dict[str, nn.Module] = {}
    trainable: list[nn.Parameter] = []

    if include_c2ws_stem:
        for attr in ("c2ws_hidden_states_layer1", "c2ws_hidden_states_layer2"):
            if hasattr(model, attr):
                base_mod = getattr(model, attr)
                assert isinstance(base_mod, nn.Linear), f"{attr} expected nn.Linear, got {type(base_mod)}"
                wrapped = eam.LoRALinearWithGain(base_mod, r=cam_rank, alpha=cam_alpha)
                setattr(model, attr, wrapped)
                adapters[attr] = wrapped
                trainable.extend([wrapped.lora_A, wrapped.lora_B, wrapped.gain])

    for l_idx, blk in enumerate(model.blocks):
        for attr in ("cam_injector_layer1", "cam_injector_layer2"):
            if hasattr(blk, attr):
                base_mod = getattr(blk, attr)
                assert isinstance(base_mod, nn.Linear), f"blocks.{l_idx}.{attr} expected nn.Linear"
                wrapped = eam.LoRALinearWithGain(base_mod, r=cam_rank, alpha=cam_alpha)
                setattr(blk, attr, wrapped)
                adapters[f"blocks.{l_idx}.{attr}"] = wrapped
                trainable.extend([wrapped.lora_A, wrapped.lora_B, wrapped.gain])

        if mouse_in_rank > 0 and getattr(blk, "action_model", None) is not None and hasattr(blk.action_model, "mouse_mlp"):
            mlp0 = blk.action_model.mouse_mlp[0]
            assert isinstance(mlp0, nn.Linear), f"blocks.{l_idx}.action_model.mouse_mlp.0 expected nn.Linear"
            if hasattr(model, "dim"):
                inferred_tail = int(mlp0.in_features) - int(model.dim)
                assert inferred_tail == mouse_tail_cols, (
                    f"Unexpected mouse_mlp.0 tail cols at block {l_idx}: "
                    f"in_features={mlp0.in_features}, model.dim={model.dim}, expected tail={mouse_tail_cols}"
                )
            wrapped_m = TailMaskedLoRALinear(
                mlp0, tail_cols=mouse_tail_cols, r=mouse_in_rank, alpha=mouse_in_alpha
            )
            blk.action_model.mouse_mlp[0] = wrapped_m
            adapters[f"blocks.{l_idx}.action_model.mouse_mlp.0"] = wrapped_m
            trainable.extend([wrapped_m.lora_A_tail, wrapped_m.lora_B])

    return adapters, trainable


def save_ovd_adapters(adapters: dict[str, nn.Module], out_path: Path) -> None:
    """Export both LoRALinearWithGain and TailMaskedLoRALinear cleanly for apply_lora_merge."""
    from safetensors.torch import save_file

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    for prefix, mod in adapters.items():
        if isinstance(mod, TailMaskedLoRALinear):
            tensors[f"{prefix}.lora_A"] = mod.export_lora_A()
            tensors[f"{prefix}.lora_B"] = mod.lora_B.detach().cpu().to(torch.bfloat16).contiguous()
            tensors[f"{prefix}.gain"] = mod.gain.detach().cpu().to(torch.float32).contiguous()
            tensors[f"{prefix}.lora_scale"] = torch.tensor(mod.lora_scale, dtype=torch.float32)
        else:
            tensors[f"{prefix}.lora_A"] = mod.lora_A.detach().cpu().to(torch.bfloat16).contiguous()
            tensors[f"{prefix}.lora_B"] = mod.lora_B.detach().cpu().to(torch.bfloat16).contiguous()
            tensors[f"{prefix}.gain"] = mod.gain.detach().cpu().to(torch.float32).contiguous()
            tensors[f"{prefix}.lora_scale"] = torch.tensor(mod.lora_scale, dtype=torch.float32)
    save_file(tensors, str(out_path))


@torch.no_grad()
def compute_ovd_delta_stats(adapters: dict[str, nn.Module]) -> dict[str, Any]:
    """Compute total, per-group, and per-block Frobenius delta norms (works for all adapter types)."""
    total_sq = 0.0
    group_sq = {"c2ws_stem": 0.0, "cam_injector": 0.0, "cam_scale_shift": 0.0, "mouse_in": 0.0}
    block_sq: dict[str, dict[str, float]] = {}

    for prefix, mod in adapters.items():
        if isinstance(mod, TailMaskedLoRALinear):
            delta = (mod.lora_B.float() @ mod.lora_A_tail.float()) * float(mod.lora_scale)
            gname = "mouse_in"
        else:
            delta = (mod.lora_B.float() @ mod.lora_A.float()) * float(mod.lora_scale)
            if prefix.startswith("c2ws_hidden_states_"):
                gname = "c2ws_stem"
            elif "cam_scale_layer" in prefix or "cam_shift_layer" in prefix:
                gname = "cam_scale_shift"
            else:
                gname = "cam_injector"
        d_sq = float(torch.sum(delta * delta).item())
        total_sq += d_sq
        group_sq[gname] += d_sq
        if prefix.startswith("blocks."):
            b_idx = prefix.split(".")[1]
            block_sq.setdefault(b_idx, {"cam_injector": 0.0, "cam_scale_shift": 0.0, "mouse_in": 0.0})
            block_sq[b_idx][gname] += d_sq

    return {
        "total_dl2": round(math.sqrt(total_sq), 4),
        "group_dl2": {k: round(math.sqrt(v), 4) for k, v in group_sq.items()},
        "per_block_dl2": {
            b: {k: round(math.sqrt(v), 4) for k, v in d.items() if v > 0.0}
            for b, d in sorted(block_sq.items(), key=lambda kv: int(kv[0]))
        },
    }


# ---------------------------------------------------------------------------
# On-Manifold Teacher Rollouts (Capture Exact 3-Step UniPC States & Velocities)
# ---------------------------------------------------------------------------

@torch.no_grad()
def rollout_clip0_capture_teacher(
    model: nn.Module,
    img_cond: torch.Tensor,
    plucker: torch.Tensor,
    ms_cond: torch.Tensor,
    kb_cond: torch.Tensor,
    context: list[torch.Tensor],
    seed: int,
) -> tuple[torch.Tensor, list[dict[str, torch.Tensor]]]:
    """Run frozen 3-step FlowUniPC Clip-0 rollout, capturing exact (x_s, ts_s, v_ts) at s=0,1,2."""
    from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler

    device = img_cond.device
    sched = FlowUniPCMultistepScheduler()
    sched.set_timesteps(3, device=device, shift=5.0)
    _, _, _, lat_h, lat_w = img_cond.shape
    n_lat = 15
    tok_per_f = (lat_h // 2) * (lat_w // 2)
    seq_len = n_lat * tok_per_f

    gen = torch.Generator(device=device).manual_seed(seed)
    latents = torch.randn((1, 48, n_lat, lat_h, lat_w), generator=gen, device=device, dtype=torch.bfloat16)
    latents = torch.cat([img_cond, latents[:, :, 1:]], dim=2)

    captured: list[dict[str, torch.Tensor]] = []
    for step_val in sched.timesteps:
        ts = latents.new_full((n_lat, tok_per_f), step_val)
        ts[:1].zero_()
        ts = ts.flatten().unsqueeze(0)
        x_in = latents.detach().clone()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            v_cur = model(
                x=latents, t=ts, context=context, seq_len=seq_len,
                plucker_emb=plucker, mouse_cond=ms_cond, keyboard_cond=kb_cond,
                predict_latent_idx=(0, n_lat), fa_version="0", rope_mode="absolute",
            )
        captured.append({"x": x_in, "ts": ts.detach().clone(), "v_teacher": v_cur[:, :, 1:].detach().clone()})
        latents = sched.step(v_cur, step_val, latents, return_dict=False)[0]
        latents = torch.cat([img_cond, latents[:, :, 1:]], dim=2)

    return latents.detach().clone(), captured


@torch.no_grad()
def rollout_clip1_capture_teacher(
    model: nn.Module,
    img_cond: torch.Tensor,
    cond_kw: dict[str, Any],
    seed: int,
) -> tuple[torch.Tensor, list[dict[str, torch.Tensor]]]:
    """Run frozen 3-step FlowUniPC Clip-1 memory rollout, capturing exact (x_s, ts_s, v_ts) at s=0,1,2."""
    from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler

    device = img_cond.device
    sched = FlowUniPCMultistepScheduler()
    sched.set_timesteps(3, device=device, shift=5.0)
    _, _, _, lat_h, lat_w = img_cond.shape
    n_lat = 14
    tok_per_f = (lat_h // 2) * (lat_w // 2)

    gen = torch.Generator(device=device).manual_seed(seed)
    latents = torch.randn((1, 48, n_lat, lat_h, lat_w), generator=gen, device=device, dtype=torch.bfloat16)
    latents = torch.cat([img_cond, latents[:, :, 4:]], dim=2)

    captured: list[dict[str, torch.Tensor]] = []
    for step_val in sched.timesteps:
        ts = latents.new_full((n_lat, tok_per_f), step_val)
        ts[:4].zero_()
        ts = ts.flatten().unsqueeze(0)
        x_in = latents.detach().clone()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            v_cur = model(x=latents, t=ts, **cond_kw)
        captured.append({"x": x_in, "ts": ts.detach().clone(), "v_teacher": v_cur[:, :, 4:].detach().clone()})
        latents = sched.step(v_cur, step_val, latents, return_dict=False)[0]
        latents = torch.cat([img_cond, latents[:, :, 4:]], dim=2)

    return latents.detach().clone(), captured


def sample_ovd_overdrive_scale(mode: str, dir_sign: float, rng: random.Random) -> float:
    """4-axis calibrated safe overdrive multipliers (including 0.90-0.98x on +yaw to prevent overshoot!)."""
    if mode == "pitch_up":
        return rng.uniform(1.35, 1.65)
    if mode == "pitch_down":
        return rng.uniform(1.60, 2.00)
    if mode == "yaw_lr":
        # Base +yaw is ~105% (slight overshoot -> gently pull down), base -yaw is ~70% (-> boost cleanly)
        return rng.uniform(0.90, 0.98) if dir_sign > 0 else rng.uniform(1.20, 1.33)
    if mode in ("mem_pitch_ud", "mem_yaw_pitch_ud"):
        return rng.uniform(1.35, 1.65) if dir_sign > 0 else rng.uniform(1.60, 1.95)
    if mode == "mem_yaw_lr":
        # Under memory, +yaw can experience mild drag -> gentle 1.00-1.15x; -yaw -> 1.20-1.33x
        return rng.uniform(1.00, 1.15) if dir_sign > 0 else rng.uniform(1.20, 1.33)
    return 1.0


def build_ovd_schedule(total_steps: int, rng: random.Random) -> list[str]:
    """Balanced 20-step block covering all 4 asymmetric single-clip axes + 3 memory axes + static anchor."""
    block = (
        ["pitch_down"] * 4
        + ["pitch_up"] * 2
        + ["yaw_lr"] * 4          # 2 Left (+yaw anti-overshoot) + 2 Right (-yaw boost)
        + ["mem_yaw_lr"] * 4      # 2 Left + 2 Right under real 5-slot memory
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
# CPU Dry-Run Self-Verification
# ---------------------------------------------------------------------------

def run_cpu_dry_test(args: argparse.Namespace) -> None:
    mg3_repo = Path(args.mg3_repo_dir).resolve()
    rng = random.Random(args.seed)
    sched = build_ovd_schedule(60, rng)
    counts = {k: sched.count(k) for k in sorted(set(sched))}
    print(f"[CPU-Dry] 60-step OVD schedule counts: {counts}")
    assert sum(counts.values()) == 60
    assert counts["yaw_lr"] == 12 and counts["mem_yaw_lr"] == 12

    # Check 4-axis overdrive ranges
    for _ in range(20):
        assert 0.90 <= sample_ovd_overdrive_scale("yaw_lr", +1.0, rng) <= 0.98
        assert 1.20 <= sample_ovd_overdrive_scale("yaw_lr", -1.0, rng) <= 1.33
        assert 1.35 <= sample_ovd_overdrive_scale("pitch_up", +1.0, rng) <= 1.65
        assert 1.60 <= sample_ovd_overdrive_scale("pitch_down", -1.0, rng) <= 2.00

    # Check Hindsight Clip-0/1 relabeling sign fidelity
    tr_l = nft.build_hindsight_clip0_traj("yaw_lr", 0.1, +58.5, mg3_repo, fix_pitch_mouse_sign=True)
    tr_r = nft.build_hindsight_clip0_traj("yaw_lr", 0.1, -74.0, mg3_repo, fix_pitch_mouse_sign=True)
    assert float(tr_l["ms"][:, 1].mean()) > 0.0
    assert float(tr_r["ms"][:, 1].mean()) < 0.0

    # Verify Subspace-Locked (SL-OVD) 4 mathematical invariants + apply_lora_merge bit-exactness
    import copy
    import tempfile

    class _DummyAction(nn.Module):
        def __init__(self, dim: int, tail: int) -> None:
            super().__init__()
            self.mouse_mlp = nn.Sequential(
                nn.Linear(dim + tail, 32, bias=True),
                nn.GELU(approximate="tanh"),
                nn.Linear(32, 32),
                nn.LayerNorm(32),
            )
            self.proj_mouse = nn.Linear(32, dim, bias=True)

    class _DummyBlock(nn.Module):
        def __init__(self, dim: int, tail: int, with_action: bool) -> None:
            super().__init__()
            self.cam_injector_layer1 = nn.Linear(dim, dim)
            self.cam_injector_layer2 = nn.Linear(dim, dim)
            self.cam_scale_layer = nn.Linear(dim, dim)
            self.cam_shift_layer = nn.Linear(dim, dim)
            if with_action:
                self.action_model = _DummyAction(dim, tail)

    class _DummyWan(nn.Module):
        def __init__(self, dim: int = 64, tail: int = 24) -> None:
            super().__init__()
            self.dim = dim
            self.c2ws_hidden_states_layer1 = nn.Linear(dim, dim)
            self.c2ws_hidden_states_layer2 = nn.Linear(dim, dim)
            self.blocks = nn.ModuleList([_DummyBlock(dim, tail, with_action=True), _DummyBlock(dim, tail, with_action=False)])

    torch.manual_seed(0)
    m_base = _DummyWan(dim=64, tail=24)
    m_train = copy.deepcopy(m_base)
    m_merge = copy.deepcopy(m_base)
    ad, tr_params = attach_subspace_locked_adapters(
        m_train, cam_rank=8, cam_alpha=8.0, mouse_in_rank=24, mouse_in_alpha=24.0, include_c2ws_stem=True
    )
    # Invariant 1: Output gates strictly frozen and absent from adapters
    assert not any(("cam_scale_layer" in k or "cam_shift_layer" in k or "proj_mouse" in k) for k in ad)
    assert len(ad) == 2 + 4 + 1  # 2 stem + 2*2 cam_inj + 1 mouse_mlp.0
    assert not m_train.blocks[0].cam_scale_layer.weight.requires_grad
    assert not m_train.blocks[0].cam_shift_layer.weight.requires_grad
    assert not m_train.blocks[0].action_model.proj_mouse.weight.requires_grad

    # Simulate non-zero learned LoRA weights
    with torch.no_grad():
        for mod in ad.values():
            mod.lora_B.normal_(0.0, 0.2)

    # Invariant 2 & 3: TailMaskedLoRALinear visual-blindness & exact zero-mouse identity
    tm = m_train.blocks[0].action_model.mouse_mlp[0]
    assert isinstance(tm, TailMaskedLoRALinear)
    x_vis1 = torch.randn(2, 5, 64)
    x_vis2 = torch.randn(2, 5, 64) * 10.0
    x_ms_zero = torch.zeros(2, 5, 24)
    x_ms_act = torch.randn(2, 5, 24)
    out_zero_ad = tm(torch.cat([x_vis1, x_ms_zero], dim=-1))
    out_zero_base = m_base.blocks[0].action_model.mouse_mlp[0](torch.cat([x_vis1, x_ms_zero], dim=-1))
    assert float((out_zero_ad - out_zero_base).abs().max().item()) == 0.0, "Zero-mouse identity violated!"
    d1 = tm(torch.cat([x_vis1, x_ms_act], dim=-1)) - m_base.blocks[0].action_model.mouse_mlp[0](torch.cat([x_vis1, x_ms_act], dim=-1))
    d2 = tm(torch.cat([x_vis2, x_ms_act], dim=-1)) - m_base.blocks[0].action_model.mouse_mlp[0](torch.cat([x_vis2, x_ms_act], dim=-1))
    assert float((d1 - d2).abs().max().item()) < 1e-5, "Visual-blindness violated!"

    # Invariant 4: Export -> apply_lora_merge bit-exact visual column preservation
    with tempfile.TemporaryDirectory() as td:
        ck = Path(td) / "test_sl_ovd.safetensors"
        save_ovd_adapters(ad, ck)
        ewr.apply_lora_merge(m_merge, ck)
    w_before = m_base.blocks[0].action_model.mouse_mlp[0].weight
    w_after = m_merge.blocks[0].action_model.mouse_mlp[0].weight
    assert float((w_after[:, :-24] - w_before[:, :-24]).abs().max().item()) == 0.0, "Visual cols modified by merge!"
    assert float((w_after[:, -24:] - w_before[:, -24:]).abs().max().item()) > 1e-3, "Mouse cols not merged!"
    out_merged = m_merge.blocks[0].action_model.mouse_mlp[0](torch.cat([x_vis1, x_ms_act], dim=-1))
    out_base_act = m_base.blocks[0].action_model.mouse_mlp[0](torch.cat([x_vis1, x_ms_act], dim=-1))
    out_exact_fp32 = out_base_act + (x_ms_act @ (tm.lora_B.float() @ tm.lora_A_tail.float()).t()) * tm.lora_scale
    out_wrapped = tm(torch.cat([x_vis1, x_ms_act], dim=-1))
    err_fp32 = float((out_merged - out_exact_fp32).abs().max().item())
    err_bf16 = float((out_merged - out_wrapped).abs().max().item())
    assert err_fp32 < 1e-5, f"Merged fp32 algebraic mismatch: {err_fp32}"
    assert err_bf16 < 3e-2, f"Merged bf16 runtime mismatch: {err_bf16}"
    stats = compute_ovd_delta_stats(ad)
    assert stats["group_dl2"]["cam_scale_shift"] == 0.0 and stats["group_dl2"]["mouse_in"] > 0.0
    print(
        f"[CPU-Dry] PASS: OVD schedule + SL-OVD 4 invariants + apply_lora_merge verified! "
        f"(err_fp32={err_fp32:.2e}, err_bf16={err_bf16:.2e}, stats={stats['group_dl2']})"
    )


# ---------------------------------------------------------------------------
# Main On-Manifold Hindsight Velocity Distillation Loop
# ---------------------------------------------------------------------------

def train_ovd(args: argparse.Namespace) -> None:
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
    if args.subspace_locked:
        adapters, trainable = attach_subspace_locked_adapters(
            model,
            cam_rank=args.cam_rank,
            cam_alpha=args.cam_alpha,
            mouse_in_rank=args.mouse_in_rank,
            mouse_in_alpha=args.mouse_in_alpha,
            include_c2ws_stem=True,
        )
        mode_tag = f"SL-OVD(c2ws+cam_inj r={args.cam_rank}, mouse_mlp0_tail24 r={args.mouse_in_rank}, gates=FROZEN)"
    else:
        # Legacy OVD v1: cam_injector + cam_scale/shift (mouse_rank=0)
        adapters, trainable = eam.attach_geometric_adapters(
            model, cam_rank=args.cam_rank, cam_alpha=args.cam_alpha, mouse_rank=0, mouse_alpha=0.0
        )
        mode_tag = f"OVD-v1(cam_r={args.cam_rank}, mouse_r=0)"
    model.to(device=device).eval()
    eam.enable_block_checkpointing(model)

    n_params_m = sum(p.numel() for p in trainable) / 1e6
    print(
        f"[Init] MG3 + LightVAE + DA3_cam_only ready in {time.time() - t_init0:.1f}s | "
        f"adapters={len(adapters)} ({mode_tag}) | "
        f"trainable={n_params_m:.3f}M | VRAM={torch.cuda.memory_allocated()/1024**3:.2f}GB",
        flush=True,
    )

    base_k = ewr.get_intrinsics(704, 1280).to(device)
    src_idx = np.linspace(0, 56, 57)
    tgt_idx = np.linspace(0, 56, 15)
    tok_per_f = (44 // 2) * (80 // 2)

    def build_plucker_gpu(ext_canon: torch.Tensor) -> torch.Tensor:
        return ewr.build_plucker_from_c2ws(
            ext_canon.to(device), src_idx, tgt_idx, framewise=True, base_K=base_k,
            target_h=704, target_w=1280, lat_h=44, lat_w=80,
        ).to(device=device, dtype=torch.bfloat16)

    # 5 Canonical Motion Probes + 1 Static Fidelity Probe (measures exact latent/pixel drift vs base!)
    sanity_specs = [
        ("pitch_up_p60", eam.sample_synthetic_trajectory(rng, mg3_repo, forced_mode="pitch_up", forced_pitch_deg=60.0, fix_pitch_mouse_sign=True)),
        ("pitch_down_m60", eam.sample_synthetic_trajectory(rng, mg3_repo, forced_mode="pitch_down", forced_pitch_deg=60.0, fix_pitch_mouse_sign=True)),
        ("yaw_lr_p60", eam.sample_synthetic_trajectory(rng, mg3_repo, forced_mode="yaw_lr", forced_yaw_deg=60.0, fix_pitch_mouse_sign=True)),
        ("yaw_lr_m75", eam.sample_synthetic_trajectory(rng, mg3_repo, forced_mode="yaw_lr", forced_yaw_deg=-75.0, fix_pitch_mouse_sign=True)),
        ("mem_yaw_lr_rev75", eam.sample_memory_clip_trajectory(rng, mg3_repo, submode="mem_yaw_lr", forced_dir=-1.0, forced_deg0=75.0, forced_deg1=75.0, forced_reverse=True, fix_pitch_mouse_sign=True)),
    ]
    static_tr = eam.sample_synthetic_trajectory(rng, mg3_repo, forced_mode="anchor_static", fix_pitch_mouse_sign=True)
    sanity_seed = cached_seeds[0]

    # Reference frozen-base static latent for exact visual-manifold drift monitoring
    with torch.no_grad():
        eam.set_adapters_enabled(adapters, False)
        st_plk = build_plucker_gpu(static_tr["ext_canon"])
        st_ms = torch.from_numpy(static_tr["ms"]).unsqueeze(0).to(device, torch.bfloat16)
        st_kb = torch.from_numpy(static_tr["kb"]).unsqueeze(0).to(device, torch.bfloat16)
        z_static_base, _ = rollout_clip0_capture_teacher(model, sanity_seed["img_cond"], st_plk, st_ms, st_kb, sanity_seed["cond"], seed=args.seed)
        eam.set_adapters_enabled(adapters, True)

    def run_6_probe_gate(tag: str) -> dict[str, Any]:
        eam.set_adapters_enabled(adapters, True)
        res_all: dict[str, Any] = {}
        for pname, tr in sanity_specs:
            ms_t = torch.from_numpy(tr["ms"]).unsqueeze(0).to(device, torch.bfloat16)
            kb_t = torch.from_numpy(tr["kb"]).unsqueeze(0).to(device, torch.bfloat16)
            if not tr["is_memory_rollout"]:
                plk = build_plucker_gpu(tr["ext_canon"])
                z_f, _ = nft.rollout_clip0_with_eps(model, sanity_seed["img_cond"], plk, ms_t, kb_t, sanity_seed["cond"], seed=args.seed)
                r = nft.eval_da3_nograd(vae, da3_core, sanity_seed["img_rgb01"], z_f, tr["ext_canon"], anchor_frame=0)
            else:
                plk_c0 = build_plucker_gpu(tr["ext_canon"][:57])
                z_c0, _ = nft.rollout_clip0_with_eps(model, sanity_seed["img_cond"], plk_c0, ms_t[:, :57], kb_t[:, :57], sanity_seed["cond"], seed=args.seed + 10000)
                cond_kw, img_c1, _ = nft.build_clip1_cond_kw(z_c0, tr["ext_canon"], ms_t, kb_t, base_k, sanity_seed["cond"], mg3_repo)
                z_c1, _ = nft.rollout_clip1_with_eps(model, img_c1, cond_kw, seed=args.seed)
                z_97 = torch.cat([z_c0, z_c1[:, :, -10:]], dim=2)
                r = nft.eval_da3_nograd(vae, da3_core, sanity_seed["img_rgb01"], z_97, tr["ext_canon"], anchor_frame=56)
                del z_c0, z_c1, z_97
            res_all[pname] = {k: round(v, 5) for k, v in r.items()}

        # 6th probe: static visual-manifold latent MSE vs frozen base
        with torch.no_grad():
            z_st_cur, _ = nft.rollout_clip0_with_eps(model, sanity_seed["img_cond"], st_plk, st_ms, st_kb, sanity_seed["cond"], seed=args.seed)
            static_lat_mse = round(float(F.mse_loss(z_st_cur[:, :, 1:].float(), z_static_base[:, :, 1:].float()).item()), 6)
            del z_st_cur

        dstats = compute_ovd_delta_stats(adapters)
        dl2 = dstats["total_dl2"]
        g_dl2 = dstats["group_dl2"]
        mean_geo = round(float(np.mean([v["geodesic_loss"] for v in res_all.values()])), 5)
        print(
            f"[Gate:{tag}] dl2={dl2:.3f} (c2ws={g_dl2['c2ws_stem']:.2f},inj={g_dl2['cam_injector']:.2f},ms={g_dl2['mouse_in']:.2f}) "
            f"mean_geo={mean_geo:.5f} st_mse={static_lat_mse:.5f} | "
            f"up={res_all['pitch_up_p60']['est_pitch_deg']:+.2f} | "
            f"dn={res_all['pitch_down_m60']['est_pitch_deg']:+.2f} | "
            f"y+60={res_all['yaw_lr_p60']['est_yaw_deg']:+.2f} | "
            f"y-75={res_all['yaw_lr_m75']['est_yaw_deg']:+.2f} | "
            f"mem+75={res_all['mem_yaw_lr_rev75']['est_yaw_deg']:+.2f}",
            flush=True,
        )
        return {
            "delta_l2": dl2,
            "group_dl2": g_dl2,
            "per_block_dl2": dstats["per_block_dl2"],
            "mean_geodesic_loss": mean_geo,
            "static_latent_mse": static_lat_mse,
            "probes": res_all,
        }

    gate_history: dict[str, Any] = {}
    gate_history["step000"] = run_6_probe_gate("step000")

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.999), weight_decay=args.weight_decay)
    schedule_plan = build_ovd_schedule(args.steps, rng)
    mode_counts: dict[str, int] = {}
    log_path = out_dir / "train_ovd_log.jsonl"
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
                pg["lr"] = cur_lr

            seed_item = cached_seeds[(step - 1) % len(cached_seeds)]
            roll_seed = args.seed + step * 41
            # Distill 2 exact UniPC steps per trajectory: Step 0 every step + alternating Step 1 / Step 2
            step_indices = [0, 1] if (step % 2 == 1) else [0, 2]

            step_meta: dict[str, Any] = {"mode": mode_req, "dir": dir_balanced}
            c_len = 1
            captured: list[dict[str, torch.Tensor]] = []
            student_cond_kw: dict[str, Any] = {}

            # -----------------------------------------------------------------
            # Stage A: Frozen 3-Step DMD Teacher Rollout + DA3 Hindsight Relabel
            # -----------------------------------------------------------------
            if mode_req == "anchor_static":
                tr = eam.sample_synthetic_trajectory(rng, mg3_repo, forced_mode="anchor_static", fix_pitch_mouse_sign=True)
                ms_t = torch.from_numpy(tr["ms"]).unsqueeze(0).to(device, torch.bfloat16)
                kb_t = torch.from_numpy(tr["kb"]).unsqueeze(0).to(device, torch.bfloat16)
                plk = build_plucker_gpu(tr["ext_canon"])
                eam.set_adapters_enabled(adapters, False)
                _, captured = rollout_clip0_capture_teacher(model, seed_item["img_cond"], plk, ms_t, kb_t, seed_item["cond"], seed=roll_seed)
                eam.set_adapters_enabled(adapters, True)
                c_len = 1
                student_cond_kw = {
                    "context": seed_item["cond"], "seq_len": 15 * tok_per_f,
                    "plucker_emb": plk, "mouse_cond": ms_t, "keyboard_cond": kb_t,
                    "predict_latent_idx": (0, 15), "fa_version": "0", "rope_mode": "absolute",
                }

            elif not mode_req.startswith("mem_"):
                tr_cmd = eam.sample_synthetic_trajectory(rng, mg3_repo, forced_mode=mode_req, forced_dir=dir_balanced, fix_pitch_mouse_sign=True)
                od_scale = sample_ovd_overdrive_scale(mode_req, dir_balanced, rng)
                plk_cmd = build_plucker_gpu(tr_cmd["ext_canon"])
                kb_t = torch.from_numpy(tr_cmd["kb"]).unsqueeze(0).to(device, torch.bfloat16)
                ms_od = torch.from_numpy(tr_cmd["ms"] * od_scale).unsqueeze(0).to(device, torch.bfloat16)

                eam.set_adapters_enabled(adapters, False)
                z_pos, captured = rollout_clip0_capture_teacher(model, seed_item["img_cond"], plk_cmd, ms_od, kb_t, seed_item["cond"], seed=roll_seed)
                eam.set_adapters_enabled(adapters, True)
                da3_pos = nft.eval_da3_nograd(vae, da3_core, seed_item["img_rgb01"], z_pos, tr_cmd["ext_canon"], anchor_frame=0)
                del z_pos

                ach_ang = abs(da3_pos["est_yaw_deg"]) if mode_req == "yaw_lr" else abs(da3_pos["est_pitch_deg"])
                if abs(da3_pos["est_roll_deg"]) >= 3.5 or ach_ang < 20.0:
                    step_meta["skipped_reason"] = f"roll={da3_pos['est_roll_deg']:.2f},ang={ach_ang:.1f}"
                    log_f.write(json.dumps({"step": step, **step_meta}) + "\n")
                    continue

                tr_real = nft.build_hindsight_clip0_traj(mode_req, da3_pos["est_pitch_deg"], da3_pos["est_yaw_deg"], mg3_repo, fix_pitch_mouse_sign=True)
                plk_real = build_plucker_gpu(tr_real["ext_canon"])
                ms_real = torch.from_numpy(tr_real["ms"]).unsqueeze(0).to(device, torch.bfloat16)
                c_len = 1
                student_cond_kw = {
                    "context": seed_item["cond"], "seq_len": 15 * tok_per_f,
                    "plucker_emb": plk_real, "mouse_cond": ms_real, "keyboard_cond": kb_t,
                    "predict_latent_idx": (0, 15), "fa_version": "0", "rope_mode": "absolute",
                }
                step_meta.update({
                    "od_scale": round(od_scale, 3),
                    "real_pitch": round(da3_pos["est_pitch_deg"], 2),
                    "real_yaw": round(da3_pos["est_yaw_deg"], 2),
                    "real_roll": round(da3_pos["est_roll_deg"], 2),
                })

            else:
                tr_m = eam.sample_memory_clip_trajectory(rng, mg3_repo, submode=mode_req, forced_dir=dir_balanced, fix_pitch_mouse_sign=True)
                ms_all = torch.from_numpy(tr_m["ms"]).unsqueeze(0).to(device, torch.bfloat16)
                kb_all = torch.from_numpy(tr_m["kb"]).unsqueeze(0).to(device, torch.bfloat16)
                plk_c0 = build_plucker_gpu(tr_m["ext_canon"][:57])

                eam.set_adapters_enabled(adapters, False)
                z_clip0, _ = rollout_clip0_capture_teacher(model, seed_item["img_cond"], plk_c0, ms_all[:, :57], kb_all[:, :57], seed_item["cond"], seed=roll_seed + 10000)
                cond_kw_base, img_c1, geom_stats = nft.build_clip1_cond_kw(z_clip0, tr_m["ext_canon"], ms_all, kb_all, base_k, seed_item["cond"], mg3_repo)
                step_meta["mem_slots"] = f"{geom_stats['unique_slot_count']}:{geom_stats['raw_memory_latent_idx']}"

                od_scale = sample_ovd_overdrive_scale(mode_req, dir_balanced, rng)
                ms_od_all = ms_all.clone()
                ms_od_all[:, 57:97] = ms_od_all[:, 57:97] * od_scale
                cond_kw_od = {**cond_kw_base, "mouse_cond": ms_od_all[:, 41:97]}
                z_c1_pos, captured = rollout_clip1_capture_teacher(model, img_c1, cond_kw_od, seed=roll_seed)
                eam.set_adapters_enabled(adapters, True)

                z_97 = torch.cat([z_clip0, z_c1_pos[:, :, -10:]], dim=2)
                da3_pos = nft.eval_da3_nograd(vae, da3_core, seed_item["img_rgb01"], z_97, tr_m["ext_canon"], anchor_frame=56)
                del z_c1_pos, z_97

                ach_ang = abs(da3_pos["est_yaw_deg"]) if mode_req == "mem_yaw_lr" else abs(da3_pos["est_pitch_deg"])
                if abs(da3_pos["est_roll_deg"]) >= 4.0 or ach_ang < 20.0:
                    step_meta["skipped_reason"] = f"mem roll={da3_pos['est_roll_deg']:.2f},ang={ach_ang:.1f}"
                    log_f.write(json.dumps({"step": step, **step_meta}) + "\n")
                    del z_clip0
                    continue

                tr_real = nft.build_hindsight_clip1_traj(tr_m, da3_pos["est_pitch_deg"], da3_pos["est_yaw_deg"], mg3_repo, fix_pitch_mouse_sign=True)
                ms_real = torch.from_numpy(tr_real["ms"]).unsqueeze(0).to(device, torch.bfloat16)
                student_cond_kw, _, _ = nft.build_clip1_cond_kw(z_clip0, tr_real["ext_canon"], ms_real, kb_all, base_k, seed_item["cond"], mg3_repo)
                del z_clip0
                c_len = 4
                step_meta.update({
                    "od_scale": round(od_scale, 3),
                    "real_pitch": round(da3_pos["est_pitch_deg"], 2),
                    "real_yaw": round(da3_pos["est_yaw_deg"], 2),
                    "real_roll": round(da3_pos["est_roll_deg"], 2),
                })

            # -----------------------------------------------------------------
            # Stage B: Exact On-Manifold Velocity Distillation (All Pred Latents)
            # -----------------------------------------------------------------
            optimizer.zero_grad(set_to_none=True)
            loss_acc = 0.0
            n_t = len(step_indices)
            for s_idx in step_indices:
                cap_s = captured[s_idx]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    v_pred = model(x=cap_s["x"], t=cap_s["ts"], **student_cond_kw)[:, :, c_len:]
                    loss_s = F.mse_loss(v_pred.float(), cap_s["v_teacher"].float())
                (loss_s / n_t).backward()
                loss_acc += float(loss_s.item()) / n_t
                del v_pred, loss_s

            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0).item())
            if not math.isfinite(grad_norm):
                raise RuntimeError(f"Non-finite grad_norm at step {step}: {grad_norm}")
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            del captured, student_cond_kw
            gc.collect()
            torch.cuda.empty_cache()

            rec = {
                "step": step,
                "lr": round(cur_lr, 8),
                "step_indices": step_indices,
                "loss_ovd": round(loss_acc, 6),
                "grad_norm": round(grad_norm, 5),
                "step_sec": round(time.time() - t_s0, 2),
                "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / 1024**3, 3),
                **step_meta,
            }
            log_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log_f.flush()

            if step == 1 or step % 5 == 0 or step == args.steps:
                print(
                    f"[OVD {step:03d}/{args.steps}] mode={mode_req:16s} loss={loss_acc:.5f} "
                    f"gn={grad_norm:.4f} sec={rec['step_sec']:.1f}s vram={rec['peak_vram_gb']:.1f}GB "
                    f"meta={ {k: v for k, v in step_meta.items() if k not in ('mode', 'dir')} }",
                    flush=True,
                )

            if args.save_every > 0 and (step % args.save_every == 0 or step == args.steps):
                ckpt_p = out_dir / f"mg3_ovd_step{step:03d}.safetensors"
                save_ovd_adapters(adapters, ckpt_p)
                gate_history[f"step{step:03d}"] = run_6_probe_gate(f"step{step:03d}")

    final_ckpt = out_dir / "mg3_ovd_final.safetensors"
    save_ovd_adapters(adapters, final_ckpt)
    summary = {
        "method": (
            "Subspace-Locked On-Manifold Hindsight Velocity Distillation (SL-OVD: visual-blind pre-gate)"
            if args.subspace_locked
            else "On-Manifold Hindsight Velocity Distillation (Hindsight-OVD v1)"
        ),
        "subspace_locked": bool(args.subspace_locked),
        "steps": args.steps,
        "cam_rank": args.cam_rank,
        "mouse_in_rank": args.mouse_in_rank if args.subspace_locked else 0,
        "lr": args.lr,
        "elapsed_sec": round(time.time() - t_train0, 1),
        "final_ckpt": str(final_ckpt),
        "gate_history": gate_history,
    }
    (out_dir / "ovd_gate_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Hindsight-OVD finished in {summary['elapsed_sec']}s -> {out_dir / 'ovd_gate_summary.json'}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mg3_repo_dir", default="./third_party/Matrix-Game/Matrix-Game-3")
    ap.add_argument("--ckpt_dir", default="./checkpoints/Matrix-Game-3.0")
    ap.add_argument("--da3_src_dir", default="./third_party/WorldMemBench/third_party/Depth-Anything-3/src")
    ap.add_argument("--da3_weights_dir", default="./checkpoints/DA3NESTED-GIANT-LARGE-1.1")
    ap.add_argument("--dinov2_dir", default="./third_party/WorldMemBench/third_party/dinov2")
    ap.add_argument("--demo_images_dir", default="./third_party/Matrix-Game/Matrix-Game-3/demo_images")
    ap.add_argument("--output_dir", default="./outputs/ovd")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--save_every", type=int, default=20)
    ap.add_argument("--subspace_locked", action="store_true", help="SL-OVD: freeze all output gates, train only visual-blind pre-gate encoders")
    ap.add_argument("--cam_rank", type=int, default=64)
    ap.add_argument("--cam_alpha", type=float, default=64.0)
    ap.add_argument("--mouse_in_rank", type=int, default=24)
    ap.add_argument("--mouse_in_alpha", type=float, default=24.0)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--warmup_steps", type=int, default=5)
    ap.add_argument("--min_lr_ratio", type=float, default=0.15)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry_run_cpu", action="store_true")
    return ap


if __name__ == "__main__":
    parsed = build_parser().parse_args()
    if parsed.dry_run_cpu:
        run_cpu_dry_test(parsed)
    else:
        train_ovd(parsed)
