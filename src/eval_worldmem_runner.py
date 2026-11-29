#!/usr/bin/env python3
"""Unified 497-frame long-horizon evaluation runner and internal memory diagnostic probe for Matrix-Game 3.0.

Supports:
- Strict held-out split protection (--unlock_blind_heldout required for heldout_locked).
- Single-process resident GPU execution without upstream exit() termination and with UMT5-XXL CPU offload.
- Memory selection strategies: original, block_nms, submodular_fov.
- Temporal RoPE indexing strategies: absolute, virtual_anchor.
- Pre-quantization LoRA folding (--lora_path) compatible with TorchAO Int8Linear.
- Clean raw RGB video export (without control-overlay graphics in scoring directories) and automatic
  WorldMemBench JSONL manifest generation.
- CPU geometry/noise/Plucker/manifest dry-run mode (--dry_run_cpu) and dual-run determinism verification
  (--verify_determinism).
"""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import hashlib
import json
import math
import random
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation, Slerp
import torch
import torch.nn.functional as F
from einops import rearrange


REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_MG3_REPO = REPO_ROOT / "repos" / "Matrix-Game" / "Matrix-Game-3"
_MG3_STAGE1_CACHE: dict[str, dict[str, Any]] = {}


def _import_mg3_stage1(mg3_repo_dir: Path | str = DEFAULT_MG3_REPO) -> dict[str, Any]:
    """Import patched upstream Matrix-Game-3 Stage 1 helpers as the single source of truth."""
    repo_path = str(Path(mg3_repo_dir).resolve())
    cached = _MG3_STAGE1_CACHE.get(repo_path)
    if cached is not None:
        return cached
    if repo_path not in sys.path:
        sys.path.insert(0, repo_path)

    from utils.cam_utils import (
        _project_in_view,
        _sample_frustum_points_world,
        align_frame_to_block,
        get_latent_idx,
        select_memory_idx_block_nms,
        select_memory_idx_fov,
        select_memory_idx_submodular_nms,
    )
    from utils.utils import compute_all_poses_from_actions

    try:
        from wan.modules.model import build_virtual_anchor_rope_idx
    except ImportError:
        def build_virtual_anchor_rope_idx(memory_latent_idx, predict_start_idx: int) -> list[int]:
            """Rank-preserving fallback when optional wan/diffusers deps are absent on local CPU."""
            vals = [int(v) for v in memory_latent_idx]
            m = len(vals)
            base = max(0, int(predict_start_idx) - m)
            order = sorted(range(m), key=lambda s: (vals[s], s))
            virt = [0] * m
            for rank, slot in enumerate(order):
                virt[slot] = base + rank
            return virt

    api = {
        "select_memory_idx_fov": select_memory_idx_fov,
        "select_memory_idx_block_nms": select_memory_idx_block_nms,
        "select_memory_idx_submodular_nms": select_memory_idx_submodular_nms,
        "get_latent_idx": get_latent_idx,
        "align_frame_to_block": align_frame_to_block,
        "_sample_frustum_points_world": _sample_frustum_points_world,
        "_project_in_view": _project_in_view,
        "compute_all_poses_from_actions": compute_all_poses_from_actions,
        "build_virtual_anchor_rope_idx": build_virtual_anchor_rope_idx,
    }
    _MG3_STAGE1_CACHE[repo_path] = api
    return api

WSAD_OFFSET = 12.35
DIAGONAL_OFFSET = 8.73
MOUSE_PITCH_SENSITIVITY = 15.0
MOUSE_YAW_SENSITIVITY = 15.0
MOUSE_THRESHOLD = 0.02


class AttrDict(dict):
    """Lightweight attribute-accessible dictionary replacement without external easydict dependency."""

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value


# ---------------------------------------------------------------------------
# Hashing, JSONL I/O & Held-Out Split Protection
# ---------------------------------------------------------------------------

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_tensor(tensor: torch.Tensor) -> str:
    arr = np.ascontiguousarray(tensor.detach().cpu().to(torch.float32).numpy())
    return sha256_bytes(arr.tobytes())


def sha256_array(arr: np.ndarray) -> str:
    return sha256_bytes(np.ascontiguousarray(arr).tobytes())


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"Expected JSON object at {path}:{line_no}")
        rows.append(obj)
    return rows


def enforce_heldout_guard(
    cases_jsonl: Path,
    rows: list[dict[str, Any]],
    unlock_blind_heldout: bool,
) -> None:
    """Block any read/execution on heldout_locked unless explicit Day-25 unlock flag is supplied."""
    name_upper = cases_jsonl.name.upper()
    locked_by_name = ("HELDOUT" in name_upper) or ("LOCKED" in name_upper)
    locked_rows = [
        r.get("uid", str(idx))
        for idx, r in enumerate(rows)
        if r.get("split") == "heldout_locked" or bool(r.get("locked_until"))
    ]
    if (locked_by_name or locked_rows) and not unlock_blind_heldout:
        detail = f"file={cases_jsonl.name}, locked_uids={locked_rows[:4]}"
        raise PermissionError(
            f"Access denied: heldout_locked split is protected for single-shot blind evaluation "
            f"({detail}). Pass --unlock_blind_heldout only for the authorized single-shot blind evaluation run."
        )


def resolve_case_path(base_dir: Path, rel_or_abs: str | None) -> Path | None:
    if not rel_or_abs:
        return None
    candidate = Path(rel_or_abs)
    if candidate.is_absolute():
        return candidate
    if (base_dir / candidate).exists():
        return (base_dir / candidate).resolve()
    if (REPO_ROOT / candidate).exists():
        return (REPO_ROOT / candidate).resolve()
    return (base_dir / candidate).resolve()


def get_git_commit(repo_dir: Path) -> str | None:
    if not repo_dir.exists():
        return None
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        return out.strip()
    except Exception:
        return None


# ---------------------------------------------------------------------------
# First-Frame Preprocessing & Pure-PyTorch Camera / Plucker Geometry
# ---------------------------------------------------------------------------

def preprocess_first_frame_tensor(
    pil_image: Image.Image,
    height: int = 704,
    width: int = 1280,
) -> torch.Tensor:
    """Replicate utils/utils.py:get_data image preprocessing in pure PyTorch without torchvision.

    Matches utils/transform.py:get_video_transform (aligned_factor=32, CenterCropResizeVideo with
    top_crop=False and bicubic antialias resize, scaled to [-1, 1]) -> shape [1, 3, 1, H, W].
    """
    align_factor = 32
    resize_h = round(height / align_factor) * align_factor
    resize_w = round(width / align_factor) * align_factor

    arr = np.asarray(pil_image.convert("RGB"), dtype=np.uint8).copy()
    clip = torch.from_numpy(arr).unsqueeze(0).permute(0, 3, 1, 2).float() / 255.0  # [1, 3, H0, W0]

    _, _, h0, w0 = clip.shape
    tr = resize_h / float(resize_w)
    if (h0 / float(w0)) > tr:
        new_h = int(w0 * tr)
        new_w = w0
    else:
        new_h = h0
        new_w = int(h0 / tr)
    i = int(round((h0 - new_h) / 2.0))
    j = int(round((w0 - new_w) / 2.0))
    cropped = clip[..., i: i + new_h, j: j + new_w]
    resized = F.interpolate(
        cropped,
        size=(resize_h, resize_w),
        mode="bicubic",
        align_corners=True,
        antialias=True,
    )
    normalized = 2.0 * resized - 1.0
    return normalized.transpose(0, 1).unsqueeze(0).contiguous()


def SE3_inverse(T: torch.Tensor) -> torch.Tensor:
    rot = T[:, :3, :3]
    trans = T[:, :3, 3:]
    r_inv = rot.transpose(-1, -2)
    t_inv = -torch.bmm(r_inv, trans)
    t_out = torch.eye(4, device=T.device, dtype=T.dtype)[None, :, :].repeat(T.shape[0], 1, 1)
    t_out[:, :3, :3] = r_inv
    t_out[:, :3, 3:] = t_inv
    return t_out


def canonicalize_c2w_to_cam0(extrinsics: torch.Tensor) -> torch.Tensor:
    """Transform camera-to-world extrinsics so frame 0 coincides with identity OpenCV cam0."""
    inv0 = SE3_inverse(extrinsics[0:1].float())
    canon = torch.matmul(inv0, extrinsics.float())
    canon[0] = torch.eye(4, device=canon.device, dtype=canon.dtype)
    return canon


def compute_relative_poses(
    c2ws_mat: torch.Tensor,
    framewise: bool = False,
    normalize_trans: bool = True,
) -> torch.Tensor:
    ref_w2cs = SE3_inverse(c2ws_mat[0:1])
    relative_poses = torch.matmul(ref_w2cs, c2ws_mat)
    relative_poses[0] = torch.eye(4, device=c2ws_mat.device, dtype=c2ws_mat.dtype)
    if framewise:
        relative_poses_fw = torch.bmm(SE3_inverse(relative_poses[:-1]), relative_poses[1:])
        relative_poses[1:] = relative_poses_fw
    if normalize_trans:
        translations = relative_poses[:, :3, 3]
        max_norm = torch.norm(translations, dim=-1).max()
        if max_norm > 0:
            relative_poses[:, :3, 3] = translations / max_norm
    return relative_poses


def interpolate_camera_poses(
    src_indices: np.ndarray,
    src_rot_mat: np.ndarray,
    src_trans_vec: np.ndarray,
    tgt_indices: np.ndarray,
) -> torch.Tensor:
    interp_trans = interp1d(
        src_indices,
        src_trans_vec,
        axis=0,
        kind="linear",
        bounds_error=False,
        fill_value="extrapolate",
    )
    trans_out = interp_trans(tgt_indices)
    src_quat = Rotation.from_matrix(src_rot_mat)
    quats = src_quat.as_quat().copy()
    for i in range(1, len(quats)):
        if np.dot(quats[i], quats[i - 1]) < 0:
            quats[i] = -quats[i]
    slerp_fn = Slerp(src_indices, Rotation.from_quat(quats))
    clamped_tgt = np.clip(tgt_indices, src_indices[0], src_indices[-1])
    rot_out = slerp_fn(clamped_tgt).as_matrix()

    poses = np.zeros((len(tgt_indices), 4, 4), dtype=np.float32)
    poses[:, :3, :3] = rot_out
    poses[:, :3, 3] = trans_out
    poses[:, 3, 3] = 1.0
    return torch.from_numpy(poses).float()


def interpolate_camera_poses_handedness(
    src_indices: np.ndarray,
    src_rot_mat: np.ndarray,
    src_trans_vec: np.ndarray,
    tgt_indices: np.ndarray,
) -> torch.Tensor:
    dets = np.linalg.det(src_rot_mat)
    flip_handedness = dets.size > 0 and float(np.median(dets)) < 0.0
    flip_mat = np.diag([1.0, 1.0, -1.0]).astype(src_rot_mat.dtype)
    if flip_handedness:
        src_rot_mat = src_rot_mat @ flip_mat
    c2ws = interpolate_camera_poses(src_indices, src_rot_mat, src_trans_vec, tgt_indices)
    if flip_handedness:
        flip_t = torch.from_numpy(flip_mat).to(c2ws.device, dtype=c2ws.dtype)
        c2ws[:, :3, :3] = c2ws[:, :3, :3] @ flip_t
    return c2ws


def get_intrinsics(height: int, width: int) -> torch.Tensor:
    fov_rad = np.deg2rad(90.0)
    fx = width / (2.0 * np.tan(fov_rad / 2.0))
    fy = height / (2.0 * np.tan(fov_rad / 2.0))
    return torch.tensor([fx, fy, width / 2.0, height / 2.0], dtype=torch.float32)


def get_plucker_embeddings(
    c2ws_mat: torch.Tensor,
    Ks: torch.Tensor,
    height: int,
    width: int,
) -> torch.Tensor:
    n_frames = c2ws_mat.shape[0]
    x_range = torch.arange(width, device=c2ws_mat.device, dtype=c2ws_mat.dtype)
    y_range = torch.arange(height, device=c2ws_mat.device, dtype=c2ws_mat.dtype)
    grid_y, grid_x = torch.meshgrid(y_range, x_range, indexing="ij")
    grid_xy = (torch.stack([grid_x, grid_y], dim=-1).view([-1, 2]) + 0.5)[None, ...].repeat(n_frames, 1, 1)

    fx, fy, cx, cy = Ks.chunk(4, dim=-1)
    i = grid_xy[..., 0]
    j = grid_xy[..., 1]
    zs = torch.ones_like(i)
    xs = (i - cx) / fx * zs
    ys = (j - cy) / fy * zs
    directions = torch.stack([xs, ys, zs], dim=-1)
    directions = directions / directions.norm(dim=-1, keepdim=True)

    rays_d = directions @ c2ws_mat[:, :3, :3].transpose(-1, -2)
    rays_o = c2ws_mat[:, :3, 3][:, None, :].expand_as(rays_d)
    return torch.cat([rays_o, rays_d], dim=-1).view([n_frames, height, width, 6])


def build_plucker_from_c2ws(
    c2ws_seq: torch.Tensor,
    src_indices: np.ndarray,
    tgt_indices: np.ndarray,
    framewise: bool,
    base_K: torch.Tensor,
    target_h: int,
    target_w: int,
    lat_h: int,
    lat_w: int,
) -> torch.Tensor:
    device = c2ws_seq.device
    c2ws_np = c2ws_seq.detach().cpu().numpy()
    c2ws_infer = interpolate_camera_poses_handedness(
        src_indices=src_indices,
        src_rot_mat=c2ws_np[:, :3, :3],
        src_trans_vec=c2ws_np[:, :3, 3],
        tgt_indices=tgt_indices,
    ).to(device=device)
    c2ws_infer = compute_relative_poses(c2ws_infer, framewise=framewise)
    ks = base_K.to(c2ws_infer.device, dtype=c2ws_infer.dtype).repeat(c2ws_infer.shape[0], 1)
    plucker = get_plucker_embeddings(c2ws_infer, ks, target_h, target_w)
    c1 = target_h // lat_h
    c2 = target_w // lat_w
    plucker = rearrange(plucker, "f (h c1) (w c2) c -> (f h w) (c c1 c2)", c1=c1, c2=c2)[None, ...]
    return rearrange(plucker, "b (f h w) c -> b c f h w", f=len(tgt_indices), h=lat_h, w=lat_w)


def build_plucker_from_pose(
    c2ws_pose: torch.Tensor,
    base_K: torch.Tensor,
    target_h: int,
    target_w: int,
    lat_h: int,
    lat_w: int,
) -> torch.Tensor:
    ks = base_K.to(c2ws_pose.device, dtype=c2ws_pose.dtype).repeat(c2ws_pose.shape[0], 1)
    plucker = get_plucker_embeddings(c2ws_pose, ks, target_h, target_w)
    c1 = target_h // lat_h
    c2 = target_w // lat_w
    plucker = rearrange(plucker, "f (h c1) (w c2) c -> (f h w) (c c1 c2)", c1=c1, c2=c2)[None, ...]
    return rearrange(plucker, "b (f h w) c -> b c f h w", f=c2ws_pose.shape[0], h=lat_h, w=lat_w)


def compute_clip_trans_scale(
    c2ws_chunk: torch.Tensor,
    src_indices: np.ndarray,
    tgt_indices: np.ndarray,
) -> float:
    """Measure framewise max translation magnitude within the current clip for scale-consistent memory Pluckers."""
    c2ws_np = c2ws_chunk.detach().cpu().numpy()
    c2ws_interp = interpolate_camera_poses_handedness(
        src_indices=src_indices,
        src_rot_mat=c2ws_np[:, :3, :3],
        src_trans_vec=c2ws_np[:, :3, 3],
        tgt_indices=tgt_indices,
    )
    rel_clip_raw = compute_relative_poses(c2ws_interp, framewise=True, normalize_trans=False)
    return float(torch.norm(rel_clip_raw[:, :3, 3], dim=-1).max().item())


def compute_memory_relative_pose(
    ref_pose: torch.Tensor,
    mem_pose: torch.Tensor,
    clip_t_scale: float,
    fix_scale: bool,
) -> torch.Tensor:
    """Compute memory-to-reference relative pose, preserving bounded log-scaled distance when fix_scale is True."""
    rel_pair = torch.cat([ref_pose, mem_pose], dim=0)
    if not fix_scale:
        return compute_relative_poses(rel_pair, framewise=False)[1:2]
    rel_pose = compute_relative_poses(rel_pair, framewise=False, normalize_trans=False)[1:2]
    if clip_t_scale > 1e-5:
        d_rel = float(torch.norm(rel_pose[0, :3, 3]).item())
        if d_rel > 1e-6:
            rel_pose[0, :3, 3] = rel_pose[0, :3, 3] * (math.log1p(d_rel / clip_t_scale) / d_rel)
    return rel_pose


def compute_all_poses_from_actions(
    keyboard_conditions: np.ndarray,
    mouse_conditions: np.ndarray,
    pitch_clamp_deg: float | None = None,
    mg3_repo_dir: Path | str = DEFAULT_MG3_REPO,
) -> np.ndarray:
    """Delegate pose integration directly to patched upstream utils/utils.py."""
    stage1 = _import_mg3_stage1(mg3_repo_dir)
    return stage1["compute_all_poses_from_actions"](
        keyboard_conditions,
        mouse_conditions,
        pitch_clamp_deg=pitch_clamp_deg,
    )


def get_extrinsics_from_euler(video_rotation: np.ndarray, video_position: np.ndarray) -> torch.Tensor:
    extrinsics_list = []
    for idx in range(len(video_rotation)):
        roll, pitch, yaw = np.radians(video_rotation[idx])
        rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
        ry = np.array([[np.cos(pitch), 0, np.sin(pitch)], [0, 1, 0], [-np.sin(pitch), 0, np.cos(pitch)]])
        rx = np.array([[1, 0, 0], [0, np.cos(roll), -np.sin(roll)], [0, np.sin(roll), np.cos(roll)]])
        mat = np.eye(4, dtype=np.float64)
        mat[:3, :3] = rz @ ry @ rx
        mat[:3, 3] = video_position[idx]
        extrinsics_list.append(mat)
    r_init = np.array([[0, 0, 1], [1, 0, 0], [0, -1, 0]], dtype=np.float64)
    ext = torch.from_numpy(np.asarray(extrinsics_list, dtype=np.float64))
    ext[:, :3, :3] = ext[:, :3, :3] @ torch.from_numpy(r_init)
    ext[:, :3, 3] = ext[:, :3, 3] * 0.01
    return ext.float()


def load_case_conditions_and_extrinsics(
    case_row: dict[str, Any],
    cases_base_dir: Path,
    num_frames: int,
    pose_source: str,
    pitch_clamp_deg: float | None,
    mg3_repo_dir: Path | str = DEFAULT_MG3_REPO,
) -> tuple[np.ndarray, np.ndarray, torch.Tensor]:
    """Load 497-frame keyboard/mouse actions and canonicalized OpenCV cam0 c2w extrinsics."""
    kb_path = resolve_case_path(cases_base_dir, case_row["keyboard_conditions"])
    ms_path = resolve_case_path(cases_base_dir, case_row["mouse_conditions"])
    poses_path = resolve_case_path(cases_base_dir, case_row.get("poses"))

    kb = np.load(kb_path, allow_pickle=False)[:num_frames].astype(np.float32)
    ms = np.load(ms_path, allow_pickle=False)[:num_frames].astype(np.float32)

    if pose_source == "poses_npy" and poses_path is not None and poses_path.is_file():
        poses_raw = np.load(poses_path, allow_pickle=False)[:num_frames].astype(np.float32)
        ext = torch.from_numpy(poses_raw)
    else:
        ap = compute_all_poses_from_actions(
            kb,
            ms,
            pitch_clamp_deg=pitch_clamp_deg,
            mg3_repo_dir=mg3_repo_dir,
        )
        rot = np.concatenate([np.zeros((len(ap), 1), dtype=np.float32), ap[:, 3:5]], axis=1)
        ext = get_extrinsics_from_euler(rot, ap[:, :3])

    ext_canon = canonicalize_c2w_to_cam0(ext)
    return kb, ms, ext_canon


# ---------------------------------------------------------------------------
# Memory Selection Modes & Virtual Anchor RoPE Mapping (Delegated to Upstream)
# ---------------------------------------------------------------------------

def get_latent_idx(frame_idx: int, mg3_repo_dir: Path | str = DEFAULT_MG3_REPO) -> int:
    return _import_mg3_stage1(mg3_repo_dir)["get_latent_idx"](frame_idx)


def align_frame_to_block(frame_idx: int, mg3_repo_dir: Path | str = DEFAULT_MG3_REPO) -> int:
    return _import_mg3_stage1(mg3_repo_dir)["align_frame_to_block"](frame_idx)


def select_memory_indices(
    memory_mode: str,
    extrinsics_all: torch.Tensor,
    current_start_frame_idx: int,
    selected_index_base: list[int],
    pitch_cos_min: float = 0.75,
    nms_block_radius: int = 1,
    mg3_repo_dir: Path | str = DEFAULT_MG3_REPO,
) -> tuple[list[int], list[float]]:
    stage1 = _import_mg3_stage1(mg3_repo_dir)
    selected, conf = stage1["select_memory_idx_fov"](
        extrinsics_all,
        current_start_frame_idx,
        selected_index_base,
        return_confidence=True,
        use_gpu=True,
        memory_mode=memory_mode,
        sink_frame_idx=4,
        pitch_cos_min=pitch_cos_min,
        nms_block_radius=nms_block_radius,
    )
    if memory_mode == "original" and current_start_frame_idx > 1 and selected:
        selected[-1] = min(4, current_start_frame_idx - 1)
    return selected, conf


def build_virtual_anchor_rope_idx(
    latent_idx: list[int],
    latent_start_idx: int,
    mg3_repo_dir: Path | str = DEFAULT_MG3_REPO,
) -> list[int]:
    """Delegate rank-preserving virtual RoPE mapping directly to wan/modules/model.py."""
    return _import_mg3_stage1(mg3_repo_dir)["build_virtual_anchor_rope_idx"](latent_idx, latent_start_idx)


def evaluate_selection_geometry(
    extrinsics_all: torch.Tensor,
    selected_index: list[int],
    selected_index_base: list[int],
    current_start_frame_idx: int,
    mg3_repo_dir: Path | str = DEFAULT_MG3_REPO,
) -> dict[str, Any]:
    """Compute true 4:1 latent-block slot uniqueness and joint 3D frustum coverage."""
    stage1 = _import_mg3_stage1(mg3_repo_dir)
    extrinsics_t = extrinsics_all.float()
    device = extrinsics_t.device
    raw_blocks = [stage1["get_latent_idx"](idx) for idx in selected_index]
    unique_count = len(set(raw_blocks))
    unique_ratio = float(unique_count) / max(len(raw_blocks), 1)

    max_hist = current_start_frame_idx - 1
    rep_frames = [min(stage1["align_frame_to_block"](idx) + 3, max_hist) for idx in selected_index]
    rep_t = torch.tensor(rep_frames, device=device, dtype=torch.long)

    q_t = torch.tensor([int(i) for i in selected_index_base[:4]], device=device, dtype=torch.long)
    pts_q_world, fx, fy = stage1["_sample_frustum_points_world"](extrinsics_t[q_t])
    pts_flat = pts_q_world.reshape(-1, 3)

    cond_idx = min(current_start_frame_idx, extrinsics_t.shape[0] - 1)
    eval_t = torch.cat([rep_t, torch.tensor([cond_idx], device=device, dtype=torch.long)])
    r_e = extrinsics_t[eval_t, :3, :3]
    t_e = extrinsics_t[eval_t, :3, 3:4]
    r_inv = r_e.transpose(1, 2)
    t_inv = -torch.bmm(r_inv, t_e)

    in_view = stage1["_project_in_view"](r_inv, t_inv, pts_flat, fx, fy)
    mem_union = in_view[: len(selected_index)].any(dim=0)
    cond_vis = in_view[len(selected_index)]
    novel_mask = ~cond_vis

    union_cov_pct = float(mem_union.float().mean().item()) * 100.0
    if bool(novel_mask.any().item()):
        novel_cov_pct = float((mem_union & novel_mask).float().sum().item() / novel_mask.float().sum().item()) * 100.0
    else:
        novel_cov_pct = union_cov_pct

    return {
        "raw_memory_latent_idx": raw_blocks,
        "unique_slot_count": unique_count,
        "unique_slot_ratio": round(unique_ratio, 6),
        "union_frustum_coverage_pct": round(union_cov_pct, 4),
        "novel_frustum_coverage_pct": round(novel_cov_pct, 4),
    }


# ---------------------------------------------------------------------------
# Pre-INT8 LoRA Weight Merging & Flash SDPA Bridge
# ---------------------------------------------------------------------------

def _load_state_dict_any(lora_path: Path) -> dict[str, torch.Tensor]:
    if lora_path.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file
        return load_file(str(lora_path), device="cpu")
    loaded = torch.load(str(lora_path), map_location="cpu", weights_only=True)
    if isinstance(loaded, dict) and "state_dict" in loaded and isinstance(loaded["state_dict"], dict):
        return loaded["state_dict"]
    if isinstance(loaded, dict):
        return loaded
    raise ValueError(f"Unsupported LoRA checkpoint container at {lora_path}")


def _resolve_target_module(named_modules: dict[str, torch.nn.Module], prefix: str) -> tuple[str, torch.nn.Module] | tuple[None, None]:
    candidates = [prefix]
    for strip_head in ("base_model.model.", "diffusion_model.", "model.", "transformer."):
        if prefix.startswith(strip_head):
            candidates.append(prefix[len(strip_head):])
    # Convert PEFT/diffusers '.base_layer' or default adapters if present
    expanded = []
    for c in candidates:
        expanded.append(c)
        if ".default" in c:
            expanded.append(c.replace(".default", ""))
    for cand in expanded:
        mod = named_modules.get(cand)
        if mod is not None and hasattr(mod, "weight"):
            return cand, mod
    return None, None


def apply_lora_merge(
    model: torch.nn.Module,
    lora_path: Path,
    lora_alpha: float = 16.0,
    default_lora_rank: int = 16,
) -> dict[str, Any]:
    """Fold LoRA (lora_B @ lora_A) * (alpha / r) into base weights prior to INT8 quantization."""
    state = _load_state_dict_any(lora_path)
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for key, val in state.items():
        if ".lora_A." in key:
            prefix = key.split(".lora_A.", 1)[0]
            pairs.setdefault(prefix, {})["A"] = val
        elif key.endswith(".lora_A"):
            prefix = key[:-len(".lora_A")]
            pairs.setdefault(prefix, {})["A"] = val
        elif ".lora_B." in key:
            prefix = key.split(".lora_B.", 1)[0]
            pairs.setdefault(prefix, {})["B"] = val
        elif key.endswith(".lora_B"):
            prefix = key[:-len(".lora_B")]
            pairs.setdefault(prefix, {})["B"] = val
        elif ".lora_down." in key:
            prefix = key.split(".lora_down.", 1)[0]
            pairs.setdefault(prefix, {})["A"] = val
        elif ".lora_up." in key:
            prefix = key.split(".lora_up.", 1)[0]
            pairs.setdefault(prefix, {})["B"] = val
        elif key.endswith(".gain"):
            prefix = key[:-len(".gain")]
            pairs.setdefault(prefix, {})["gain"] = val
        elif key.endswith(".lora_scale"):
            prefix = key[:-len(".lora_scale")]
            pairs.setdefault(prefix, {})["scale"] = val

    named_modules = dict(model.named_modules())
    merged_layers: list[str] = []
    total_delta_l2_sq = 0.0
    for prefix in sorted(pairs.keys()):
        ab = pairs[prefix]
        if "A" not in ab or "B" not in ab:
            raise ValueError(f"Incomplete LoRA pair for prefix {prefix}: keys={list(ab.keys())}")
        mod_name, module = _resolve_target_module(named_modules, prefix)
        if module is None:
            raise KeyError(f"Cannot map LoRA prefix '{prefix}' to any weighted module in model.")
        lora_a = ab["A"].to(device=module.weight.device, dtype=torch.float32)
        lora_b = ab["B"].to(device=module.weight.device, dtype=torch.float32)
        rank = int(lora_a.shape[0]) if lora_a.shape[0] > 0 else int(default_lora_rank)
        scale = float(ab["scale"].item()) if "scale" in ab else (float(lora_alpha) / float(rank))
        gain = float(ab["gain"].item()) if "gain" in ab else 1.0
        delta = (lora_b @ lora_a) * scale
        if delta.shape != module.weight.shape:
            raise ValueError(
                f"Shape mismatch merging LoRA '{mod_name}': delta={tuple(delta.shape)} vs weight={tuple(module.weight.shape)}"
            )
        with torch.no_grad():
            module.weight.data.copy_((module.weight.data.float() * gain + delta).to(module.weight.dtype))
            if gain != 1.0 and module.bias is not None:
                module.bias.data.copy_((module.bias.data.float() * gain).to(module.bias.dtype))
        total_delta_l2_sq += float(torch.sum(delta * delta).item())
        merged_layers.append(mod_name)

    return {
        "lora_path": str(lora_path),
        "lora_alpha": float(lora_alpha),
        "num_merged_layers": len(merged_layers),
        "total_delta_l2": round(math.sqrt(total_delta_l2_sq), 6),
        "sample_merged_layers": merged_layers[:8],
    }


def install_flash_sdpa_bridge() -> None:
    """Install q_lens/k_lens-sliced PyTorch native Flash SDPA bridge when flash_attn is absent."""
    import wan.modules as wan_mods
    import wan.modules.attention as attn_mod
    import wan.modules.model as model_mod

    if getattr(attn_mod, "_WM_SDPA_PATCHED", False):
        return
    orig_flash_attention = attn_mod.flash_attention

    def patched_flash_attention(
        q,
        k,
        v,
        q_lens=None,
        k_lens=None,
        dropout_p=0.0,
        softmax_scale=None,
        q_scale=None,
        causal=False,
        window_size=(-1, -1),
        deterministic=False,
        dtype=torch.bfloat16,
        version=None,
    ):
        if version == "0" or not (attn_mod.FLASH_ATTN_2_AVAILABLE or attn_mod.FLASH_ATTN_3_AVAILABLE):
            b, lq, _lk = q.size(0), q.size(1), k.size(1)

            def _half(x):
                return x if x.dtype in (torch.float16, torch.bfloat16) else x.to(dtype)

            q_s, k_s, v_s = _half(q), _half(k), _half(v)
            if q_scale is not None:
                q_s = q_s * q_scale
            if b == 1:
                if q_lens is not None and int(q_lens[0]) < lq:
                    q_s = q_s[:, : int(q_lens[0])]
                if k_lens is not None and int(k_lens[0]) < _lk:
                    k_s = k_s[:, : int(k_lens[0])]
                    v_s = v_s[:, : int(k_lens[0])]
                out = F.scaled_dot_product_attention(
                    q_s.transpose(1, 2),
                    k_s.transpose(1, 2),
                    v_s.transpose(1, 2),
                    is_causal=causal,
                    dropout_p=dropout_p,
                    scale=softmax_scale,
                ).transpose(1, 2).contiguous()
                if q_lens is not None and int(q_lens[0]) < lq:
                    pad = torch.zeros((b, lq, out.size(2), out.size(3)), dtype=out.dtype, device=out.device)
                    pad[:, : int(q_lens[0])] = out
                    out = pad
                return out.type(q.dtype)
        return orig_flash_attention(
            q=q,
            k=k,
            v=v,
            q_lens=q_lens,
            k_lens=k_lens,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            q_scale=q_scale,
            causal=causal,
            window_size=window_size,
            deterministic=deterministic,
            dtype=dtype,
            version=version,
        )

    attn_mod.flash_attention = patched_flash_attention
    wan_mods.flash_attention = patched_flash_attention
    model_mod.flash_attention = patched_flash_attention
    ulysses_mod = sys.modules.get("wan.distributed.ulysses")
    if ulysses_mod is not None and hasattr(ulysses_mod, "flash_attention"):
        ulysses_mod.flash_attention = patched_flash_attention
    attn_mod._WM_SDPA_PATCHED = True


# ---------------------------------------------------------------------------
# Video Exporting, Sidecar Staging & WorldMemBench Manifest Generation
# ---------------------------------------------------------------------------

def write_clean_rgb_video_mp4(frames_uint8: np.ndarray, output_path: Path, fps: float = 17.0) -> None:
    """Write T x H x W x 3 uint8 RGB frames cleanly to MP4 without UI overlays."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _, h, w, _ = frames_uint8.shape
    try:
        import imageio.v2 as imageio_v2
        with imageio_v2.get_writer(str(output_path), fps=fps, codec="libx264", quality=8) as writer:
            for frame in frames_uint8:
                writer.append_data(frame)
        return
    except Exception:
        pass

    import cv2

    for fourcc_str in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*fourcc_str), float(fps), (w, h))
        if writer.isOpened():
            try:
                for frame in frames_uint8:
                    writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            finally:
                writer.release()
            return
    raise RuntimeError(f"Failed to initialize MP4 video writer for {output_path}")


def write_placeholder_mp4_from_first_frame(
    first_frame_path: Path,
    output_path: Path,
    num_frames: int,
    target_h: int = 704,
    target_w: int = 1280,
    fps: float = 17.0,
) -> str:
    """Generate a compact deterministic placeholder MP4 for CPU manifest validation."""
    with Image.open(first_frame_path) as img:
        resized = img.convert("RGB").resize((target_w, target_h), resample=Image.BICUBIC)
        frame = np.asarray(resized, dtype=np.uint8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    import cv2

    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (target_w, target_h))
    if not writer.isOpened():
        raise RuntimeError(f"cv2.VideoWriter failed to open {output_path}")
    bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    try:
        for _ in range(num_frames):
            writer.write(bgr)
    finally:
        writer.release()
    return sha256_array(frame)


def stage_case_sidecars(
    case_row: dict[str, Any],
    cases_base_dir: Path,
    case_out_dir: Path,
    num_frames: int,
) -> dict[str, Path]:
    """Copy prompt, trajectory, masks, and pose sidecars into the standard WorldMemBench case directory."""
    case_out_dir.mkdir(parents=True, exist_ok=True)
    staged: dict[str, Path] = {}

    for field in ("first_frame", "prompt_json", "generation_meta_json", "trajectory_json", "object_mask"):
        src = resolve_case_path(cases_base_dir, case_row.get(field))
        if src is not None and src.is_file():
            dst = case_out_dir / src.name
            shutil.copy2(src, dst)
            staged[field] = dst

    poses_src = resolve_case_path(cases_base_dir, case_row.get("poses"))
    if poses_src is not None and poses_src.is_file():
        poses_arr = np.load(poses_src, allow_pickle=False)[:num_frames]
        poses_dst = case_out_dir / "poses.npy"
        np.save(poses_dst, poses_arr)
        staged["poses"] = poses_dst

    tpose_src = resolve_case_path(cases_base_dir, case_row.get("target_poses"))
    if tpose_src is not None and tpose_src.is_file():
        tpose_dst = case_out_dir / "target_poses.npz"
        with np.load(tpose_src, allow_pickle=False) as z:
            payload = {
                "c2w": z["c2w"][:num_frames],
                "frame_indices": np.arange(min(num_frames, len(z["c2w"])), dtype=np.int64),
            }
        np.savez(tpose_dst, **payload)
        staged["target_poses"] = tpose_dst

    return staged


def build_worldmembench_manifests(
    processed_records: list[dict[str, Any]],
    manifests_dir: Path,
) -> dict[str, Path]:
    """Emit WorldMemBench-compatible JSONL manifests with relative paths from manifests_dir."""
    manifests_dir.mkdir(parents=True, exist_ok=True)
    buckets: dict[str, list[dict[str, Any]]] = {
        "environment": [],
        "object": [],
        "human": [],
        "camera_translation": [],
        "camera_rotation": [],
        "general_video_quality": [],
    }

    for rec in processed_records:
        row = rec["case_row"]
        case_dir = rec["case_out_dir"]
        video_path = rec["video_path"]
        sample_id = case_dir.name  # MUST match video.parent.name for WorldMemBench Human prep
        rel_video = os.path.relpath(video_path, manifests_dir).replace("\\", "/")

        base_entry = {
            "item_id": row["item_id"],
            "model_id": rec["model_id"],
            "category": row["category"],
            "condition_id": row["condition_id"],
            "sample_id": sample_id,
            "source_case_id": row.get("source_case_id"),
            "video": rel_video,
        }

        buckets["general_video_quality"].append(dict(base_entry))

        if row["eval_entry"] == "environment":
            traj_data = json.loads((case_dir / "trajectory.json").read_text(encoding="utf-8"))
            env_entry = {
                **base_entry,
                "annotations": {"environment_protocol": traj_data},
                "artifacts": {
                    "da3": os.path.relpath(case_dir / "da3" / "results.npz", manifests_dir).replace("\\", "/"),
                    "da3_scene": os.path.relpath(case_dir / "da3" / "scene_geometry.npz", manifests_dir).replace("\\", "/"),
                },
            }
            buckets["environment"].append(env_entry)

        elif row["eval_entry"] == "object":
            prompt_data = json.loads((case_dir / "prompt.json").read_text(encoding="utf-8"))
            obj_meta = prompt_data["object"]
            obj_entry = {
                **base_entry,
                "annotations": {
                    "condition_image": os.path.relpath(
                        case_dir / prompt_data.get("first_frame", "first_frame.jpg"), manifests_dir
                    ).replace("\\", "/"),
                    "target_object_mask_first_frame": os.path.relpath(
                        case_dir / obj_meta.get("object_mask", "object_mask.npy"), manifests_dir
                    ).replace("\\", "/"),
                    "target": obj_meta["target"],
                    "expected_revisits": row.get("expected_revisits"),
                },
            }
            buckets["object"].append(obj_entry)

        elif row["eval_entry"] == "human":
            hum_entry = {
                **base_entry,
                "annotations": {"expected_revisits": row.get("expected_revisits")},
            }
            buckets["human"].append(hum_entry)

        elif row["eval_entry"] == "camera_translation":
            tpose_path = rec["staged"].get("target_poses") or (case_dir / "target_poses.npz")
            trans_entry = {
                **base_entry,
                "annotations": {"camera_motion_type": "translation"},
                "artifacts": {
                    "target_poses": os.path.relpath(tpose_path, manifests_dir).replace("\\", "/"),
                    "da3": os.path.relpath(case_dir / "da3" / "results.npz", manifests_dir).replace("\\", "/"),
                    "vipe": os.path.relpath(case_dir / "vipe" / "results.npz", manifests_dir).replace("\\", "/"),
                },
            }
            buckets["camera_translation"].append(trans_entry)

        if row["condition_id"] != "translate_square" and "poses" in rec["staged"]:
            rot_entry = {
                **base_entry,
                "annotations": {"camera_motion_type": "rotation"},
                "artifacts": {
                    "target_poses": os.path.relpath(rec["staged"]["poses"], manifests_dir).replace("\\", "/"),
                    "da3": os.path.relpath(case_dir / "da3" / "results.npz", manifests_dir).replace("\\", "/"),
                },
            }
            buckets["camera_rotation"].append(rot_entry)

    written: dict[str, Path] = {}
    for metric_group, items in buckets.items():
        if not items:
            continue
        out_path = manifests_dir / f"{metric_group}.jsonl"
        out_path.write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items),
            encoding="utf-8",
        )
        written[metric_group] = out_path
    return written


# ---------------------------------------------------------------------------
# Resident Single-Process GPU Pipeline Runner
# ---------------------------------------------------------------------------

class ResidentMG3Runner:
    """Single-process Matrix-Game 3.0 runner loading weights once and iterating across all cases."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        mg3_dir = str(Path(args.mg3_repo_dir).resolve())
        if mg3_dir not in sys.path:
            sys.path.insert(0, mg3_dir)

        install_flash_sdpa_bridge()

        from wan.configs import WAN_CONFIGS
        from wan.modules import WanModel
        from wan.modules.t5 import T5EncoderModel
        from wan.modules.model import convert_model_to_int8
        from pipeline.vae_config import load_vae

        self.device = torch.device("cuda:0")
        self.weight_dtype = torch.bfloat16
        self.config = WAN_CONFIGS["matrix_game3"]
        self.vae_stride = self.config.vae_stride
        self.patch_size = self.config.patch_size

        t5_ckpt = os.path.join(args.ckpt_dir, self.config.t5_checkpoint)
        t5_tok = os.path.join(args.ckpt_dir, self.config.t5_tokenizer)
        self.text_encoder = T5EncoderModel(
            text_len=self.config.text_len,
            dtype=self.config.t5_dtype,
            device=torch.device("cpu"),
            checkpoint_path=t5_ckpt,
            tokenizer_path=t5_tok,
            shard_fn=None,
        )

        model_ckpt_dir = os.path.join(args.ckpt_dir, "base_distilled_model")
        model_config = WanModel.load_config(model_ckpt_dir)
        if isinstance(model_config, tuple):
            model_config = model_config[0]
        self.model = WanModel.from_pretrained(model_ckpt_dir, torch_dtype=torch.bfloat16, **model_config)

        self.lora_info: dict[str, Any] | None = None
        if args.lora_path:
            self.lora_info = apply_lora_merge(
                self.model,
                Path(args.lora_path),
                lora_alpha=args.lora_alpha,
                default_lora_rank=args.lora_rank,
            )

        if args.use_int8:
            self.model = convert_model_to_int8(self.model, target_layers=["q", "k", "v", "o"])

        self.model.to(dtype=torch.bfloat16, device=self.device)
        self.model.requires_grad_(False)
        self.model.eval()

        vae_args = AttrDict(
            ckpt_dir=args.ckpt_dir,
            vae_type=args.vae_type,
            lightvae_pruning_rate=args.lightvae_pruning_rate,
        )
        self.vae = load_vae(device_id=0, args=vae_args)

    def run_case(
        self,
        case_row: dict[str, Any],
        cases_base_dir: Path,
        video_out_path: Path,
        preview_overlay_path: Path | None,
    ) -> dict[str, Any]:
        from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler

        args = self.args
        clip_frame = 56
        first_clip_frame = clip_frame + 1
        past_frame = 16
        num_iterations = args.num_iterations
        num_frames = first_clip_frame + (num_iterations - 1) * 40
        height, width = (int(v) for v in args.size.split("*"))

        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.reset_peak_memory_stats(self.device)
        generator = torch.Generator(device=self.device).manual_seed(args.seed)

        first_frame_path = resolve_case_path(cases_base_dir, case_row["first_frame"])
        with Image.open(first_frame_path) as pil_img:
            current_image = preprocess_first_frame_tensor(pil_img, height=height, width=width)
        first_frame_digest = sha256_tensor(current_image)
        current_image = current_image.to(device=self.device, dtype=self.weight_dtype)

        kb_np, ms_np, ext_canon = load_case_conditions_and_extrinsics(
            case_row,
            cases_base_dir,
            num_frames=num_frames,
            pose_source=args.pose_source,
            pitch_clamp_deg=args.pitch_clamp_deg,
            mg3_repo_dir=args.mg3_repo_dir,
        )
        extrinsics_all = ext_canon.to(device=self.device, dtype=torch.float32)
        kb_all = torch.from_numpy(kb_np).unsqueeze(0).to(device=self.device, dtype=self.weight_dtype)
        ms_model_np = ms_np.copy()
        if getattr(args, "fix_pitch_mouse_sign", False):
            # Align WorldMemBench/cam_utils pitch channel 0 sign with pretrained ActionModule conditions.py.
            ms_model_np[:, 0] = -ms_model_np[:, 0]
        ms_all = torch.from_numpy(ms_model_np).unsqueeze(0).to(device=self.device, dtype=self.weight_dtype)
        idc_controller = None
        if getattr(args, "idc_controller_json", None):
            idc_controller = json.loads(Path(args.idc_controller_json).read_text(encoding="utf-8"))
        extrinsics_all_np = extrinsics_all.cpu().numpy()

        self.text_encoder.model.to(self.device)
        cond = self.text_encoder([case_row["prompt"]], device=self.device)
        if args.t5_cpu:
            self.text_encoder.model.cpu()
            torch.cuda.empty_cache()

        lat_h = current_image.shape[-2] // self.vae_stride[1]
        lat_w = current_image.shape[-1] // self.vae_stride[2]
        target_h = lat_h * self.vae_stride[1]
        target_w = lat_w * self.vae_stride[2]
        base_k = get_intrinsics(target_h, target_w)

        img_cond = self.vae.encode([current_image[0]])[0].unsqueeze(0).to(
            device=self.device, dtype=self.weight_dtype
        ).contiguous()

        max_lat_f = (first_clip_frame - 1) // self.vae_stride[0] + 1
        max_seq_len = (max_lat_f + 5) * lat_h * lat_w // (self.patch_size[1] * self.patch_size[2])
        vae_cache = [None for _ in range(32)]
        all_latents_list: list[torch.Tensor] = []
        all_videos_list: list[torch.Tensor] = []
        iter_probes: list[dict[str, Any]] = []

        case_t0 = time.perf_counter()
        with torch.no_grad():
            for clip_idx in range(num_iterations):
                clip_t0 = time.perf_counter()
                first_clip = clip_idx == 0
                current_end = first_clip_frame if first_clip else first_clip_frame + clip_idx * (clip_frame - past_frame)
                current_start = 0 if first_clip else current_end - clip_frame

                c2ws_chunk = extrinsics_all[current_start:current_end]
                src_idx = np.linspace(current_start, current_end - 1, first_clip_frame if first_clip else clip_frame)
                tgt_len = (first_clip_frame - 1) // 4 + 1 if first_clip else (clip_frame // 4)
                tgt_idx = np.linspace(0 if first_clip else current_start + 3, current_end - 1, tgt_len)
                plucker = build_plucker_from_c2ws(
                    c2ws_chunk,
                    src_idx,
                    tgt_idx,
                    framewise=True,
                    base_K=base_k,
                    target_h=target_h,
                    target_w=target_w,
                    lat_h=lat_h,
                    lat_w=lat_w,
                )
                plucker_no_mem = plucker.to(device=self.device, dtype=self.weight_dtype)

                clip_t_scale = compute_clip_trans_scale(c2ws_chunk, src_idx, tgt_idx) if getattr(args, "fix_mem_plucker_scale", False) else 0.0

                latent_start_idx = get_latent_idx(current_start, mg3_repo_dir=args.mg3_repo_dir)
                latent_end_idx = get_latent_idx(current_end, mg3_repo_dir=args.mg3_repo_dir)

                if first_clip:
                    x_memory = None
                    mem_mouse = None
                    mem_kb = None
                    raw_latent_idx = None
                    rope_latent_idx = None
                    t_mem = None
                    probe_entry: dict[str, Any] = {
                        "clip_idx": clip_idx,
                        "frame_range": [current_start, current_end - 1],
                        "predict_latent_idx": [latent_start_idx, latent_end_idx],
                        "selected_index": None,
                        "memory_latent_idx": None,
                        "rope_memory_latent_idx": None,
                        "unique_slot_count": None,
                        "unique_slot_ratio": None,
                        "union_frustum_coverage_pct": None,
                        "novel_frustum_coverage_pct": None,
                        "max_rope_temporal_delta": None,
                        "selection_ms": 0.0,
                    }
                else:
                    sel_base = [current_end - o for o in range(1, 34, 8)]
                    sel_t0 = time.perf_counter()
                    selected_index, _ = select_memory_indices(
                        args.memory_mode,
                        extrinsics_all,
                        current_start,
                        sel_base,
                        pitch_cos_min=args.pitch_cos_min,
                        nms_block_radius=args.nms_block_radius,
                        mg3_repo_dir=args.mg3_repo_dir,
                    )
                    selection_ms = (time.perf_counter() - sel_t0) * 1000.0
                    geom_stats = evaluate_selection_geometry(
                        extrinsics_all,
                        selected_index,
                        sel_base,
                        current_start,
                        mg3_repo_dir=args.mg3_repo_dir,
                    )
                    raw_latent_idx = geom_stats["raw_memory_latent_idx"]
                    rope_latent_idx = (
                        build_virtual_anchor_rope_idx(
                            raw_latent_idx,
                            latent_start_idx,
                            mg3_repo_dir=args.mg3_repo_dir,
                        )
                        if args.rope_mode == "virtual_anchor"
                        else list(raw_latent_idx)
                    )

                    memory_pluckers = []
                    for mem_idx, ref_idx in zip(selected_index, sel_base):
                        mem_aligned = align_frame_to_block(mem_idx, mg3_repo_dir=args.mg3_repo_dir)
                        mem_block = extrinsics_all[mem_aligned : mem_aligned + 4]
                        mem_src = np.linspace(mem_aligned, mem_aligned + 3, mem_block.shape[0])
                        mem_tgt = np.array([min(mem_aligned + 3, mem_src[-1])], dtype=np.float32)
                        mem_pose = interpolate_camera_poses_handedness(
                            src_indices=mem_src,
                            src_rot_mat=mem_block[:, :3, :3].cpu().numpy(),
                            src_trans_vec=mem_block[:, :3, 3].cpu().numpy(),
                            tgt_indices=mem_tgt,
                        )
                        ref_pose = extrinsics_all[ref_idx : ref_idx + 1].cpu()
                        rel_pose = compute_memory_relative_pose(
                            ref_pose,
                            mem_pose,
                            clip_t_scale=clip_t_scale,
                            fix_scale=bool(getattr(args, "fix_mem_plucker_scale", False)),
                        ).to(device=self.device)
                        memory_pluckers.append(
                            build_plucker_from_pose(rel_pose, base_k, target_h, target_w, lat_h, lat_w)
                        )
                    plucker = torch.cat(memory_pluckers + [plucker], dim=2)
                    src_latents = torch.cat(all_latents_list, dim=2)
                    x_memory = src_latents[:, :, raw_latent_idx]
                    mem_mouse = torch.ones((1, len(selected_index), 2), device=self.device, dtype=self.weight_dtype)
                    mem_kb = -torch.ones((1, len(selected_index), 6), device=self.device, dtype=self.weight_dtype)
                    t_mem = x_memory.new_zeros((1, x_memory.shape[2] * x_memory.shape[3] * x_memory.shape[4] // 4))

                    probe_entry = {
                        "clip_idx": clip_idx,
                        "frame_range": [current_start, current_end - 1],
                        "predict_latent_idx": [latent_start_idx, latent_end_idx],
                        "selected_index_base": sel_base,
                        "selected_index": selected_index,
                        "memory_latent_idx": raw_latent_idx,
                        "rope_memory_latent_idx": rope_latent_idx,
                        "unique_slot_count": geom_stats["unique_slot_count"],
                        "unique_slot_ratio": geom_stats["unique_slot_ratio"],
                        "union_frustum_coverage_pct": geom_stats["union_frustum_coverage_pct"],
                        "novel_frustum_coverage_pct": geom_stats["novel_frustum_coverage_pct"],
                        "max_rope_temporal_delta": max(abs((latent_end_idx - 1) - r) for r in rope_latent_idx),
                        "selection_ms": round(selection_ms, 4),
                    }

                kb_cond = kb_all[:, current_start:current_end]
                if idc_controller is not None:
                    import train_mg3_idc as _idc
                    ms_clip_eff = _idc.apply_idc_to_clip_mouse(
                        ms_model_np[current_start:current_end],
                        extrinsics_all_np,
                        current_start,
                        current_end,
                        selected_index if clip_idx > 0 else None,
                        idc_controller,
                    )
                    ms_cond = torch.from_numpy(ms_clip_eff).unsqueeze(0).to(device=self.device, dtype=self.weight_dtype)
                else:
                    ms_cond = ms_all[:, current_start:current_end]
                plucker = plucker.to(device=self.device, dtype=self.weight_dtype)

                scheduler = FlowUniPCMultistepScheduler()
                scheduler.set_timesteps(args.num_inference_steps, device=self.device, shift=args.sample_shift)

                latents = torch.randn(
                    (1, 48, latent_end_idx - latent_start_idx, img_cond.shape[-2], img_cond.shape[-1]),
                    generator=generator,
                    device=self.device,
                    dtype=self.weight_dtype,
                )
                noise_digest = sha256_tensor(latents)
                plucker_digest = sha256_tensor(plucker)
                latents = torch.cat([img_cond, latents[:, :, img_cond.shape[2] :]], dim=2)

                conditions_full = {
                    "mouse_cond": ms_cond,
                    "keyboard_cond": kb_cond,
                    "context": cond,
                    "plucker_emb": plucker,
                    "x_memory": x_memory,
                    "timestep_memory": t_mem,
                    "keyboard_cond_memory": mem_kb,
                    "mouse_cond_memory": mem_mouse,
                    "memory_latent_idx": raw_latent_idx,
                    "predict_latent_idx": (latent_start_idx, latent_end_idx),
                    "fa_version": args.fa_version,
                    "rope_mode": args.rope_mode,
                }

                n_pred_tok = int(latents.shape[2]) * lat_h * lat_w // 4
                c_len = int(img_cond.shape[2])
                flow_mode = getattr(args, "flow_decouple_mode", "none")
                conditions_nomem = {
                    **conditions_full,
                    "plucker_emb": plucker_no_mem,
                    "x_memory": None,
                    "timestep_memory": None,
                    "keyboard_cond_memory": None,
                    "mouse_cond_memory": None,
                    "memory_latent_idx": None,
                    "rope_mode": "absolute",
                }
                plucker_id_cache = None

                def _apply_antidrag_step(cur_latents: torch.Tensor, cur_ts: torch.Tensor, step_tag: str) -> torch.Tensor:
                    nonlocal plucker_id_cache
                    v_full = self.model(
                        x=cur_latents,
                        t=cur_ts,
                        seq_len=max_seq_len,
                        **{**conditions_full, "rope_mode": "virtual_anchor"},
                    )
                    v_nomem = self.model(x=cur_latents, t=cur_ts, seq_len=n_pred_tok, **conditions_nomem)
                    if plucker_id_cache is None:
                        eye_poses = torch.eye(4, device=self.device, dtype=torch.float32).unsqueeze(0).repeat(plucker_no_mem.shape[2], 1, 1)
                        plucker_id_cache = build_plucker_from_pose(
                            eye_poses, base_k, target_h, target_w, lat_h, lat_w
                        ).to(device=self.device, dtype=self.weight_dtype)
                    v_zero = self.model(
                        x=cur_latents,
                        t=cur_ts,
                        seq_len=n_pred_tok,
                        **{
                            **conditions_nomem,
                            "mouse_cond": torch.zeros_like(ms_cond),
                            "keyboard_cond": torch.zeros_like(kb_cond),
                            "plucker_emb": plucker_id_cache,
                        },
                    )
                    dv_mem = (v_full[:, :, c_len:] - v_nomem[:, :, c_len:]).float()
                    u_exec = (v_nomem[:, :, c_len:] - v_zero[:, :, c_len:]).float()
                    u_hat = u_exec / (u_exec.norm() + 1e-6)
                    dot = (dv_mem * u_hat).sum()
                    cos_before = float((dot / (dv_mem.norm() + 1e-6)).item())
                    probe_entry[f"antidrag_{step_tag}_cos"] = round(cos_before, 5)
                    probe_entry[f"antidrag_{step_tag}_proj"] = round(float(dot.item()), 4)
                    if dot < 0.0:
                        dv_mem = dv_mem - dot * u_hat
                    return torch.cat(
                        [v_full[:, :, :c_len], (v_nomem[:, :, c_len:].float() + dv_mem).to(v_full.dtype)],
                        dim=2,
                    )

                for step_idx, step_val in enumerate(scheduler.timesteps):
                    ts = latents.new_full((latents.shape[2], latents.shape[3] * latents.shape[4] // 4), step_val)
                    ts[: img_cond.shape[2]].zero_()
                    ts = ts.flatten().unsqueeze(0)

                    if first_clip or flow_mode == "none":
                        noise_pred = self.model(x=latents, t=ts, seq_len=max_seq_len, **conditions_full)
                    elif flow_mode == "phase_s0off":
                        if step_idx == 0:
                            noise_pred = self.model(x=latents, t=ts, seq_len=n_pred_tok, **conditions_nomem)
                        elif step_idx == 1:
                            noise_pred = self.model(x=latents, t=ts, seq_len=max_seq_len, **{**conditions_full, "rope_mode": "absolute"})
                        else:
                            noise_pred = self.model(x=latents, t=ts, seq_len=max_seq_len, **{**conditions_full, "rope_mode": "virtual_anchor"})
                    elif flow_mode == "phase_vav":
                        step_rope = "absolute" if step_idx == 1 else "virtual_anchor"
                        noise_pred = self.model(x=latents, t=ts, seq_len=max_seq_len, **{**conditions_full, "rope_mode": step_rope})
                    elif flow_mode == "antidrag":
                        if step_idx == 0:
                            noise_pred = self.model(x=latents, t=ts, seq_len=n_pred_tok, **conditions_nomem)
                        elif step_idx == 1:
                            noise_pred = _apply_antidrag_step(latents, ts, "step1")
                        else:
                            noise_pred = self.model(x=latents, t=ts, seq_len=max_seq_len, **{**conditions_full, "rope_mode": "virtual_anchor"})
                    elif flow_mode == "antidrag_s01":
                        if step_idx in (0, 1):
                            noise_pred = _apply_antidrag_step(latents, ts, f"step{step_idx}")
                        else:
                            noise_pred = self.model(x=latents, t=ts, seq_len=max_seq_len, **{**conditions_full, "rope_mode": "virtual_anchor"})
                    else:
                        raise ValueError(f"Unsupported flow_decouple_mode: {flow_mode}")

                    latents = scheduler.step(noise_pred, step_val, latents, return_dict=False)[0]
                    latents = torch.cat([img_cond, latents[:, :, img_cond.shape[2] :]], dim=2)

                img_cond = latents[:, :, -4:]
                denoised_pred = latents if first_clip else latents[:, :, -10:]
                video_chunk, vae_cache = self.vae.stream_decode(
                    denoised_pred.to(dtype=self.vae.dtype),
                    vae_cache,
                    first_chunk=first_clip,
                    segment_size=int(os.environ.get("WAN_VAE_SEGMENT_SIZE", "4")),
                    profiler={},
                    compile_decoder=False,
                )
                all_videos_list.append(video_chunk.cpu())
                all_latents_list.append(denoised_pred)

                probe_entry.update(
                    plucker_sha256=plucker_digest,
                    noise_init_sha256=noise_digest,
                    clip_elapsed_sec=round(time.perf_counter() - clip_t0, 4),
                    peak_vram_gb=round(torch.cuda.max_memory_allocated(self.device) / (1024**3), 4),
                )
                iter_probes.append(probe_entry)

        full_video_t = torch.concat(all_videos_list, dim=2)[0]
        frames_uint8 = np.ascontiguousarray(
            ((rearrange(full_video_t, "C T H W -> T H W C").float() + 1.0) * 127.5)
            .clip(0, 255)
            .numpy()
            .astype(np.uint8)
        )
        write_clean_rgb_video_mp4(frames_uint8, video_out_path, fps=17.0)

        if preview_overlay_path is not None:
            from utils.visualize import process_video

            preview_overlay_path.parent.mkdir(parents=True, exist_ok=True)
            mouse_icon = str(Path(args.mg3_repo_dir) / "assets" / "images" / "mouse.png")
            process_video(
                frames_uint8.copy(),
                str(preview_overlay_path),
                (kb_np[:num_frames], ms_np[:num_frames]),
                mouse_icon,
                mouse_scale=0.2,
                default_frame_res=(height, width),
            )

        return {
            "first_frame_tensor_sha256": first_frame_digest,
            "extrinsics_sha256": sha256_tensor(extrinsics_all),
            "video_frames_sha256": sha256_array(frames_uint8),
            "video_file_sha256": sha256_file(video_out_path),
            "case_elapsed_sec": round(time.perf_counter() - case_t0, 4),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated(self.device) / (1024**3), 4),
            "iterations": iter_probes,
        }


# ---------------------------------------------------------------------------
# CPU Dry-Run Simulation & Full Trajectory Probe Collector
# ---------------------------------------------------------------------------

def run_case_dry_cpu(
    case_row: dict[str, Any],
    cases_base_dir: Path,
    args: argparse.Namespace,
    video_out_path: Path,
) -> dict[str, Any]:
    """Execute zero-GPU preprocessing, extrinsics, retrieval, RoPE mapping, and optional noise/Plucker hashes."""
    clip_frame = 56
    first_clip_frame = clip_frame + 1
    past_frame = 16
    num_iterations = args.num_iterations
    num_frames = first_clip_frame + (num_iterations - 1) * 40
    height, width = (int(v) for v in args.size.split("*"))

    first_frame_path = resolve_case_path(cases_base_dir, case_row["first_frame"])
    with Image.open(first_frame_path) as pil_img:
        current_image = preprocess_first_frame_tensor(pil_img, height=height, width=width)
    first_frame_digest = sha256_tensor(current_image)

    kb_np, ms_np, ext_canon = load_case_conditions_and_extrinsics(
        case_row,
        cases_base_dir,
        num_frames=num_frames,
        pose_source=args.pose_source,
        pitch_clamp_deg=args.pitch_clamp_deg,
        mg3_repo_dir=args.mg3_repo_dir,
    )

    lat_h = current_image.shape[-2] // 16
    lat_w = current_image.shape[-1] // 16
    target_h = lat_h * 16
    target_w = lat_w * 16
    base_k = get_intrinsics(target_h, target_w)
    cpu_gen = torch.Generator(device="cpu").manual_seed(args.seed)

    iter_probes: list[dict[str, Any]] = []
    case_t0 = time.perf_counter()

    for clip_idx in range(num_iterations):
        clip_t0 = time.perf_counter()
        first_clip = clip_idx == 0
        current_end = first_clip_frame if first_clip else first_clip_frame + clip_idx * (clip_frame - past_frame)
        current_start = 0 if first_clip else current_end - clip_frame
        latent_start_idx = get_latent_idx(current_start, mg3_repo_dir=args.mg3_repo_dir)
        latent_end_idx = get_latent_idx(current_end, mg3_repo_dir=args.mg3_repo_dir)

        plucker_digest = None
        noise_digest = None

        if args.compute_plucker_and_noise_digests:
            c2ws_chunk = ext_canon[current_start:current_end]
            src_idx = np.linspace(current_start, current_end - 1, first_clip_frame if first_clip else clip_frame)
            tgt_len = (first_clip_frame - 1) // 4 + 1 if first_clip else (clip_frame // 4)
            tgt_idx = np.linspace(0 if first_clip else current_start + 3, current_end - 1, tgt_len)
            plucker = build_plucker_from_c2ws(
                c2ws_chunk,
                src_idx,
                tgt_idx,
                framewise=True,
                base_K=base_k,
                target_h=target_h,
                target_w=target_w,
                lat_h=lat_h,
                lat_w=lat_w,
            )
            clip_t_scale = compute_clip_trans_scale(c2ws_chunk, src_idx, tgt_idx) if getattr(args, "fix_mem_plucker_scale", False) else 0.0
            latents_noise = torch.randn(
                (1, 48, latent_end_idx - latent_start_idx, lat_h, lat_w),
                generator=cpu_gen,
                dtype=torch.float32,
            )
            noise_digest = sha256_tensor(latents_noise)

        if first_clip:
            if args.compute_plucker_and_noise_digests:
                plucker_digest = sha256_tensor(plucker)
            probe_entry = {
                "clip_idx": clip_idx,
                "frame_range": [current_start, current_end - 1],
                "predict_latent_idx": [latent_start_idx, latent_end_idx],
                "selected_index": None,
                "memory_latent_idx": None,
                "rope_memory_latent_idx": None,
                "unique_slot_count": None,
                "unique_slot_ratio": None,
                "union_frustum_coverage_pct": None,
                "novel_frustum_coverage_pct": None,
                "max_rope_temporal_delta": None,
                "selection_ms": 0.0,
                "plucker_sha256": plucker_digest,
                "noise_init_sha256": noise_digest,
                "clip_elapsed_sec": round(time.perf_counter() - clip_t0, 6),
                "peak_vram_gb": 0.0,
            }
        else:
            sel_base = [current_end - o for o in range(1, 34, 8)]
            sel_t0 = time.perf_counter()
            selected_index, _ = select_memory_indices(
                args.memory_mode,
                ext_canon,
                current_start,
                sel_base,
                pitch_cos_min=args.pitch_cos_min,
                nms_block_radius=args.nms_block_radius,
                mg3_repo_dir=args.mg3_repo_dir,
            )
            selection_ms = (time.perf_counter() - sel_t0) * 1000.0
            geom_stats = evaluate_selection_geometry(
                ext_canon,
                selected_index,
                sel_base,
                current_start,
                mg3_repo_dir=args.mg3_repo_dir,
            )
            raw_latent_idx = geom_stats["raw_memory_latent_idx"]
            rope_latent_idx = (
                build_virtual_anchor_rope_idx(
                    raw_latent_idx,
                    latent_start_idx,
                    mg3_repo_dir=args.mg3_repo_dir,
                )
                if args.rope_mode == "virtual_anchor"
                else list(raw_latent_idx)
            )

            if args.compute_plucker_and_noise_digests:
                memory_pluckers = []
                for mem_idx, ref_idx in zip(selected_index, sel_base):
                    mem_aligned = align_frame_to_block(mem_idx, mg3_repo_dir=args.mg3_repo_dir)
                    mem_block = ext_canon[mem_aligned : mem_aligned + 4]
                    mem_src = np.linspace(mem_aligned, mem_aligned + 3, mem_block.shape[0])
                    mem_tgt = np.array([min(mem_aligned + 3, mem_src[-1])], dtype=np.float32)
                    mem_pose = interpolate_camera_poses_handedness(
                        src_indices=mem_src,
                        src_rot_mat=mem_block[:, :3, :3].numpy(),
                        src_trans_vec=mem_block[:, :3, 3].numpy(),
                        tgt_indices=mem_tgt,
                    )
                    ref_pose = ext_canon[ref_idx : ref_idx + 1]
                    rel_pose = compute_memory_relative_pose(
                        ref_pose,
                        mem_pose,
                        clip_t_scale=clip_t_scale,
                        fix_scale=bool(getattr(args, "fix_mem_plucker_scale", False)),
                    )
                    memory_pluckers.append(
                        build_plucker_from_pose(rel_pose, base_k, target_h, target_w, lat_h, lat_w)
                    )
                plucker = torch.cat(memory_pluckers + [plucker], dim=2)
                plucker_digest = sha256_tensor(plucker)

            probe_entry = {
                "clip_idx": clip_idx,
                "frame_range": [current_start, current_end - 1],
                "predict_latent_idx": [latent_start_idx, latent_end_idx],
                "selected_index_base": sel_base,
                "selected_index": selected_index,
                "memory_latent_idx": raw_latent_idx,
                "rope_memory_latent_idx": rope_latent_idx,
                "unique_slot_count": geom_stats["unique_slot_count"],
                "unique_slot_ratio": geom_stats["unique_slot_ratio"],
                "union_frustum_coverage_pct": geom_stats["union_frustum_coverage_pct"],
                "novel_frustum_coverage_pct": geom_stats["novel_frustum_coverage_pct"],
                "max_rope_temporal_delta": max(abs((latent_end_idx - 1) - r) for r in rope_latent_idx),
                "selection_ms": round(selection_ms, 4),
                "plucker_sha256": plucker_digest,
                "noise_init_sha256": noise_digest,
                "clip_elapsed_sec": round(time.perf_counter() - clip_t0, 6),
                "peak_vram_gb": 0.0,
            }
        iter_probes.append(probe_entry)

    placeholder_frame_sha = None
    placeholder_file_sha = None
    if args.emit_placeholder_mp4:
        placeholder_frame_sha = write_placeholder_mp4_from_first_frame(
            first_frame_path, video_out_path, num_frames=num_frames, target_h=target_h, target_w=target_w, fps=17.0
        )
        placeholder_file_sha = sha256_file(video_out_path)

    return {
        "first_frame_tensor_sha256": first_frame_digest,
        "keyboard_sha256": sha256_array(kb_np),
        "mouse_sha256": sha256_array(ms_np),
        "extrinsics_sha256": sha256_tensor(ext_canon),
        "video_frames_sha256": placeholder_frame_sha,
        "video_file_sha256": placeholder_file_sha,
        "case_elapsed_sec": round(time.perf_counter() - case_t0, 6),
        "peak_vram_gb": 0.0,
        "iterations": iter_probes,
    }


# ---------------------------------------------------------------------------
# Batch Execution & Dual-Run Determinism Audit
# ---------------------------------------------------------------------------

def summarize_probes(case_probes: list[dict[str, Any]]) -> dict[str, Any]:
    mem_iters = [it for cp in case_probes for it in cp["iterations"] if it["clip_idx"] >= 1]
    if not mem_iters:
        return {"num_cases": len(case_probes), "num_memory_iterations": 0}
    return {
        "num_cases": len(case_probes),
        "num_memory_iterations": len(mem_iters),
        "mean_unique_slot_count": round(float(np.mean([it["unique_slot_count"] for it in mem_iters])), 4),
        "mean_unique_slot_ratio": round(float(np.mean([it["unique_slot_ratio"] for it in mem_iters])), 4),
        "min_unique_slot_count": int(min(it["unique_slot_count"] for it in mem_iters)),
        "mean_union_frustum_coverage_pct": round(float(np.mean([it["union_frustum_coverage_pct"] for it in mem_iters])), 4),
        "mean_novel_frustum_coverage_pct": round(float(np.mean([it["novel_frustum_coverage_pct"] for it in mem_iters])), 4),
        "max_rope_temporal_delta": int(max(it["max_rope_temporal_delta"] for it in mem_iters)),
        "mean_rope_temporal_delta": round(float(np.mean([it["max_rope_temporal_delta"] for it in mem_iters])), 4),
        "mean_selection_ms": round(float(np.mean([it["selection_ms"] for it in mem_iters])), 4),
    }


def run_single_pass(
    args: argparse.Namespace,
    output_dir: Path,
    resident_gpu_runner: ResidentMG3Runner | None = None,
) -> dict[str, Any]:
    cases_jsonl = Path(args.cases_jsonl).expanduser().resolve()
    rows = read_jsonl(cases_jsonl)
    enforce_heldout_guard(cases_jsonl, rows, unlock_blind_heldout=args.unlock_blind_heldout)

    if args.case_uids:
        wanted = set(args.case_uids)
        rows = [r for r in rows if r.get("uid") in wanted or r.get("source_case_id") in wanted]
    if args.max_cases is not None:
        rows = rows[: args.max_cases]
    if not rows:
        raise ValueError("No cases remain after filtering.")

    output_dir.mkdir(parents=True, exist_ok=True)
    probes_dir = output_dir / "probes"
    probes_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir = output_dir / "manifests"
    samples_root = output_dir / "samples" / args.model_id

    num_frames = 57 + (args.num_iterations - 1) * 40
    processed_records: list[dict[str, Any]] = []
    case_probes_all: list[dict[str, Any]] = []

    if not args.dry_run_cpu and resident_gpu_runner is None:
        resident_gpu_runner = ResidentMG3Runner(args)

    for row in rows:
        uid = row["uid"]
        case_out_dir = samples_root / row["eval_entry"] / row["condition_id"] / f"case_{uid}"
        video_out_path = case_out_dir / "video.mp4"
        staged = stage_case_sidecars(row, cases_jsonl.parent, case_out_dir, num_frames=num_frames)

        if args.dry_run_cpu:
            metrics = run_case_dry_cpu(row, cases_jsonl.parent, args, video_out_path)
        else:
            preview_path = (output_dir / "preview_overlays" / f"{uid}.mp4") if args.save_overlay_preview else None
            metrics = resident_gpu_runner.run_case(row, cases_jsonl.parent, video_out_path, preview_path)

        probe_doc = {
            "uid": uid,
            "item_id": row["item_id"],
            "category": row["category"],
            "eval_entry": row["eval_entry"],
            "condition_id": row["condition_id"],
            "num_frames": num_frames,
            "seed": args.seed,
            "memory_mode": args.memory_mode,
            "rope_mode": args.rope_mode,
            "flow_decouple_mode": getattr(args, "flow_decouple_mode", "none"),
            "fix_mem_plucker_scale": bool(getattr(args, "fix_mem_plucker_scale", False)),
            **metrics,
        }
        (probes_dir / f"{uid}.json").write_text(
            json.dumps(probe_doc, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        case_probes_all.append(probe_doc)
        processed_records.append(
            {
                "case_row": row,
                "case_out_dir": case_out_dir,
                "video_path": video_out_path,
                "staged": staged,
                "model_id": args.model_id,
            }
        )

    (probes_dir / "all_cases_probes.jsonl").write_text(
        "".join(json.dumps(doc, ensure_ascii=False) + "\n" for doc in case_probes_all),
        encoding="utf-8",
    )

    manifests_written = build_worldmembench_manifests(processed_records, manifests_dir)
    agg = summarize_probes(case_probes_all)

    snapshot = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "cases_jsonl": str(cases_jsonl),
        "cases_jsonl_sha256": sha256_file(cases_jsonl),
        "num_cases": len(case_probes_all),
        "num_frames": num_frames,
        "cli_args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "git_commits": {
            "matrix_game_3": get_git_commit(REPO_ROOT / "repos" / "Matrix-Game"),
            "worldmembench": get_git_commit(REPO_ROOT / "repos" / "WorldMemBench"),
        },
        "runtime_versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
        "lora_merge_info": getattr(resident_gpu_runner, "lora_info", None),
        "manifests": {k: str(v) for k, v in manifests_written.items()},
        "aggregate_metrics": agg,
    }
    (output_dir / "run_config_snapshot.json").write_text(
        json.dumps(snapshot, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return {
        "snapshot": snapshot,
        "case_probes": case_probes_all,
        "manifests": manifests_written,
        "resident_gpu_runner": resident_gpu_runner,
    }


def compare_determinism_runs(
    run1_dir: Path,
    run2_dir: Path,
    case_probes_1: list[dict[str, Any]],
    case_probes_2: list[dict[str, Any]],
    manifests_1: dict[str, Path],
    manifests_2: dict[str, Path],
) -> dict[str, Any]:
    """Compare every deterministic field across two repeated runs and fail on any discrepancy."""
    diffs: list[dict[str, Any]] = []
    if len(case_probes_1) != len(case_probes_2):
        diffs.append({"field": "num_cases", "run1": len(case_probes_1), "run2": len(case_probes_2)})

    deterministic_case_fields = (
        "uid",
        "item_id",
        "num_frames",
        "seed",
        "memory_mode",
        "rope_mode",
        "first_frame_tensor_sha256",
        "extrinsics_sha256",
        "video_frames_sha256",
        "video_file_sha256",
    )
    deterministic_iter_fields = (
        "clip_idx",
        "frame_range",
        "predict_latent_idx",
        "selected_index",
        "memory_latent_idx",
        "rope_memory_latent_idx",
        "unique_slot_count",
        "unique_slot_ratio",
        "union_frustum_coverage_pct",
        "novel_frustum_coverage_pct",
        "max_rope_temporal_delta",
        "plucker_sha256",
        "noise_init_sha256",
    )

    for c1, c2 in zip(case_probes_1, case_probes_2):
        uid = c1.get("uid")
        for f in deterministic_case_fields:
            if c1.get(f) != c2.get(f):
                diffs.append({"uid": uid, "field": f, "run1": c1.get(f), "run2": c2.get(f)})
        for it1, it2 in zip(c1.get("iterations", []), c2.get("iterations", [])):
            for f in deterministic_iter_fields:
                if it1.get(f) != it2.get(f):
                    diffs.append(
                        {"uid": uid, "clip_idx": it1.get("clip_idx"), "field": f, "run1": it1.get(f), "run2": it2.get(f)}
                    )

    if set(manifests_1.keys()) != set(manifests_2.keys()):
        diffs.append({"field": "manifest_keys", "run1": sorted(manifests_1.keys()), "run2": sorted(manifests_2.keys())})
    else:
        for k in sorted(manifests_1.keys()):
            if sha256_file(manifests_1[k]) != sha256_file(manifests_2[k]):
                diffs.append({"field": f"manifest.{k}", "run1": str(manifests_1[k]), "run2": str(manifests_2[k])})

    return {
        "run1_dir": str(run1_dir),
        "run2_dir": str(run2_dir),
        "num_cases_checked": len(case_probes_1),
        "drift_count": len(diffs),
        "deterministic": len(diffs) == 0,
        "diffs": diffs[:20],
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Unified Matrix-Game 3.0 x WorldMemBench Evaluation Runner")
    parser.add_argument("--cases_jsonl", type=str, required=True, help="Input split JSONL manifest path.")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory for videos, probes, and manifests.")
    parser.add_argument("--model_id", type=str, default="matrix-game-3-b0")
    parser.add_argument("--ckpt_dir", type=str, default="./checkpoints/Matrix-Game-3.0")
    parser.add_argument("--mg3_repo_dir", type=str, default=str(DEFAULT_MG3_REPO))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_iterations", type=int, default=12)
    parser.add_argument("--num_inference_steps", type=int, default=3)
    parser.add_argument("--sample_shift", type=float, default=5.0)
    parser.add_argument("--sample_guide_scale", type=float, default=5.0)
    parser.add_argument("--size", type=str, default="704*1280")
    parser.add_argument("--memory_mode", type=str, choices=["original", "block_nms", "submodular_fov"], default="original")
    parser.add_argument("--rope_mode", type=str, choices=["absolute", "virtual_anchor"], default="absolute")
    parser.add_argument("--flow_decouple_mode", type=str, choices=["none", "phase_s0off", "phase_vav", "antidrag", "antidrag_s01"], default="none")
    parser.add_argument("--fix_mem_plucker_scale", action="store_true", default=False)
    parser.add_argument(
        "--fix_pitch_mouse_sign",
        action="store_true",
        default=False,
        help="Align mouse pitch sign (channel 0) from cam_utils/WorldMemBench convention to pretrained ActionModule conditions.py convention without modifying poses or dataset files.",
    )
    parser.add_argument("--pose_source", type=str, choices=["poses_npy", "actions_integrated"], default="poses_npy")
    parser.add_argument("--pitch_clamp_deg", type=float, default=None)
    parser.add_argument("--pitch_cos_min", type=float, default=0.75)
    parser.add_argument("--nms_block_radius", type=int, default=1)
    parser.add_argument("--lora_path", type=str, default=None)
    parser.add_argument("--lora_alpha", type=float, default=16.0)
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument(
        "--idc_controller_json",
        type=str,
        default=None,
        help="Optional Hindsight-IDC controller JSON (Memory-Aware Inverse-Dynamics Calibration; 0 DiT weight mutation).",
    )

    int8_group = parser.add_mutually_exclusive_group()
    int8_group.add_argument("--use_int8", dest="use_int8", action="store_true")
    int8_group.add_argument("--no_int8", dest="use_int8", action="store_false")
    parser.set_defaults(use_int8=True)

    t5_group = parser.add_mutually_exclusive_group()
    t5_group.add_argument("--t5_cpu", dest="t5_cpu", action="store_true")
    t5_group.add_argument("--no_t5_cpu", dest="t5_cpu", action="store_false")
    parser.set_defaults(t5_cpu=True)

    parser.add_argument("--fa_version", type=str, default="0")
    parser.add_argument("--vae_type", type=str, default="mg_lightvae_v2")
    parser.add_argument("--lightvae_pruning_rate", type=float, default=0.75)
    parser.add_argument("--case_uids", nargs="*", default=None)
    parser.add_argument("--max_cases", type=int, default=None)
    parser.add_argument("--save_overlay_preview", action="store_true", default=False)
    parser.add_argument("--unlock_blind_heldout", action="store_true", default=False)
    parser.add_argument("--dry_run_cpu", action="store_true", default=False)
    parser.add_argument("--compute_plucker_and_noise_digests", action="store_true", default=False)
    parser.add_argument("--emit_placeholder_mp4", action="store_true", default=False)
    parser.add_argument("--verify_determinism", action="store_true", default=False)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.emit_placeholder_mp4 and not args.dry_run_cpu:
        parser.error("--emit_placeholder_mp4 requires --dry_run_cpu")

    out_dir = Path(args.output_dir).expanduser().resolve()

    try:
        if not args.verify_determinism:
            res = run_single_pass(args, out_dir)
            print(json.dumps(res["snapshot"]["aggregate_metrics"], ensure_ascii=False))
            return 0

        res1 = run_single_pass(args, out_dir / "det_run_1")
        res2 = run_single_pass(args, out_dir / "det_run_2", resident_gpu_runner=res1["resident_gpu_runner"])
        report = compare_determinism_runs(
            out_dir / "det_run_1",
            out_dir / "det_run_2",
            res1["case_probes"],
            res2["case_probes"],
            res1["manifests"],
            res2["manifests"],
        )
        (out_dir / "determinism_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(json.dumps(report, ensure_ascii=False))
        return 0 if report["deterministic"] else 1
    except PermissionError as exc:
        print(f"[SECURITY GUARD] {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
