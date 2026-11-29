import hashlib
import io
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SPLITS_DIR = ROOT / "data" / "splits"
INPUTS_DIR = SPLITS_DIR / "inputs"
PILOT_IMAGE_PATH = ROOT / "repos" / "Matrix-Game" / "Matrix-Game-3" / "demo_images" / "001" / "image.png"
PILOT_PROMPT = "A colorful, animated cityscape with a gas station and various buildings."

STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "in", "on", "at", "to", "for", "with",
    "by", "from", "into", "across", "along", "towards", "toward", "through",
    "between", "behind", "above", "below", "under", "over", "near", "beside",
    "is", "are", "was", "were", "be", "being", "been", "has", "have", "had",
    "view", "looks", "shows", "scene", "image", "frame", "visible", "features",
    "stands", "sits", "lies", "set", "left", "right", "center", "centered",
    "foreground", "midground", "background", "distance", "side", "area", "various",
    "large", "small", "bright", "dark", "light", "white", "black", "gray", "grey",
    "two", "three", "one", "person", "woman", "man", "people",
}


import threading

_THREAD_LOCAL = threading.local()


def _get_session() -> requests.Session:
    if not hasattr(_THREAD_LOCAL, "session"):
        _THREAD_LOCAL.session = requests.Session()
    return _THREAD_LOCAL.session


def fetch_bytes(rel_path: str) -> bytes:
    last_err = None
    sess = _get_session()
    for attempt in range(8):
        host = "https://huggingface.co" if attempt % 2 == 0 else "https://hf-mirror.com"
        url = f"{host}/datasets/rescuerz/WorldMemBench/resolve/main/{rel_path}"
        try:
            r = sess.get(url, timeout=25, allow_redirects=True)
            if r.status_code == 200 and len(r.content) > 0:
                return r.content
            last_err = RuntimeError(f"HTTP {r.status_code} ({len(r.content)}B) for {url}")
        except Exception as exc:
            last_err = exc
            time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch {rel_path}: {last_err}")


def fetch_optional_bytes(rel_path: str) -> bytes | None:
    try:
        return fetch_bytes(rel_path)
    except Exception:
        return None


def compute_dhash64(img_bytes: bytes) -> int:
    img = Image.open(io.BytesIO(img_bytes)).convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    arr = np.asarray(img, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    val = 0
    for bit in diff.flatten():
        val = (val << 1) | int(bit)
    return val


def hamming_dist(h1: int, h2: int) -> int:
    return (h1 ^ h2).bit_count()


def content_tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z]{3,}", text.lower())
    return {w for w in words if w not in STOPWORDS}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


# Candidate specifications matching the exact stratified design:
# 12 dev + 12 heldout_locked = 24 cases
# Per split: 4 Environment + 4 Object + 4 Human
# Trajectories per split: 2 translate_square + 3 lrlr + 4 lrlrlr + 3 lrud
CANDIDATE_SPECS = [
    # --- DEV SPLIT ---
    {
        "split": "dev", "uid": "dev_01_env_trans", "category": "environment",
        "subtype": "outdoor_urban", "eval_entry": "camera_translation",
        "condition_id": "translate_square",
        "candidates": [("case_002", "case_001"), ("case_005", "case_004"), ("case_010", "case_008")],
    },
    {
        "split": "dev", "uid": "dev_02_env_lrlr", "category": "environment",
        "subtype": "indoor_public", "eval_entry": "environment",
        "condition_id": "lrlr_sym_0p75dpf",
        "candidates": [("case_012", None), ("case_035", None), ("case_060", None)],
    },
    {
        "split": "dev", "uid": "dev_03_env_lrlrlr", "category": "environment",
        "subtype": "indoor_residential", "eval_entry": "environment",
        "condition_id": "lrlrlr_sym_1dpf",
        "candidates": [("case_020", None), ("case_025", None), ("case_033", None)],
    },
    {
        "split": "dev", "uid": "dev_04_env_lrud", "category": "environment",
        "subtype": "outdoor_nature", "eval_entry": "environment",
        "condition_id": "lrud_sym_0p75dpf",
        "candidates": [("case_000", None), ("case_030", None), ("case_040", None)],
    },
    {
        "split": "dev", "uid": "dev_05_obj_trans", "category": "object",
        "subtype": "outdoor_landmark", "eval_entry": "camera_translation",
        "condition_id": "translate_square",
        "candidates": [("case_000", "case_066"), ("case_001", "case_067"), ("case_006", "case_071")],
    },
    {
        "split": "dev", "uid": "dev_06_obj_lrlr", "category": "object",
        "subtype": "indoor_furniture", "eval_entry": "object",
        "condition_id": "lrlr_sym_0p75dpf",
        "candidates": [("case_020", None), ("case_017", None), ("case_042", None)],
    },
    {
        "split": "dev", "uid": "dev_07_obj_lrlrlr", "category": "object",
        "subtype": "indoor_furniture", "eval_entry": "object",
        "condition_id": "lrlrlr_sym_1dpf",
        "candidates": [("case_046", None), ("case_030", None), ("case_051", None)],
    },
    {
        "split": "dev", "uid": "dev_08_obj_lrud", "category": "object",
        "subtype": "outdoor_landmark", "eval_entry": "object",
        "condition_id": "lrud_sym_0p75dpf",
        "candidates": [("case_024", None), ("case_002", None), ("case_012", None)],
    },
    {
        "split": "dev", "uid": "dev_09_hum_lrlr", "category": "human",
        "subtype": "single_person", "eval_entry": "human",
        "condition_id": "lrlr_sym_0p75dpf",
        "candidates": [("case_000", None), ("case_001", None), ("case_012", None)],
    },
    {
        "split": "dev", "uid": "dev_10_hum_lrlrlr_s", "category": "human",
        "subtype": "single_person", "eval_entry": "human",
        "condition_id": "lrlrlr_sym_1dpf",
        "candidates": [("case_002", None), ("case_003", None), ("case_013", None)],
    },
    {
        "split": "dev", "uid": "dev_11_hum_lrlrlr_m", "category": "human",
        "subtype": "multi_person", "eval_entry": "human",
        "condition_id": "lrlrlr_sym_1dpf",
        "candidates": [("case_005", None), ("case_047", None), ("case_054", None)],
    },
    {
        "split": "dev", "uid": "dev_12_hum_lrud", "category": "human",
        "subtype": "single_person", "eval_entry": "human",
        "condition_id": "lrud_sym_0p75dpf",
        "candidates": [("case_004", None), ("case_007", None), ("case_014", None)],
    },
    # --- HELDOUT_LOCKED SPLIT ---
    {
        "split": "heldout_locked", "uid": "hold_01_env_trans", "category": "environment",
        "subtype": "outdoor_architecture", "eval_entry": "camera_translation",
        "condition_id": "translate_square",
        "candidates": [("case_050", "case_047"), ("case_015", "case_013"), ("case_055", "case_052")],
    },
    {
        "split": "heldout_locked", "uid": "hold_02_env_lrlr", "category": "environment",
        "subtype": "indoor_cultural", "eval_entry": "environment",
        "condition_id": "lrlr_sym_0p75dpf",
        "candidates": [("case_062", None), ("case_042", None), ("case_065", None)],
    },
    {
        "split": "heldout_locked", "uid": "hold_03_env_lrlrlr", "category": "environment",
        "subtype": "indoor_institutional", "eval_entry": "environment",
        "condition_id": "lrlrlr_sym_1dpf",
        "candidates": [("case_048", None), ("case_045", None), ("case_052", None)],
    },
    {
        "split": "heldout_locked", "uid": "hold_04_env_lrud", "category": "environment",
        "subtype": "outdoor_nature", "eval_entry": "environment",
        "condition_id": "lrud_sym_0p75dpf",
        "candidates": [("case_008", None), ("case_003", None), ("case_058", None)],
    },
    {
        "split": "heldout_locked", "uid": "hold_05_obj_trans", "category": "object",
        "subtype": "outdoor_landmark", "eval_entry": "camera_translation",
        "condition_id": "translate_square",
        "candidates": [("case_003", "case_068"), ("case_005", "case_070"), ("case_010", "case_073")],
    },
    {
        "split": "heldout_locked", "uid": "hold_06_obj_lrlr", "category": "object",
        "subtype": "indoor_furniture", "eval_entry": "object",
        "condition_id": "lrlr_sym_0p75dpf",
        "candidates": [("case_058", None), ("case_050", None), ("case_062", None)],
    },
    {
        "split": "heldout_locked", "uid": "hold_07_obj_lrlrlr", "category": "object",
        "subtype": "indoor_artifact", "eval_entry": "object",
        "condition_id": "lrlrlr_sym_1dpf",
        "candidates": [("case_040", None), ("case_069", None), ("case_031", None)],
    },
    {
        "split": "heldout_locked", "uid": "hold_08_obj_lrud", "category": "object",
        "subtype": "outdoor_landmark", "eval_entry": "object",
        "condition_id": "lrud_sym_0p75dpf",
        "candidates": [("case_013", None), ("case_009", None), ("case_027", None)],
    },
    {
        "split": "heldout_locked", "uid": "hold_09_hum_lrlr", "category": "human",
        "subtype": "single_person", "eval_entry": "human",
        "condition_id": "lrlr_sym_0p75dpf",
        "candidates": [("case_006", None), ("case_009", None), ("case_015", None)],
    },
    {
        "split": "heldout_locked", "uid": "hold_10_hum_lrlrlr_s", "category": "human",
        "subtype": "single_person", "eval_entry": "human",
        "condition_id": "lrlrlr_sym_1dpf",
        "candidates": [("case_008", None), ("case_011", None), ("case_016", None)],
    },
    {
        "split": "heldout_locked", "uid": "hold_11_hum_lrlrlr_m", "category": "human",
        "subtype": "multi_person", "eval_entry": "human",
        "condition_id": "lrlrlr_sym_1dpf",
        "candidates": [("case_038", None), ("case_048", None), ("case_053", None)],
    },
    {
        "split": "heldout_locked", "uid": "hold_12_hum_lrud", "category": "human",
        "subtype": "single_person", "eval_entry": "human",
        "condition_id": "lrud_sym_0p75dpf",
        "candidates": [("case_010", None), ("case_012", None), ("case_018", None)],
    },
]


def download_case_bundle(spec: dict, source_case: str, cf_case: str | None) -> dict:
    split = spec["split"]
    uid = spec["uid"]
    cat = spec["category"]
    cond = spec["condition_id"]
    out_dir = INPUTS_DIR / split / uid
    out_dir.mkdir(parents=True, exist_ok=True)

    if cond == "translate_square":
        assert cf_case is not None
        remote_dir = f"camera_translation/matrix-game-3/translate_square/{cf_case}"
    else:
        remote_dir = f"{cat}/matrix-game-3/{cond}/{source_case}"

    required_files = [
        "first_frame.jpg",
        "generation_meta.json",
        "keyboard_conditions.npy",
        "mouse_conditions.npy",
        "poses.npy",
        "prompt.json",
    ]
    if cond == "translate_square":
        required_files.extend(["trajectory.json", "target_poses.npz"])
    elif cat == "environment":
        required_files.append("trajectory.json")
    elif cat == "object":
        required_files.append("object_mask.npy")

    downloaded: dict[str, bytes] = {}
    for fname in required_files:
        local_p = out_dir / fname
        if local_p.exists() and local_p.stat().st_size > 0:
            downloaded[fname] = local_p.read_bytes()
        else:
            data = fetch_bytes(f"{remote_dir}/{fname}")
            local_p.write_bytes(data)
            downloaded[fname] = data

    # Ensure object/human rotation cases also have reference phase trajectory.json stored cleanly
    if cond != "translate_square" and "trajectory.json" not in downloaded:
        traj_p = out_dir / "trajectory.json"
        if traj_p.exists() and traj_p.stat().st_size > 0:
            downloaded["trajectory.json"] = traj_p.read_bytes()
        else:
            ref_traj = fetch_bytes(f"environment/matrix-game-3/{cond}/case_000/trajectory.json")
            traj_p.write_bytes(ref_traj)
            downloaded["trajectory.json"] = ref_traj

    # Verify prompt metadata and supplement from testsets if needed
    prompt_obj = json.loads(downloaded["prompt.json"].decode("utf-8"))
    if not prompt_obj.get("prompt"):
        ts_prompt = json.loads(fetch_bytes(f"testsets/{cat}/{source_case}/prompt.json").decode("utf-8"))
        prompt_obj["prompt"] = ts_prompt.get("prompt", "")
        (out_dir / "prompt.json").write_text(json.dumps(prompt_obj, ensure_ascii=False, indent=2), encoding="utf-8")

    gen_meta = json.loads(downloaded["generation_meta.json"].decode("utf-8"))
    traj_obj = json.loads(downloaded["trajectory.json"].decode("utf-8"))

    # Inspect shapes strictly in memory
    kb = np.load(io.BytesIO(downloaded["keyboard_conditions.npy"]), allow_pickle=False)
    ms = np.load(io.BytesIO(downloaded["mouse_conditions.npy"]), allow_pickle=False)
    ps = np.load(io.BytesIO(downloaded["poses.npy"]), allow_pickle=False)
    if kb.shape != (497, 6) or ms.shape != (497, 2) or ps.shape != (497, 4, 4):
        raise ValueError(f"{uid} unexpected shapes: kb={kb.shape}, ms={ms.shape}, ps={ps.shape}")

    img_bytes = downloaded["first_frame.jpg"]
    img = Image.open(io.BytesIO(img_bytes))
    img_w, img_h = img.size
    sha256_hex = hashlib.sha256(img_bytes).hexdigest()
    dhash_val = compute_dhash64(img_bytes)

    extra_target = None
    if cat == "object":
        extra_target = (prompt_obj.get("object") or {}).get("target")
        if not extra_target and cond == "translate_square":
            ts_prompt = json.loads(fetch_bytes(f"testsets/object/{source_case}/prompt.json").decode("utf-8"))
            extra_target = (ts_prompt.get("object") or {}).get("target")
            if extra_target:
                prompt_obj["object"] = ts_prompt.get("object")
                (out_dir / "prompt.json").write_text(json.dumps(prompt_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    elif cat == "human":
        ann = prompt_obj.get("annotations") or {}
        extra_target = f"{len(ann.get('target_descriptions', []))} person(s)"

    expected_revisits = None if cond == "translate_square" else (3 if cond == "lrlrlr_sym_1dpf" else 2)
    total_bytes = sum(len(v) for v in downloaded.values())

    return {
        "item_id": f"matrix-game-3/{spec['eval_entry']}/{cond}/{uid}",
        "uid": uid,
        "split": split,
        "locked_until": "single_shot_blind_eval" if split == "heldout_locked" else None,
        "category": cat,
        "subtype": spec["subtype"],
        "eval_entry": spec["eval_entry"],
        "condition_id": cond,
        "source_case_id": source_case,
        "camera_following_case_id": cf_case,
        "expected_revisits": expected_revisits,
        "remote_source_dir": remote_dir,
        "local_dir": f"inputs/{split}/{uid}",
        "first_frame": f"inputs/{split}/{uid}/first_frame.jpg",
        "prompt_json": f"inputs/{split}/{uid}/prompt.json",
        "generation_meta_json": f"inputs/{split}/{uid}/generation_meta.json",
        "keyboard_conditions": f"inputs/{split}/{uid}/keyboard_conditions.npy",
        "mouse_conditions": f"inputs/{split}/{uid}/mouse_conditions.npy",
        "poses": f"inputs/{split}/{uid}/poses.npy",
        "trajectory_json": f"inputs/{split}/{uid}/trajectory.json",
        "object_mask": f"inputs/{split}/{uid}/object_mask.npy" if cat == "object" and cond != "translate_square" else None,
        "target_poses": f"inputs/{split}/{uid}/target_poses.npz" if cond == "translate_square" else None,
        "camera_action_value": (gen_meta.get("inference_options") or {}).get("camera_action_value"),
        "num_frames": gen_meta.get("num_frames", 497),
        "fps": gen_meta.get("fps", 17.0),
        "resolution": [gen_meta.get("height", 704), gen_meta.get("width", 1280)],
        "first_frame_size": [img_w, img_h],
        "first_frame_sha256": sha256_hex,
        "first_frame_dhash64": f"0x{dhash_val:016x}",
        "_dhash_int": dhash_val,
        "target_label": extra_target,
        "prompt": prompt_obj["prompt"],
        "trajectory_protocol": traj_obj,
        "array_shapes": {
            "keyboard": list(kb.shape),
            "mouse": list(ms.shape),
            "poses": list(ps.shape),
        },
        "cached_bytes": total_bytes,
    }


def main():
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    pilot_bytes = PILOT_IMAGE_PATH.read_bytes()
    pilot_sha = hashlib.sha256(pilot_bytes).hexdigest()
    pilot_dhash = compute_dhash64(pilot_bytes)
    pilot_tokens = content_tokens(PILOT_PROMPT)

    # First pass: try candidate index 0 for all 24 slots in parallel
    selected: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=2) as ex:
        fut_map = {
            ex.submit(download_case_bundle, spec, spec["candidates"][0][0], spec["candidates"][0][1]): spec
            for spec in CANDIDATE_SPECS
        }
        for fut in as_completed(fut_map):
            spec = fut_map[fut]
            selected[spec["uid"]] = fut.result()

    # Deterministic order
    records = [selected[spec["uid"]] for spec in CANDIDATE_SPECS]

    # Isolation audit and fallback resolution if any collision detected
    def find_violations(recs: list[dict]) -> list[tuple[str, str, str]]:
        issues = []
        # Check against pilot
        for r in recs:
            if r["first_frame_sha256"] == pilot_sha:
                issues.append(("sha256_pilot", r["uid"], "pilot"))
            if hamming_dist(r["_dhash_int"], pilot_dhash) < 10:
                issues.append(("dhash_pilot", r["uid"], "pilot"))
        # Pairwise across all 24
        for i in range(len(recs)):
            for j in range(i + 1, len(recs)):
                a, b = recs[i], recs[j]
                if a["first_frame_sha256"] == b["first_frame_sha256"]:
                    issues.append(("sha256_dup", a["uid"], b["uid"]))
                dh = hamming_dist(a["_dhash_int"], b["_dhash_int"])
                if dh < 10:
                    issues.append((f"dhash_{dh}", a["uid"], b["uid"]))
                if a["category"] == b["category"] and a["source_case_id"] == b["source_case_id"]:
                    issues.append(("same_source_case", a["uid"], b["uid"]))
                if a["split"] != b["split"]:
                    jac = jaccard(content_tokens(a["prompt"]), content_tokens(b["prompt"]))
                    if jac >= 0.28:
                        issues.append((f"jaccard_{jac:.3f}", a["uid"], b["uid"]))
        return issues

    cand_idx = {spec["uid"]: 0 for spec in CANDIDATE_SPECS}
    spec_map = {spec["uid"]: spec for spec in CANDIDATE_SPECS}
    for _ in range(12):
        issues = find_violations(records)
        if not issues:
            break
        # Replace the second offending uid with next fallback candidate
        reason, uid_a, uid_b = issues[0]
        target_uid = uid_b if uid_b in spec_map else uid_a
        idx = cand_idx[target_uid] + 1
        if idx >= len(spec_map[target_uid]["candidates"]):
            target_uid = uid_a
            idx = cand_idx[target_uid] + 1
        if idx >= len(spec_map[target_uid]["candidates"]):
            raise RuntimeError(f"Exhausted fallback candidates for {issues[0]}")
        cand_idx[target_uid] = idx
        # Clear directory before replacement
        rep_dir = INPUTS_DIR / spec_map[target_uid]["split"] / target_uid
        if rep_dir.exists():
            for p in rep_dir.iterdir():
                p.unlink()
        sc, cf = spec_map[target_uid]["candidates"][idx]
        new_rec = download_case_bundle(spec_map[target_uid], sc, cf)
        records = [new_rec if r["uid"] == target_uid else r for r in records]

    final_issues = find_violations(records)
    if final_issues:
        raise RuntimeError(f"Unresolved isolation violations: {final_issues}")

    # Compute final audit statistics
    all_dhashes = [pilot_dhash] + [r["_dhash_int"] for r in records]
    all_shas = [pilot_sha] + [r["first_frame_sha256"] for r in records]
    min_dhash_dist = min(
        hamming_dist(all_dhashes[i], all_dhashes[j])
        for i in range(len(all_dhashes))
        for j in range(i + 1, len(all_dhashes))
    )
    dev_recs = [r for r in records if r["split"] == "dev"]
    hold_recs = [r for r in records if r["split"] == "heldout_locked"]
    cross_jacs = [
        jaccard(content_tokens(a["prompt"]), content_tokens(b["prompt"]))
        for a in dev_recs
        for b in hold_recs
    ]
    all_jacs = [
        jaccard(content_tokens(records[i]["prompt"]), content_tokens(records[j]["prompt"]))
        for i in range(len(records))
        for j in range(i + 1, len(records))
    ]
    pilot_jacs = [jaccard(pilot_tokens, content_tokens(r["prompt"])) for r in records]

    # Strip internal _dhash_int before writing jsonl
    clean_records = [{k: v for k, v in r.items() if k != "_dhash_int"} for r in records]
    dev_clean = [r for r in clean_records if r["split"] == "dev"]
    hold_clean = [r for r in clean_records if r["split"] == "heldout_locked"]

    (SPLITS_DIR / "cases_dev.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in dev_clean) + "\n", encoding="utf-8"
    )
    (SPLITS_DIR / "cases_heldout_LOCKED.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in hold_clean) + "\n", encoding="utf-8"
    )
    (SPLITS_DIR / "cases.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in clean_records) + "\n", encoding="utf-8"
    )

    heldout_lock_sha = hashlib.sha256((SPLITS_DIR / "cases_heldout_LOCKED.jsonl").read_bytes()).hexdigest()
    dev_sha = hashlib.sha256((SPLITS_DIR / "cases_dev.jsonl").read_bytes()).hexdigest()
    total_cached_bytes = sum(r["cached_bytes"] for r in clean_records)

    audit = {
        "pilot_image": str(PILOT_IMAGE_PATH.relative_to(ROOT)).replace("\\", "/"),
        "pilot_sha256": pilot_sha,
        "pilot_dhash64": f"0x{pilot_dhash:016x}",
        "total_eval_cases": len(clean_records),
        "dev_cases": len(dev_clean),
        "heldout_cases": len(hold_clean),
        "unique_sha256_including_pilot": len(set(all_shas)),
        "min_pairwise_dhash_hamming": min_dhash_dist,
        "max_cross_split_prompt_jaccard": round(max(cross_jacs), 4),
        "max_any_pair_prompt_jaccard": round(max(all_jacs), 4),
        "max_pilot_prompt_jaccard": round(max(pilot_jacs), 4),
        "heldout_manifest_lock_sha256": heldout_lock_sha,
        "dev_manifest_sha256": dev_sha,
        "total_cached_input_bytes": total_cached_bytes,
        "total_cached_input_mb": round(total_cached_bytes / (1024 * 1024), 3),
        "breakdown_dev": {
            "by_category": {c: sum(1 for r in dev_clean if r["category"] == c) for c in ["environment", "object", "human"]},
            "by_condition": {t: sum(1 for r in dev_clean if r["condition_id"] == t) for t in ["translate_square", "lrlr_sym_0p75dpf", "lrlrlr_sym_1dpf", "lrud_sym_0p75dpf"]},
        },
        "breakdown_heldout": {
            "by_category": {c: sum(1 for r in hold_clean if r["category"] == c) for c in ["environment", "object", "human"]},
            "by_condition": {t: sum(1 for r in hold_clean if r["condition_id"] == t) for t in ["translate_square", "lrlr_sym_0p75dpf", "lrlrlr_sym_1dpf", "lrud_sym_0p75dpf"]},
        },
        "cases": [
            {
                "uid": r["uid"], "split": r["split"], "category": r["category"],
                "subtype": r["subtype"], "condition_id": r["condition_id"],
                "source_case_id": r["source_case_id"], "cf_case_id": r["camera_following_case_id"],
                "camera_action_value": r["camera_action_value"],
                "expected_revisits": r["expected_revisits"],
                "sha256_prefix": r["first_frame_sha256"][:12],
                "target_label": r["target_label"],
                "prompt_head": r["prompt"][:90],
            }
            for r in clean_records
        ],
    }
    (SPLITS_DIR / "split_audit_summary.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in audit.items() if k != "cases"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
