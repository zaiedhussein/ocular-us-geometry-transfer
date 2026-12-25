#!/usr/bin/env python3
"""
Multi-Geometry Ocular Ultrasound Training and External ERDES Evaluation Runner
===============================================================================
STRICT PROVENANCE RULE:
- NEVER modifies existing `outputs/benchmark_suite/`, `outputs/primary_ablation/`,
  or `outputs/exploratory_controls/`.
- Writes ALL outputs cleanly to `--out-dir` with crash-safe atomic mirroring to
  `--backup-dir` (e.g., Google Drive).

Capabilities:
1. Auto-discovers existing `*_fp16.pt` checkpoints across `--ckpt-search-dirs`.
   For any `(arm, seed)` missing a checkpoint, retrains identically under the locked
   Benchmark / Post-hoc protocol (`E1..E7` 5 seeds; `C_ASL`, `C_Q2L`, `Legacy EffNet-1x`,
   `Legacy EffNet-5x`, `C_HFlip`, `C_EffMfan` 3 seeds), permanently saving `*_fp16.pt`,
   `*_val_preds.npz`, `*_test_preds.npz` (PLUS `z_dir`, `delta`, `gate` for `E4`/`E6`!).
2. Audits `detect_sector_cone` and `_estimate_left_apex_with_diag` across ALL `1,269`
   official ERDES test clips (`6,345` frames) and ALL `5,381` full-release clips
   (`26,905` frames), saving JSON/CSV telemetry and generating the 12-clip visual
   ERDES Orientation & Apex-Fit Montage (`fig_s_erdes_orientation_montage.png/.pdf`).
3. Runs strictly zero-shot multi-geometry inference across ALL `5,381` ERDES clips
   (official test `1,077`/`230` + strictly untouched `4,112` confirmation clips!) under:
     - `auto_sector`      : original automatic chord-divergence detector
     - `linear_top`       : explicit forced `orientation="top"` (`np.rot90(k=1)`)
     - `linear_top_rect`  : forced `orientation="top"` + parallel linear-array coords
     - `legacy_crop`      : Oculo official `CROP_PCT=(20,6,9,20)` (for Legacy EffNet)
4. Runs 15-frame `[5%, 95%]` temporal sampling sensitivity on the `1,269` official
   ERDES test clips under `linear_top` (Minor #8).
5. Runs the fixed CUDA L4 + CPU latency benchmark (Minor #7, no `imread_rgb` double-count).
6. Supports `--smoke` for rapid local CPU verification on synthetic data before GPU runs.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
import hashlib
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_oculo_core import (  # noqa: E402
    SHORT_NAMES,
    InMemoryLegacyLoader,
    InMemoryLegacyStore,
    InMemoryPALoader,
    InMemoryPAStore,
    _crop_legacy_rgb,
    _file_sha256,
    _move_batch,
    _set_seed,
    compute_val_metrics,
    prewarm_pa_cache,
    save_key_fp16_checkpoint,
    train_and_eval_arm,
)
from scripts.train_exploratory_controls import (  # noqa: E402
    DualFlipSpatialPALoader,
)
from scripts.train_benchmark_suite import (  # noqa: E402
    BackupMirror,
    PRIMARY_7_ARMS,
    _atomic_save_npz,
    _reload_primary_ablation_checkpoint,
    _resolve_erdes_video_path,
    build_benchmark_arm_registry,
)
from src.oof_safe_trainer import compute_oof_benefit_targets, dampen_pos_weights  # noqa: E402
from src.polar_acoustic_net import TARGET_5_COLS, AsyncEMAShadowHeadBank, PolarAcousticNet  # noqa: E402
from src.polar_acoustic import (  # noqa: E402
    _canonicalize_to_left,
    _estimate_left_apex_with_diag,
    de_render_console_overlays,
    detect_sector_cone,
    prepare_polar_acoustic_inputs,
)

ALL_13_ARMS: Tuple[str, ...] = (
    "E1_M0_Clean",
    "E2_M1_PCARP",
    "E3_M2_AZQ",
    "E4_M3a_SafeOOF_Only",
    "E5_M3b_AsyncEMA_Only",
    "E6_M4_Full",
    "E7_Spec5x_Tuned",
    "C_ASL_Clean",
    "C_Query2Label_Clean",
    "P1_EffNetB0_1x_LegacyCrop_BCE",
    "P1_EffNetB0_5x_LegacyCrop_Spec",
    "C_HFlip",
    "C_EffMfan",
)

CORE_7_ARMS: Tuple[str, ...] = (
    "E1_M0_Clean",
    "E2_M1_PCARP",
    "E3_M2_AZQ",
    "E4_M3a_SafeOOF_Only",
    "C_HFlip",
    "C_EffMfan",
    "P1_EffNetB0_1x_LegacyCrop_BCE",
)

DEFAULT_SEEDS_BY_ARM: Dict[str, List[int]] = {
    "E1_M0_Clean": [0, 1, 2, 3, 4],
    "E2_M1_PCARP": [0, 1, 2, 3, 4],
    "E3_M2_AZQ": [0, 1, 2, 3, 4],
    "E4_M3a_SafeOOF_Only": [0, 1, 2, 3, 4],
    "E5_M3b_AsyncEMA_Only": [0, 1, 2, 3, 4],
    "E6_M4_Full": [0, 1, 2, 3, 4],
    "E7_Spec5x_Tuned": [0, 1, 2, 3, 4],
    "C_ASL_Clean": [0, 1, 2],
    "C_Query2Label_Clean": [0, 1, 2],
    "P1_EffNetB0_1x_LegacyCrop_BCE": [0, 1, 2],
    "P1_EffNetB0_5x_LegacyCrop_Spec": [0, 1, 2],
    "C_HFlip": [0, 1, 2],
    "C_EffMfan": [0, 1, 2],
}

# Leaf folder -> compact integer subtype code for macular-status stratification
SUBTYPE_CODE_MAP: Dict[str, int] = {
    "Non_Retinal_Detachment/Normal": 0,
    "Non_Retinal_Detachment/Posterior_Vitreous_Detachment": 1,
    "Retinal_Detachment/Macula_Intact/ND": 2,
    "Retinal_Detachment/Macula_Intact/TD": 3,
    "Retinal_Detachment/Macula_Detached/TD": 4,
    "Retinal_Detachment/Macula_Detached/Bilateral": 5,
}


def subtype_code_from_path(rel_path: str) -> int:
    norm = str(rel_path).replace("\\", "/").lstrip("/")
    if norm.startswith("clips/"):
        norm = norm[len("clips/") :]
    folder = "/".join(norm.split("/")[:-1])
    return SUBTYPE_CODE_MAP.get(folder, -1)


def build_all_13_arm_registry(pretrained: bool = True) -> Dict[str, Dict[str, object]]:
    """Unified registry for all 13 benchmark models (11 prespecified + 2 exploratory controls)."""
    reg = build_benchmark_arm_registry(pretrained=pretrained)
    reg["C_HFlip"] = {
        "priority": 21,
        "arm_tag": "C_HFlip",
        "mode": "joint",
        "track": "pa_dualflip",
        "aug_mode": "e1_hflip",
        "use_polar": False,
        "loss_mode": "bce_pw",
        "use_pc_arp": False,
        "use_az_q": False,
        "use_safe_oof": False,
        "use_async_ema": False,
        "lr_mult": 1.0,
        "grad_accum_steps": 1,
        "selection_metric": "ap_bce",
        "builder": (
            lambda pr=pretrained: PolarAcousticNet(
                "convnext_tiny", 5, "joint", pr, use_pc_arp=False, use_az_q=False, use_safe_oof=False
            )
        ),
    }
    reg["C_EffMfan"] = {
        "priority": 22,
        "arm_tag": "C_EffMfan",
        "mode": "joint",
        "track": "pa_dualflip",
        "aug_mode": "eff_mfan",
        "use_polar": False,
        "loss_mode": "bce_pw",
        "use_pc_arp": False,
        "use_az_q": False,
        "use_safe_oof": False,
        "use_async_ema": False,
        "lr_mult": 1.0,
        "grad_accum_steps": 1,
        "selection_metric": "ap_bce",
        "builder": (
            lambda pr=pretrained: PolarAcousticNet(
                "efficientnet_b0", 5, "joint", pr, use_pc_arp=False, use_az_q=False, use_safe_oof=False
            )
        ),
    }
    return reg


def _decode_k_frames(
    video_path: Path, n_frames: int = 5, lo_frac: float = 0.2, hi_frac: float = 0.8
) -> Optional[List[np.ndarray]]:
    """Decode `n_frames` evenly spaced frames in `[lo_frac, hi_frac]` of a video clip.
    Uses single-pass sequential grab/retrieve with retry backoff so overlayfs write contention
    never triggers OpenCV/FFmpeg random-seek stream timeouts or silently drops clips."""
    for attempt in range(3):
        cap = cv2.VideoCapture(str(video_path))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if n <= 0:
            cap.release()
            time.sleep(0.5 * (attempt + 1))
            continue
        raw_idx = np.round(np.linspace(lo_frac * (n - 1), hi_frac * (n - 1), n_frames)).astype(int)
        indices = np.unique(np.clip(raw_idx, 0, n - 1)).tolist()
        target_set = set(indices)
        max_idx = indices[-1]
        frames: List[np.ndarray] = []
        ok_seq = True
        for fi in range(max_idx + 1):
            if not cap.grab():
                ok_seq = False
                break
            if fi in target_set:
                ok, bgr = cap.retrieve()
                if not ok or bgr is None:
                    ok_seq = False
                    break
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        cap.release()
        if ok_seq and len(frames) == len(indices):
            return frames
        # Fallback: direct seek pass on retry if container frame count exceeded sequential grab
        if attempt >= 1:
            cap = cv2.VideoCapture(str(video_path))
            frames = []
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    frames = []
                    break
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            cap.release()
            if len(frames) == len(indices):
                return frames
        time.sleep(0.5 * (attempt + 1))
    return None


def _load_erdes_all_manifests(erdes_dir: Path, include_full_5381: bool = True) -> Dict[str, object]:
    """Read official ERDES test splits + full train/val/test manifests for 5,381-clip coverage."""
    nonrd_test = pd.read_csv(erdes_dir / "splits" / "non_rd_vs_rd" / "test.csv")
    pvd_test = pd.read_csv(erdes_dir / "splits" / "pvd_vs_rd" / "test.csv")

    all_nonrd_dfs = [nonrd_test]
    all_pvd_dfs = [pvd_test]
    untouched_nonrd_dfs: List[pd.DataFrame] = []
    untouched_pvd_dfs: List[pd.DataFrame] = []

    if include_full_5381:
        for split_name in ("train.csv", "val.csv"):
            p_nr = erdes_dir / "splits" / "non_rd_vs_rd" / split_name
            p_pv = erdes_dir / "splits" / "pvd_vs_rd" / split_name
            if p_nr.exists():
                df_s = pd.read_csv(p_nr)
                all_nonrd_dfs.append(df_s)
                untouched_nonrd_dfs.append(df_s)
            if p_pv.exists():
                df_s = pd.read_csv(p_pv)
                all_pvd_dfs.append(df_s)
                untouched_pvd_dfs.append(df_s)

    df_nonrd_full = pd.concat(all_nonrd_dfs, ignore_index=True).drop_duplicates(subset=["path"])
    df_pvd_full = pd.concat(all_pvd_dfs, ignore_index=True).drop_duplicates(subset=["path"])

    test_paths_union = set(nonrd_test["path"].astype(str).tolist()) | set(pvd_test["path"].astype(str).tolist())
    unique_paths = sorted(set(df_nonrd_full["path"].astype(str).tolist()) | set(df_pvd_full["path"].astype(str).tolist()))

    # Strictly unseen clips = clips appearing in NEITHER official test split (4,112 clips in full ERDES)
    df_untouched_nonrd = df_nonrd_full[~df_nonrd_full["path"].astype(str).isin(test_paths_union)].reset_index(drop=True)
    df_untouched_pvd = df_pvd_full[~df_pvd_full["path"].astype(str).isin(test_paths_union)].reset_index(drop=True)

    return {
        "unique_paths": unique_paths,
        "nonrd_test": nonrd_test,
        "pvd_test": pvd_test,
        "nonrd_full": df_nonrd_full,
        "pvd_full": df_pvd_full,
        "nonrd_untouched": df_untouched_nonrd,
        "pvd_untouched": df_untouched_pvd,
        "test_paths_union": sorted(test_paths_union),
    }


def _build_erdes_mode_chunk_worker(
    task: Tuple[int, List[str], str, str, str, int, int, int, int, float, float]
) -> Tuple[str, List[str], List[int], List[Dict[str, object]]]:
    """Picklable worker building one compact FP16 NPZ chunk for a given geometry mode + logging orientation telemetry."""
    (
        chunk_idx,
        rel_paths,
        erdes_dir_s,
        cache_dir_s,
        mode,
        out_size,
        n_r,
        n_theta,
        n_frames,
        lo_frac,
        hi_frac,
    ) = task
    erdes_dir = Path(erdes_dir_s)
    chunk_p = Path(cache_dir_s) / f"chunk_{chunk_idx:04d}.npz"
    meta_p = Path(cache_dir_s) / f"chunk_{chunk_idx:04d}_meta.json"
    if chunk_p.exists() and meta_p.exists():
        with np.load(chunk_p, allow_pickle=True) as z:
            m = json.loads(meta_p.read_text(encoding="utf-8"))
            return str(chunk_p), z["rel_paths"].tolist(), [int(x) for x in z["frame_counts"].tolist()], m

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    bscan_l, mfan_l, spolar_l, pcoords_l, c2p_l, leg_l = [], [], [], [], [], []
    kept_paths: List[str] = []
    frame_counts: List[int] = []
    clip_telemetry: List[Dict[str, object]] = []

    for rel_p in rel_paths:
        vp = _resolve_erdes_video_path(erdes_dir, rel_p)
        if vp is None:
            continue
        frames = _decode_k_frames(vp, n_frames=n_frames, lo_frac=lo_frac, hi_frac=hi_frac)
        if not frames:
            continue
        kept_paths.append(rel_p)
        frame_counts.append(len(frames))
        orient_list: List[str] = []
        auto_orient_list: List[str] = []
        tie_count = 0
        rect_count = 0
        apex_fb_count = 0
        fan_ratios: List[float] = []
        margins: List[float] = []

        for fr in frames:
            if mode == "legacy_crop":
                leg_l.append(_crop_legacy_rgb(fr, out_size).transpose(2, 0, 1))
            else:
                p = prepare_polar_acoustic_inputs(
                    fr, out_size=out_size, n_r=n_r, n_theta=n_theta, probe_geometry=mode
                )
                # Store grayscale bscan as uint8 (6x smaller than float16 3-channel, bit-identical)
                bscan_l.append(np.asarray(p["bscan_u8"][:, :, 0], dtype=np.uint8))
                mfan_l.append((np.asarray(p["m_fan_512"]) > 0.5).astype(np.uint8))
                spolar_l.append(np.asarray(p["s_polar"], dtype=np.float16))
                pcoords_l.append(np.asarray(p["polar_coords_512"], dtype=np.float16))
                c2p_l.append(np.asarray(p["c2p_grid_512"], dtype=np.float16))
                pm = p["meta"]  # type: ignore[assignment]
                orient_list.append(str(pm["orientation"]))
                auto_orient_list.append(str(pm["auto_orientation"]))
                tie_count += int(bool(pm["orientation_is_tie"]))
                rect_count += int(bool(pm["is_near_rectangular"]))
                apex_fb_count += int(bool(pm["apex_fallback"]))
                fan_ratios.append(float(pm["fan_area_ratio"]))
                margins.append(float(pm["orientation_score_margin"]))

        if mode != "legacy_crop":
            clip_telemetry.append(
                {
                    "path": rel_p,
                    "subtype_code": subtype_code_from_path(rel_p),
                    "n_frames": len(frames),
                    "frame_shape": [int(frames[0].shape[0]), int(frames[0].shape[1])],
                    "orientations": orient_list,
                    "auto_orientations": auto_orient_list,
                    "n_unique_auto_orient": len(set(auto_orient_list)),
                    "tie_frames": tie_count,
                    "near_rect_frames": rect_count,
                    "apex_fallback_frames": apex_fb_count,
                    "mean_fan_area_ratio": round(float(np.mean(fan_ratios)), 4),
                    "mean_score_margin": round(float(np.mean(margins)), 3),
                }
            )

    if not kept_paths:
        return "", [], [], []

    chunk_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = chunk_p.with_name(f"{chunk_p.stem}.tmp_{os.getpid()}.npz")
    if mode == "legacy_crop":
        np.savez(
            tmp_p,
            legacy_u8=np.stack(leg_l, axis=0),
            rel_paths=np.asarray(kept_paths, dtype=object),
            frame_counts=np.asarray(frame_counts, dtype=np.int64),
        )
    else:
        np.savez(
            tmp_p,
            bscan_gray_u8=np.stack(bscan_l, axis=0),
            m_fan_512=np.stack(mfan_l, axis=0),
            s_polar=np.stack(spolar_l, axis=0),
            polar_coords_512=np.stack(pcoords_l, axis=0),
            c2p_grid_512=np.stack(c2p_l, axis=0),
            rel_paths=np.asarray(kept_paths, dtype=object),
            frame_counts=np.asarray(frame_counts, dtype=np.int64),
        )
    tmp_p.replace(chunk_p)
    meta_p.write_text(json.dumps(clip_telemetry), encoding="utf-8")
    return str(chunk_p), kept_paths, frame_counts, clip_telemetry


def prepare_erdes_mode_bundle(
    erdes_dir: Path,
    manifests: Dict[str, object],
    mode: str,
    cache_dir: Path,
    subset_paths: Optional[List[str]] = None,
    out_size: int = 512,
    n_r: int = 256,
    n_theta: int = 128,
    n_frames: int = 5,
    lo_frac: float = 0.2,
    hi_frac: float = 0.8,
    workers: int = 4,
    chunk_size: int = 64,
) -> Dict[str, object]:
    """Build disk-backed FP16 chunks for a specific ERDES geometry mode & frame-sampling config."""
    target_paths: List[str] = subset_paths if subset_paths is not None else manifests["unique_paths"]  # type: ignore[assignment]
    mode_cache = cache_dir / f"{mode}_s{out_size}_f{n_frames}"
    mode_cache.mkdir(parents=True, exist_ok=True)

    # Keep peak host RAM bounded per worker (~320 frames/chunk -> ~1.1 GB uncompressed,
    # ~2.2 GB peak during np.stack) regardless of n_frames (e.g., 15-frame sensitivity).
    cs = max(1, min(int(chunk_size), int(round(int(chunk_size) * 5.0 / max(1, int(n_frames))))))
    eff_workers = min(int(workers), 2) if int(n_frames) > 5 else int(workers)
    tasks = [
        (
            i,
            target_paths[i * cs : (i + 1) * cs],
            str(erdes_dir),
            str(mode_cache),
            mode,
            int(out_size),
            int(n_r),
            int(n_theta),
            int(n_frames),
            float(lo_frac),
            float(hi_frac),
        )
        for i in range((len(target_paths) + cs - 1) // cs)
    ]

    if eff_workers > 1 and len(tasks) > 1:
        import multiprocessing as _mp
        with ProcessPoolExecutor(max_workers=eff_workers, mp_context=_mp.get_context("spawn")) as pool:
            results = []
            for done_c, res in enumerate(pool.map(_build_erdes_mode_chunk_worker, tasks), start=1):
                results.append(res)
                if done_c % 10 == 0 or done_c == len(tasks):
                    print(f"  [ERDES CHUNK '{mode}'] {done_c}/{len(tasks)} chunks built", flush=True)
    else:
        results = [_build_erdes_mode_chunk_worker(t) for t in tasks]

    chunk_files: List[str] = []
    ordered_paths: List[str] = []
    clip_slices: List[Tuple[int, int]] = []
    telemetry: List[Dict[str, object]] = []
    cursor = 0
    for cp_s, kept_paths, fcounts, telem in results:
        if not cp_s or not kept_paths:
            continue
        chunk_files.append(cp_s)
        telemetry.extend(telem)
        for rel_p, nf in zip(kept_paths, fcounts):
            ordered_paths.append(rel_p)
            clip_slices.append((cursor, cursor + int(nf)))
            cursor += int(nf)

    if not ordered_paths:
        raise FileNotFoundError(f"Zero readable ERDES clips resolved under {erdes_dir}")

    path_to_idx = {p: i for i, p in enumerate(ordered_paths)}

    def _index_df(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        rows = [r for r in df.to_dict("records") if str(r["path"]) in path_to_idx]
        idx = np.asarray([path_to_idx[str(r["path"])] for r in rows], dtype=np.int64)
        y = np.asarray([int(r["label"]) for r in rows], dtype=np.int64)
        return idx, y

    nonrd_test_idx, nonrd_test_y = _index_df(manifests["nonrd_test"])  # type: ignore[arg-type]
    pvd_test_idx, pvd_test_y = _index_df(manifests["pvd_test"])  # type: ignore[arg-type]
    nonrd_full_idx, nonrd_full_y = _index_df(manifests["nonrd_full"])  # type: ignore[arg-type]
    pvd_full_idx, pvd_full_y = _index_df(manifests["pvd_full"])  # type: ignore[arg-type]
    nonrd_unseen_idx, nonrd_unseen_y = _index_df(manifests["nonrd_untouched"])  # type: ignore[arg-type]
    pvd_unseen_idx, pvd_unseen_y = _index_df(manifests["pvd_untouched"])  # type: ignore[arg-type]
    subtype_codes = np.asarray([subtype_code_from_path(p) for p in ordered_paths], dtype=np.int64)

    return {
        "mode": mode,
        "n_frames_cfg": int(n_frames),
        "chunk_files": chunk_files,
        "n_total_frames": int(cursor),
        "ordered_paths": np.asarray(ordered_paths, dtype=object),
        "clip_slices": np.asarray(clip_slices, dtype=np.int64),
        "subtype_codes": subtype_codes,
        "nonrd_idx": nonrd_test_idx,
        "nonrd_y": nonrd_test_y,
        "pvd_idx": pvd_test_idx,
        "pvd_y": pvd_test_y,
        "nonrd_full_idx": nonrd_full_idx,
        "nonrd_full_y": nonrd_full_y,
        "pvd_full_idx": pvd_full_idx,
        "pvd_full_y": pvd_full_y,
        "nonrd_unseen_idx": nonrd_unseen_idx,
        "nonrd_unseen_y": nonrd_unseen_y,
        "pvd_unseen_idx": pvd_unseen_idx,
        "pvd_unseen_y": pvd_unseen_y,
        "telemetry": telemetry,
    }


def _summarize_orientation_telemetry(telemetry: List[Dict[str, object]], test_paths_set: set) -> Dict[str, object]:
    """Aggregate exact orientation, tie, apex-fallback, and intra-clip flip rates."""
    def _agg(rows: List[Dict[str, object]]) -> Dict[str, object]:
        if not rows:
            return {"n_clips": 0, "n_frames": 0}
        orient_counts = {"left": 0, "right": 0, "top": 0, "bottom": 0}
        n_frames = 0
        tie_f = 0
        rect_f = 0
        apex_fb = 0
        flip_clips = 0
        by_sub: Dict[int, Dict[str, int]] = {}
        for r in rows:
            nf = int(r["n_frames"])
            n_frames += nf
            tie_f += int(r["tie_frames"])
            rect_f += int(r["near_rect_frames"])
            apex_fb += int(r["apex_fallback_frames"])
            if int(r["n_unique_auto_orient"]) >= 2:
                flip_clips += 1
            sc = int(r["subtype_code"])
            if sc not in by_sub:
                by_sub[sc] = {"clips": 0, "frames": 0, "left": 0, "right": 0, "top": 0, "bottom": 0, "flip_clips": 0, "apex_fb": 0}
            by_sub[sc]["clips"] += 1
            by_sub[sc]["frames"] += nf
            by_sub[sc]["apex_fb"] += int(r["apex_fallback_frames"])
            if int(r["n_unique_auto_orient"]) >= 2:
                by_sub[sc]["flip_clips"] += 1
            for o in r["auto_orientations"]:  # type: ignore[attr-defined]
                orient_counts[str(o)] = orient_counts.get(str(o), 0) + 1
                by_sub[sc][str(o)] = by_sub[sc].get(str(o), 0) + 1
        mis_f = n_frames - orient_counts["top"]
        return {
            "n_clips": len(rows),
            "n_frames": n_frames,
            "auto_orientation_counts": orient_counts,
            "auto_orientation_pct": {k: round(100.0 * v / max(1, n_frames), 2) for k, v in orient_counts.items()},
            "misoriented_frames_count": mis_f,
            "misoriented_frames_pct": round(100.0 * mis_f / max(1, n_frames), 2),
            "exact_tie_frames_count": tie_f,
            "exact_tie_frames_pct": round(100.0 * tie_f / max(1, n_frames), 2),
            "near_rectangular_frames_pct": round(100.0 * rect_f / max(1, n_frames), 2),
            "apex_fallback_frames_count": apex_fb,
            "apex_fallback_frames_pct": round(100.0 * apex_fb / max(1, n_frames), 2),
            "intra_clip_flipping_clips_count": flip_clips,
            "intra_clip_flipping_clips_pct": round(100.0 * flip_clips / max(1, len(rows)), 2),
            "by_subtype_code": by_sub,
        }

    test_rows = [r for r in telemetry if str(r["path"]) in test_paths_set]
    return {
        "official_test_subset": _agg(test_rows),
        "all_evaluated_clips": _agg(telemetry),
    }


def generate_erdes_orientation_montage(
    erdes_dir: Path,
    telemetry: List[Dict[str, object]],
    out_png: Path,
    out_pdf: Path,
) -> None:
    """Create a 12-clip publication montage across all 6 ERDES diagnostic folders showing
    (1) Raw YOLOv8 linear crop, (2) Broken auto_sector output + fallback apex,
    (3) Forced linear_top alignment, and (4) linear_top_rect axial depth coordinate map."""
    code_labels = {
        0: "Normal",
        1: "PVD",
        2: "MI / Nasal RD",
        3: "MI / Temporal RD",
        4: "MD / Temporal RD",
        5: "MD / Bilateral RD",
    }
    picks: List[Dict[str, object]] = []
    for code in range(6):
        cands = [r for r in telemetry if int(r["subtype_code"]) == code]
        # Prefer one misoriented ("bottom" or "left") clip + one flipping clip per class
        bad = [r for r in cands if "bottom" in r["auto_orientations"] or int(r["n_unique_auto_orient"]) >= 2]  # type: ignore[operator]
        chosen = (bad[:2] if len(bad) >= 2 else (bad + [c for c in cands if c not in bad])[:2])
        picks.extend(chosen)
    if not picks:
        return

    n_rows = min(12, len(picks))
    fig, axes = plt.subplots(n_rows, 4, figsize=(7.1, 1.38 * n_rows), dpi=300)
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)
    col_titles = [
        "Raw ERDES\nLinear Crop",
        "Auto-Sector Output\n(Actual Detector)",
        "Corrected Linear-Top\n(Forced 90° CCW)",
        "Linear-Array Depth\nMap (r_lin)",
    ]
    for c, ttl in enumerate(col_titles):
        axes[0, c].set_title(ttl, fontsize=7.6, fontweight="bold", pad=4)

    for r_i, rec in enumerate(picks[:n_rows]):
        rel_p = str(rec["path"])
        vp = _resolve_erdes_video_path(erdes_dir, rel_p)
        if vp is None:
            continue
        frs = _decode_k_frames(vp, n_frames=5, lo_frac=0.2, hi_frac=0.8)
        if not frs:
            continue
        # Pick the mid frame (or first misoriented frame)
        mid_idx = len(frs) // 2
        auto_os = rec["auto_orientations"]  # type: ignore[index]
        for fi, ao in enumerate(auto_os):  # type: ignore[arg-type]
            if ao == "bottom":
                mid_idx = fi
                break
        fr = frs[min(mid_idx, len(frs) - 1)]
        p_auto = prepare_polar_acoustic_inputs(fr, out_size=256, n_r=128, n_theta=64, probe_geometry="auto_sector")
        p_lin = prepare_polar_acoustic_inputs(fr, out_size=256, n_r=128, n_theta=64, probe_geometry="linear_top")
        p_rect = prepare_polar_acoustic_inputs(fr, out_size=256, n_r=128, n_theta=64, probe_geometry="linear_top_rect")

        ma = p_auto["meta"]  # type: ignore[assignment]
        axes[r_i, 0].imshow(fr)
        axes[r_i, 0].set_ylabel(
            f"{code_labels.get(int(rec['subtype_code']), '?')}\n({Path(rel_p).stem})",
            fontsize=6.8,
            fontweight="bold",
        )
        axes[r_i, 1].imshow(p_auto["bscan_u8"])
        axes[r_i, 1].text(
            4,
            18,
            f"auto={ma['auto_orientation']} | fb={int(ma['apex_fallback'])}",
            color="yellow" if ma["auto_orientation"] != "top" else "lime",
            fontsize=6.4,
            fontweight="bold",
            bbox=dict(facecolor="black", alpha=0.65, pad=1.2, edgecolor="none"),
        )
        axes[r_i, 2].imshow(p_lin["bscan_u8"])
        axes[r_i, 2].text(
            4,
            18,
            "forced=top (ant->post)",
            color="cyan",
            fontsize=6.4,
            fontweight="bold",
            bbox=dict(facecolor="black", alpha=0.65, pad=1.2, edgecolor="none"),
        )
        r_lin = p_rect["polar_coords_512"][0]
        m_sq = p_rect["m_fan_512"][0] > 0.5
        disp = np.where(m_sq, r_lin, np.nan)
        axes[r_i, 3].imshow(p_rect["bscan_u8"], alpha=0.55)
        axes[r_i, 3].imshow(disp, cmap="viridis", alpha=0.55, vmin=0.0, vmax=1.0)

        for c in range(4):
            axes[r_i, c].set_xticks([])
            axes[r_i, c].set_yticks([])

    plt.tight_layout(pad=0.35, h_pad=0.30, w_pad=0.25)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def _eval_model_on_loader_with_telemetry(
    model: nn.Module,
    loader,
    device: torch.device,
    ema_bank: Optional[AsyncEMAShadowHeadBank] = None,
) -> Dict[str, np.ndarray]:
    """Run deterministic inference on Oculo loader returning logits, labels, plus z_dir/delta/gate if PolarAcousticNet."""
    model.eval()
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    logits_l, labels_l, zdir_l, delta_l, gate_l = [], [], [], [], []
    with torch.no_grad():
        for raw_b in loader:
            b = _move_batch(raw_b, device)
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                if ema_bank is not None and isinstance(model, PolarAcousticNet):
                    out = ema_bank.predict_consolidated_single_trunk(
                        model,
                        b["bscan"],
                        s_polar=b.get("s_polar"),
                        polar_coords=b.get("polar_coords"),
                        c2p_grid=b.get("c2p_grid"),
                        m_fan=b.get("m_fan"),
                    )
                elif isinstance(model, PolarAcousticNet):
                    out = model(
                        b["bscan"],
                        s_polar=b.get("s_polar"),
                        polar_coords=b.get("polar_coords"),
                        c2p_grid=b.get("c2p_grid"),
                        m_fan=b.get("m_fan"),
                    )
                else:
                    out = model(b["bscan"])
            logits_l.append(out["logits"].float().cpu().numpy())
            labels_l.append(b["labels"].float().cpu().numpy())
            if "z_dir" in out and out["z_dir"] is not None:
                zdir_l.append(out["z_dir"].float().cpu().numpy())
            if "delta" in out and out["delta"] is not None:
                delta_l.append(out["delta"].float().cpu().numpy())
            if "gate" in out and out["gate"] is not None:
                gate_l.append(out["gate"].float().cpu().numpy())
    res: Dict[str, np.ndarray] = {
        "logits": np.concatenate(logits_l, axis=0),
        "labels": np.concatenate(labels_l, axis=0),
    }
    if zdir_l:
        res["z_dir"] = np.concatenate(zdir_l, axis=0)
    if delta_l:
        res["delta"] = np.concatenate(delta_l, axis=0)
    if gate_l:
        res["gate"] = np.concatenate(gate_l, axis=0)
    return res


def _eval_models_batch_on_mode_bundle(
    model_entries: Sequence[Tuple[str, int, nn.Module, Optional[AsyncEMAShadowHeadBank]]],
    bundle: Dict[str, object],
    device: torch.device,
    batch_size: int = 32,
    tag: str = "",
) -> List[np.ndarray]:
    """Stream ERDES FP16 chunks ONCE from disk and evaluate a batch of models on identical GPU batches.

    Bit-identical to calling `_eval_model_on_mode_bundle` per model while cutting disk I/O and CPU
    tensor casting by `len(model_entries)`x (up to 26x in Wave 1).
    """
    n_models = len(model_entries)
    if n_models == 0:
        return []
    for _, _, m_obj, _ in model_entries:
        m_obj.eval()

    mean_t = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    is_legacy = str(bundle["mode"]) == "legacy_crop"
    chunk_files: Sequence[str] = bundle["chunk_files"]  # type: ignore[assignment]
    n_chunks = len(chunk_files)

    all_chunks_per_model: List[List[np.ndarray]] = [[] for _ in range(n_models)]
    t0 = time.perf_counter()
    with torch.no_grad():
        for c_idx, chunk_path in enumerate(chunk_files, 1):
            with np.load(str(chunk_path), allow_pickle=False) as z:
                if is_legacy:
                    leg_arr = z["legacy_u8"]
                    n_f = int(leg_arr.shape[0])
                    for st in range(0, n_f, batch_size):
                        ed = min(st + batch_size, n_f)
                        b_t = torch.from_numpy(leg_arr[st:ed]).to(device, non_blocking=True).float()
                        b_t = (b_t.div_(255.0) - mean_t) / std_t
                        if device.type == "cuda":
                            b_t = b_t.contiguous(memory_format=torch.channels_last)
                        for mi, (_, _, m_obj, _) in enumerate(model_entries):
                            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                                out = m_obj(b_t)
                            all_chunks_per_model[mi].append(out["logits"].float().cpu().numpy())
                else:
                    if "bscan_gray_u8" in z:
                        bg_arr = z["bscan_gray_u8"]
                        is_gray_u8 = True
                        n_f = int(bg_arr.shape[0])
                    else:
                        b_arr = z["bscan_3ch"]
                        is_gray_u8 = False
                        n_f = int(b_arr.shape[0])
                    sp_arr = z["s_polar"]
                    pc_arr = z["polar_coords_512"]
                    c2_arr = z["c2p_grid_512"]
                    mf_arr = z["m_fan_512"]
                    for st in range(0, n_f, batch_size):
                        ed = min(st + batch_size, n_f)
                        if is_gray_u8:
                            g_t = torch.from_numpy(bg_arr[st:ed]).to(device, non_blocking=True).float().div_(255.0)
                            b_t = (g_t.unsqueeze(1).expand(-1, 3, -1, -1) - mean_t) / std_t
                        else:
                            b_t = (torch.from_numpy(b_arr[st:ed]).to(device, non_blocking=True).float() - mean_t) / std_t
                        sp_t = torch.from_numpy(sp_arr[st:ed]).to(device, non_blocking=True).float()
                        pc_t = torch.from_numpy(pc_arr[st:ed]).to(device, non_blocking=True).float()
                        c2_t = torch.from_numpy(c2_arr[st:ed]).to(device, non_blocking=True).float()
                        mf_t = torch.from_numpy(mf_arr[st:ed]).to(device, non_blocking=True).float()
                        if device.type == "cuda":
                            b_t = b_t.contiguous(memory_format=torch.channels_last)
                        for mi, (_, _, m_obj, ema_obj) in enumerate(model_entries):
                            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                                if ema_obj is not None and isinstance(m_obj, PolarAcousticNet):
                                    out = ema_obj.predict_consolidated_single_trunk(
                                        m_obj, b_t, s_polar=sp_t, polar_coords=pc_t, c2p_grid=c2_t, m_fan=mf_t
                                    )
                                elif isinstance(m_obj, PolarAcousticNet):
                                    out = m_obj(b_t, s_polar=sp_t, polar_coords=pc_t, c2p_grid=c2_t, m_fan=mf_t)
                                else:
                                    out = m_obj(b_t)
                            all_chunks_per_model[mi].append(out["logits"].float().cpu().numpy())
            if (c_idx % 10 == 0) or (c_idx == n_chunks):
                print(
                    f"  [EVAL '{tag}'] {c_idx}/{n_chunks} chunks ({n_models} models, {time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )
    return [np.concatenate(chunks, axis=0) for chunks in all_chunks_per_model]


def _eval_model_on_mode_bundle(
    model: nn.Module,
    bundle: Dict[str, object],
    device: torch.device,
    batch_size: int = 32,
    ema_bank: Optional[AsyncEMAShadowHeadBank] = None,
) -> np.ndarray:
    """Stream ERDES FP16 chunks from disk and return `(N_frames, C)` logits."""
    return _eval_models_batch_on_mode_bundle(
        [("single", 0, model, ema_bank)], bundle, device, batch_size=batch_size, tag=str(bundle.get("mode", ""))
    )[0]


def _save_erdes_mode_preds(
    path: Path, frame_logits: np.ndarray, bundle: Dict[str, object], mirror: BackupMirror
) -> None:
    _atomic_save_npz(
        path,
        frame_logits=frame_logits.astype(np.float32),
        clip_slices=bundle["clip_slices"],
        ordered_paths=bundle["ordered_paths"],
        subtype_codes=bundle["subtype_codes"],
        nonrd_idx=bundle["nonrd_idx"],
        nonrd_y=bundle["nonrd_y"],
        pvd_idx=bundle["pvd_idx"],
        pvd_y=bundle["pvd_y"],
        nonrd_full_idx=bundle["nonrd_full_idx"],
        nonrd_full_y=bundle["nonrd_full_y"],
        pvd_full_idx=bundle["pvd_full_idx"],
        pvd_full_y=bundle["pvd_full_y"],
        nonrd_unseen_idx=bundle["nonrd_unseen_idx"],
        nonrd_unseen_y=bundle["nonrd_unseen_y"],
        pvd_unseen_idx=bundle["pvd_unseen_idx"],
        pvd_unseen_y=bundle["pvd_unseen_y"],
    )
    mirror.mirror_file(path)


def _find_existing_ckpt(search_dirs: Sequence[Path], fname: str) -> Optional[Path]:
    for d in search_dirs:
        if not d.exists():
            continue
        direct = d / fname
        if direct.is_file():
            return direct
        nested = d / "checkpoints" / fname
        if nested.is_file():
            return nested
    return None


def _create_synthetic_smoke_env(smoke_root: Path) -> Dict[str, Path]:
    """Create tiny synthetic Oculo + ERDES mp4 workspace for fast local CPU end-to-end smoke test."""
    if smoke_root.exists():
        shutil.rmtree(smoke_root)
    raw_dir = smoke_root / "raw_oculo"
    splits_dir = smoke_root / "splits"
    erdes_dir = smoke_root / "erdes"
    raw_dir.mkdir(parents=True)
    splits_dir.mkdir(parents=True)

    rng = np.random.default_rng(123)
    rows_all = []
    for iid in range(1, 25):
        img = np.zeros((256, 256, 3), dtype=np.uint8)
        pts = np.array([[25, 115], [25, 141], [235, 35], [235, 221]], dtype=np.int32)
        cv2.fillConvexPoly(img, pts, (55, 55, 55))
        noise = rng.integers(0, 40, size=(256, 256), dtype=np.uint8)
        m = img[:, :, 0] > 0
        for c in range(3):
            img[:, :, c][m] = np.clip(img[:, :, c][m].astype(np.int16) + noise[m], 0, 255).astype(np.uint8)
        cv2.imwrite(str(raw_dir / f"{iid}.png"), img)
        rows_all.append(
            {
                "image_id": iid,
                TARGET_5_COLS[0]: int(iid % 2 == 0),
                TARGET_5_COLS[1]: int(iid % 4 == 0),
                TARGET_5_COLS[2]: int(iid % 3 == 0),
                TARGET_5_COLS[3]: int(iid % 3 == 0 and iid % 2 == 0),
                TARGET_5_COLS[4]: int(iid % 5 == 0),
            }
        )
    df_all = pd.DataFrame(rows_all)
    df_all.iloc[:12].to_csv(splits_dir / "train.csv", index=False)
    df_all.iloc[12:18].to_csv(splits_dir / "val.csv", index=False)
    df_all.iloc[18:24].to_csv(splits_dir / "test.csv", index=False)

    # Create 12 synthetic ERDES mp4 clips across all 6 diagnostic folders (2 each, 12 frames each)
    erdes_rows_nr_te, erdes_rows_nr_tr, erdes_rows_pvd_te, erdes_rows_pvd_tr = [], [], [], []
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    for code, folder in enumerate(SUBTYPE_CODE_MAP.keys()):
        fdir = erdes_dir / "clips" / folder
        fdir.mkdir(parents=True, exist_ok=True)
        for rep in range(2):
            rel = f"{folder}/{100000 + code}_{rep + 1:05d}.mp4"
            vp = erdes_dir / "clips" / rel
            vw = cv2.VideoWriter(str(vp), fourcc, 15.0, (256, 256))
            for f_i in range(12):
                fr = np.zeros((256, 256, 3), dtype=np.uint8)
                fr[10:246, 36:220] = 35
                fr[14:42, 36:220] = 175
                fr[200:228, 36:220] = 200
                if rep == 0 and f_i % 2 == 0:
                    fr[190:, 36:44] = 0
                    fr[190:, 212:220] = 0
                vw.write(fr)
            vw.release()
            lbl = 1 if code >= 2 else 0
            rec = {"path": rel, "label": lbl}
            if rep == 0:
                erdes_rows_nr_te.append(rec)
                if code >= 1:
                    erdes_rows_pvd_te.append(rec)
            else:
                erdes_rows_nr_tr.append(rec)
                if code >= 1:
                    erdes_rows_pvd_tr.append(rec)

    (erdes_dir / "splits" / "non_rd_vs_rd").mkdir(parents=True, exist_ok=True)
    (erdes_dir / "splits" / "pvd_vs_rd").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(erdes_rows_nr_te).to_csv(erdes_dir / "splits" / "non_rd_vs_rd" / "test.csv", index=False)
    pd.DataFrame(erdes_rows_nr_tr).to_csv(erdes_dir / "splits" / "non_rd_vs_rd" / "train.csv", index=False)
    pd.DataFrame(erdes_rows_pvd_te).to_csv(erdes_dir / "splits" / "pvd_vs_rd" / "test.csv", index=False)
    pd.DataFrame(erdes_rows_pvd_tr).to_csv(erdes_dir / "splits" / "pvd_vs_rd" / "train.csv", index=False)

    # Synthetic OOF donor bank for E4/E6 smoke test
    oof_pt = smoke_root / "oof_donors_smoke.pt"
    torch.save({"u_oof": torch.zeros((12, 5)), "v_oof": torch.zeros((12, 5))}, oof_pt)
    return {
        "train_csv": splits_dir / "train.csv",
        "val_csv": splits_dir / "val.csv",
        "test_csv": splits_dir / "test.csv",
        "raw_dir": raw_dir,
        "erdes_dir": erdes_dir,
        "oof_pt": oof_pt,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-Geometry Ocular Ultrasound Training and 5,381-Clip ERDES Evaluation Runner")
    parser.add_argument("--train-csv", type=str, default=str(ROOT / "splits" / "train.csv"))
    parser.add_argument("--val-csv", type=str, default=str(ROOT / "splits" / "val.csv"))
    parser.add_argument("--test-csv", type=str, default=str(ROOT / "splits" / "test.csv"))
    parser.add_argument("--raw-img-dir", type=str, default=str(ROOT / "data" / "raw_hf" / "images"))
    parser.add_argument("--erdes-dir", type=str, default="")
    parser.add_argument("--cache-dir", type=str, default=str(ROOT / ".cache" / "erdes_multigeometry"))
    parser.add_argument("--oof-pt", type=str, default=str(ROOT / "artifacts" / "oof_donors_train1222.pt"))
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "outputs/erdes_multigeometry"))
    parser.add_argument("--backup-dir", type=str, default="")
    parser.add_argument("--ckpt-search-dirs", nargs="*", default=[])
    parser.add_argument(
        "--arms",
        nargs="+",
        default=["all"],
        help="List of arm names, or 'core' (7 key arms) or 'all' (all 13 arms).",
    )
    parser.add_argument("--seeds", type=int, nargs="*", default=None, help="Override seed list (default: 5s E1-E7, 3s others).")
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--out-size", type=int, default=512)
    parser.add_argument(
        "--erdes-modes",
        nargs="+",
        default=["auto_sector", "linear_top", "linear_top_rect"],
        help="ERDES geometry modes for PA/M_fan models.",
    )
    parser.add_argument("--full-5381", action="store_true", help="Evaluate all 5,381 ERDES clips (test + 4,112 unseen).")
    parser.add_argument("--run-15frame-sensitivity", action="store_true", help="Run 15-frame [5%%,95%%] sensitivity on 1,269 test clips.")
    parser.add_argument("--cleanup-mode-cache", action="store_true", help="Delete each ERDES mode chunk directory after scoring all arms (keeps peak SSD < 110 GB).")
    parser.add_argument("--phase", choices=["all", "train_only", "eval_erdes"], default="all", help="Run Stage-1 Oculo training, Stage-2 ERDES multi-geometry scoring, or both.")
    parser.add_argument("--precache-workers", type=int, default=max(2, min(8, (os.cpu_count() or 4) - 1)))
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Fast local CPU synthetic end-to-end smoke test.")
    args = parser.parse_args()

    if args.smoke:
        smoke_root = Path(args.out_dir) / "_smoke_tmp"
        s_paths = _create_synthetic_smoke_env(smoke_root)
        train_csv = s_paths["train_csv"]
        val_csv = s_paths["val_csv"]
        test_csv = s_paths["test_csv"]
        raw_dir = s_paths["raw_dir"]
        erdes_dir = s_paths["erdes_dir"]
        oof_pt = s_paths["oof_pt"]
        args.out_size = 224
        args.epochs = 1
        args.batch_size = 4
        args.eval_batch_size = 8
        args.precache_workers = 1
        args.chunk_size = 6
        args.no_pretrained = True
        args.full_5381 = True
        args.run_15frame_sensitivity = True
        args.cache_dir = str(smoke_root / "cache")
        selected_arms = ["E1_M0_Clean", "E3_M2_AZQ", "E4_M3a_SafeOOF_Only", "C_HFlip", "P1_EffNetB0_1x_LegacyCrop_BCE"]
        seeds_override = [0]
    else:
        train_csv = Path(args.train_csv)
        val_csv = Path(args.val_csv)
        test_csv = Path(args.test_csv)
        raw_dir = Path(args.raw_img_dir)
        erdes_dir = Path(args.erdes_dir) if args.erdes_dir else None
        oof_pt = Path(args.oof_pt)
        if args.arms == ["all"]:
            selected_arms = list(ALL_13_ARMS)
        elif args.arms == ["core"]:
            selected_arms = list(CORE_7_ARMS)
        else:
            selected_arms = list(args.arms)
        seeds_override = args.seeds

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    print(f"[EVAL RUN START] device={device} arms={len(selected_arms)} full_5381={args.full_5381}", flush=True)

    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    spec_partial_dir = ckpt_dir / "_spec_partials"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    spec_partial_dir.mkdir(parents=True, exist_ok=True)

    mirror = BackupMirror(out_dir, Path(args.backup_dir) if args.backup_dir else None)
    n_restored = mirror.restore_if_missing()
    if n_restored:
        print(f"[BACKUP RESTORE] Restored {n_restored} files from {args.backup_dir}", flush=True)

    ckpt_search_dirs = [ckpt_dir] + [Path(d) for d in args.ckpt_search_dirs if d]
    if args.backup_dir:
        ckpt_search_dirs.append(Path(args.backup_dir) / "checkpoints")

    arm_registry = build_all_13_arm_registry(pretrained=(not args.no_pretrained))
    for arm in selected_arms:
        if arm not in arm_registry:
            raise KeyError(f"Unknown arm '{arm}'. Available: {sorted(arm_registry.keys())}")

    # =========================================================================
    # STAGE 1: Train / Reload Checkpoints & Score Oculo Val/Test (+ z_dir/gate)
    # (Zero ERDES disk space consumed during training!)
    # =========================================================================
    val_df = pd.read_csv(val_csv)
    test_df = pd.read_csv(test_csv)
    val_ids = val_df["image_id"].astype(int).to_numpy()
    test_ids = test_df["image_id"].astype(int).to_numpy()

    jsonl_path = out_dir / "multigeometry_run_log.jsonl"
    log_rows: Dict[Tuple[str, int], Dict[str, object]] = {}
    if jsonl_path.exists():
        for ln in jsonl_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                log_rows[(str(r["arm"]), int(r["seed"]))] = r

    def _record_row(row: Dict[str, object]) -> None:
        log_rows[(str(row["arm"]), int(row["seed"]))] = row
        with jsonl_path.open("w", encoding="utf-8") as fj:
            for _, rv in sorted(log_rows.items()):
                fj.write(json.dumps(rv) + "\n")
        mirror.mirror_file(jsonl_path)

    def _ckpt_exists_for_arm(arm: str, seed: int) -> bool:
        sp = arm_registry[arm]
        if sp["mode"] == "specialist":
            return _find_existing_ckpt(ckpt_search_dirs, f"{arm}_seed{seed}_c3_fp16.pt") is not None
        return _find_existing_ckpt(ckpt_search_dirs, f"{arm}_seed{seed}_fp16.pt") is not None

    if args.phase in ("all", "train_only"):
        need_train_arms = [
            a
            for a in selected_arms
            if any(
                args.overwrite
                or (not _ckpt_exists_for_arm(a, s))
                or (not (ckpt_dir / f"{a}_seed{s}_test_preds.npz").exists())
                for s in (seeds_override if seeds_override is not None else DEFAULT_SEEDS_BY_ARM[a])
            )
        ]
        need_pa_polar = any(str(arm_registry[a].get("track", "pa")) == "pa" for a in need_train_arms)
        need_pa_dual = any(str(arm_registry[a].get("track", "pa")) == "pa_dualflip" for a in need_train_arms)
        need_legacy = any(str(arm_registry[a].get("track", "pa")) == "legacy" for a in need_train_arms)

        tr_pa_store = va_pa_store = te_pa_store = va_pa_loader = te_pa_loader = None
        pos_w = u_oof = b_oof = t_best = None
        if need_pa_polar or need_pa_dual:
            pa_cache = Path(args.cache_dir) / f"oculo_pa_s{args.out_size}"
            prewarm_pa_cache([train_csv, val_csv], raw_dir, pa_cache, workers=args.precache_workers, out_size=args.out_size)
            tr_pa_store = InMemoryPAStore(train_csv, raw_dir, cache_dir=pa_cache, out_size=args.out_size, include_polar=need_pa_polar, workers=args.precache_workers, storage_device=device)
            va_pa_store = InMemoryPAStore(val_csv, raw_dir, cache_dir=pa_cache, out_size=args.out_size, include_polar=need_pa_polar, workers=args.precache_workers, storage_device=device)
            te_pa_store = InMemoryPAStore(test_csv, raw_dir, cache_dir=pa_cache, out_size=args.out_size, include_polar=need_pa_polar, workers=args.precache_workers, storage_device=device, allow_confirmatory_test=True)
            pos_w = dampen_pos_weights(tr_pa_store.get_pos_weights())
            va_pa_loader = InMemoryPALoader(va_pa_store, batch_size=args.eval_batch_size, shuffle=False, augment=False, device=device, seed=0, pad_to_batch=False)
            te_pa_loader = InMemoryPALoader(te_pa_store, batch_size=args.eval_batch_size, shuffle=False, augment=False, device=device, seed=0, pad_to_batch=False)

            if any(arm_registry[a].get("loss_mode") == "safe_oof" for a in need_train_arms):
                if not oof_pt.exists():
                    raise FileNotFoundError(f"Safe-OOF requires donor bank: {oof_pt}")
                blob = torch.load(oof_pt, map_location="cpu", weights_only=True)
                u_oof = blob["u_oof"].float()
                v_oof = blob["v_oof"].float()
                b_oof, t_best = compute_oof_benefit_targets(
                    u_oof, v_oof, torch.tensor(tr_pa_store.df[TARGET_5_COLS].values, dtype=torch.float32), pos_weight=pos_w
                )

        tr_leg_store = va_leg_store = te_leg_store = va_leg_loader = te_leg_loader = None
        pos_w_leg = None
        if need_legacy:
            tr_leg_store = InMemoryLegacyStore(train_csv, raw_dir, out_size=args.out_size, workers=args.precache_workers, storage_device=device)
            va_leg_store = InMemoryLegacyStore(val_csv, raw_dir, out_size=args.out_size, workers=args.precache_workers, storage_device=device)
            te_leg_store = InMemoryLegacyStore(test_csv, raw_dir, out_size=args.out_size, workers=args.precache_workers, storage_device=device, allow_confirmatory_test=True)
            pos_w_leg = dampen_pos_weights(tr_leg_store.get_pos_weights())
            va_leg_loader = InMemoryLegacyLoader(va_leg_store, batch_size=args.eval_batch_size, shuffle=False, augment=False, device=device, seed=0, pad_to_batch=False)
            te_leg_loader = InMemoryLegacyLoader(te_leg_store, batch_size=args.eval_batch_size, shuffle=False, augment=False, device=device, seed=0, pad_to_batch=False)

        for arm in selected_arms:
            sp = arm_registry[arm]
            track = str(sp.get("track", "pa"))
            is_leg = track == "legacy"
            is_dual = track == "pa_dualflip"
            arm_seeds = seeds_override if seeds_override is not None else DEFAULT_SEEDS_BY_ARM[arm]

            for seed in arm_seeds:
                val_npz = ckpt_dir / f"{arm}_seed{seed}_val_preds.npz"
                test_npz = ckpt_dir / f"{arm}_seed{seed}_test_preds.npz"
                if (not args.overwrite) and val_npz.exists() and test_npz.exists() and _ckpt_exists_for_arm(arm, seed):
                    print(f"[STAGE1 SKIP] {arm} seed={seed} ckpt+oculo ready", flush=True)
                    continue

                t_start = time.perf_counter()
                arm_lr = float(args.lr) * float(sp.get("lr_mult", 1.0))  # type: ignore[arg-type]
                reloaded = False

                cur_tr_store = tr_leg_store if is_leg else tr_pa_store
                cur_va_loader = va_leg_loader if is_leg else va_pa_loader
                cur_te_loader = te_leg_loader if is_leg else te_pa_loader
                cur_pos_w = pos_w_leg if is_leg else pos_w
                assert cur_tr_store is not None and cur_va_loader is not None and cur_te_loader is not None and cur_pos_w is not None

                if sp["mode"] == "specialist":
                    n_val, n_test = len(val_df), len(test_df)
                    val_logits = np.zeros((n_val, len(TARGET_5_COLS)), dtype=np.float32)
                    val_labels = np.zeros_like(val_logits)
                    test_logits = np.zeros((n_test, len(TARGET_5_COLS)), dtype=np.float32)
                    test_labels = np.zeros_like(test_logits)

                    for k in range(len(TARGET_5_COLS)):
                        part_p = spec_partial_dir / f"{arm}_seed{seed}_c{k}_preds.npz"
                        part_ckpt = _find_existing_ckpt(ckpt_search_dirs, f"{arm}_seed{seed}_c{k}_fp16.pt")
                        if part_p.exists() and not args.overwrite and (k != 3 or part_ckpt is not None):
                            with np.load(part_p) as zp:
                                val_logits[:, k] = zp["val_logits"].astype(np.float32)
                                val_labels[:, k] = zp["val_labels"].astype(np.float32)
                                test_logits[:, k] = zp["test_logits"].astype(np.float32)
                                test_labels[:, k] = zp["test_labels"].astype(np.float32)
                            continue

                        if part_ckpt is not None and not args.overwrite:
                            trained_m, _ = _reload_primary_ablation_checkpoint(part_ckpt, sp, device)
                            reloaded = True
                            v_out = _eval_model_on_loader_with_telemetry(trained_m, cur_va_loader, device)
                            val_logits[:, k] = v_out["logits"][:, 0]
                            val_labels[:, k] = v_out["labels"][:, k]
                        else:
                            _set_seed(seed + k)
                            tr_loader_k = (
                                InMemoryLegacyLoader(cur_tr_store, batch_size=args.batch_size, shuffle=True, augment=True, device=device, seed=seed + k, pad_to_batch=(device.type == "cuda"))
                                if is_leg
                                else InMemoryPALoader(cur_tr_store, batch_size=args.batch_size, shuffle=True, augment=True, device=device, seed=seed + k, pad_to_batch=(device.type == "cuda"))
                            )
                            sm = sp["builder"]()  # type: ignore[operator]
                            r_sp = train_and_eval_arm(
                                f"{arm}_c{k}", sm, tr_loader_k, cur_va_loader, device,
                                epochs=args.epochs, lr=arm_lr, pos_weight=cur_pos_w, target_col_idx=k,
                                seed=seed + k, need_final_model=True,
                                selection_metric=str(sp.get("selection_metric", "ap_bce")),
                                grad_accum_steps=int(sp.get("grad_accum_steps", 1)),  # type: ignore[arg-type]
                            )
                            trained_m = r_sp["model"]
                            assert trained_m is not None
                            val_logits[:, k] = np.asarray(r_sp["val_logits"], dtype=np.float32)[:, 0]
                            val_labels[:, k] = np.asarray(r_sp["val_labels"], dtype=np.float32)[:, 0]
                            if k == 3:
                                ck_out = ckpt_dir / f"{arm}_seed{seed}_c3_fp16.pt"
                                save_key_fp16_checkpoint(ck_out, f"{arm}_c3", trained_m, None, seed + 3)  # type: ignore[arg-type]
                                mirror.mirror_file(ck_out)

                        t_out = _eval_model_on_loader_with_telemetry(trained_m, cur_te_loader, device)
                        test_logits[:, k] = t_out["logits"][:, 0]
                        test_labels[:, k] = t_out["labels"][:, k]
                        _atomic_save_npz(
                            part_p,
                            val_logits=val_logits[:, k],
                            val_labels=val_labels[:, k],
                            test_logits=test_logits[:, k],
                            test_labels=test_labels[:, k],
                        )
                        mirror.mirror_file(part_p)
                        del trained_m
                        gc.collect()
                        if device.type == "cuda":
                            torch.cuda.empty_cache()

                    _atomic_save_npz(val_npz, logits=val_logits, labels=val_labels, image_ids=val_ids)
                    _atomic_save_npz(test_npz, logits=test_logits, labels=test_labels, image_ids=test_ids)
                    mirror.mirror_file(val_npz)
                    mirror.mirror_file(test_npz)
                    _record_row({
                        "arm": arm,
                        "seed": int(seed),
                        "status": "OK",
                        "reloaded_ckpt": reloaded,
                        "val_raw": compute_val_metrics(val_logits, val_labels),
                        "test_raw": compute_val_metrics(test_logits, test_labels),
                        "elapsed_s": round(time.perf_counter() - t_start, 2),
                    })
                    continue

                # Joint models
                existing_ckpt = _find_existing_ckpt(ckpt_search_dirs, f"{arm}_seed{seed}_fp16.pt")
                if existing_ckpt is not None and not args.overwrite:
                    print(f"[RELOAD CKPT] {arm} seed={seed} from {existing_ckpt}", flush=True)
                    model_obj, ema_obj = _reload_primary_ablation_checkpoint(existing_ckpt, sp, device)
                    reloaded = True
                else:
                    print(f"[TRAIN] {arm} seed={seed} epochs={args.epochs}", flush=True)
                    _set_seed(seed)
                    if is_leg:
                        tr_loader = InMemoryLegacyLoader(cur_tr_store, batch_size=args.batch_size, shuffle=True, augment=True, device=device, seed=seed, pad_to_batch=(device.type == "cuda"))
                    elif is_dual:
                        tr_loader = DualFlipSpatialPALoader(
                            cur_tr_store, aug_mode=str(sp["aug_mode"]), batch_size=args.batch_size,
                            shuffle=True, augment=True, device=device, seed=seed, pad_to_batch=(device.type == "cuda"),
                        )
                    else:
                        tr_loader = InMemoryPALoader(cur_tr_store, batch_size=args.batch_size, shuffle=True, augment=True, device=device, seed=seed, pad_to_batch=(device.type == "cuda"))

                    r_tr = train_and_eval_arm(
                        arm,
                        sp["builder"](),  # type: ignore[operator]
                        tr_loader,
                        cur_va_loader,
                        device,
                        epochs=args.epochs,
                        lr=arm_lr,
                        loss_mode=str(sp["loss_mode"]),
                        pos_weight=cur_pos_w,
                        u_oof_bank=u_oof,
                        b_oof_bank=b_oof,
                        teacher_bank=t_best,
                        teacher_safe_bank=t_best,
                        use_async_ema=bool(sp["use_async_ema"]),
                        seed=seed,
                        need_final_model=True,
                        selection_metric=str(sp.get("selection_metric", "ap_bce")),
                        grad_accum_steps=int(sp.get("grad_accum_steps", 1)),  # type: ignore[arg-type]
                    )
                    model_obj = r_tr["model"]
                    ema_obj = r_tr.get("ema_bank")
                    assert model_obj is not None
                    fp16_pt = ckpt_dir / f"{arm}_seed{seed}_fp16.pt"
                    save_key_fp16_checkpoint(fp16_pt, arm, model_obj, ema_obj, seed)  # type: ignore[arg-type]
                    mirror.mirror_file(fp16_pt)

                v_out = _eval_model_on_loader_with_telemetry(model_obj, cur_va_loader, device, ema_bank=ema_obj)
                t_out = _eval_model_on_loader_with_telemetry(model_obj, cur_te_loader, device, ema_bank=ema_obj)
                _atomic_save_npz(val_npz, image_ids=val_ids, **v_out)
                _atomic_save_npz(test_npz, image_ids=test_ids, **t_out)
                mirror.mirror_file(val_npz)
                mirror.mirror_file(test_npz)

                mean_gate_test = float(t_out["gate"].mean()) if "gate" in t_out else None
                _record_row({
                    "arm": arm,
                    "seed": int(seed),
                    "status": "OK",
                    "reloaded_ckpt": reloaded,
                    "mean_gate_test": round(mean_gate_test, 5) if mean_gate_test is not None else None,
                    "val_raw": compute_val_metrics(v_out["logits"], v_out["labels"]),
                    "test_raw": compute_val_metrics(t_out["logits"], t_out["labels"]),
                    "elapsed_s": round(time.perf_counter() - t_start, 2),
                })

                del model_obj, ema_obj
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        # Release Oculo VRAM stores before Stage 2 ERDES inference
        del tr_pa_store, va_pa_store, te_pa_store, tr_leg_store, va_leg_store, te_leg_store
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # =========================================================================
    # STAGE 2: Stream ONE ERDES Mode at a Time Across ALL Saved Checkpoints
    # (Disk-safe: optionally deletes temp chunk dir after scoring each mode!)
    # =========================================================================
    if args.phase in ("all", "eval_erdes") and erdes_dir is not None and erdes_dir.exists():
        manifests = _load_erdes_all_manifests(erdes_dir, include_full_5381=args.full_5381)
        print(
            f"[ERDES STAGE 2] unique={len(manifests['unique_paths'])} | "
            f"test_union={len(manifests['test_paths_union'])} | "
            f"unseen_nonrd={len(manifests['nonrd_untouched'])} | unseen_pvd={len(manifests['pvd_untouched'])}",
            flush=True,
        )
        need_legacy_erdes = any(str(arm_registry[a].get("track", "pa")) == "legacy" for a in selected_arms)
        mode_jobs: List[Tuple[str, Optional[List[str]], int, float, float, str]] = []
        for m in args.erdes_modes:
            mode_jobs.append((m, None, 5, 0.2, 0.8, f"erdes_{m}"))
        if need_legacy_erdes:
            mode_jobs.append(("legacy_crop", None, 5, 0.2, 0.8, "erdes_legacy_crop"))
        if args.run_15frame_sensitivity:
            mode_jobs.append(("linear_top", manifests["test_paths_union"], 15, 0.05, 0.95, "erdes1269_15fr_linear_top"))  # type: ignore[arg-type]

        for mode, sub_paths, nf, lo_f, hi_f, tag in mode_jobs:
            # Determine which (arm, seed) pairs actually need scoring on this mode
            pending_pairs: List[Tuple[str, int]] = []
            for arm in selected_arms:
                sp = arm_registry[arm]
                is_leg = str(sp.get("track", "pa")) == "legacy"
                if mode == "legacy_crop" and not is_leg:
                    continue
                if mode != "legacy_crop" and is_leg:
                    continue
                arm_seeds = seeds_override if seeds_override is not None else DEFAULT_SEEDS_BY_ARM[arm]
                for seed in arm_seeds:
                    ep = ckpt_dir / f"{arm}_seed{seed}_{tag}_preds.npz"
                    if args.overwrite or (not ep.exists()):
                        pending_pairs.append((arm, seed))

            audit_done = (out_dir / "erdes_orientation_audit.json").exists() and (out_dir / "fig_s_erdes_orientation_montage.png").exists()
            if (not pending_pairs) and (mode != "auto_sector" or audit_done):
                print(f"[ERDES MODE SKIP] '{tag}' already complete for all selected arms", flush=True)
                continue

            t_b = time.perf_counter()
            mode_cache_root = Path(args.cache_dir) / f"chunks_{tag}"
            bundle = prepare_erdes_mode_bundle(
                erdes_dir,
                manifests,
                mode=mode,
                cache_dir=mode_cache_root,
                subset_paths=sub_paths,
                out_size=args.out_size,
                n_r=256 if not args.smoke else 64,
                n_theta=128 if not args.smoke else 32,
                n_frames=nf,
                lo_frac=lo_f,
                hi_frac=hi_f,
                workers=args.precache_workers,
                chunk_size=args.chunk_size,
            )
            print(
                f"[ERDES BUNDLE '{tag}'] clips={len(bundle['ordered_paths'])} frames={bundle['n_total_frames']} "
                f"chunks={len(bundle['chunk_files'])} ({time.perf_counter()-t_b:.1f}s)",
                flush=True,
            )

            if mode == "auto_sector" and tag == "erdes_auto_sector":
                summary_orient = _summarize_orientation_telemetry(
                    bundle["telemetry"], set(manifests["test_paths_union"])  # type: ignore[arg-type]
                )
                audit_json = out_dir / "erdes_orientation_audit.json"
                audit_json.write_text(json.dumps(summary_orient, indent=2), encoding="utf-8")
                mirror.mirror_file(audit_json)
                pd.DataFrame(bundle["telemetry"]).to_csv(out_dir / "erdes_orientation_per_clip.csv", index=False)
                mirror.mirror_file(out_dir / "erdes_orientation_per_clip.csv")
                print(
                    f"[ORIENT AUDIT] test misoriented={summary_orient['official_test_subset'].get('misoriented_frames_pct')}% "
                    f"| all misoriented={summary_orient['all_evaluated_clips'].get('misoriented_frames_pct')}%",
                    flush=True,
                )
                montage_png = out_dir / "fig_s_erdes_orientation_montage.png"
                montage_pdf = out_dir / "fig_s_erdes_orientation_montage.pdf"
                generate_erdes_orientation_montage(erdes_dir, bundle["telemetry"], montage_png, montage_pdf)  # type: ignore[arg-type]
                mirror.mirror_file(montage_png)
                mirror.mirror_file(montage_pdf)

            # Group pending checkpoints into VRAM-safe batches (up to 32 models per disk pass,
            # ~3.5 GB VRAM on L4) so each chunk is read from disk and cast on GPU only ONCE.
            model_group_size = 32 if device.type == "cuda" else 4
            for g_start in range(0, len(pending_pairs), model_group_size):
                group_pairs = pending_pairs[g_start : g_start + model_group_size]
                loaded_entries: List[Tuple[str, int, nn.Module, Optional[AsyncEMAShadowHeadBank]]] = []
                for arm, seed in group_pairs:
                    sp = arm_registry[arm]
                    ckpt_name = f"{arm}_seed{seed}_c3_fp16.pt" if sp["mode"] == "specialist" else f"{arm}_seed{seed}_fp16.pt"
                    ck_p = _find_existing_ckpt(ckpt_search_dirs, ckpt_name)
                    if ck_p is None:
                        print(f"[WARN] Missing checkpoint {ckpt_name}, skipping {tag}", flush=True)
                        continue
                    model_obj, ema_obj = _reload_primary_ablation_checkpoint(ck_p, sp, device)
                    loaded_entries.append((arm, seed, model_obj, ema_obj))
                if not loaded_entries:
                    continue
                t_ev = time.perf_counter()
                logits_list = _eval_models_batch_on_mode_bundle(
                    loaded_entries, bundle, device, batch_size=args.eval_batch_size, tag=tag
                )
                dt_ev = time.perf_counter() - t_ev
                for (arm, seed, _, _), fl in zip(loaded_entries, logits_list):
                    ep = ckpt_dir / f"{arm}_seed{seed}_{tag}_preds.npz"
                    _save_erdes_mode_preds(ep, fl, bundle, mirror)
                print(
                    f"  [SCORED BATCH] {len(loaded_entries)} models on {tag} "
                    f"({len(logits_list[0])} frames, {dt_ev:.1f}s total)",
                    flush=True,
                )
                for _, _, m_obj, ema_obj in loaded_entries:
                    del m_obj, ema_obj
                loaded_entries.clear()
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            if args.cleanup_mode_cache and mode_cache_root.exists():
                shutil.rmtree(mode_cache_root, ignore_errors=True)
                print(f"[DISK CLEANUP] Removed temp chunk cache {mode_cache_root}", flush=True)

    print(f"[EVAL RUN COMPLETE] All outputs saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
