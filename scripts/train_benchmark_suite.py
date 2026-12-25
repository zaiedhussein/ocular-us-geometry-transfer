#!/usr/bin/env python3
"""
Benchmark Suite Evaluation Runner (Oculo Holdout Test + External ERDES)
=============================================================================
Enforces the pre-registered holdout firewall and Primary-Ablation frozen calibrator lock
before touching `splits/test.csv`:
  1. Verifies `--prereg-md` contains a valid 40-hex `**Frozen at commit:**` stamp
     and `--calibrators-json` matches the locked Primary-Ablation SHA-256 digest (unless
     `--allow-synthetic-smoke` is explicitly passed in unit tests).
  2. Trains and evaluates the locked 7-arm x 5-seed matrix (`E1..E7`, matching
     Primary-Ablation `epochs=32`, `ap_bce` selection, `min_candidate_epoch=16`, and
     regularized 3-fold OOF donors) plus optional SOTA / Foundation comparators.
  3. Persists per-(arm, seed) atomic checkpoints & predictions (`_val_preds.npz`,
     `_test_preds.npz`, `_erdes_preds.npz`, `_fp16.pt`) with optional `--backup-dir`
     mirroring for crash-safe resumption.
  4. Computes Seed-0 `E1..E6` post-fix Two-Tier (`4A`/`4B`) perturbations on both
     `val.csv` and `test.csv`, plus multi-angle (`90/180/270` deg) rotation checks.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import gc
import hashlib
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_oculo_core import (  # noqa: E402
    KEY_CKPT_ARMS,
    SHORT_NAMES,
    InMemoryLegacyLoader,
    InMemoryLegacyStore,
    InMemoryPALoader,
    InMemoryPAStore,
    Query2LabelWrapper,
    _assert_no_test_split,
    _crop_legacy_rgb,
    _file_sha256,
    _move_batch,
    _set_seed,
    build_primary_ablation_7arm_specs,
    compute_val_metrics,
    prewarm_pa_cache,
    run_two_tier_perturbation_eval,
    save_key_fp16_checkpoint,
    train_and_eval_arm,
)
from src.calibration_and_stress import (  # noqa: E402
    CrossFittedCalibrator,
    compute_region_preservation_metrics,
    evaluate_perturbation_suite,
)
from src.foundation_models import (  # noqa: E402
    FOUNDATION_WEIGHTS,
    build_foundation_model,
)
from src.oof_safe_trainer import (  # noqa: E402
    build_leakfree_train_oof_folds,
    compute_oof_benefit_targets,
    dampen_pos_weights,
)
from src.polar_acoustic_net import TARGET_5_COLS, AsyncEMAShadowHeadBank, PolarAcousticNet  # noqa: E402
from src.polar_acoustic import prepare_polar_acoustic_inputs  # noqa: E402

PHASE_A_CALIBRATOR_SHA256 = "ac9f417a603d03f970e632ff6ad5cbfafab165328afb1e10b052d897ede7a11a"
PREREG_STAMP_RE = re.compile(r"^\*\*Frozen at commit:\*\*\s+[0-9a-f]{40}\s*$", re.MULTILINE)
PRIMARY_7_ARMS: Tuple[str, ...] = (
    "E1_M0_Clean",
    "E2_M1_PCARP",
    "E3_M2_AZQ",
    "E4_M3a_SafeOOF_Only",
    "E5_M3b_AsyncEMA_Only",
    "E6_M4_Full",
    "E7_Spec5x_Tuned",
)


def verify_prereg_before_confirmatory(
    prereg_md: Path,
    calibrators_json: Path,
    allow_synthetic_smoke: bool = False,
) -> None:
    """Enforce frozen pre-registration stamp and locked Primary-Ablation calibrator digest."""
    if not calibrators_json.exists():
        raise FileNotFoundError(f"Missing calibrators JSON: {calibrators_json}")
    if allow_synthetic_smoke:
        return
    if not prereg_md.exists():
        raise FileNotFoundError(f"Pre-registration file not found: {prereg_md}")
    text = prereg_md.read_text(encoding="utf-8")
    if not PREREG_STAMP_RE.search(text):
        raise PermissionError(
            f"CONFIRMATORY FIREWALL: {prereg_md} lacks a valid 40-hex '**Frozen at commit:** <hash>' stamp"
        )
    got_sha = _file_sha256(calibrators_json)
    if got_sha != PHASE_A_CALIBRATOR_SHA256:
        raise ValueError(
            f"CALIBRATOR INTEGRITY FAILURE: expected SHA-256 {PHASE_A_CALIBRATOR_SHA256}, got {got_sha}"
        )


class FoundationModelWrapper(nn.Module):
    """Wrap 224x224 foundation classifiers into the Benchmark dict output contract."""

    def __init__(self, backbone_clf: nn.Module, input_size: int = 224):
        super().__init__()
        self.backbone_clf = backbone_clf
        self.input_size = int(input_size)

    def forward(self, bscan: torch.Tensor, **kwargs) -> Dict[str, torch.Tensor]:
        x = (
            bscan
            if (bscan.shape[-2] == self.input_size and bscan.shape[-1] == self.input_size)
            else F.interpolate(bscan, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False)
        )
        logits = self.backbone_clf(x)
        zeros = torch.zeros_like(logits)
        return {"logits": logits, "z_dir": logits, "delta": zeros, "gate": zeros}


def _compute_dct_phash64(img_path: Path) -> int:
    """Compute a 64-bit 8x8 low-frequency DCT perceptual hash from grayscale luminance."""
    bgr = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image for pHash: {img_path}")
    small = cv2.resize(bgr, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(small)[:8, :8].flatten()
    med = float(np.median(dct[1:]))
    bits = (dct > med).astype(np.uint64)
    out = 0
    for i, b in enumerate(bits.tolist()):
        if b:
            out |= 1 << i
    return int(out)


def compute_test_dedup_masks(
    train_csv: Path,
    val_csv: Path,
    test_csv: Path,
    raw_dir: Path,
    phash_max_hamming: int = 6,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build exact-SHA256 and <=6-bit pHash novelty masks on `test_csv` against `train U val`."""
    _assert_no_test_split(train_csv, val_csv)
    ref_ids = sorted(
        set(pd.read_csv(train_csv)["image_id"].astype(int).tolist())
        | set(pd.read_csv(val_csv)["image_id"].astype(int).tolist())
    )
    ref_shas = {_file_sha256(raw_dir / f"{iid}.png") for iid in ref_ids}
    ref_phashes = [_compute_dct_phash64(raw_dir / f"{iid}.png") for iid in ref_ids]

    test_ids = pd.read_csv(test_csv)["image_id"].astype(int).tolist()
    exact_keep: List[bool] = []
    phash_keep: List[bool] = []
    seen_test_shas = set()
    seen_test_phashes: List[int] = []

    for iid in test_ids:
        p = raw_dir / f"{iid}.png"
        sha = _file_sha256(p)
        exact_ok = (sha not in ref_shas) and (sha not in seen_test_shas)
        exact_keep.append(exact_ok)
        seen_test_shas.add(sha)

        ph = _compute_dct_phash64(p)
        near_ref = any((ph ^ rph).bit_count() <= phash_max_hamming for rph in ref_phashes)
        near_self = any((ph ^ sph).bit_count() <= phash_max_hamming for sph in seen_test_phashes)
        phash_keep.append((not near_ref) and (not near_self))
        seen_test_phashes.append(ph)

    return np.asarray(exact_keep, dtype=bool), np.asarray(phash_keep, dtype=bool)


def build_benchmark_arm_registry(
    pretrained: bool = True,
    fm_weights_dir: Optional[Path] = None,
) -> Dict[str, Dict[str, object]]:
    """Return specs for all 7 Primary-Ablation arms plus optional SOTA, LegacyCrop, and FM comparators."""
    reg: Dict[str, Dict[str, object]] = {}
    for sp in build_primary_ablation_7arm_specs():
        tag = str(sp["arm_tag"])
        sp_copy = dict(sp)
        orig_builder = sp["builder"]
        sp_copy["track"] = "pa"
        sp_copy["builder"] = (lambda b=orig_builder, pr=pretrained: b(pretrained=pr))
        reg[tag] = sp_copy

    reg["P1_EffNetB0_1x_LegacyCrop_BCE"] = {
        "priority": 11,
        "arm_tag": "P1_EffNetB0_1x_LegacyCrop_BCE",
        "mode": "joint",
        "track": "legacy",
        "loss_mode": "bce_pw",
        "use_pc_arp": False,
        "use_az_q": False,
        "use_safe_oof": False,
        "use_async_ema": False,
        "lr_mult": 1.0,
        "grad_accum_steps": 1,
        "selection_metric": "ap_bce",
        "builder": (lambda pr=pretrained: PolarAcousticNet("efficientnet_b0", 5, "joint", pr, use_pc_arp=False, use_az_q=False, use_safe_oof=False)),
    }
    reg["P1_EffNetB0_5x_LegacyCrop_Spec"] = {
        "priority": 12,
        "arm_tag": "P1_EffNetB0_5x_LegacyCrop_Spec",
        "mode": "specialist",
        "track": "legacy",
        "loss_mode": "bce_pw",
        "use_pc_arp": False,
        "use_az_q": False,
        "use_safe_oof": False,
        "use_async_ema": False,
        "lr_mult": 1.0,
        "grad_accum_steps": 1,
        "selection_metric": "ap_bce",
        "builder": (lambda pr=pretrained: PolarAcousticNet("efficientnet_b0", 1, "specialist", pr, use_pc_arp=False, use_az_q=False, use_safe_oof=False)),
    }
    reg["C_Query2Label_Clean"] = {
        "priority": 13,
        "arm_tag": "C_Query2Label_Clean",
        "mode": "joint",
        "track": "pa",
        "use_polar": False,
        "loss_mode": "bce_pw",
        "use_pc_arp": False,
        "use_az_q": False,
        "use_safe_oof": False,
        "use_async_ema": False,
        "lr_mult": 1.0,
        "grad_accum_steps": 1,
        "selection_metric": "ap_bce",
        "builder": (lambda pr=pretrained: Query2LabelWrapper("convnext_tiny", 5, pretrained=pr)),
    }
    reg["C_ASL_Clean"] = {
        "priority": 14,
        "arm_tag": "C_ASL_Clean",
        "mode": "joint",
        "track": "pa",
        "use_polar": False,
        "loss_mode": "asl",
        "use_pc_arp": False,
        "use_az_q": False,
        "use_safe_oof": False,
        "use_async_ema": False,
        "lr_mult": 1.0,
        "grad_accum_steps": 1,
        "selection_metric": "ap_bce",
        "builder": (lambda pr=pretrained: PolarAcousticNet("convnext_tiny", 5, "joint", pr, use_pc_arp=False, use_az_q=False, use_safe_oof=False)),
    }
    for fm_arm, fm_key in [("FM_USFM", "usfm"), ("FM_VisionFM", "visionfm"), ("FM_OpenUS", "openus")]:
        rel_w = FOUNDATION_WEIGHTS[fm_key]
        candidate = (fm_weights_dir / Path(rel_w).name) if fm_weights_dir is not None else (ROOT / rel_w)
        if not candidate.exists() and (ROOT / rel_w).exists():
            candidate = ROOT / rel_w
        reg[fm_arm] = {
            "priority": 15,
            "arm_tag": fm_arm,
            "mode": "foundation",
            "fm_key": fm_key,
            "weight_path": str(candidate),
            "track": "pa",
            "use_polar": False,
            "loss_mode": "bce_pw",
            "use_pc_arp": False,
            "use_az_q": False,
            "use_safe_oof": False,
            "use_async_ema": False,
            "lr_mult": 1.0,
            "grad_accum_steps": 1,
            "selection_metric": "ap_bce",
            "builder": (lambda fk=fm_key, wp=str(candidate): FoundationModelWrapper(build_foundation_model(fk, 5, wp))),
        }
    return reg


class BackupMirror:
    """Crash-safe bi-directional sync of completed Benchmark artifacts to a persistent backup dir."""

    def __init__(self, out_dir: Path, backup_dir: Optional[Path]):
        self.out_dir = out_dir
        self.backup_dir = backup_dir
        if self.backup_dir is not None:
            self.backup_dir.mkdir(parents=True, exist_ok=True)

    def restore_if_missing(self) -> int:
        if self.backup_dir is None or not self.backup_dir.exists():
            return 0
        restored = 0
        for src in self.backup_dir.rglob("*"):
            if not src.is_file():
                continue
            rel = src.relative_to(self.backup_dir)
            dst = self.out_dir / rel
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_name(f"{dst.name}.tmp_{os.getpid()}")
                shutil.copy2(src, tmp)
                tmp.replace(dst)
                restored += 1
        return restored

    def mirror_file(self, path: Path) -> None:
        if self.backup_dir is None or not path.exists():
            return
        rel = path.relative_to(self.out_dir)
        dst = self.backup_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f"{dst.name}.tmp_{os.getpid()}")
        shutil.copy2(path, tmp)
        tmp.replace(dst)


def _atomic_save_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.tmp_{os.getpid()}.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def _eval_model_on_loader(
    model: nn.Module,
    loader,
    device: torch.device,
    ema_bank: Optional[AsyncEMAShadowHeadBank] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run deterministic inference on a DataLoader/InMemoryLoader and return (logits, labels)."""
    model.eval()
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    logits_list: List[np.ndarray] = []
    labels_list: List[np.ndarray] = []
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
            logits_list.append(out["logits"].float().cpu().numpy())
            labels_list.append(b["labels"].float().cpu().numpy())
    return np.concatenate(logits_list, axis=0), np.concatenate(labels_list, axis=0)


def eval_multi_angle_rotation(
    model: nn.Module,
    df: pd.DataFrame,
    raw_dir: Path,
    device: torch.device,
    thresholds: np.ndarray,
    ema_bank: Optional[AsyncEMAShadowHeadBank] = None,
    calibrator: Optional[CrossFittedCalibrator] = None,
    out_size: int = 512,
    batch_size: int = 16,
    n_boot: int = 2000,
) -> Dict[str, object]:
    """Evaluate 90/180/270-degree rotation consistency and calibrated performance."""
    model.eval()
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    img_ids = [int(x) for x in df["image_id"].tolist()]
    y_true = df[TARGET_5_COLS].to_numpy(dtype=np.float32)

    rot_codes = {
        "rot90": cv2.ROTATE_90_COUNTERCLOCKWISE,
        "rot180": cv2.ROTATE_180,
        "rot270": cv2.ROTATE_90_CLOCKWISE,
    }
    raw_rgbs: Dict[int, np.ndarray] = {}
    for iid in img_ids:
        bgr = cv2.imread(str(raw_dir / f"{iid}.png"), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Missing image {raw_dir / f'{iid}.png'}")
        raw_rgbs[iid] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def _run_variant(rot_code: Optional[int]) -> Tuple[np.ndarray, List[Dict[str, np.ndarray]]]:
        preps: List[Dict[str, np.ndarray]] = []
        for iid in img_ids:
            rgb = raw_rgbs[iid] if rot_code is None else cv2.rotate(raw_rgbs[iid], rot_code)
            p = prepare_polar_acoustic_inputs(rgb, out_size=out_size, n_r=256, n_theta=128)
            preps.append({k: np.asarray(p[k], dtype=np.float32) for k in ("bscan_3ch", "m_fan_512", "s_polar", "polar_coords_512", "c2p_grid_512")})
        chunks: List[np.ndarray] = []
        with torch.no_grad():
            for st in range(0, len(preps), batch_size):
                chunk = preps[st : st + batch_size]
                b_t = torch.from_numpy(np.stack([(it["bscan_3ch"] - mean) / std for it in chunk])).to(device)
                sp_t = torch.from_numpy(np.stack([it["s_polar"] for it in chunk])).to(device)
                pc_t = torch.from_numpy(np.stack([it["polar_coords_512"] for it in chunk])).to(device)
                c2_t = torch.from_numpy(np.stack([it["c2p_grid_512"] for it in chunk])).to(device)
                mf_t = torch.from_numpy(np.stack([it["m_fan_512"] for it in chunk])).to(device)
                if device.type == "cuda":
                    b_t = b_t.contiguous(memory_format=torch.channels_last)
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                    if ema_bank is not None and isinstance(model, PolarAcousticNet):
                        out = ema_bank.predict_consolidated_single_trunk(
                            model, b_t, s_polar=sp_t, polar_coords=pc_t, c2p_grid=c2_t, m_fan=mf_t
                        )
                    else:
                        out = model(b_t, s_polar=sp_t, polar_coords=pc_t, c2p_grid=c2_t, m_fan=mf_t)
                chunks.append(out["logits"].float().cpu().numpy())
        logits = np.concatenate(chunks, axis=0)
        probs = (
            calibrator.predict_proba(logits)
            if calibrator is not None
            else (1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))).astype(np.float32)
        )
        return probs, preps

    base_probs, _ = _run_variant(None)
    report: Dict[str, object] = {}
    for vname, code in rot_codes.items():
        pert_probs, _ = _run_variant(code)
        stat = evaluate_perturbation_suite(
            y_true=y_true,
            base_probs=base_probs,
            pert_probs=pert_probs,
            thresholds=thresholds,
            n_boot=n_boot,
        )
        report[vname] = stat
    return report


def _decode_five_frames(video_path: Path) -> Optional[List[np.ndarray]]:
    """Decode 5 evenly spaced frames in [20%, 80%] of a clinical ultrasound clip."""
    cap = cv2.VideoCapture(str(video_path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n <= 0:
        cap.release()
        return None
    indices = np.unique(np.round(np.linspace(0.2 * (n - 1), 0.8 * (n - 1), 5)).astype(int)).tolist()
    frames: List[np.ndarray] = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, bgr = cap.read()
        if not ok or bgr is None:
            cap.release()
            return None
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def _resolve_erdes_video_path(erdes_dir: Path, rel_p: str) -> Optional[Path]:
    clean = rel_p.lstrip("/\\")
    candidates = [
        erdes_dir / clean,
        erdes_dir / "clips" / clean,
    ]
    if clean.startswith("clips/"):
        candidates.append(erdes_dir / clean[len("clips/") :])
    for c in candidates:
        if c.exists():
            return c
    return None


def _build_erdes_chunk_worker(
    task: Tuple[int, List[str], str, str, int, int, int]
) -> Tuple[str, List[str], List[int]]:
    """Picklable worker building one compact NPZ chunk of <=32 ERDES clips on disk."""
    chunk_idx, rel_paths, erdes_dir_s, cache_dir_s, out_size, n_r, n_theta = task
    erdes_dir = Path(erdes_dir_s)
    chunk_p = Path(cache_dir_s) / f"chunk_{chunk_idx:03d}.npz"
    if chunk_p.exists():
        with np.load(chunk_p, allow_pickle=True) as z:
            return str(chunk_p), z["rel_paths"].tolist(), [int(x) for x in z["frame_counts"].tolist()]

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    bscan_l, mfan_l, spolar_l, pcoords_l, c2p_l, leg_l = [], [], [], [], [], []
    kept_paths: List[str] = []
    frame_counts: List[int] = []

    for rel_p in rel_paths:
        vp = _resolve_erdes_video_path(erdes_dir, rel_p)
        if vp is None:
            continue
        frames = _decode_five_frames(vp)
        if not frames:
            continue
        kept_paths.append(rel_p)
        frame_counts.append(len(frames))
        for fr in frames:
            p = prepare_polar_acoustic_inputs(fr, out_size=out_size, n_r=n_r, n_theta=n_theta)
            bscan_l.append(np.asarray(p["bscan_3ch"], dtype=np.float16))
            mfan_l.append((np.asarray(p["m_fan_512"]) > 0.5).astype(np.uint8))
            spolar_l.append(np.asarray(p["s_polar"], dtype=np.float16))
            pcoords_l.append(np.asarray(p["polar_coords_512"], dtype=np.float16))
            c2p_l.append(np.asarray(p["c2p_grid_512"], dtype=np.float16))
            leg_l.append(_crop_legacy_rgb(fr, out_size).transpose(2, 0, 1))

    if not kept_paths:
        return "", [], []

    chunk_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = chunk_p.with_name(f"{chunk_p.stem}.tmp_{os.getpid()}.npz")
    np.savez(
        tmp_p,
        bscan_3ch=np.stack(bscan_l, axis=0),
        m_fan_512=np.stack(mfan_l, axis=0),
        s_polar=np.stack(spolar_l, axis=0),
        polar_coords_512=np.stack(pcoords_l, axis=0),
        c2p_grid_512=np.stack(c2p_l, axis=0),
        legacy_u8=np.stack(leg_l, axis=0),
        rel_paths=np.asarray(kept_paths, dtype=object),
        frame_counts=np.asarray(frame_counts, dtype=np.int64),
    )
    tmp_p.replace(chunk_p)
    return str(chunk_p), kept_paths, frame_counts


def prepare_erdes_bundle(
    erdes_dir: Path,
    cache_dir: Optional[Path] = None,
    out_size: int = 512,
    n_r: int = 256,
    n_theta: int = 128,
    workers: int = 4,
    chunk_size: int = 32,
) -> Dict[str, object]:
    """Build disk-backed NPZ chunks (`<=chunk_size` clips each) for low-RAM ERDES inference."""
    nonrd_csv = erdes_dir / "splits" / "non_rd_vs_rd" / "test.csv"
    pvd_csv = erdes_dir / "splits" / "pvd_vs_rd" / "test.csv"
    df_nonrd = pd.read_csv(nonrd_csv)
    df_pvd = pd.read_csv(pvd_csv)

    unique_paths = sorted(set(df_nonrd["path"].astype(str).tolist()) | set(df_pvd["path"].astype(str).tolist()))
    if cache_dir is None:
        cache_dir = erdes_dir / ".cache_erdes" / f"s{out_size}_r{n_r}_t{n_theta}"
    cache_dir.mkdir(parents=True, exist_ok=True)

    cs = max(1, int(chunk_size))
    tasks = [
        (i, unique_paths[i * cs : (i + 1) * cs], str(erdes_dir), str(cache_dir), int(out_size), int(n_r), int(n_theta))
        for i in range((len(unique_paths) + cs - 1) // cs)
    ]

    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_build_erdes_chunk_worker, tasks))
    else:
        results = [_build_erdes_chunk_worker(t) for t in tasks]

    chunk_files: List[str] = []
    ordered_paths: List[str] = []
    clip_slices: List[Tuple[int, int]] = []
    cursor = 0
    for cp_s, kept_paths, fcounts in results:
        if not cp_s or not kept_paths:
            continue
        chunk_files.append(cp_s)
        for rel_p, nf in zip(kept_paths, fcounts):
            ordered_paths.append(rel_p)
            clip_slices.append((cursor, cursor + int(nf)))
            cursor += int(nf)

    if not ordered_paths:
        raise FileNotFoundError(f"Zero readable ERDES video clips resolved under {erdes_dir}")

    path_to_idx = {p: i for i, p in enumerate(ordered_paths)}
    nonrd_rows = [r for r in df_nonrd.to_dict("records") if str(r["path"]) in path_to_idx]
    pvd_rows = [r for r in df_pvd.to_dict("records") if str(r["path"]) in path_to_idx]

    return {
        "chunk_files": chunk_files,
        "n_total_frames": int(cursor),
        "ordered_paths": np.asarray(ordered_paths, dtype=object),
        "clip_slices": np.asarray(clip_slices, dtype=np.int64),
        "nonrd_idx": np.asarray([path_to_idx[str(r["path"])] for r in nonrd_rows], dtype=np.int64),
        "nonrd_y": np.asarray([int(r["label"]) for r in nonrd_rows], dtype=np.int64),
        "pvd_idx": np.asarray([path_to_idx[str(r["path"])] for r in pvd_rows], dtype=np.int64),
        "pvd_y": np.asarray([int(r["label"]) for r in pvd_rows], dtype=np.int64),
    }


def _eval_model_on_erdes(
    model: nn.Module,
    erdes_bundle: Dict[str, object],
    device: torch.device,
    batch_size: int = 16,
    ema_bank: Optional[AsyncEMAShadowHeadBank] = None,
    is_legacy: bool = False,
) -> np.ndarray:
    """Stream ERDES NPZ chunks from disk one at a time and return `(N_frames, C)` logits."""
    model.eval()
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[None, :, None, None]
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[None, :, None, None]
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    all_chunks: List[np.ndarray] = []
    with torch.no_grad():
        for chunk_path in erdes_bundle["chunk_files"]:  # type: ignore[attr-defined]
            with np.load(str(chunk_path), allow_pickle=False) as z:
                if is_legacy:
                    leg_arr = z["legacy_u8"]
                    n_f = int(leg_arr.shape[0])
                    for st in range(0, n_f, batch_size):
                        ed = min(st + batch_size, n_f)
                        b_np = (leg_arr[st:ed].astype(np.float32) / 255.0 - mean) / std
                        b_t = torch.from_numpy(b_np).to(device)
                        if device.type == "cuda":
                            b_t = b_t.contiguous(memory_format=torch.channels_last)
                        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                            out = model(b_t)
                        all_chunks.append(out["logits"].float().cpu().numpy())
                else:
                    b_arr = z["bscan_3ch"]
                    sp_arr = z["s_polar"]
                    pc_arr = z["polar_coords_512"]
                    c2_arr = z["c2p_grid_512"]
                    mf_arr = z["m_fan_512"]
                    n_f = int(b_arr.shape[0])
                    for st in range(0, n_f, batch_size):
                        ed = min(st + batch_size, n_f)
                        b_np = (b_arr[st:ed].astype(np.float32) - mean) / std
                        b_t = torch.from_numpy(b_np).to(device)
                        sp_t = torch.from_numpy(sp_arr[st:ed].astype(np.float32)).to(device)
                        pc_t = torch.from_numpy(pc_arr[st:ed].astype(np.float32)).to(device)
                        c2_t = torch.from_numpy(c2_arr[st:ed].astype(np.float32)).to(device)
                        mf_t = torch.from_numpy(mf_arr[st:ed].astype(np.float32)).to(device)
                        if device.type == "cuda":
                            b_t = b_t.contiguous(memory_format=torch.channels_last)
                        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                            if ema_bank is not None and isinstance(model, PolarAcousticNet):
                                out = ema_bank.predict_consolidated_single_trunk(
                                    model, b_t, s_polar=sp_t, polar_coords=pc_t, c2p_grid=c2_t, m_fan=mf_t
                                )
                            elif isinstance(model, PolarAcousticNet):
                                out = model(b_t, s_polar=sp_t, polar_coords=pc_t, c2p_grid=c2_t, m_fan=mf_t)
                            else:
                                out = model(b_t)
                        all_chunks.append(out["logits"].float().cpu().numpy())
    return np.concatenate(all_chunks, axis=0)


def _train_and_eval_5x_specialists_confirmatory(
    arm_tag: str,
    model_builder: Callable[[], PolarAcousticNet],
    tr_loader,
    va_loader,
    te_loader,
    device: torch.device,
    epochs: int,
    lr: float,
    pos_w: torch.Tensor,
    n_val: int,
    n_test: int,
    seed: int,
    partial_dir: Path,
    mirror: BackupMirror,
    overwrite: bool = False,
    compile_model: bool = False,
    selection_metric: str = "ap_bce",
    grad_accum_steps: int = 1,
    erdes_bundle: Optional[Dict[str, object]] = None,
    batch_size: int = 16,
    is_legacy: bool = False,
) -> Dict[str, object]:
    """Train 5 independent single-task specialists and immediately score val, test, and ERDES RD."""
    t0 = time.perf_counter()
    partial_dir.mkdir(parents=True, exist_ok=True)
    val_logits = np.zeros((n_val, len(TARGET_5_COLS)), dtype=np.float32)
    val_labels = np.zeros_like(val_logits)
    test_logits = np.zeros((n_test, len(TARGET_5_COLS)), dtype=np.float32)
    test_labels = np.zeros_like(test_logits)
    erdes_rd_frame_logits: Optional[np.ndarray] = None

    for k in range(len(TARGET_5_COLS)):
        part_p = partial_dir / f"{arm_tag}_seed{seed}_c{k}_preds.npz"
        if part_p.exists() and not overwrite:
            with np.load(part_p) as zp:
                val_logits[:, k] = zp["val_logits"].astype(np.float32)
                val_labels[:, k] = zp["val_labels"].astype(np.float32)
                test_logits[:, k] = zp["test_logits"].astype(np.float32)
                test_labels[:, k] = zp["test_labels"].astype(np.float32)
                if k == 3 and "erdes_rd_frame_logits" in zp:
                    erdes_rd_frame_logits = zp["erdes_rd_frame_logits"].astype(np.float32)
            print(f"  [SPEC SKIP] Loaded {part_p.name}", flush=True)
            if k != 3 or erdes_bundle is None or erdes_rd_frame_logits is not None:
                continue

        _set_seed(seed + k)
        if hasattr(tr_loader, "seed"):
            tr_loader.seed = seed + k
            tr_loader._epoch = 0
        sm = model_builder()
        r_sp = train_and_eval_arm(
            f"{arm_tag}_c{k}",
            sm,
            tr_loader,
            va_loader,
            device,
            epochs=epochs,
            lr=lr,
            pos_weight=pos_w,
            target_col_idx=k,
            seed=seed + k,
            need_final_model=True,
            compile_model=compile_model,
            selection_metric=selection_metric,
            grad_accum_steps=grad_accum_steps,
        )
        trained_m = r_sp["model"]
        assert trained_m is not None
        val_logits[:, k] = np.asarray(r_sp["val_logits"], dtype=np.float32)[:, 0]
        val_labels[:, k] = np.asarray(r_sp["val_labels"], dtype=np.float32)[:, 0]

        te_lg, te_lb = _eval_model_on_loader(trained_m, te_loader, device)  # type: ignore[arg-type]
        test_logits[:, k] = te_lg[:, 0]
        test_labels[:, k] = te_lb[:, k] if te_lb.shape[1] > 1 else te_lb[:, 0]

        save_kwargs = {
            "val_logits": val_logits[:, k],
            "val_labels": val_labels[:, k],
            "test_logits": test_logits[:, k],
            "test_labels": test_labels[:, k],
        }
        if k == 3 and erdes_bundle is not None:
            e_lg = _eval_model_on_erdes(
                trained_m, erdes_bundle, device, batch_size=batch_size, is_legacy=is_legacy  # type: ignore[arg-type]
            )
            erdes_rd_frame_logits = e_lg[:, 0] if e_lg.shape[1] == 1 else e_lg[:, 3]
            save_kwargs["erdes_rd_frame_logits"] = erdes_rd_frame_logits

        _atomic_save_npz(part_p, **save_kwargs)
        mirror.mirror_file(part_p)
        del trained_m, sm, r_sp
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "arm": arm_tag,
        "val_logits": val_logits,
        "val_labels": val_labels,
        "test_logits": test_logits,
        "test_labels": test_labels,
        "erdes_rd_frame_logits": erdes_rd_frame_logits,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "model": None,
        "ema_bank": None,
        "mean_gate": None,
        "snapshot_epochs": None,
    }


def _reload_primary_ablation_checkpoint(
    ckpt_path: Path,
    spec: Dict[str, object],
    device: torch.device,
) -> Tuple[nn.Module, Optional[AsyncEMAShadowHeadBank]]:
    """Reload a saved *_seed*_fp16.pt checkpoint + consolidated EMA shadows for inference."""
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = spec["builder"]()  # type: ignore[operator]
    model.load_state_dict({k: v.float() for k, v in payload["model_state"].items()}, strict=True)
    model = model.to(device=device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    ema_bank: Optional[AsyncEMAShadowHeadBank] = None
    if payload.get("ema_snapshots") is not None and isinstance(model, PolarAcousticNet):
        ema_bank = AsyncEMAShadowHeadBank(model, beta=0.992)
        ema_bank.snapshots = {
            int(k): {
                attr: {
                    sn: (sv.float().to(device=device) if sv.is_floating_point() else sv.to(device=device))
                    for sn, sv in sd.items()
                }
                for attr, sd in hmap.items()
            }
            for k, hmap in payload["ema_snapshots"].items()
        }
        ema_bank.snapshot_epochs = {int(k): int(ep) for k, ep in payload["snapshot_epochs"].items()}
    model.eval()
    return model, ema_bank


class _IndexedLegacyStoreView:
    """Zero-copy fold view over `InMemoryLegacyStore` supporting subset indexing."""

    def __init__(self, base_store: InMemoryLegacyStore, indices: Sequence[int]):
        idx_t = torch.as_tensor(list(indices), dtype=torch.long)
        s_dev = getattr(base_store, "storage_device", torch.device("cpu"))
        if s_dev.type == "cuda":
            idx_s = idx_t.to(s_dev)
            self.bscan_u8 = base_store.bscan_u8[idx_s]
            self.labels = base_store.labels[idx_s]
        else:
            self.bscan_u8 = base_store.bscan_u8[idx_t]
            self.labels = base_store.labels[idx_t]
        self.storage_device = s_dev

    def __len__(self) -> int:
        return int(self.labels.shape[0])


def _fit_extra_arm_calibrator(
    arm_tag: str,
    spec: Dict[str, object],
    train_store,
    train_csv: Path,
    raw_dir: Path,
    device: torch.device,
    epochs: int,
    batch_size: int,
    base_lr: float,
    pos_w: torch.Tensor,
    extra_cal_json: Path,
    mirror: BackupMirror,
) -> CrossFittedCalibrator:
    """Fit a leak-free 3-fold OOF CrossFittedCalibrator on `train.csv` for non-Primary-Ablation comparators."""
    existing = json.loads(extra_cal_json.read_text(encoding="utf-8")) if extra_cal_json.exists() else {}
    if arm_tag in existing:
        return CrossFittedCalibrator.from_frozen_dict(existing[arm_tag])

    fold_ids, fold_rep = build_leakfree_train_oof_folds(train_csv, raw_dir, n_splits=3, seed=42)
    assert fold_rep["cross_fold_duplicate_pairs"] == 0
    n_train = len(train_store)
    y_tr = train_store.df[TARGET_5_COLS].to_numpy(dtype=np.float32)
    oof_logits = np.zeros((n_train, len(TARGET_5_COLS)), dtype=np.float32)
    is_legacy = str(spec.get("track", "pa")) == "legacy"

    for f in range(3):
        tr_idx = np.where(fold_ids != f)[0].tolist()
        ho_idx = np.where(fold_ids == f)[0].tolist()
        tr_loader = (
            InMemoryPALoader(train_store, batch_size=batch_size, shuffle=True, augment=True, device=device, seed=300 + f, indices=tr_idx, pad_to_batch=(device.type == "cuda"))
            if not is_legacy
            else InMemoryLegacyLoader(_IndexedLegacyStoreView(train_store, tr_idx), batch_size=batch_size, shuffle=True, augment=True, device=device, seed=300 + f)  # type: ignore[arg-type]
        )
        ho_loader = (
            InMemoryPALoader(train_store, batch_size=batch_size, shuffle=False, augment=False, device=device, seed=0, indices=ho_idx, pad_to_batch=False)
            if not is_legacy
            else InMemoryLegacyLoader(_IndexedLegacyStoreView(train_store, ho_idx), batch_size=batch_size, shuffle=False, augment=False, device=device, seed=0)  # type: ignore[arg-type]
        )
        arm_lr = float(base_lr) * float(spec.get("lr_mult", 1.0))  # type: ignore[arg-type]
        _set_seed(300 + f)
        if spec["mode"] == "specialist":
            cols = []
            for k in range(len(TARGET_5_COLS)):
                r_k = train_and_eval_arm(
                    f"{arm_tag}_calF{f}_c{k}", spec["builder"](), tr_loader, ho_loader, device,  # type: ignore[operator]
                    epochs=epochs, lr=arm_lr, loss_mode="bce_pw", pos_weight=pos_w, target_col_idx=k, seed=300 + f + k,
                    need_final_model=False, selection_metric="ap_bce",
                )
                cols.append(np.asarray(r_k["val_logits"], dtype=np.float32)[:, 0])
            oof_logits[ho_idx] = np.stack(cols, axis=1)
        else:
            r_f = train_and_eval_arm(
                f"{arm_tag}_calF{f}", spec["builder"](), tr_loader, ho_loader, device,  # type: ignore[operator]
                epochs=epochs, lr=arm_lr, loss_mode=str(spec["loss_mode"]), pos_weight=pos_w,
                seed=300 + f, need_final_model=False, selection_metric="ap_bce",
            )
            oof_logits[ho_idx] = np.asarray(r_f["val_logits"], dtype=np.float32)

    cal = CrossFittedCalibrator(class_names=SHORT_NAMES).fit_oof(oof_logits, y_tr)
    existing[arm_tag] = cal.to_frozen_dict()
    extra_cal_json.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    mirror.mirror_file(extra_cal_json)
    return cal


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Suite Evaluation Runner (Oculo + ERDES)")
    parser.add_argument("--train-csv", type=str, default=str(ROOT / "splits" / "train.csv"))
    parser.add_argument("--val-csv", type=str, default=str(ROOT / "splits" / "val.csv"))
    parser.add_argument("--test-csv", type=str, default=str(ROOT / "splits" / "test.csv"))
    parser.add_argument("--raw-img-dir", type=str, default=str(ROOT / "data" / "raw_hf" / "images"))
    parser.add_argument("--erdes-dir", type=str, default="")
    parser.add_argument("--cache-dir", type=str, default=str(ROOT / ".cache" / "polar_acoustic_512"))
    parser.add_argument("--oof-pt", type=str, default=str(ROOT / "artifacts" / "oof_donors_train1222.pt"))
    parser.add_argument("--calibrators-json", type=str, default=str(ROOT / "configs" / "calibrators_primary.json"))
    parser.add_argument("--primary-ablation-ckpt-dir", type=str, default="")
    parser.add_argument("--prereg-md", type=str, default=str(ROOT / "configs" / "evaluation_protocol.md"))
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "outputs/benchmark_suite"))
    parser.add_argument("--backup-dir", type=str, default="")
    parser.add_argument("--fm-weights-dir", type=str, default="")
    parser.add_argument("--arms", nargs="+", default=list(PRIMARY_7_ARMS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--oof-epochs", type=int, default=22)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--out-size", type=int, default=512)
    parser.add_argument("--n-boot-pert", type=int, default=2000)
    parser.add_argument("--precache-workers", type=int, default=max(2, min(8, (os.cpu_count() or 4) - 2)))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--skip-extra-calibrator-fit", action="store_true")
    parser.add_argument("--allow-synthetic-smoke", action="store_true")
    args = parser.parse_args()

    train_csv = Path(args.train_csv)
    val_csv = Path(args.val_csv)
    test_csv = Path(args.test_csv)
    raw_dir = Path(args.raw_img_dir)
    out_dir = Path(args.out_dir)
    calibrators_json = Path(args.calibrators_json)
    prereg_md = Path(args.prereg_md)
    _assert_no_test_split(train_csv, val_csv)
    verify_prereg_before_confirmatory(prereg_md, calibrators_json, allow_synthetic_smoke=args.allow_synthetic_smoke)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    spec_partial_dir = ckpt_dir / "_spec_partials"
    spec_partial_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "benchmark_rows.jsonl"
    mirror = BackupMirror(out_dir, Path(args.backup_dir) if args.backup_dir else None)
    n_restored = mirror.restore_if_missing()
    if n_restored:
        print(f"[BACKUP RESTORE] Restored {n_restored} files from {args.backup_dir}", flush=True)

    cal_raw = json.loads(calibrators_json.read_text(encoding="utf-8"))
    calibrators: Dict[str, CrossFittedCalibrator] = {
        arm: CrossFittedCalibrator.from_frozen_dict(blob) for arm, blob in cal_raw.items()
    }

    pretrained = (not args.no_pretrained) and (not args.allow_synthetic_smoke)
    fm_dir = Path(args.fm_weights_dir) if args.fm_weights_dir else None
    arm_registry = build_benchmark_arm_registry(pretrained=pretrained, fm_weights_dir=fm_dir)
    for arm in args.arms:
        if arm not in arm_registry:
            raise KeyError(f"Unknown Benchmark arm '{arm}'. Available: {sorted(arm_registry.keys())}")

    exact_dedup_mask, phash6_dedup_mask = compute_test_dedup_masks(train_csv, val_csv, test_csv, raw_dir)
    val_df = pd.read_csv(val_csv)
    test_df = pd.read_csv(test_csv)
    test_ids = test_df["image_id"].astype(int).to_numpy()
    val_ids = val_df["image_id"].astype(int).to_numpy()

    erdes_bundle: Optional[Dict[str, object]] = None
    if args.erdes_dir:
        erdes_bundle = prepare_erdes_bundle(
            Path(args.erdes_dir),
            cache_dir=Path(args.cache_dir) / f"erdes_s{args.out_size}",
            out_size=args.out_size,
            n_r=256,
            n_theta=128,
            workers=min(4, args.precache_workers),
            chunk_size=32,
        )
        print(
            f"[ERDES READY] clips={len(erdes_bundle['ordered_paths'])} "
            f"chunks={len(erdes_bundle['chunk_files'])} "
            f"nonrd={len(erdes_bundle['nonrd_y'])} pvd={len(erdes_bundle['pvd_y'])}",
            flush=True,
        )

    existing_rows: Dict[Tuple[str, int], Dict[str, object]] = {}
    if jsonl_path.exists():
        for ln in jsonl_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                existing_rows[(str(r["arm"]), int(r.get("seed", -1)))] = r

    def _save_jsonl_row(row: Dict[str, object]) -> None:
        existing_rows[(str(row["arm"]), int(row.get("seed", -1)))] = row
        with jsonl_path.open("w", encoding="utf-8") as fj:
            for _, rv in sorted(existing_rows.items()):
                fj.write(json.dumps(rv) + "\n")
        mirror.mirror_file(jsonl_path)

    def _already_done(arm: str, seed: int) -> bool:
        if args.overwrite:
            return False
        t_npz = ckpt_dir / f"{arm}_seed{seed}_test_preds.npz"
        v_npz = ckpt_dir / f"{arm}_seed{seed}_val_preds.npz"
        e_npz = ckpt_dir / f"{arm}_seed{seed}_erdes_preds.npz"
        ok = t_npz.exists() and v_npz.exists()
        if erdes_bundle is not None:
            ok = ok and e_npz.exists()
        return ok

    # Check if any non-blocked work actually needs training/data loading
    need_pa = any(
        str(arm_registry[a].get("track", "pa")) == "pa" and arm_registry[a]["mode"] != "foundation"
        and any(not _already_done(a, s) for s in args.seeds)
        for a in args.arms
    ) or any(
        arm_registry[a]["mode"] == "foundation"
        and Path(str(arm_registry[a]["weight_path"])).exists()
        and any(not _already_done(a, s) for s in args.seeds)
        for a in args.arms
    )
    need_legacy = any(
        str(arm_registry[a].get("track", "pa")) == "legacy"
        and any(not _already_done(a, s) for s in args.seeds)
        for a in args.arms
    )

    tr_pa_store = va_pa_store = te_pa_store = va_pa_loader = te_pa_loader = None
    pos_w: Optional[torch.Tensor] = None
    u_oof = b_oof = t_best = None

    if need_pa:
        prewarm_pa_cache([train_csv, val_csv], raw_dir, Path(args.cache_dir), workers=args.precache_workers, out_size=args.out_size)
        tr_pa_store = InMemoryPAStore(train_csv, raw_dir, cache_dir=args.cache_dir, out_size=args.out_size, include_polar=True, workers=args.precache_workers, storage_device=device)
        va_pa_store = InMemoryPAStore(val_csv, raw_dir, cache_dir=args.cache_dir, out_size=args.out_size, include_polar=True, workers=args.precache_workers, storage_device=device)
        te_pa_store = InMemoryPAStore(test_csv, raw_dir, cache_dir=args.cache_dir, out_size=args.out_size, include_polar=True, workers=args.precache_workers, storage_device=device, allow_confirmatory_test=True)
        pos_w = dampen_pos_weights(tr_pa_store.get_pos_weights())
        va_pa_loader = InMemoryPALoader(va_pa_store, batch_size=args.batch_size, shuffle=False, augment=False, device=device, seed=0, pad_to_batch=False)
        te_pa_loader = InMemoryPALoader(te_pa_store, batch_size=args.batch_size, shuffle=False, augment=False, device=device, seed=0, pad_to_batch=False)

        oof_needed = any(arm_registry[a].get("loss_mode") == "safe_oof" for a in args.arms)
        if oof_needed:
            oof_p = Path(args.oof_pt)
            if not oof_p.exists():
                raise FileNotFoundError(f"Safe-OOF requires frozen donor bank {oof_p}")
            blob = torch.load(oof_p, map_location="cpu", weights_only=True)
            u_oof = blob["u_oof"].float()
            v_oof = blob["v_oof"].float()
            b_oof, t_best = compute_oof_benefit_targets(
                u_oof, v_oof, torch.tensor(tr_pa_store.df[TARGET_5_COLS].values, dtype=torch.float32), pos_weight=pos_w
            )

    tr_leg_store = va_leg_store = te_leg_store = va_leg_loader = te_leg_loader = None
    pos_w_leg: Optional[torch.Tensor] = None
    if need_legacy:
        tr_leg_store = InMemoryLegacyStore(train_csv, raw_dir, out_size=args.out_size, workers=args.precache_workers, storage_device=device)
        va_leg_store = InMemoryLegacyStore(val_csv, raw_dir, out_size=args.out_size, workers=args.precache_workers, storage_device=device)
        te_leg_store = InMemoryLegacyStore(test_csv, raw_dir, out_size=args.out_size, workers=args.precache_workers, storage_device=device, allow_confirmatory_test=True)
        pos_w_leg = dampen_pos_weights(tr_leg_store.get_pos_weights())
        va_leg_loader = InMemoryLegacyLoader(va_leg_store, batch_size=args.batch_size, shuffle=False, augment=False, device=device, seed=0, pad_to_batch=False)
        te_leg_loader = InMemoryLegacyLoader(te_leg_store, batch_size=args.batch_size, shuffle=False, augment=False, device=device, seed=0, pad_to_batch=False)

    primary_ablation_ckpt_dir = Path(args.primary_ablation_ckpt_dir) if args.primary_ablation_ckpt_dir else None
    extra_cal_json = out_dir / "benchmark_extra_calibrators.json"

    for arm in args.arms:
        sp = arm_registry[arm]
        if sp["mode"] == "foundation":
            w_path = Path(str(sp["weight_path"]))
            if not w_path.exists():
                msg = {"arm": arm, "seed": -1, "status": "REALITY_GATE_BLOCKED", "missing_weight": str(w_path)}
                print(f"[REALITY_GATE_BLOCKED] {arm}: missing weight {w_path}", flush=True)
                _save_jsonl_row(msg)
                continue

        is_leg = str(sp.get("track", "pa")) == "legacy"
        cur_tr_store = tr_leg_store if is_leg else tr_pa_store
        cur_va_loader = va_leg_loader if is_leg else va_pa_loader
        cur_te_loader = te_leg_loader if is_leg else te_pa_loader
        cur_pos_w = pos_w_leg if is_leg else pos_w

        cal_obj = calibrators.get(arm)
        if cal_obj is None and (not args.skip_extra_calibrator_fit) and cur_tr_store is not None and cur_pos_w is not None:
            cal_obj = _fit_extra_arm_calibrator(
                arm, sp, cur_tr_store, train_csv, raw_dir, device,
                epochs=args.epochs, batch_size=args.batch_size, base_lr=args.lr,
                pos_w=cur_pos_w, extra_cal_json=extra_cal_json, mirror=mirror,
            )
            calibrators[arm] = cal_obj

        taus = cal_obj.get_thresholds("f1") if cal_obj is not None else np.full(len(TARGET_5_COLS), 0.5, dtype=np.float32)

        for seed in args.seeds:
            if _already_done(arm, seed):
                print(f"[SKIP] {arm} seed={seed} already completed", flush=True)
                continue
            assert cur_tr_store is not None and cur_va_loader is not None and cur_te_loader is not None and cur_pos_w is not None
            tr_loader = (
                InMemoryLegacyLoader(cur_tr_store, batch_size=args.batch_size, shuffle=True, augment=True, device=device, seed=seed, pad_to_batch=(device.type == "cuda"))
                if is_leg
                else InMemoryPALoader(cur_tr_store, batch_size=args.batch_size, shuffle=True, augment=True, device=device, seed=seed, pad_to_batch=(device.type == "cuda"))
            )
            _set_seed(seed)
            arm_lr = float(args.lr) * float(sp.get("lr_mult", 1.0))  # type: ignore[arg-type]
            need_m = (not is_leg) and (sp["mode"] != "specialist")
            erdes_logits: Optional[np.ndarray] = None

            if sp["mode"] == "specialist":
                res = _train_and_eval_5x_specialists_confirmatory(
                    arm,
                    sp["builder"],  # type: ignore[arg-type]
                    tr_loader,
                    cur_va_loader,
                    cur_te_loader,
                    device,
                    epochs=args.epochs,
                    lr=arm_lr,
                    pos_w=cur_pos_w,
                    n_val=len(val_df),
                    n_test=len(test_df),
                    seed=seed,
                    partial_dir=spec_partial_dir,
                    mirror=mirror,
                    overwrite=args.overwrite,
                    compile_model=args.compile,
                    selection_metric=str(sp.get("selection_metric", "ap_bce")),
                    grad_accum_steps=int(sp.get("grad_accum_steps", 1)),  # type: ignore[arg-type]
                    erdes_bundle=erdes_bundle,
                    batch_size=args.batch_size,
                    is_legacy=is_leg,
                )
                erdes_logits = res.get("erdes_rd_frame_logits")  # type: ignore[assignment]
            else:
                reloaded_ckpt = primary_ablation_ckpt_dir / f"{arm}_seed{seed}_fp16.pt" if (primary_ablation_ckpt_dir is not None and seed == 0) else None
                if reloaded_ckpt is not None and reloaded_ckpt.exists():
                    t_rl = time.perf_counter()
                    rl_m, rl_ema = _reload_primary_ablation_checkpoint(reloaded_ckpt, sp, device)
                    v_lg, v_lb = _eval_model_on_loader(rl_m, cur_va_loader, device, ema_bank=rl_ema)
                    res = {
                        "arm": arm,
                        "val_logits": v_lg,
                        "val_labels": v_lb,
                        "mean_gate": None,
                        "snapshot_epochs": dict(rl_ema.snapshot_epochs) if rl_ema is not None else None,
                        "elapsed_s": round(time.perf_counter() - t_rl, 2),
                        "model": rl_m,
                        "ema_bank": rl_ema,
                        "reloaded_from_primary_ablation": True,
                    }
                else:
                    res = train_and_eval_arm(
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
                        need_final_model=need_m or (erdes_bundle is not None),
                        compile_model=args.compile,
                        selection_metric=str(sp.get("selection_metric", "ap_bce")),
                        grad_accum_steps=int(sp.get("grad_accum_steps", 1)),  # type: ignore[arg-type]
                    )

                model_obj = res.get("model")
                ema_obj = res.get("ema_bank")
                assert model_obj is not None
                t_lg, t_lb = _eval_model_on_loader(model_obj, cur_te_loader, device, ema_bank=ema_obj)  # type: ignore[arg-type]
                res["test_logits"] = t_lg
                res["test_labels"] = t_lb
                if erdes_bundle is not None:
                    erdes_logits = _eval_model_on_erdes(
                        model_obj, erdes_bundle, device, batch_size=args.batch_size, ema_bank=ema_obj, is_legacy=is_leg  # type: ignore[arg-type]
                    )

            val_npz = ckpt_dir / f"{arm}_seed{seed}_val_preds.npz"
            test_npz = ckpt_dir / f"{arm}_seed{seed}_test_preds.npz"
            _atomic_save_npz(
                val_npz,
                logits=np.asarray(res["val_logits"], dtype=np.float32),
                labels=np.asarray(res["val_labels"], dtype=np.float32),
                image_ids=val_ids,
            )
            _atomic_save_npz(
                test_npz,
                logits=np.asarray(res["test_logits"], dtype=np.float32),
                labels=np.asarray(res["test_labels"], dtype=np.float32),
                image_ids=test_ids,
                exact_dedup_mask=exact_dedup_mask,
                phash6_dedup_mask=phash6_dedup_mask,
            )
            mirror.mirror_file(val_npz)
            mirror.mirror_file(test_npz)

            if erdes_bundle is not None and erdes_logits is not None:
                erdes_npz = ckpt_dir / f"{arm}_seed{seed}_erdes_preds.npz"
                _atomic_save_npz(
                    erdes_npz,
                    frame_logits=erdes_logits.astype(np.float32),
                    clip_slices=erdes_bundle["clip_slices"],
                    ordered_paths=erdes_bundle["ordered_paths"],
                    nonrd_idx=erdes_bundle["nonrd_idx"],
                    nonrd_y=erdes_bundle["nonrd_y"],
                    pvd_idx=erdes_bundle["pvd_idx"],
                    pvd_y=erdes_bundle["pvd_y"],
                )
                mirror.mirror_file(erdes_npz)

            if need_m and res.get("model") is not None and arm in KEY_CKPT_ARMS:
                fp16_pt = ckpt_dir / f"{arm}_seed{seed}_fp16.pt"
                save_key_fp16_checkpoint(fp16_pt, arm, res["model"], res.get("ema_bank"), seed)  # type: ignore[arg-type]
                mirror.mirror_file(fp16_pt)

            row: Dict[str, object] = {
                "arm": arm,
                "seed": int(seed),
                "status": "OK",
                "val_raw": compute_val_metrics(np.asarray(res["val_logits"]), np.asarray(res["val_labels"])),
                "test_raw": compute_val_metrics(np.asarray(res["test_logits"]), np.asarray(res["test_labels"])),
                "n_test_exact_dedup": int(exact_dedup_mask.sum()),
                "n_test_phash6_dedup": int(phash6_dedup_mask.sum()),
                "mean_gate": res.get("mean_gate"),
                "snapshot_epochs": res.get("snapshot_epochs"),
                "elapsed_s": res.get("elapsed_s"),
                "reloaded_from_primary_ablation": bool(res.get("reloaded_from_primary_ablation", False)),
            }

            if seed == 0 and arm in KEY_CKPT_ARMS and res.get("model") is not None:
                row["two_tier_val_post_fix"] = run_two_tier_perturbation_eval(
                    res["model"],  # type: ignore[arg-type]
                    val_df,
                    raw_dir,
                    device,
                    thresholds=taus,
                    out_size=args.out_size,
                    ema_bank=res.get("ema_bank"),  # type: ignore[arg-type]
                    cache_dir=args.cache_dir,
                    batch_size=args.batch_size,
                    n_boot=args.n_boot_pert,
                    prewarm_workers=args.precache_workers,
                    calibrator=cal_obj,
                )
                row["two_tier_test"] = run_two_tier_perturbation_eval(
                    res["model"],  # type: ignore[arg-type]
                    test_df,
                    raw_dir,
                    device,
                    thresholds=taus,
                    out_size=args.out_size,
                    ema_bank=res.get("ema_bank"),  # type: ignore[arg-type]
                    cache_dir=args.cache_dir,
                    batch_size=args.batch_size,
                    n_boot=args.n_boot_pert,
                    prewarm_workers=args.precache_workers,
                    calibrator=cal_obj,
                )
                row["multi_angle_test"] = eval_multi_angle_rotation(
                    res["model"],  # type: ignore[arg-type]
                    test_df,
                    raw_dir,
                    device,
                    thresholds=taus,
                    ema_bank=res.get("ema_bank"),  # type: ignore[arg-type]
                    calibrator=cal_obj,
                    out_size=args.out_size,
                    batch_size=args.batch_size,
                    n_boot=args.n_boot_pert,
                )

            _save_jsonl_row(row)
            del res
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    print(f"[STAGE 3 RUNNER COMPLETE] Outputs in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
