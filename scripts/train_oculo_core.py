#!/usr/bin/env python3
"""
Stage 2 Colab L4 GPU Pilot Runner (`P1` Benchmark Calibration + `P2` Mechanism Falsifiers)
==========================================================================================
STRICTLY EVALUATES ON `splits/val.csv` ONLY (`splits/test.csv` IS HARD-BLOCKED).

Phased & Resumable `--pilot` modes:
  precache   : Parallel-precompute canonical `512x512` Polar-Acoustic NPZ cache for train+val.
  p1_track_m : Literal MICCAI `CROP_PCT=(20, 6, 9, 20)` EfficientNet-B0 1x & 5x Specialists.
  p1_track_c : Overlay-clean full-cone EffNet-B0 (1x & 5x), ConvNeXt-Tiny M0 (1x & 5x),
               C_ASL, and C_Q2L baselines on `val.csv`.
  p2_oof     : 3-fold leak-free OOF donor bank (`u_oof` specialists + `v_oof` joint) on `train.csv`.
  p2_m4_only : `M4_Full_1x` ONLY (using cached `p2_oof`, never runs ablations).
  p2_main    : `M1_PCARP_1x`, `M2_AZQ_1x`, `M2_Unrestricted_1x`, `C_PCGrad_M2`, `C_OOF_Distill_M2`,
               and `M4_Full_1x` (+ caliper/heldout-cyan/90-deg stability controls).
  p2_spec    : `M4_Full_5x_Specialist` (`PC-ARP + AZ-Q` per diagnosis).
  p1 / p2 / all : Convenience bundles chaining the sub-phases above.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import gc
import hashlib
import json
import math
import os

os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/pa_inductor_cache")
os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")

from pathlib import Path
import random
import sys
import time
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
import timm
import torch
from torch import nn
from torch.nn import functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR
from torch.utils.data import DataLoader, Dataset, Subset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.oof_safe_trainer import (  # noqa: E402
    PolarAcousticDataset,
    SafeOOFLoss,
    build_leakfree_train_oof_folds,
    compute_oof_benefit_targets,
    dampen_pos_weights,
)
from src.polar_acoustic_net import (  # noqa: E402
    TARGET_5_COLS,
    AsyncEMAShadowHeadBank,
    PolarAcousticNet,
)
from src.polar_acoustic import (  # noqa: E402
    de_render_console_overlays,
    detect_sector_cone,
    prepare_polar_acoustic_inputs,
)
from src.calibration_and_stress import (  # noqa: E402
    CrossFittedCalibrator,
    build_destructive_occlusion_variant,
    build_translucent_tint_variant,
    compute_region_preservation_metrics,
    evaluate_perturbation_suite,
)
from src.comparators import (  # noqa: E402
    AsymmetricLoss,
    OOFDistillationLoss,
    Query2LabelHead,
    pcgrad_backward,
)

FORBIDDEN_SPLITS = {"test.csv"}
SHORT_NAMES = ["VDE", "AC", "ME", "RD", "ML"]
CROP_PCT = (20, 6, 9, 20)
KEY_CKPT_ARMS = {
    "P1_EffNetB0_1x_Clean_BCE",
    "P1_CNXT_M0_Clean_BCE",
    "M1_PCARP_1x",
    "M2_AZQ_1x",
    "M4_Full_1x",
    "E1_M0_Clean",
    "E2_M1_PCARP",
    "E3_M2_AZQ",
    "E4_M3a_SafeOOF_Only",
    "E5_M3b_AsyncEMA_Only",
    "E6_M4_Full",
}


def build_primary_ablation_7arm_specs() -> List[Dict[str, object]]:
    """
    Construct the standardized 7-experiment Primary-Ablation factorial ablation specifications
    from external review Section 4 (`E1..E7`), isolating PC-ARP, AZ-Q, Safe-OOF,
    Async-EMA, Combined PolarAcousticNet, and Fairly Regularized 5x Specialists.
    """
    return [
        {
            "priority": 1,
            "arm_tag": "E1_M0_Clean",
            "mode": "joint",
            "loss_mode": "bce_pw",
            "use_pc_arp": False,
            "use_az_q": False,
            "use_safe_oof": False,
            "use_async_ema": False,
            "drop_path_rate": 0.0,
            "lr_mult": 1.0,
            "grad_accum_steps": 1,
            "selection_metric": "ap_bce",
            "builder": lambda pretrained=True: PolarAcousticNet(
                "convnext_tiny", 5, "joint", pretrained,
                use_pc_arp=False, use_az_q=False, use_safe_oof=False,
            ),
        },
        {
            "priority": 2,
            "arm_tag": "E2_M1_PCARP",
            "mode": "joint",
            "loss_mode": "bce_pw",
            "use_pc_arp": True,
            "use_az_q": False,
            "use_safe_oof": False,
            "use_async_ema": False,
            "drop_path_rate": 0.0,
            "lr_mult": 1.0,
            "grad_accum_steps": 1,
            "selection_metric": "ap_bce",
            "builder": lambda pretrained=True: PolarAcousticNet(
                "convnext_tiny", 5, "joint", pretrained,
                use_pc_arp=True, use_az_q=False, use_safe_oof=False,
            ),
        },
        {
            "priority": 3,
            "arm_tag": "E3_M2_AZQ",
            "mode": "joint",
            "loss_mode": "bce_pw",
            "use_pc_arp": True,
            "use_az_q": True,
            "use_safe_oof": False,
            "use_async_ema": False,
            "drop_path_rate": 0.0,
            "lr_mult": 1.0,
            "grad_accum_steps": 1,
            "selection_metric": "ap_bce",
            "builder": lambda pretrained=True: PolarAcousticNet(
                "convnext_tiny", 5, "joint", pretrained,
                use_pc_arp=True, use_az_q=True, use_safe_oof=False,
            ),
        },
        {
            "priority": 4,
            "arm_tag": "E4_M3a_SafeOOF_Only",
            "mode": "joint",
            "loss_mode": "safe_oof",
            "use_pc_arp": True,
            "use_az_q": True,
            "use_safe_oof": True,
            "use_async_ema": False,
            "drop_path_rate": 0.0,
            "lr_mult": 1.0,
            "grad_accum_steps": 1,
            "selection_metric": "ap_bce",
            "builder": lambda pretrained=True: PolarAcousticNet(
                "convnext_tiny", 5, "joint", pretrained,
                use_pc_arp=True, use_az_q=True, use_safe_oof=True,
            ),
        },
        {
            "priority": 5,
            "arm_tag": "E5_M3b_AsyncEMA_Only",
            "mode": "joint",
            "loss_mode": "bce_pw",
            "use_pc_arp": True,
            "use_az_q": True,
            "use_safe_oof": False,
            "use_async_ema": True,
            "drop_path_rate": 0.0,
            "lr_mult": 1.0,
            "grad_accum_steps": 1,
            "selection_metric": "ap_bce",
            "builder": lambda pretrained=True: PolarAcousticNet(
                "convnext_tiny", 5, "joint", pretrained,
                use_pc_arp=True, use_az_q=True, use_safe_oof=False,
            ),
        },
        {
            "priority": 6,
            "arm_tag": "E6_M4_Full",
            "mode": "joint",
            "loss_mode": "safe_oof",
            "use_pc_arp": True,
            "use_az_q": True,
            "use_safe_oof": True,
            "use_async_ema": True,
            "drop_path_rate": 0.0,
            "lr_mult": 1.0,
            "grad_accum_steps": 1,
            "selection_metric": "ap_bce",
            "builder": lambda pretrained=True: PolarAcousticNet(
                "convnext_tiny", 5, "joint", pretrained,
                use_pc_arp=True, use_az_q=True, use_safe_oof=True,
            ),
        },
        {
            "priority": 7,
            "arm_tag": "E7_Spec5x_Tuned",
            "mode": "specialist",
            "loss_mode": "bce_pw",
            "use_pc_arp": True,
            "use_az_q": True,
            "use_safe_oof": False,
            "use_async_ema": False,
            "drop_path_rate": 0.20,
            "lr_mult": 0.5,
            "grad_accum_steps": 2,
            "selection_metric": "ap_bce",
            "builder": lambda pretrained=True: PolarAcousticNet(
                "convnext_tiny", 1, "specialist", pretrained,
                use_pc_arp=True, use_az_q=True, use_safe_oof=False, drop_path_rate=0.20,
            ),
        },
    ]


def _assert_no_test_split(*paths: str | Path) -> None:
    for p in paths:
        name = Path(p).name.lower()
        if name in FORBIDDEN_SPLITS or "test" in name:
            raise PermissionError(f"TEST-SET FIREWALL VIOLATION: refusing {p} during Stage 2 Val Pilot")


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _get_val_dedup_mask(train_csv: Path, val_csv: Path, raw_dir: Path) -> np.ndarray:
    """Identify val.csv rows NOT sharing exact raw SHA-256 with train.csv (never reads test.csv)."""
    _assert_no_test_split(train_csv, val_csv)
    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)
    train_hashes = {_file_sha256(raw_dir / f"{int(i)}.png") for i in train_df["image_id"]}
    keep = []
    seen_val = set()
    for i in val_df["image_id"]:
        h = _file_sha256(raw_dir / f"{int(i)}.png")
        keep.append((h not in train_hashes) and (h not in seen_val))
        seen_val.add(h)
    return np.asarray(keep, dtype=bool)


def compute_val_metrics(logits: np.ndarray, labels: np.ndarray, threshold: float = 0.5) -> Dict[str, object]:
    """Compute exact MICCAI Macro-F1 (tau=0.5), AUROC, mAP, per-class F1, and discordant ME=1,RD=0 FPR."""
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
    preds = (probs >= threshold).astype(int)
    per_cls = {}
    f1s, aucs, aps = [], [], []
    for k, short in enumerate(SHORT_NAMES):
        yt, yp, ypr = labels[:, k], preds[:, k], probs[:, k]
        f1 = float(f1_score(yt, yp, zero_division=0))
        auc = float(roc_auc_score(yt, ypr)) if yt.sum() > 0 and (1 - yt).sum() > 0 else float("nan")
        ap = float(average_precision_score(yt, ypr)) if yt.sum() > 0 else float("nan")
        per_cls[short] = {"f1": round(f1, 4), "auroc": round(auc, 4), "ap": round(ap, 4)}
        f1s.append(f1)
        if not np.isnan(auc):
            aucs.append(auc)
        if not np.isnan(ap):
            aps.append(ap)

    disc_mask = (labels[:, 2] > 0.5) & (labels[:, 3] < 0.5)
    rd_fpr_isome = float(preds[disc_mask, 3].mean()) if disc_mask.any() else 0.0

    return {
        "macro_f1_05": round(float(np.mean(f1s)), 4),
        "macro_auroc": round(float(np.mean(aucs)), 4),
        "macro_map": round(float(np.mean(aps)), 4),
        "rd_fpr_isome": round(rd_fpr_isome, 4),
        "per_class": per_cls,
    }


def _crop_legacy_rgb(rgb: np.ndarray, out_size: int) -> np.ndarray:
    """Apply literal MICCAI `CROP_PCT=(20, 6, 9, 20)` + `INTER_LINEAR` resize to uint8 RGB."""
    h, w = rgb.shape[:2]
    top_p, bot_p, left_p, right_p = CROP_PCT
    top = int(h * top_p / 100)
    bot = h - int(h * bot_p / 100)
    left = int(w * left_p / 100)
    right = w - int(w * right_p / 100)
    cropped = rgb[top:bot, left:right]
    return cv2.resize(cropped, (out_size, out_size), interpolation=cv2.INTER_LINEAR)


class LegacyCropDataset(Dataset):
    """
    Literal MICCAI legacy crop (`CROP_PCT = (20, 6, 9, 20)`) + `512x512` bilinear resize
    dataset for `Track M` baseline calibration (`splits/train.csv` & `splits/val.csv` only).
    """

    def __init__(
        self,
        csv_path: Path | str,
        raw_img_dir: Path | str,
        label_cols: Sequence[str] = TARGET_5_COLS,
        out_size: int = 512,
        n_r: int = 256,
        n_theta: int = 128,
        augment: bool = False,
        seed: int = 42,
    ):
        _assert_no_test_split(csv_path)
        self.csv_path = Path(csv_path)
        self.df = pd.read_csv(self.csv_path)
        self.raw_img_dir = Path(raw_img_dir)
        self.label_cols = list(label_cols)
        self.out_size = int(out_size)
        self.n_r = int(n_r)
        self.n_theta = int(n_theta)
        self.augment = augment
        self.rng = np.random.default_rng(seed)

        self._mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
        self._std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
        self._m_fan = torch.ones((1, self.out_size, self.out_size), dtype=torch.float32)
        self._s_polar = torch.zeros((3, self.n_r, self.n_theta), dtype=torch.float32)
        self._polar_coords = torch.zeros((4, self.out_size, self.out_size), dtype=torch.float32)
        self._c2p_grid = torch.zeros((self.out_size, self.out_size, 2), dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        row = self.df.iloc[idx]
        img_id = int(row["image_id"])
        img_path = self.raw_img_dir / f"{img_id}.png"
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Could not read image: {img_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        resized = _crop_legacy_rgb(rgb, self.out_size)
        bscan = (resized.astype(np.float32).transpose(2, 0, 1)) / 255.0

        if self.augment:
            winfo = torch.utils.data.get_worker_info()
            if winfo is not None and getattr(self, "_worker_seed", None) != winfo.seed:
                self.rng = np.random.default_rng(winfo.seed)
                self._worker_seed = winfo.seed
            if float(self.rng.random()) < 0.5:
                bscan = bscan[:, :, ::-1].copy()
            if float(self.rng.random()) < 0.5:
                bscan = bscan[:, ::-1, :].copy()
            if float(self.rng.random()) < 0.6:
                gain = float(self.rng.uniform(0.85, 1.15))
                bscan = np.clip(bscan * gain, 0.0, 1.0)

        bscan_norm = (bscan - self._mean) / self._std
        labels = torch.tensor([float(row[c]) for c in self.label_cols], dtype=torch.float32)
        return {
            "image_id": img_id,
            "bscan": torch.from_numpy(bscan_norm.astype(np.float32)),
            "m_fan": self._m_fan,
            "s_polar": self._s_polar,
            "polar_coords": self._polar_coords,
            "c2p_grid": self._c2p_grid,
            "labels": labels,
            "row_idx": idx,
        }

    def get_pos_weights(self) -> torch.Tensor:
        counts = self.df[self.label_cols].sum().to_numpy(dtype=np.float32)
        neg = float(len(self.df)) - counts
        return torch.tensor(neg / (counts + 1e-6), dtype=torch.float32)


def _prewarm_one_image(task: Tuple[int, str, str, int, int, int]) -> int:
    """Picklable worker building one uncompressed atomic NPZ cache entry."""
    img_id, raw_dir_s, cache_dir_s, out_size, n_r, n_theta = task
    cache_file = Path(cache_dir_s) / f"{img_id}_s{out_size}_r{n_r}_t{n_theta}.npz"
    if cache_file.exists():
        return 0
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    img_path = Path(raw_dir_s) / f"{img_id}.png"
    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image for precache: {img_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    prep = prepare_polar_acoustic_inputs(rgb, out_size=out_size, n_r=n_r, n_theta=n_theta)
    payload = {
        "bscan_3ch": np.asarray(prep["bscan_3ch"], dtype=np.float32),
        "m_fan_512": np.asarray(prep["m_fan_512"], dtype=np.float32),
        "s_polar": np.asarray(prep["s_polar"], dtype=np.float32),
        "polar_coords_512": np.asarray(prep["polar_coords_512"], dtype=np.float32),
        "c2p_grid_512": np.asarray(prep["c2p_grid_512"], dtype=np.float32),
    }
    tmp_file = cache_file.with_name(f"{cache_file.stem}.tmp_{os.getpid()}.npz")
    np.savez(tmp_file, **payload)
    tmp_file.replace(cache_file)
    return 1


def _build_stab_variant_rgb(
    rgb: np.ndarray,
    vname: str,
    m_fan_raw: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Create deterministic two-tier perturbation variant without mutating source array."""
    if vname == "cal":
        v_img = rgb.copy()
        cv2.line(v_img, (30, 120), (46, 120), (255, 230, 25), 2)
        cv2.line(v_img, (38, 112), (38, 128), (255, 230, 25), 2)
        return v_img
    if vname in ("translucent_cyan", "translucent_magenta", "translucent_green"):
        tint = vname.split("_", 1)[1]
        return build_translucent_tint_variant(rgb, tint=tint, alpha=0.35)
    if vname.startswith("occ_"):
        frac = float(vname.split("_", 1)[1]) / 100.0
        fan = m_fan_raw if m_fan_raw is not None else np.ones(rgb.shape[:2], dtype=bool)
        return build_destructive_occlusion_variant(rgb, m_fan=fan, occlusion_frac=frac)
    if vname in ("cyan", "cyan_destructive"):
        arr = rgb.astype(np.int16)
        col_mask = (arr.max(2) - arr.min(2) > 25) & (arr.max(2) > 45)
        v_img = rgb.copy()
        v_img[col_mask] = (0, 225, 255)
        return v_img
    if vname == "rot":
        return np.rot90(rgb, k=3).copy()
    return rgb


def _prewarm_stab_item(task: Tuple[int, str, str, str, int]) -> int:
    """Picklable worker precomputing one stability perturbation Polar-Acoustic cache file."""
    img_id, vname, raw_dir_s, cache_dir_s, out_size = task
    c_file = (
        Path(cache_dir_s) / f"{img_id}_s{out_size}_r256_t128.npz"
        if vname == "base"
        else Path(cache_dir_s) / f"stab_{vname}_{img_id}_s{out_size}_r256_t128.npz"
    )
    if c_file.exists():
        return 0
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    bgr = cv2.imread(str(Path(raw_dir_s) / f"{img_id}.png"), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image for stability cache: {img_id}.png")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    m_fan_raw = None
    if vname.startswith("occ_"):
        g_tmp, _ = de_render_console_overlays(rgb)
        m_fan_raw = detect_sector_cone(g_tmp)["m_fan"]  # type: ignore[assignment]
    v_img = _build_stab_variant_rgb(rgb, vname, m_fan_raw=m_fan_raw)
    prep = prepare_polar_acoustic_inputs(v_img, out_size=out_size, n_r=256, n_theta=128)
    payload = {
        "bscan_3ch": np.asarray(prep["bscan_3ch"], dtype=np.float32),
        "m_fan_512": np.asarray(prep["m_fan_512"], dtype=np.float32),
        "s_polar": np.asarray(prep["s_polar"], dtype=np.float32),
        "polar_coords_512": np.asarray(prep["polar_coords_512"], dtype=np.float32),
        "c2p_grid_512": np.asarray(prep["c2p_grid_512"], dtype=np.float32),
    }
    tmp_file = c_file.with_name(f"{c_file.stem}.tmp_{os.getpid()}.npz")
    np.savez(tmp_file, **payload)
    tmp_file.replace(c_file)
    return 1


def prewarm_pa_cache(
    csv_paths: Sequence[Path],
    raw_dir: Path,
    cache_dir: Path,
    workers: int = 8,
    out_size: int = 512,
    n_r: int = 256,
    n_theta: int = 128,
) -> Dict[str, object]:
    """Parallel precompute canonical Polar-Acoustic cache strictly over train + val CSVs."""
    _assert_no_test_split(*csv_paths)
    cache_dir.mkdir(parents=True, exist_ok=True)
    unique_ids: List[int] = []
    seen = set()
    for p in csv_paths:
        df = pd.read_csv(p)
        for iid in df["image_id"].astype(int).tolist():
            if iid not in seen:
                seen.add(iid)
                unique_ids.append(iid)

    tasks = [(iid, str(raw_dir), str(cache_dir), out_size, n_r, n_theta) for iid in unique_ids]
    t0 = time.perf_counter()
    newly_built = 0
    if workers > 1:
        import multiprocessing as _mp
        with ProcessPoolExecutor(max_workers=workers, mp_context=_mp.get_context("spawn")) as pool:
            for done_i, flag in enumerate(pool.map(_prewarm_one_image, tasks, chunksize=8), start=1):
                newly_built += flag
                if done_i % 250 == 0 or done_i == len(tasks):
                    print(f"[PRECACHE] {done_i}/{len(tasks)} checked (newly_built={newly_built}, elapsed={time.perf_counter() - t0:.1f}s)", flush=True)
    else:
        for done_i, t in enumerate(tasks, start=1):
            newly_built += _prewarm_one_image(t)
            if done_i % 250 == 0 or done_i == len(tasks):
                print(f"[PRECACHE] {done_i}/{len(tasks)} checked (newly_built={newly_built}, elapsed={time.perf_counter() - t0:.1f}s)", flush=True)

    return {"total_unique_ids": len(unique_ids), "newly_built": newly_built, "elapsed_s": round(time.perf_counter() - t0, 2)}


class Query2LabelWrapper(nn.Module):
    """Wraps a 4-stage timm backbone with Cartesian Query2LabelHead comparator."""

    def __init__(self, backbone_name: str, num_classes: int = 5, hidden_dim: int = 192, pretrained: bool = True):
        super().__init__()
        self.backbone_name = backbone_name
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, features_only=True)
        in_c = int(self.backbone.feature_info.channels()[-1])
        self.q2l = Query2LabelHead(in_channels=in_c, num_classes=num_classes, hidden_dim=hidden_dim)

    def forward(self, bscan: torch.Tensor, **kwargs) -> Dict[str, torch.Tensor]:
        feats = self.backbone(bscan)
        logits = self.q2l(feats[-1])
        return {"logits": logits, "z_dir": logits, "delta": torch.zeros_like(logits), "gate": torch.zeros_like(logits)}


def _move_batch(batch: Dict[str, object], device: torch.device) -> Dict[str, torch.Tensor]:
    out = {}
    for k in ("bscan", "m_fan", "s_polar", "polar_coords", "c2p_grid", "labels", "row_idx"):
        v = batch.get(k)
        if isinstance(v, torch.Tensor):
            if k == "row_idx":
                out[k] = v.cpu() if v.device.type != "cpu" else v
            else:
                t = v if v.device == device else v.to(device, non_blocking=True)
                if k == "bscan" and device.type == "cuda" and not t.is_contiguous(memory_format=torch.channels_last):
                    t = t.contiguous(memory_format=torch.channels_last)
                out[k] = t
    return out


class InMemoryLegacyStore:
    """Preload Track M legacy-cropped uint8 RGB tensors once into GPU/pinned CPU RAM for zero-I/O batching."""

    def __init__(
        self,
        csv_path: Path | str,
        raw_img_dir: Path | str,
        label_cols: Sequence[str] = TARGET_5_COLS,
        out_size: int = 512,
        workers: int = 8,
        storage_device: Optional[torch.device] = None,
        allow_confirmatory_test: bool = False,
    ):
        if not allow_confirmatory_test:
            _assert_no_test_split(csv_path)
        t0 = time.perf_counter()
        self.csv_path = Path(csv_path)
        self.df = pd.read_csv(self.csv_path)
        self.raw_img_dir = Path(raw_img_dir)
        self.label_cols = list(label_cols)
        self.out_size = int(out_size)
        n = len(self.df)
        self.bscan_u8 = torch.empty((n, 3, self.out_size, self.out_size), dtype=torch.uint8)
        self.labels = torch.tensor(self.df[self.label_cols].values, dtype=torch.float32)

        cv2.setNumThreads(1)
        img_ids = [int(x) for x in self.df["image_id"].tolist()]

        def _load_one(pos_and_id: Tuple[int, int]) -> None:
            pos, iid = pos_and_id
            bgr = cv2.imread(str(self.raw_img_dir / f"{iid}.png"), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(f"Could not read image: {self.raw_img_dir / f'{iid}.png'}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            resized = _crop_legacy_rgb(rgb, self.out_size)
            self.bscan_u8[pos].copy_(torch.from_numpy(np.ascontiguousarray(resized.transpose(2, 0, 1))))

        with ThreadPoolExecutor(max_workers=max(1, min(workers, n))) as pool:
            list(pool.map(_load_one, enumerate(img_ids)))

        total_bytes = self.bscan_u8.numel() + self.labels.numel() * 4
        self.storage_device = torch.device("cpu")
        if storage_device is not None and storage_device.type == "cuda":
            free_b, _ = torch.cuda.mem_get_info(storage_device)
            if free_b > total_bytes + 8_500_000_000:
                self.bscan_u8 = self.bscan_u8.to(storage_device)
                self.labels = self.labels.to(storage_device)
                self.storage_device = storage_device
        if self.storage_device.type == "cpu" and torch.cuda.is_available():
            self.bscan_u8 = self.bscan_u8.pin_memory()
            self.labels = self.labels.pin_memory()

        print(
            f"[RAM STORE Legacy] {self.csv_path.name}: N={n}, tensor={total_bytes / 1e9:.2f} GB, "
            f"resident={self.storage_device}, loaded in {time.perf_counter() - t0:.2f}s",
            flush=True,
        )

    def __len__(self) -> int:
        return len(self.df)

    def get_pos_weights(self) -> torch.Tensor:
        counts = self.df[self.label_cols].sum().to_numpy(dtype=np.float32)
        neg = float(len(self.df)) - counts
        return torch.tensor(neg / (counts + 1e-6), dtype=torch.float32)


class InMemoryLegacyLoader:
    """Zero-copy GPU batch slicer + vectorized GPU augmentations matching `LegacyCropDataset`."""

    def __init__(
        self,
        store: InMemoryLegacyStore,
        batch_size: int = 16,
        shuffle: bool = False,
        augment: bool = False,
        device: torch.device = torch.device("cpu"),
        seed: int = 42,
        pad_to_batch: bool = False,
    ):
        self.store = store
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.augment = bool(augment)
        self.device = device
        self.seed = int(seed)
        self.pad_to_batch = bool(pad_to_batch)
        self._epoch = 0
        self._mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32, device=device).view(1, 3, 1, 1)
        self._std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32, device=device).view(1, 3, 1, 1)

    def __len__(self) -> int:
        return max(1, math.ceil(len(self.store) / self.batch_size))

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        n = len(self.store)
        gen = torch.Generator().manual_seed(self.seed * 10007 + self._epoch)
        self._epoch += 1
        perm = torch.randperm(n, generator=gen) if self.shuffle else torch.arange(n, dtype=torch.long)
        if self.shuffle and self.pad_to_batch and n > self.batch_size and (n % self.batch_size) != 0:
            perm = torch.cat([perm, perm[: self.batch_size - (n % self.batch_size)]], dim=0)
        store_dev = getattr(self.store, "storage_device", torch.device("cpu"))
        for start in range(0, len(perm), self.batch_size):
            idx = perm[start : start + self.batch_size]
            idx_s = idx.to(store_dev) if store_dev.type == "cuda" else idx
            bscan = self.store.bscan_u8[idx_s]
            if bscan.device != self.device:
                bscan = bscan.to(device=self.device, non_blocking=True)
            bscan = bscan.float() / 255.0
            labels = self.store.labels[idx_s]
            if labels.device != self.device:
                labels = labels.to(device=self.device, non_blocking=True)
            if self.augment:
                bsz = len(idx)
                hflip = torch.rand(bsz, generator=gen) < 0.5
                if hflip.any():
                    hf = hflip.to(self.device)
                    bscan[hf] = torch.flip(bscan[hf], dims=[3])
                vflip = torch.rand(bsz, generator=gen) < 0.5
                if vflip.any():
                    vf = vflip.to(self.device)
                    bscan[vf] = torch.flip(bscan[vf], dims=[2])
                gmask = torch.rand(bsz, generator=gen) < 0.6
                if gmask.any():
                    gm = gmask.to(self.device)
                    gains = (0.85 + 0.30 * torch.rand((int(gmask.sum().item()), 1, 1, 1), generator=gen)).to(self.device)
                    bscan[gm] = (bscan[gm] * gains).clamp(0.0, 1.0)
            bscan = (bscan - self._mean) / self._std
            if self.device.type == "cuda":
                bscan = bscan.contiguous(memory_format=torch.channels_last)
            yield {"bscan": bscan, "labels": labels, "row_idx": idx}


class InMemoryPAStore:
    """Preload Polar-Acoustic NPZ tensors once into GPU/pinned compact fp16/uint8 RAM."""

    def __init__(
        self,
        csv_path: Path | str,
        raw_img_dir: Path | str,
        cache_dir: Optional[Path | str] = None,
        label_cols: Sequence[str] = TARGET_5_COLS,
        out_size: int = 512,
        n_r: int = 256,
        n_theta: int = 128,
        include_polar: bool = True,
        workers: int = 8,
        storage_device: Optional[torch.device] = None,
        allow_confirmatory_test: bool = False,
    ):
        if not allow_confirmatory_test:
            _assert_no_test_split(csv_path)
        t0 = time.perf_counter()
        self.csv_path = Path(csv_path)
        self.df = pd.read_csv(self.csv_path)
        self.raw_img_dir = Path(raw_img_dir)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.label_cols = list(label_cols)
        self.out_size = int(out_size)
        self.n_r = int(n_r)
        self.n_theta = int(n_theta)
        self.include_polar = bool(include_polar)

        n = len(self.df)
        self.labels = torch.tensor(self.df[self.label_cols].values, dtype=torch.float32)
        self.bscan_fp16 = torch.empty((n, 3, self.out_size, self.out_size), dtype=torch.float16)
        self.m_fan_u8 = torch.empty((n, 1, self.out_size, self.out_size), dtype=torch.uint8)
        self.s_polar_fp16 = torch.empty((n, 3, self.n_r, self.n_theta), dtype=torch.float16) if self.include_polar else None
        self.polar_coords_fp16 = torch.empty((n, 4, self.out_size, self.out_size), dtype=torch.float16) if self.include_polar else None
        self.c2p_grid_fp16 = torch.empty((n, self.out_size, self.out_size, 2), dtype=torch.float16) if self.include_polar else None

        helper_ds = PolarAcousticDataset(
            self.csv_path, self.raw_img_dir, label_cols=self.label_cols,
            out_size=self.out_size, n_r=self.n_r, n_theta=self.n_theta,
            augment=False, cache_dir=self.cache_dir, seed=0,
        )
        cv2.setNumThreads(1)
        img_ids = [int(x) for x in self.df["image_id"].tolist()]

        def _load_one(pos_and_id: Tuple[int, int]) -> None:
            pos, iid = pos_and_id
            data = helper_ds._load_or_prepare(iid)
            self.bscan_fp16[pos].copy_(torch.from_numpy(data["bscan_3ch"]).half())
            self.m_fan_u8[pos].copy_(torch.from_numpy((data["m_fan_512"] > 0.5).astype(np.uint8)))
            if self.include_polar and self.s_polar_fp16 is not None and self.polar_coords_fp16 is not None and self.c2p_grid_fp16 is not None:
                self.s_polar_fp16[pos].copy_(torch.from_numpy(data["s_polar"]).half())
                self.polar_coords_fp16[pos].copy_(torch.from_numpy(data["polar_coords_512"]).half())
                self.c2p_grid_fp16[pos].copy_(torch.from_numpy(data["c2p_grid_512"]).half())

        with ThreadPoolExecutor(max_workers=max(1, min(workers, n))) as pool:
            list(pool.map(_load_one, enumerate(img_ids)))

        total_bytes = self.bscan_fp16.numel() * 2 + self.m_fan_u8.numel() + self.labels.numel() * 4
        if self.include_polar and self.s_polar_fp16 is not None and self.polar_coords_fp16 is not None and self.c2p_grid_fp16 is not None:
            total_bytes += (self.s_polar_fp16.numel() + self.polar_coords_fp16.numel() + self.c2p_grid_fp16.numel()) * 2

        self.storage_device = torch.device("cpu")
        if storage_device is not None and storage_device.type == "cuda":
            free_b, _ = torch.cuda.mem_get_info(storage_device)
            if free_b > total_bytes + 8_500_000_000:
                self.bscan_fp16 = self.bscan_fp16.to(storage_device)
                self.m_fan_u8 = self.m_fan_u8.to(storage_device)
                self.labels = self.labels.to(storage_device)
                if self.include_polar and self.s_polar_fp16 is not None and self.polar_coords_fp16 is not None and self.c2p_grid_fp16 is not None:
                    self.s_polar_fp16 = self.s_polar_fp16.to(storage_device)
                    self.polar_coords_fp16 = self.polar_coords_fp16.to(storage_device)
                    self.c2p_grid_fp16 = self.c2p_grid_fp16.to(storage_device)
                self.storage_device = storage_device

        if self.storage_device.type == "cpu" and torch.cuda.is_available():
            self.bscan_fp16 = self.bscan_fp16.pin_memory()
            self.m_fan_u8 = self.m_fan_u8.pin_memory()
            self.labels = self.labels.pin_memory()
            if self.include_polar and self.s_polar_fp16 is not None and self.polar_coords_fp16 is not None and self.c2p_grid_fp16 is not None:
                self.s_polar_fp16 = self.s_polar_fp16.pin_memory()
                self.polar_coords_fp16 = self.polar_coords_fp16.pin_memory()
                self.c2p_grid_fp16 = self.c2p_grid_fp16.pin_memory()

        print(
            f"[RAM STORE PA] {self.csv_path.name} (polar={self.include_polar}): N={n}, "
            f"RAM={total_bytes / 1e9:.2f} GB, resident={self.storage_device}, loaded in {time.perf_counter() - t0:.2f}s",
            flush=True,
        )

    def __len__(self) -> int:
        return len(self.df)

    def get_pos_weights(self) -> torch.Tensor:
        counts = self.df[self.label_cols].sum().to_numpy(dtype=np.float32)
        neg = float(len(self.df)) - counts
        return torch.tensor(neg / (counts + 1e-6), dtype=torch.float32)


def _recompute_s_polar_batch(p_env: torch.Tensor) -> torch.Tensor:
    """Recompute [P, dP/dr, DistalShadow] tensorially on GPU/CPU from acoustic envelope `p_env`."""
    n_r = p_env.shape[1]
    dp_dr = torch.zeros_like(p_env)
    if n_r >= 3:
        dp_dr[:, 1:-1, :] = 0.5 * (p_env[:, 2:, :] - p_env[:, :-2, :])
        dp_dr[:, 0, :] = p_env[:, 1, :] - p_env[:, 0, :]
        dp_dr[:, -1, :] = p_env[:, -1, :] - p_env[:, -2, :]
    rev_cum = torch.flip(torch.cumsum(torch.flip(p_env, dims=[1]), dim=1), dims=[1])
    rev_cnt = torch.arange(n_r, 0, -1, device=p_env.device, dtype=p_env.dtype).view(1, -1, 1)
    distal_shadow = p_env - (rev_cum / rev_cnt)
    return torch.stack([p_env, dp_dr, distal_shadow], dim=1)


class InMemoryPALoader:
    """Zero-copy GPU batch slicer + vectorized geometry-consistent GPU augmentations matching `PolarAcousticDataset`."""

    def __init__(
        self,
        store: InMemoryPAStore,
        batch_size: int = 16,
        shuffle: bool = False,
        augment: bool = False,
        device: torch.device = torch.device("cpu"),
        seed: int = 42,
        indices: Optional[Sequence[int]] = None,
        pad_to_batch: bool = False,
    ):
        self.store = store
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.augment = bool(augment)
        self.device = device
        self.seed = int(seed)
        self.pad_to_batch = bool(pad_to_batch)
        self._epoch = 0
        self.indices = (
            torch.arange(len(store), dtype=torch.long)
            if indices is None
            else torch.as_tensor(list(indices), dtype=torch.long)
        )
        self._mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32, device=device).view(1, 3, 1, 1)
        self._std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32, device=device).view(1, 3, 1, 1)

    def __len__(self) -> int:
        return max(1, math.ceil(len(self.indices) / self.batch_size))

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        n = len(self.indices)
        gen = torch.Generator().manual_seed(self.seed * 10007 + self._epoch)
        self._epoch += 1
        perm = torch.randperm(n, generator=gen) if self.shuffle else torch.arange(n, dtype=torch.long)
        if self.shuffle and self.pad_to_batch and n > self.batch_size and (n % self.batch_size) != 0:
            perm = torch.cat([perm, perm[: self.batch_size - (n % self.batch_size)]], dim=0)
        has_polar = (
            self.store.include_polar
            and self.store.s_polar_fp16 is not None
            and self.store.polar_coords_fp16 is not None
            and self.store.c2p_grid_fp16 is not None
        )
        store_dev = getattr(self.store, "storage_device", torch.device("cpu"))
        for start in range(0, len(perm), self.batch_size):
            row_idx = self.indices[perm[start : start + self.batch_size]]
            idx_s = row_idx.to(store_dev) if store_dev.type == "cuda" else row_idx
            bscan = self.store.bscan_fp16[idx_s]
            if bscan.device != self.device:
                bscan = bscan.to(device=self.device, non_blocking=True)
            bscan = bscan.float()
            m_fan = self.store.m_fan_u8[idx_s]
            if m_fan.device != self.device:
                m_fan = m_fan.to(device=self.device, non_blocking=True)
            m_fan = m_fan.float()
            labels = self.store.labels[idx_s]
            if labels.device != self.device:
                labels = labels.to(device=self.device, non_blocking=True)
            if has_polar:
                s_polar = self.store.s_polar_fp16[idx_s]  # type: ignore[index]
                if s_polar.device != self.device:
                    s_polar = s_polar.to(device=self.device, non_blocking=True)
                s_polar = s_polar.float()
                polar_coords = self.store.polar_coords_fp16[idx_s]  # type: ignore[index]
                if polar_coords.device != self.device:
                    polar_coords = polar_coords.to(device=self.device, non_blocking=True)
                polar_coords = polar_coords.float()
                c2p_grid = self.store.c2p_grid_fp16[idx_s]  # type: ignore[index]
                if c2p_grid.device != self.device:
                    c2p_grid = c2p_grid.to(device=self.device, non_blocking=True)
                c2p_grid = c2p_grid.float()
            if self.augment:
                bsz = len(row_idx)
                vf_cpu = torch.rand(bsz, generator=gen) < 0.5
                if vf_cpu.any():
                    vf = vf_cpu.to(self.device)
                    bscan[vf] = torch.flip(bscan[vf], dims=[2])
                    m_fan[vf] = torch.flip(m_fan[vf], dims=[2])
                    if has_polar:
                        pc_vf = torch.flip(polar_coords[vf], dims=[2])
                        pc_vf[:, 1] = -pc_vf[:, 1]
                        pc_vf[:, 2] = -pc_vf[:, 2]
                        polar_coords[vf] = pc_vf
                        c2_vf = torch.flip(c2p_grid[vf], dims=[1])
                        inside = m_fan[vf, 0] > 0.5
                        c2_vf[..., 0] = torch.where(inside, -c2_vf[..., 0], c2_vf[..., 0])
                        c2p_grid[vf] = c2_vf
                        s_polar[vf] = torch.flip(s_polar[vf], dims=[3])

                # Synchronized 2D similarity warp (rot ±10 deg, zoom 0.92..1.08, shift ±4%)
                wm_cpu = torch.rand(bsz, generator=gen) < 0.75
                if wm_cpu.any():
                    wm = wm_cpu.to(self.device)
                    n_w = int(wm_cpu.sum().item())
                    angles = ((-10.0 + 20.0 * torch.rand(n_w, generator=gen)) * (math.pi / 180.0)).to(self.device)
                    scales = (0.92 + 0.16 * torch.rand(n_w, generator=gen)).to(self.device)
                    tx = (-0.04 + 0.08 * torch.rand(n_w, generator=gen)).to(self.device)
                    ty = (-0.04 + 0.08 * torch.rand(n_w, generator=gen)).to(self.device)
                    inv_s = 1.0 / scales
                    ca = torch.cos(angles)
                    sa = torch.sin(angles)
                    theta = torch.zeros((n_w, 2, 3), device=self.device, dtype=torch.float32)
                    theta[:, 0, 0] = inv_s * ca
                    theta[:, 0, 1] = -inv_s * sa
                    theta[:, 0, 2] = tx
                    theta[:, 1, 0] = inv_s * sa
                    theta[:, 1, 1] = inv_s * ca
                    theta[:, 1, 2] = ty

                    m_w = m_fan[wm]
                    if has_polar:
                        c2p_chw = c2p_grid[wm].permute(0, 3, 1, 2)
                        pack = torch.cat([bscan[wm] * m_w, m_w, polar_coords[wm] * m_w, c2p_chw * m_w], dim=1)
                    else:
                        pack = torch.cat([bscan[wm] * m_w, m_w], dim=1)
                    grid_w = F.affine_grid(theta, pack.shape, align_corners=False)
                    warped = F.grid_sample(pack, grid_w, mode="bilinear", padding_mode="zeros", align_corners=False)
                    m_den = warped[:, 3:4]
                    m_new = (m_den > 0.5).float()
                    denom = m_den.clamp_min(1e-4)
                    bscan[wm] = torch.where(m_new > 0.5, (warped[:, :3] / denom).clamp(0.0, 1.0), torch.zeros_like(bscan[wm]))
                    m_fan[wm] = m_new
                    if has_polar:
                        pc_new = torch.where(m_new > 0.5, warped[:, 4:8] / denom, torch.zeros_like(polar_coords[wm]))
                        pc_new[:, 0] = pc_new[:, 0].clamp(0.0, 1.0)
                        pc_new[:, 1] = pc_new[:, 1].clamp(-1.0, 1.0)
                        pc_new[:, 2] = torch.sin(math.pi * pc_new[:, 1])
                        pc_new[:, 3] = torch.cos(math.pi * pc_new[:, 1])
                        polar_coords[wm] = pc_new * m_new
                        c2p_new_chw = (warped[:, 8:10] / denom).permute(0, 2, 3, 1).clamp(-1.0, 1.0)
                        m_in_2d = m_new.squeeze(1).unsqueeze(-1) > 0.5
                        c2p_grid[wm] = torch.where(m_in_2d, c2p_new_chw, torch.full_like(c2p_grid[wm], 2.0))

                # Synchronized acoustic gamma, gain, and mild speckle inside fan cone
                gm_cpu = torch.rand(bsz, generator=gen) < 0.6
                if gm_cpu.any():
                    gm = gm_cpu.to(self.device)
                    gam = (0.85 + 0.33 * torch.rand((int(gm_cpu.sum().item()), 1, 1, 1), generator=gen)).to(self.device)
                    bscan[gm] = (bscan[gm].clamp_min(1e-6).pow(gam) * m_fan[gm]).clamp(0.0, 1.0)
                    if has_polar:
                        p_g = s_polar[gm, 0]
                        s_polar[gm, 0] = torch.where(
                            p_g > 1e-6, p_g.clamp_min(1e-6).pow(gam.squeeze(1)).clamp(0.0, 1.0), torch.zeros_like(p_g)
                        )
                gf_cpu = torch.rand(bsz, generator=gen) < 0.6
                if gf_cpu.any():
                    gf = gf_cpu.to(self.device)
                    gains = (0.85 + 0.30 * torch.rand((int(gf_cpu.sum().item()), 1, 1, 1), generator=gen)).to(self.device)
                    bscan[gf] = (bscan[gf] * gains).clamp(0.0, 1.0) * m_fan[gf]
                    if has_polar:
                        s_polar[gf, 0] = (s_polar[gf, 0] * gains.squeeze(1)).clamp(0.0, 1.0)
                sp_cpu = torch.rand(bsz, generator=gen) < 0.4
                if sp_cpu.any():
                    sp = sp_cpu.to(self.device)
                    n_s = int(sp_cpu.sum().item())
                    noise_b = (1.0 + 0.025 * torch.randn((n_s, 1, bscan.shape[2], bscan.shape[3]), generator=gen)).to(self.device)
                    bscan[sp] = (bscan[sp] * noise_b).clamp(0.0, 1.0) * m_fan[sp]
                    if has_polar:
                        noise_p = (1.0 + 0.025 * torch.randn((n_s, s_polar.shape[2], s_polar.shape[3]), generator=gen)).to(self.device)
                        p_s = s_polar[sp, 0]
                        s_polar[sp, 0] = torch.where(
                            p_s > 1e-6, (p_s * noise_p).clamp(0.0, 1.0), torch.zeros_like(p_s)
                        )
                if has_polar:
                    ch_cpu = gm_cpu | gf_cpu | sp_cpu
                    if ch_cpu.any():
                        ch = ch_cpu.to(self.device)
                        s_polar[ch] = _recompute_s_polar_batch(s_polar[ch, 0])
            bscan = (bscan - self._mean) / self._std
            if self.device.type == "cuda":
                bscan = bscan.contiguous(memory_format=torch.channels_last)
            batch: Dict[str, torch.Tensor] = {
                "bscan": bscan,
                "m_fan": m_fan,
                "labels": labels,
                "row_idx": row_idx,
            }
            if has_polar:
                batch["s_polar"] = s_polar
                batch["polar_coords"] = polar_coords
                batch["c2p_grid"] = c2p_grid
            yield batch


def _to_fp16_state(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {
        k: (
            v.float().cpu()
            if (v.is_floating_point() and (v.ndim <= 1 or "running_" in k))
            else (v.half().cpu() if (v.is_floating_point() and v.dtype != torch.float16) else v.cpu())
        )
        for k, v in sd.items()
    }


def save_key_fp16_checkpoint(
    out_path: Path,
    arm: str,
    model: PolarAcousticNet,
    ema_bank: Optional[AsyncEMAShadowHeadBank],
    seed: int,
) -> None:
    """Save compact fp16 checkpoint + architecture metadata + EMA snapshots for strict reload verification."""
    payload: Dict[str, object] = {
        "arm": arm,
        "seed": int(seed),
        "spec": {
            "backbone_name": model.backbone_name,
            "num_classes": model.num_classes,
            "mode": model.mode,
            "hidden_dim": model.hidden_dim,
            "use_pc_arp": model.use_pc_arp,
            "use_az_q": model.use_az_q,
            "use_safe_oof": model.use_safe_oof,
        },
        "model_state": _to_fp16_state(model.state_dict()),
        "ema_snapshots": None,
        "snapshot_epochs": None,
    }
    if ema_bank is not None:
        payload["ema_snapshots"] = {
            cls_idx: {attr: _to_fp16_state(sd) for attr, sd in head_map.items()}
            for cls_idx, head_map in ema_bank.snapshots.items()
        }
        payload["snapshot_epochs"] = dict(ema_bank.snapshot_epochs)
    torch.save(payload, out_path)


def run_pcgrad_step(
    raw_model: PolarAcousticNet,
    batch: Dict[str, torch.Tensor],
    y_f32: torch.Tensor,
    pw_dev: Optional[torch.Tensor],
    g_ovr: Optional[torch.Tensor],
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
    seed: int,
) -> None:
    """
    Trunk-boundary + shared readout head PCGrad step on PolarAcousticNet:
    1. Extract multi-scale pyramid features once through `backbone + PC-ARP`.
    2. Project conflicting per-task BCE gradients over pyramid feature maps + readout heads.
    3. Backpropagate projected pyramid gradients through the shared trunk in one pass.
    """
    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
        feats_trunk, r_hat, m_f = raw_model.extract_pyramid_features(
            batch["bscan"],
            s_polar=batch.get("s_polar"),
            polar_coords=batch.get("polar_coords"),
            c2p_grid=batch.get("c2p_grid"),
            m_fan=batch.get("m_fan"),
        )

    feats_leaf = [f.detach().float().requires_grad_(True) for f in feats_trunk]
    r_hat_f32 = r_hat.detach().float()
    m_f_f32 = m_f.detach().float()
    g_ovr_f32 = g_ovr.float() if g_ovr is not None else None

    with torch.amp.autocast(device.type, enabled=False):
        out_pcg = raw_model.forward_heads_from_features(
            feats_leaf, r_hat_f32, m_f_f32, gate_override=g_ovr_f32
        )
        logits_f32 = out_pcg["logits"].float()
        num_c = logits_f32.shape[1]
        per_task_losses = [
            F.binary_cross_entropy_with_logits(
                logits_f32[:, k],
                y_f32[:, k],
                pos_weight=pw_dev[k] if pw_dev is not None else None,
            )
            for k in range(num_c)
        ]
        head_params: List[nn.Parameter] = []
        for attr in ("azq_head", "safe_router", "gap_norm", "gap_classifier"):
            sub = getattr(raw_model, attr, None)
            if sub is not None:
                head_params.extend([p for p in sub.parameters() if p.requires_grad])
        pcgrad_backward(per_task_losses, list(feats_leaf) + head_params, seed=seed)

    grad_targets: List[torch.Tensor] = []
    grad_outputs: List[torch.Tensor] = []
    for f_t, f_l in zip(feats_trunk, feats_leaf):
        if f_t.requires_grad and f_l.grad is not None:
            grad_targets.append(f_t)
            grad_outputs.append(f_l.grad.to(dtype=f_t.dtype))
    if grad_targets:
        torch.autograd.backward(grad_targets, grad_outputs)


def _infer_train_pos_rates(train_loader: DataLoader, target_col_idx: Optional[int]) -> Optional[List[float]]:
    cols = [TARGET_5_COLS[target_col_idx]] if target_col_idx is not None else list(TARGET_5_COLS)
    store = getattr(train_loader, "store", None)
    if store is not None and hasattr(store, "df"):
        df = store.df
        idx = getattr(train_loader, "indices", None)
        arr = df.iloc[idx][cols].values if idx is not None else df[cols].values
        return [float(x) for x in np.mean(arr, axis=0)]
    ds = getattr(train_loader, "dataset", None)
    if isinstance(ds, Subset) and hasattr(ds.dataset, "df"):
        arr = ds.dataset.df.iloc[list(ds.indices)][cols].values
        return [float(x) for x in np.mean(arr, axis=0)]
    if ds is not None and hasattr(ds, "df"):
        arr = ds.df[cols].values
        return [float(x) for x in np.mean(arr, axis=0)]
    return None


def _score_val_epoch(
    vl_np: np.ndarray,
    yt_np: np.ndarray,
    selection_metric: str = "ap_bce",
) -> Tuple[Tuple[float, float], float, float, float, List[float]]:
    """
    Score a validation epoch for checkpoint/trunk selection without duplicating logic.
    `selection_metric="ap_bce"` avoids discrete `F1@0.5` step-function noise.
    """
    num_c = yt_np.shape[1]
    z_clip = np.clip(vl_np.astype(np.float64), -30.0, 30.0)
    probs = 1.0 / (1.0 + np.exp(-z_clip))
    bce = float((np.logaddexp(0.0, z_clip) - yt_np.astype(np.float64) * z_clip).mean())
    f1s = [float(f1_score(yt_np[:, k], (probs[:, k] >= 0.5).astype(int), zero_division=0)) for k in range(num_c)]
    macro_f1 = float(np.mean(f1s))
    aps = [
        float(average_precision_score(yt_np[:, k], probs[:, k]))
        for k in range(num_c)
        if (yt_np[:, k] > 0.5).any()
    ]
    macro_ap = float(np.mean(aps)) if aps else macro_f1
    if selection_metric == "f1_05":
        score_key = (round(macro_f1, 6), round(macro_ap, 6))
    else:
        score_key = (round(macro_ap, 6), round(-bce, 6))
    return score_key, macro_f1, macro_ap, bce, f1s


def _eval_loader_logits(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    target_col_idx: Optional[int],
    gate_override_val: Optional[float],
    amp_dtype: torch.dtype,
    use_amp: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    val_logits_ep, val_labels_ep = [], []
    with torch.no_grad():
        for raw_b in val_loader:
            b = _move_batch(raw_b, device)
            y = b["labels"] if target_col_idx is None else b["labels"][:, target_col_idx : target_col_idx + 1]
            g_ovr = torch.full_like(y, gate_override_val) if gate_override_val is not None else None
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                out_v = model(
                    b["bscan"],
                    s_polar=b.get("s_polar"),
                    polar_coords=b.get("polar_coords"),
                    c2p_grid=b.get("c2p_grid"),
                    m_fan=b.get("m_fan"),
                    gate_override=g_ovr,
                )
            val_logits_ep.append(out_v["logits"].float().cpu())
            val_labels_ep.append(y.float().cpu())
    return torch.cat(val_logits_ep, dim=0).numpy(), torch.cat(val_labels_ep, dim=0).numpy()


def train_and_eval_arm(
    arm_name: str,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 32,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    loss_mode: str = "bce_pw",
    pos_weight: Optional[torch.Tensor] = None,
    use_pcgrad: bool = False,
    u_oof_bank: Optional[torch.Tensor] = None,
    b_oof_bank: Optional[torch.Tensor] = None,
    teacher_bank: Optional[torch.Tensor] = None,
    teacher_safe_bank: Optional[torch.Tensor] = None,
    use_async_ema: bool = False,
    gate_override_val: Optional[float] = None,
    target_col_idx: Optional[int] = None,
    seed: int = 0,
    need_final_model: bool = True,
    compile_model: bool = False,
    selection_metric: str = "ap_bce",
    grad_accum_steps: int = 1,
) -> Dict[str, object]:
    """Unified CUDA bfloat16/fp16-safe training & val-only evaluation engine."""
    t_arm0 = time.perf_counter()
    raw_model = model.to(device=device)
    if device.type == "cuda":
        raw_model = raw_model.to(memory_format=torch.channels_last)
    if isinstance(raw_model, PolarAcousticNet) and hasattr(raw_model, "init_prior_bias"):
        pos_rates = _infer_train_pos_rates(train_loader, target_col_idx)
        if pos_rates is not None:
            raw_model.init_prior_bias(pos_rates)
    ema_bank = AsyncEMAShadowHeadBank(raw_model, beta=0.992) if (use_async_ema and isinstance(raw_model, PolarAcousticNet)) else None
    num_c = 1 if target_col_idx is not None else len(TARGET_5_COLS)
    pw_slice = pos_weight[target_col_idx : target_col_idx + 1] if (pos_weight is not None and target_col_idx is not None) else pos_weight
    pw_dev = pw_slice.to(device=device, dtype=torch.float32) if pw_slice is not None else None

    if loss_mode == "asl":
        criterion = AsymmetricLoss()
    elif loss_mode == "safe_oof":
        criterion = SafeOOFLoss(pos_weight=pw_slice)
    elif loss_mode == "oof_distill":
        criterion = OOFDistillationLoss(alpha_distill=0.5, temperature=1.5, pos_weight=pw_slice)
    else:
        criterion = nn.BCEWithLogitsLoss(pos_weight=pw_dev)

    u_oof_dev = u_oof_bank.to(device=device, dtype=torch.float32) if (isinstance(criterion, SafeOOFLoss) and u_oof_bank is not None) else None
    b_oof_dev = b_oof_bank.to(device=device, dtype=torch.float32) if (isinstance(criterion, SafeOOFLoss) and b_oof_bank is not None) else None
    t_src_bank = teacher_safe_bank if (teacher_safe_bank is not None and isinstance(criterion, SafeOOFLoss)) else teacher_bank
    t_best_dev = (
        t_src_bank.to(device=device, dtype=torch.float32)
        if (isinstance(criterion, (SafeOOFLoss, OOFDistillationLoss)) and t_src_bank is not None)
        else None
    )

    backbone_decay, backbone_no_decay, head_decay, head_no_decay = [], [], [], []
    for pname, p in raw_model.named_parameters():
        if not p.requires_grad:
            continue
        is_no_decay = (p.ndim < 2) or pname.endswith(".bias")
        if pname.startswith("backbone."):
            (backbone_no_decay if is_no_decay else backbone_decay).append(p)
        else:
            (head_no_decay if is_no_decay else head_decay).append(p)
    param_groups = []
    if backbone_decay:
        param_groups.append({"params": backbone_decay, "lr": lr, "weight_decay": weight_decay})
    if backbone_no_decay:
        param_groups.append({"params": backbone_no_decay, "lr": lr, "weight_decay": 0.0})
    if head_decay:
        param_groups.append({"params": head_decay, "lr": lr * 2.5, "weight_decay": weight_decay})
    if head_no_decay:
        param_groups.append({"params": head_no_decay, "lr": lr * 2.5, "weight_decay": 0.0})

    optimizer = AdamW(param_groups, lr=lr, weight_decay=weight_decay, fused=(device.type == "cuda"))

    accum_steps = max(1, int(grad_accum_steps))
    if hasattr(train_loader, "__len__"):
        n_batches = max(1, int(len(train_loader)))
    elif hasattr(train_loader, "indices") and hasattr(train_loader, "batch_size"):
        n_items = len(train_loader.indices) if train_loader.indices is not None else len(train_loader.store)
        bs = max(1, int(train_loader.batch_size))
        n_batches = max(1, (n_items + bs - 1) // bs)
    else:
        n_batches = 100
    steps_per_epoch = max(1, math.ceil(n_batches / accum_steps))
    total_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = min(2 * steps_per_epoch, max(1, total_steps // 4)) if epochs > 2 else max(1, total_steps // 4)
    if total_steps <= 2:
        warmup_steps = 0

    def _lr_lambda(step_idx: int) -> float:
        if warmup_steps > 0 and step_idx < warmup_steps:
            return 0.1 + 0.9 * (float(step_idx + 1) / float(warmup_steps))
        rem = max(1, total_steps - warmup_steps)
        prog = min(1.0, max(0.0, float(step_idx - warmup_steps) / float(rem)))
        min_ratio = min(1.0, 1e-6 / max(lr, 1e-12))
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + float(np.cos(np.pi * prog)))

    scheduler = LambdaLR(optimizer, lr_lambda=_lr_lambda)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
    snap_start_ep = max(1, epochs // 2)

    bb_name = getattr(raw_model, "backbone_name", "convnext_tiny")
    use_compile = bool(compile_model and (device.type == "cuda") and (not use_pcgrad) and ("convnext" in str(bb_name)))
    fwd_model = torch.compile(raw_model, mode="default") if use_compile else raw_model

    best_score_key: Optional[Tuple[float, float]] = None
    best_ema_rank_key: Optional[Tuple[int, float, float]] = None
    best_macro_f1 = -1.0
    best_macro_ap = -1.0
    best_macro_ep = 1
    best_per_cls_f1 = [-1.0] * num_c
    best_val_logits = None
    best_val_labels = None
    best_single_state = None
    best_ema_full_state = None
    keep_best_state = bool(need_final_model or (ema_bank is not None))

    try:
        for ep in range(1, epochs + 1):
            raw_model.train()
            optimizer.zero_grad(set_to_none=True)
            for step_i, raw_b in enumerate(train_loader):
                b = _move_batch(raw_b, device)
                y = b["labels"] if target_col_idx is None else b["labels"][:, target_col_idx : target_col_idx + 1]
                ridx = b["row_idx"]
                g_ovr = torch.full_like(y, gate_override_val) if gate_override_val is not None else None
                is_accum_boundary = (((step_i + 1) % accum_steps) == 0) or ((step_i + 1) == n_batches)

                if use_pcgrad and num_c > 1 and isinstance(raw_model, PolarAcousticNet):
                    optimizer.zero_grad(set_to_none=True)
                    pcg_amp = use_amp and not scaler.is_enabled()
                    run_pcgrad_step(
                        raw_model, b, y.float(), pw_dev, g_ovr, device, amp_dtype, pcg_amp,
                        seed=seed * 1000 + ep * 100 + step_i,
                    )
                    torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 2.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                else:
                    fwd_amp = use_amp and not (use_pcgrad and scaler.is_enabled())
                    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=fwd_amp):
                        out = fwd_model(
                            b["bscan"],
                            s_polar=b.get("s_polar"),
                            polar_coords=b.get("polar_coords"),
                            c2p_grid=b.get("c2p_grid"),
                            m_fan=b.get("m_fan"),
                            gate_override=g_ovr,
                        )

                    logits_f32 = out["logits"].float()
                    z_dir_f32 = out["z_dir"].float()
                    gate_f32 = out["gate"].float()
                    y_f32 = y.float()

                    if use_pcgrad and num_c > 1:
                        optimizer.zero_grad(set_to_none=True)
                        per_task_losses = [
                            F.binary_cross_entropy_with_logits(
                                logits_f32[:, k],
                                y_f32[:, k],
                                pos_weight=pw_dev[k] if pw_dev is not None else None,
                            )
                            for k in range(num_c)
                        ]
                        pcgrad_backward(per_task_losses, raw_model.parameters(), seed=seed * 1000 + ep * 100 + step_i)
                        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 2.0)
                        optimizer.step()
                        scheduler.step()
                        optimizer.zero_grad(set_to_none=True)
                    else:
                        ridx_dev = ridx if ridx.device == device else ridx.to(device=device, non_blocking=True)
                        if isinstance(criterion, SafeOOFLoss):
                            u_b = u_oof_dev[ridx_dev] if u_oof_dev is not None else None
                            t_b = b_oof_dev[ridx_dev] if b_oof_dev is not None else None
                            t_s = t_best_dev[ridx_dev] if t_best_dev is not None else None
                            loss, _ = criterion(logits_f32, z_dir_f32, gate_f32, y_f32, u_b, t_b, teacher_safe_logits=t_s)
                        elif isinstance(criterion, OOFDistillationLoss):
                            t_l = t_best_dev[ridx_dev] if t_best_dev is not None else logits_f32.detach()
                            loss = criterion(logits_f32, t_l, y_f32)
                        else:
                            loss = criterion(logits_f32, y_f32)

                        scaler.scale(loss / float(accum_steps)).backward()
                        if is_accum_boundary:
                            scaler.unscale_(optimizer)
                            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 2.0)
                            scaler.step(optimizer)
                            scaler.update()
                            scheduler.step()
                            optimizer.zero_grad(set_to_none=True)

                if ema_bank is not None and isinstance(raw_model, PolarAcousticNet) and is_accum_boundary:
                    ema_bank.update(raw_model)

            raw_model.eval()
            if ema_bank is not None and isinstance(raw_model, PolarAcousticNet):
                with ema_bank.swap_to_full_ema(raw_model):
                    vl_np, yt_np = _eval_loader_logits(
                        raw_model, val_loader, device, target_col_idx, gate_override_val, amp_dtype, use_amp
                    )
                    score_key, macro_ep, macro_ap_ep, _, f1s_ep = _score_val_epoch(vl_np, yt_np, selection_metric)
                    ema_rank_key = (1 if ep >= snap_start_ep else 0, score_key[0], score_key[1])
                    is_new_best = (best_ema_rank_key is None) or (ema_rank_key >= best_ema_rank_key)
                    # Guard against ep=1 underfit candidates entering Async-EMA pool
                    if ep >= snap_start_ep:
                        ema_bank.record_epoch_candidate(ep)
                        for k in range(num_c):
                            if ep == snap_start_ep or f1s_ep[k] >= best_per_cls_f1[k]:
                                best_per_cls_f1[k] = f1s_ep[k]
                                ema_bank.snapshot_best_for_class(k, epoch=ep)
                    if is_new_best:
                        best_ema_rank_key = ema_rank_key
                        best_score_key = score_key
                        best_macro_f1 = macro_ep
                        best_macro_ap = macro_ap_ep
                        best_macro_ep = ep
                        best_val_logits = vl_np
                        best_val_labels = yt_np
                        if keep_best_state:
                            best_ema_full_state = {k: v.cpu().clone() for k, v in raw_model.state_dict().items()}
            else:
                vl_np, yt_np = _eval_loader_logits(
                    raw_model, val_loader, device, target_col_idx, gate_override_val, amp_dtype, use_amp
                )
                score_key, macro_ep, macro_ap_ep, _, _ = _score_val_epoch(vl_np, yt_np, selection_metric)
                if (best_score_key is None) or (score_key >= best_score_key):
                    best_score_key = score_key
                    best_macro_f1 = macro_ep
                    best_macro_ap = macro_ap_ep
                    best_macro_ep = ep
                    best_val_logits = vl_np
                    best_val_labels = yt_np
                    if keep_best_state:
                        best_single_state = {k: v.cpu().clone() for k, v in raw_model.state_dict().items()}

            if (target_col_idx is None and ep in (1, max(2, epochs // 2), epochs)) or (ep == epochs):
                print(
                    f"  [{arm_name} | ep={ep}/{epochs}] val_f1={macro_ep:.4f} mAP={macro_ap_ep:.4f} "
                    f"(best_ep={best_macro_ep}, best_mAP={best_macro_ap:.4f}) | {time.perf_counter() - t_arm0:.1f}s",
                    flush=True,
                )

        if ema_bank is not None and isinstance(raw_model, PolarAcousticNet):
            if keep_best_state and best_ema_full_state is not None:
                raw_model.load_state_dict(best_ema_full_state)
            raw_model.eval()
            final_logits, final_labels, final_gates = ema_bank.consolidate_on_locked_trunk(
                raw_model,
                val_loader,
                device=device,
                default_epoch=best_macro_ep,
                amp_dtype=amp_dtype,
                use_amp=use_amp,
                gate_override=gate_override_val,
                min_candidate_epoch=snap_start_ep,
                selection_metric=selection_metric,
            )
            mean_gate = round(float(np.mean(final_gates)), 4)
            snapshot_eps = dict(ema_bank.snapshot_epochs)
        else:
            if keep_best_state and best_single_state is not None:
                raw_model.load_state_dict(best_single_state)
            final_logits = best_val_logits
            final_labels = best_val_labels
            mean_gate = None
            snapshot_eps = None

        return {
            "arm": arm_name,
            "val_logits": final_logits,
            "val_labels": final_labels,
            "mean_gate": mean_gate,
            "snapshot_epochs": snapshot_eps,
            "elapsed_s": round(time.perf_counter() - t_arm0, 2),
            "model": raw_model if need_final_model else None,
            "ema_bank": ema_bank if need_final_model else None,
        }
    finally:
        if use_compile:
            del fwd_model
            if hasattr(torch, "_dynamo"):
                torch._dynamo.reset()
        if not need_final_model:
            del raw_model, optimizer, scheduler
        if device.type == "cuda":
            torch.cuda.empty_cache()


def generate_or_load_3fold_oof_donors(
    train_source: PolarAcousticDataset | InMemoryPAStore,
    raw_img_dir: Path,
    train_csv: Path,
    out_dir: Path,
    backbone_name: str,
    device: torch.device,
    epochs: int = 22,
    batch_size: int = 8,
    lr: float = 1e-4,
    num_workers: int = 2,
    seed: int = 100,
    overwrite: bool = False,
    compile_model: bool = False,
    regularize_specialists: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, object]]:
    """Train or reload leak-free 3-fold `u_oof` (5x Specialists) & `v_oof` (unrestricted joint) donor logits."""
    _assert_no_test_split(train_csv)
    bank_pt = out_dir / "oof_donors_train1222.pt"
    report_json = out_dir / "oof_fold_report.json"
    fold_seed = 42 if regularize_specialists else seed

    if bank_pt.exists() and report_json.exists() and not overwrite:
        blob = torch.load(bank_pt, map_location="cpu", weights_only=True)
        fold_report = json.loads(report_json.read_text(encoding="utf-8"))
        cache_ok = (int(blob.get("oof_epochs", -1)) == int(epochs)) and (
            bool(blob.get("regularize_specialists", False)) == bool(regularize_specialists)
        )
        if cache_ok:
            u_oof = blob["u_oof"].float()
            v_oof = blob["v_oof"].float()
            if "oof_train_metrics" not in fold_report and hasattr(train_source, "df"):
                y_tr_np = train_source.df[TARGET_5_COLS].values.astype(np.float32)
                u_m = compute_val_metrics(u_oof.numpy(), y_tr_np)
                v_m = compute_val_metrics(v_oof.numpy(), y_tr_np)
                fold_report["oof_train_metrics"] = {
                    "u_oof_macro_f1_05": u_m["macro_f1_05"],
                    "u_oof_macro_auroc": u_m["macro_auroc"],
                    "u_oof_macro_map": u_m["macro_map"],
                    "u_oof_rd_fpr_isome": u_m["rd_fpr_isome"],
                    "u_oof_per_class": u_m["per_class"],
                    "v_oof_macro_f1_05": v_m["macro_f1_05"],
                    "v_oof_macro_auroc": v_m["macro_auroc"],
                    "v_oof_macro_map": v_m["macro_map"],
                    "v_oof_rd_fpr_isome": v_m["rd_fpr_isome"],
                    "v_oof_per_class": v_m["per_class"],
                }
                report_json.write_text(json.dumps(fold_report, indent=2), encoding="utf-8")
            print(f"[OOF] Reloaded cached 3-fold OOF donor bank from {bank_pt}", flush=True)
            return u_oof, v_oof, fold_report

    fold_ids, fold_report = build_leakfree_train_oof_folds(train_csv, raw_img_dir, n_splits=3, seed=fold_seed)
    assert fold_report["cross_fold_duplicate_pairs"] == 0, f"OOF duplicate leak detected: {fold_report}"

    partial_dir = out_dir / "_oof_partials"
    partial_dir.mkdir(parents=True, exist_ok=True)
    eval_train_ds = None
    if not isinstance(train_source, InMemoryPAStore):
        eval_train_ds = PolarAcousticDataset(
            train_csv,
            raw_img_dir,
            label_cols=train_source.label_cols,
            out_size=train_source.out_size,
            n_r=train_source.n_r,
            n_theta=train_source.n_theta,
            augment=False,
            cache_dir=train_source.cache_dir,
            seed=0,
        )
    n_train = len(train_source)
    num_c = len(TARGET_5_COLS)
    u_oof = torch.zeros((n_train, num_c), dtype=torch.float32)
    v_oof = torch.zeros((n_train, num_c), dtype=torch.float32)
    pos_w = dampen_pos_weights(train_source.get_pos_weights())

    for f in range(3):
        tr_idx = np.where(fold_ids != f)[0].tolist()
        ho_idx = np.where(fold_ids == f)[0].tolist()
        assert set(tr_idx).isdisjoint(set(ho_idx)), f"Fold {f} train/holdout overlap!"

        if isinstance(train_source, InMemoryPAStore):
            tr_loader = InMemoryPALoader(
                train_source, batch_size=batch_size, shuffle=True, augment=True,
                device=device, seed=seed + f, indices=tr_idx, pad_to_batch=(device.type == "cuda"),
            )
            ho_loader = InMemoryPALoader(
                train_source, batch_size=batch_size, shuffle=False, augment=False,
                device=device, seed=0, indices=ho_idx, pad_to_batch=False,
            )
        else:
            assert eval_train_ds is not None
            tr_loader = DataLoader(Subset(train_source, tr_idx), batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
            ho_loader = DataLoader(Subset(eval_train_ds, ho_idx), batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

        v_part = partial_dir / f"f{f}_v.pt"
        if v_part.exists() and not overwrite:
            v_oof[ho_idx] = torch.load(v_part, map_location="cpu", weights_only=True)["logits"].float()
            print(f"[OOF SKIP] Loaded {v_part.name}", flush=True)
        else:
            _set_seed(seed + f * 10)
            if hasattr(tr_loader, "seed"):
                tr_loader.seed = seed + f
                tr_loader._epoch = 0
            joint_m = PolarAcousticNet(backbone_name=backbone_name, num_classes=num_c, mode="joint", pretrained=True)
            res_v = train_and_eval_arm(
                f"v_oof_fold{f}", joint_m, tr_loader, ho_loader, device, epochs=epochs, lr=lr,
                pos_weight=pos_w, gate_override_val=1.0, seed=seed + f, need_final_model=False,
                compile_model=compile_model,
            )
            t_v = torch.from_numpy(res_v["val_logits"]).float()
            tmp_v = v_part.with_name(f"{v_part.stem}.tmp_{os.getpid()}.pt")
            torch.save({"logits": t_v}, tmp_v)
            tmp_v.replace(v_part)
            v_oof[ho_idx] = t_v
            del joint_m, res_v
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        for k in range(num_c):
            u_part = partial_dir / f"f{f}_u_c{k}.pt"
            if u_part.exists() and not overwrite:
                u_oof[ho_idx, k] = torch.load(u_part, map_location="cpu", weights_only=True)["logits"].float()
                print(f"[OOF SKIP] Loaded {u_part.name}", flush=True)
                continue
            _set_seed(seed + f * 10 + k + 1)
            if hasattr(tr_loader, "seed"):
                tr_loader.seed = seed + f * 10 + k + 1
                tr_loader._epoch = 0
            spec_m = PolarAcousticNet(
                backbone_name=backbone_name,
                num_classes=1,
                mode="specialist",
                pretrained=True,
                drop_path_rate=0.20 if regularize_specialists else 0.0,
            )
            res_u = train_and_eval_arm(
                f"u_oof_f{f}_c{k}", spec_m, tr_loader, ho_loader, device, epochs=epochs,
                lr=(lr * 0.5) if regularize_specialists else lr,
                pos_weight=pos_w, target_col_idx=k, seed=(300 + f + k) if regularize_specialists else (seed + f + k),
                need_final_model=False, compile_model=compile_model,
                selection_metric="ap_bce",
                grad_accum_steps=2 if regularize_specialists else 1,
            )
            t_u = torch.from_numpy(res_u["val_logits"][:, 0]).float()
            tmp_u = u_part.with_name(f"{u_part.stem}.tmp_{os.getpid()}.pt")
            torch.save({"logits": t_u}, tmp_u)
            tmp_u.replace(u_part)
            u_oof[ho_idx, k] = t_u
            del spec_m, res_u
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        print(f"[OOF] Completed fold {f+1}/3 (1 joint + 5 specialist donors)", flush=True)

    y_tr_np = train_source.df[TARGET_5_COLS].values.astype(np.float32)
    u_oof_metrics = compute_val_metrics(u_oof.numpy(), y_tr_np)
    v_oof_metrics = compute_val_metrics(v_oof.numpy(), y_tr_np)
    fold_report["oof_epochs"] = int(epochs)
    fold_report["oof_lr"] = float(lr)
    fold_report["oof_batch_size"] = int(batch_size)
    fold_report["regularize_specialists"] = bool(regularize_specialists)
    fold_report["fold_seed"] = int(fold_seed)
    fold_report["oof_train_metrics"] = {
        "u_oof_macro_f1_05": u_oof_metrics["macro_f1_05"],
        "u_oof_macro_auroc": u_oof_metrics["macro_auroc"],
        "u_oof_macro_map": u_oof_metrics["macro_map"],
        "u_oof_rd_fpr_isome": u_oof_metrics["rd_fpr_isome"],
        "u_oof_per_class": u_oof_metrics["per_class"],
        "v_oof_macro_f1_05": v_oof_metrics["macro_f1_05"],
        "v_oof_macro_auroc": v_oof_metrics["macro_auroc"],
        "v_oof_macro_map": v_oof_metrics["macro_map"],
        "v_oof_rd_fpr_isome": v_oof_metrics["rd_fpr_isome"],
        "v_oof_per_class": v_oof_metrics["per_class"],
    }
    print(
        f"[OOF TRAIN METRICS] u_oof_F1={u_oof_metrics['macro_f1_05']:.4f} "
        f"(AUROC={u_oof_metrics['macro_auroc']:.4f}) | "
        f"v_oof_F1={v_oof_metrics['macro_f1_05']:.4f} "
        f"(AUROC={v_oof_metrics['macro_auroc']:.4f})",
        flush=True,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "u_oof": u_oof,
            "v_oof": v_oof,
            "oof_epochs": epochs,
            "seed": seed,
            "fold_seed": int(fold_seed),
            "regularize_specialists": bool(regularize_specialists),
        },
        bank_pt,
    )
    report_json.write_text(json.dumps(fold_report, indent=2), encoding="utf-8")
    print(f"[OOF] Saved 3-fold OOF donor bank -> {bank_pt}", flush=True)
    return u_oof, v_oof, fold_report


def run_stability_controls(
    model: nn.Module,
    val_df: pd.DataFrame,
    raw_dir: Path,
    device: torch.device,
    out_size: int = 512,
    ema_bank: Optional[AsyncEMAShadowHeadBank] = None,
    use_legacy_crop: bool = False,
    cache_dir: Optional[Path | str] = None,
    batch_size: int = 16,
    prewarm_workers: int = 6,
) -> Dict[str, float]:
    """Measure val.csv decision stability under peripheral yellow calipers, cyan recolor, and 90-deg rotation."""
    model.eval()
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    cache_p = Path(cache_dir) if cache_dir is not None else None
    img_ids = [int(x) for x in val_df["image_id"].tolist()]
    variant_names = ("base", "cal", "cyan", "rot")

    if cache_p is not None and not use_legacy_crop:
        cache_p.mkdir(parents=True, exist_ok=True)
        missing_tasks = []
        for vname in variant_names:
            for iid in img_ids:
                c_file = (
                    cache_p / f"{iid}_s{out_size}_r256_t128.npz"
                    if vname == "base"
                    else cache_p / f"stab_{vname}_{iid}_s{out_size}_r256_t128.npz"
                )
                if not c_file.exists():
                    missing_tasks.append((iid, vname, str(raw_dir), str(cache_p), out_size))
        if missing_tasks:
            t_pw = time.perf_counter()
            if prewarm_workers > 1 and len(missing_tasks) > 1:
                with ProcessPoolExecutor(max_workers=prewarm_workers) as pool:
                    list(pool.map(_prewarm_stab_item, missing_tasks, chunksize=8))
            else:
                for t in missing_tasks:
                    _prewarm_stab_item(t)
            print(f"[STABILITY CACHE] Prewarmed {len(missing_tasks)} items in {time.perf_counter() - t_pw:.1f}s", flush=True)

    preds_by_variant: Dict[str, List[np.ndarray]] = {v: [] for v in variant_names}

    def _get_prepared(img_id: int, vname: str) -> Dict[str, np.ndarray]:
        if cache_p is not None and not use_legacy_crop:
            c_file = (
                cache_p / f"{img_id}_s{out_size}_r256_t128.npz"
                if vname == "base"
                else cache_p / f"stab_{vname}_{img_id}_s{out_size}_r256_t128.npz"
            )
            if c_file.exists():
                with np.load(c_file) as z:
                    return {
                        "bscan_3ch": z["bscan_3ch"].astype(np.float32),
                        "m_fan_512": z["m_fan_512"].astype(np.float32),
                        "s_polar": z["s_polar"].astype(np.float32),
                        "polar_coords_512": z["polar_coords_512"].astype(np.float32),
                        "c2p_grid_512": z["c2p_grid_512"].astype(np.float32),
                    }
        bgr = cv2.imread(str(raw_dir / f"{img_id}.png"))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        v_img = _build_stab_variant_rgb(rgb, vname)

        if use_legacy_crop:
            resized = _crop_legacy_rgb(v_img, out_size)
            bscan = (resized.astype(np.float32).transpose(2, 0, 1)) / 255.0
            return {"bscan_3ch": bscan}

        _prewarm_stab_item((img_id, vname, str(raw_dir), str(cache_p or Path(".")), out_size))
        prep = prepare_polar_acoustic_inputs(v_img, out_size=out_size, n_r=256, n_theta=128)
        return {
            "bscan_3ch": np.asarray(prep["bscan_3ch"], dtype=np.float32),
            "m_fan_512": np.asarray(prep["m_fan_512"], dtype=np.float32),
            "s_polar": np.asarray(prep["s_polar"], dtype=np.float32),
            "polar_coords_512": np.asarray(prep["polar_coords_512"], dtype=np.float32),
            "c2p_grid_512": np.asarray(prep["c2p_grid_512"], dtype=np.float32),
        }

    def _predict_variant_probs(vname: str) -> Tuple[np.ndarray, Optional[Dict[str, float]]]:
        prob_chunks: List[np.ndarray] = []
        pres_stats: List[Dict[str, float]] = []
        for start in range(0, len(img_ids), batch_size):
            chunk_ids = img_ids[start : start + batch_size]
            items = [_get_prepared(iid, vname) for iid in chunk_ids]
            b_t = torch.from_numpy(np.stack([(it["bscan_3ch"] - mean) / std for it in items])).to(device)
            if device.type == "cuda":
                b_t = b_t.contiguous(memory_format=torch.channels_last)
            if use_legacy_crop:
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                    out = model(b_t)
            else:
                sp_t = torch.from_numpy(np.stack([it["s_polar"] for it in items])).to(device)
                pc_t = torch.from_numpy(np.stack([it["polar_coords_512"] for it in items])).to(device)
                c2_t = torch.from_numpy(np.stack([it["c2p_grid_512"] for it in items])).to(device)
                mf_t = torch.from_numpy(np.stack([it["m_fan_512"] for it in items])).to(device)
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                    if ema_bank is not None and isinstance(model, PolarAcousticNet):
                        out = ema_bank.predict_consolidated_single_trunk(
                            model, b_t, s_polar=sp_t, polar_coords=pc_t, c2p_grid=c2_t, m_fan=mf_t
                        )
                    else:
                        out = model(b_t, s_polar=sp_t, polar_coords=pc_t, c2p_grid=c2_t, m_fan=mf_t)
            prob_chunks.append(torch.sigmoid(out["logits"].float()).cpu().numpy())
            if vname != "base" and not use_legacy_crop and start == 0:
                # Sample region-preservation check on first chunk's canonical grayscale channel inside M_fan
                base_items = [_get_prepared(iid, "base") for iid in chunk_ids]
                for b_it, p_it in zip(base_items, items):
                    b_u8 = np.clip(np.round(b_it["bscan_3ch"][0] * 255.0), 0, 255).astype(np.uint8)
                    p_u8 = np.clip(np.round(p_it["bscan_3ch"][0] * 255.0), 0, 255).astype(np.uint8)
                    pres_stats.append(compute_region_preservation_metrics(b_u8, p_u8, b_it["m_fan_512"][0] > 0.5))
        pres_agg = (
            {
                "mean_psnr_db": round(float(np.mean([s["psnr_db"] for s in pres_stats])), 2),
                "mean_ssim": round(float(np.mean([s["ssim"] for s in pres_stats])), 4),
            }
            if pres_stats else None
        )
        return np.concatenate(prob_chunks, axis=0), pres_agg

    with torch.no_grad():
        base_probs, _ = _predict_variant_probs("base")
        bp = (base_probs >= 0.5).astype(int)
        for vname in variant_names[1:]:
            p_var, pres = _predict_variant_probs(vname)
            preds_by_variant[vname] = [((p_var >= 0.5).astype(int)), pres, p_var]  # type: ignore[list-item]

    return {
        "ctrl_caliper_flip_pct": round(100.0 * float((bp != preds_by_variant["cal"][0]).mean()), 3),  # type: ignore[index]
        "ctrl_heldout_cyan_flip_pct": round(100.0 * float((bp != preds_by_variant["cyan"][0]).mean()), 3),  # type: ignore[index]
        "ctrl_90deg_rot_flip_pct": round(100.0 * float((bp != preds_by_variant["rot"][0]).mean()), 3),  # type: ignore[index]
    }


def run_two_tier_perturbation_eval(
    model: nn.Module,
    val_df: pd.DataFrame,
    raw_dir: Path,
    device: torch.device,
    thresholds: np.ndarray,
    out_size: int = 512,
    ema_bank: Optional[AsyncEMAShadowHeadBank] = None,
    cache_dir: Optional[Path | str] = None,
    batch_size: int = 16,
    n_boot: int = 2000,
    prewarm_workers: int = 6,
    calibrator: Optional[CrossFittedCalibrator] = None,
) -> Dict[str, object]:
    """
    Execute Experiment 4A (physically plausible translucent cyan/magenta/caliper + rot90)
    and Experiment 4B (explicitly destructive 5%/15%/25% opaque active-cone occlusions),
    reporting consistency, diagnostic delta CIs, and region preservation with no arbitrary 1% gate.
    """
    model.eval()
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    img_ids = [int(x) for x in val_df["image_id"].tolist()]
    y_true = val_df[TARGET_5_COLS].to_numpy(dtype=np.float32)
    cache_p = Path(cache_dir) if cache_dir is not None else None
    variants = ("base", "cal", "translucent_cyan", "translucent_magenta", "rot", "occ_05", "occ_15", "occ_25")

    if cache_p is not None:
        cache_p.mkdir(parents=True, exist_ok=True)
        missing_tasks = []
        for vname in variants:
            for iid in img_ids:
                c_file = (
                    cache_p / f"{iid}_s{out_size}_r256_t128.npz"
                    if vname == "base"
                    else cache_p / f"stab_{vname}_{iid}_s{out_size}_r256_t128.npz"
                )
                if not c_file.exists():
                    missing_tasks.append((iid, vname, str(raw_dir), str(cache_p), out_size))
        if missing_tasks:
            t_pw = time.perf_counter()
            if prewarm_workers > 1 and len(missing_tasks) > 1:
                with ProcessPoolExecutor(max_workers=prewarm_workers) as pool:
                    list(pool.map(_prewarm_stab_item, missing_tasks, chunksize=8))
            else:
                for t in missing_tasks:
                    _prewarm_stab_item(t)
            print(f"[TWO-TIER CACHE] Prewarmed {len(missing_tasks)} perturbation items in {time.perf_counter() - t_pw:.1f}s", flush=True)

    def _load_or_build(iid: int, vname: str) -> Dict[str, np.ndarray]:
        if cache_p is not None:
            cf = (
                cache_p / f"{iid}_s{out_size}_r256_t128.npz"
                if vname == "base"
                else cache_p / f"stab_{vname}_{iid}_s{out_size}_r256_t128.npz"
            )
            if cf.exists():
                with np.load(cf) as z:
                    return {k: z[k].astype(np.float32) for k in ("bscan_3ch", "m_fan_512", "s_polar", "polar_coords_512", "c2p_grid_512")}
        bgr = cv2.imread(str(raw_dir / f"{iid}.png"))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        m_fan_raw = detect_sector_cone(de_render_console_overlays(rgb)[0])["m_fan"] if vname.startswith("occ_") else None  # type: ignore[index]
        v_img = _build_stab_variant_rgb(rgb, vname, m_fan_raw=m_fan_raw)  # type: ignore[arg-type]
        prep = prepare_polar_acoustic_inputs(v_img, out_size=out_size, n_r=256, n_theta=128)
        return {k: np.asarray(prep[k], dtype=np.float32) for k in ("bscan_3ch", "m_fan_512", "s_polar", "polar_coords_512", "c2p_grid_512")}

    base_items_all = [_load_or_build(iid, "base") for iid in img_ids]
    probs_map: Dict[str, np.ndarray] = {}
    pres_map: Dict[str, Dict[str, float]] = {}

    with torch.no_grad():
        for vname in variants:
            items_all = base_items_all if vname == "base" else [_load_or_build(iid, vname) for iid in img_ids]
            chunks: List[np.ndarray] = []
            for start in range(0, len(img_ids), batch_size):
                chunk = items_all[start : start + batch_size]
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
            logits_v = np.concatenate(chunks, axis=0)
            probs_map[vname] = (
                calibrator.predict_proba(logits_v)
                if calibrator is not None
                else (1.0 / (1.0 + np.exp(-np.clip(logits_v, -30.0, 30.0)))).astype(np.float32)
            )
            if vname != "base":
                psnrs, ssims = [], []
                for bi, pi in zip(base_items_all, items_all):
                    rp = compute_region_preservation_metrics(
                        np.clip(np.round(bi["bscan_3ch"][0] * 255.0), 0, 255).astype(np.uint8),
                        np.clip(np.round(pi["bscan_3ch"][0] * 255.0), 0, 255).astype(np.uint8),
                        bi["m_fan_512"][0] > 0.5,
                    )
                    psnrs.append(rp["psnr_db"])
                    ssims.append(rp["ssim"])
                pres_map[vname] = {
                    "mean_psnr_db": round(float(np.mean(psnrs)), 2),
                    "mean_ssim": round(float(np.mean(ssims)), 4),
                }

    report: Dict[str, object] = {}
    for vname in variants[1:]:
        tier = "4A_plausible" if not vname.startswith("occ_") else "4B_destructive"
        stat_dict = evaluate_perturbation_suite(
            y_true=y_true,
            base_probs=probs_map["base"],
            pert_probs=probs_map[vname],
            thresholds=thresholds,
            n_boot=n_boot,
        )
        stat_dict["tier"] = tier
        stat_dict["region_preservation"] = pres_map[vname]
        report[vname] = stat_dict
    return report


def _train_5x_specialists(
    arm_tag: str,
    model_builder: Callable[[], PolarAcousticNet],
    tr_loader: DataLoader,
    va_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    pos_w: torch.Tensor,
    n_val: int,
    seed: int,
    partial_dir: Optional[Path] = None,
    overwrite: bool = False,
    compile_model: bool = False,
    selection_metric: str = "ap_bce",
    grad_accum_steps: int = 1,
) -> Dict[str, object]:
    """Train 5 independent single-task specialists cleanly with per-class checkpoint resumability."""
    t0 = time.perf_counter()
    if partial_dir is not None:
        partial_dir.mkdir(parents=True, exist_ok=True)
    spec_logits = np.zeros((n_val, len(TARGET_5_COLS)), dtype=np.float32)
    spec_labels = np.zeros_like(spec_logits)
    for k in range(len(TARGET_5_COLS)):
        sp_part = partial_dir / f"{arm_tag}_seed{seed}_c{k}.npz" if partial_dir is not None else None
        if sp_part is not None and sp_part.exists() and not overwrite:
            with np.load(sp_part) as zp:
                spec_logits[:, k] = zp["logits"].astype(np.float32)
                spec_labels[:, k] = zp["labels"].astype(np.float32)
            print(f"  [SPEC SKIP] Loaded {sp_part.name}", flush=True)
            continue

        _set_seed(seed + k)
        if hasattr(tr_loader, "seed"):
            tr_loader.seed = seed + k
            tr_loader._epoch = 0
        sm = model_builder()
        r_sp = train_and_eval_arm(
            f"{arm_tag}_c{k}", sm, tr_loader, va_loader, device,
            epochs=epochs, lr=lr, pos_weight=pos_w, target_col_idx=k, seed=seed + k, need_final_model=False,
            compile_model=compile_model, selection_metric=selection_metric, grad_accum_steps=grad_accum_steps,
        )
        col_logits = np.asarray(r_sp["val_logits"], dtype=np.float32)[:, 0]
        col_labels = np.asarray(r_sp["val_labels"], dtype=np.float32)[:, 0]
        spec_logits[:, k] = col_logits
        spec_labels[:, k] = col_labels
        if sp_part is not None:
            tmp_sp = sp_part.with_name(f"{sp_part.stem}.tmp_{os.getpid()}.npz")
            np.savez_compressed(tmp_sp, logits=col_logits, labels=col_labels)
            tmp_sp.replace(sp_part)
        del sm, r_sp
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return {
        "arm": arm_tag,
        "val_logits": spec_logits,
        "val_labels": spec_labels,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "model": None,
        "ema_bank": None,
    }


def build_model_matched_oof_calibrators(
    arm_specs: Sequence[Dict[str, object]],
    train_pa_store: InMemoryPAStore,
    raw_img_dir: Path,
    train_csv: Path,
    out_dir: Path,
    device: torch.device,
    epochs: int,
    batch_size: int,
    base_lr: float,
    pos_w: torch.Tensor,
    u_oof: Optional[torch.Tensor] = None,
    b_oof: Optional[torch.Tensor] = None,
    t_best: Optional[torch.Tensor] = None,
    overwrite: bool = False,
    compile_model: bool = False,
    oof_epochs: int = 22,
    regularized_u_oof: bool = False,
) -> Dict[str, CrossFittedCalibrator]:
    """
    Methodological Correction 3: Cross-fit 3-fold OOF logits per primary model family `m`
    under its exact final training protocol, then freeze Platt/temperature parameters + thresholds.
    """
    _assert_no_test_split(train_csv)
    cal_json = out_dir / "frozen_primary_ablation_calibrators.json"
    if cal_json.exists() and not overwrite:
        raw_map = json.loads(cal_json.read_text(encoding="utf-8"))
        return {arm: CrossFittedCalibrator.from_frozen_dict(blob) for arm, blob in raw_map.items()}

    fold_ids, fold_rep = build_leakfree_train_oof_folds(train_csv, raw_img_dir, n_splits=3, seed=42)
    assert fold_rep["cross_fold_duplicate_pairs"] == 0
    cal_partial = out_dir / "_cal_oof_partials"
    cal_partial.mkdir(parents=True, exist_ok=True)
    n_train = len(train_pa_store)
    y_tr = train_pa_store.df[TARGET_5_COLS].to_numpy(dtype=np.float32)

    calibrators: Dict[str, CrossFittedCalibrator] = {}
    frozen_payload: Dict[str, Dict[str, object]] = {}

    for spec in arm_specs:
        arm_tag = str(spec["arm_tag"])
        arm_logits_pt = cal_partial / f"{arm_tag}_oof_logits.pt"
        if arm_logits_pt.exists() and not overwrite:
            oof_logits = torch.load(arm_logits_pt, map_location="cpu", weights_only=True)["logits"].numpy()
        elif (
            arm_tag == "E7_Spec5x_Tuned"
            and u_oof is not None
            and regularized_u_oof
            and int(oof_epochs) == int(epochs)
        ):
            # Protocol-matched: regularized 32-ep 3-fold (seed=42) u_oof is identical to E7_Spec5x_Tuned
            u_cpu = u_oof.detach().cpu().float()
            torch.save({"logits": u_cpu}, arm_logits_pt)
            oof_logits = u_cpu.numpy()
            print("[CALIBRATOR REUSE E7_Spec5x_Tuned] Reusing protocol-matched regularized u_oof (seed=42, epochs=32)", flush=True)
        else:
            oof_logits = np.zeros((n_train, len(TARGET_5_COLS)), dtype=np.float32)
            for f in range(3):
                tr_idx = np.where(fold_ids != f)[0].tolist()
                ho_idx = np.where(fold_ids == f)[0].tolist()
                tr_loader = InMemoryPALoader(
                    train_pa_store, batch_size=batch_size, shuffle=True, augment=True,
                    device=device, seed=300 + f, indices=tr_idx, pad_to_batch=(device.type == "cuda"),
                )
                ho_loader = InMemoryPALoader(
                    train_pa_store, batch_size=batch_size, shuffle=False, augment=False,
                    device=device, seed=0, indices=ho_idx, pad_to_batch=False,
                )
                arm_lr = float(base_lr) * float(spec.get("lr_mult", 1.0))  # type: ignore[arg-type]
                if spec["mode"] == "specialist":
                    res_f = _train_5x_specialists(
                        f"{arm_tag}_calF{f}",
                        spec["builder"],  # type: ignore[arg-type]
                        tr_loader, ho_loader, device, epochs, arm_lr, pos_w, len(ho_idx), seed=300 + f,
                        partial_dir=cal_partial, overwrite=overwrite, compile_model=compile_model,
                        selection_metric=str(spec.get("selection_metric", "ap_bce")),
                        grad_accum_steps=int(spec.get("grad_accum_steps", 1)),  # type: ignore[arg-type]
                    )
                else:
                    _set_seed(300 + f)
                    res_f = train_and_eval_arm(
                        f"{arm_tag}_calF{f}",
                        spec["builder"](),  # type: ignore[operator]
                        tr_loader, ho_loader, device, epochs=epochs, lr=arm_lr,
                        loss_mode=str(spec["loss_mode"]), pos_weight=pos_w,
                        u_oof_bank=u_oof, b_oof_bank=b_oof, teacher_bank=t_best, teacher_safe_bank=t_best,
                        use_async_ema=bool(spec["use_async_ema"]), seed=300 + f, need_final_model=False,
                        compile_model=compile_model, selection_metric=str(spec.get("selection_metric", "ap_bce")),
                        grad_accum_steps=int(spec.get("grad_accum_steps", 1)),  # type: ignore[arg-type]
                    )
                oof_logits[ho_idx] = np.asarray(res_f["val_logits"], dtype=np.float32)
            torch.save({"logits": torch.from_numpy(oof_logits)}, arm_logits_pt)

        cal = CrossFittedCalibrator(class_names=SHORT_NAMES).fit_oof(oof_logits, y_tr)
        calibrators[arm_tag] = cal
        frozen_payload[arm_tag] = cal.to_frozen_dict()
        print(f"[CALIBRATOR FROZEN {arm_tag}] tau_f1={cal.tau_f1} a={cal.a_scales} b={cal.b_biases}", flush=True)

    cal_json.write_text(json.dumps(frozen_payload, indent=2), encoding="utf-8")
    return calibrators


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 Colab L4 Val Pilot (Phased & Resumable)")
    parser.add_argument(
        "--pilot",
        choices=[
            "precache", "p1_track_m", "p1_track_c", "p1_track_c_1x", "p1_track_c_5x",
            "p2_oof", "p2_main", "p2_m4_only", "p2_spec", "primary_ablation_7arm", "primary_ablation_crossfit_cal", "p1", "p2", "all",
        ],
        default="all",
    )
    parser.add_argument("--train-csv", type=str, default=str(ROOT / "splits" / "train.csv"))
    parser.add_argument("--val-csv", type=str, default=str(ROOT / "splits" / "val.csv"))
    parser.add_argument("--raw-img-dir", type=str, default=str(ROOT / "data" / "raw_hf" / "images"))
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "experiments_pilot_val"))
    parser.add_argument("--cache-dir", type=str, default=str(ROOT / ".cache" / "polar_acoustic_512"))
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--oof-epochs", type=int, default=22)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--precache-workers", type=int, default=max(2, min(8, (os.cpu_count() or 4) - 2)))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--spec-seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--raw-legacy-pos-weights", action="store_true", help="Preserve historical raw pos_weight on LegacyCrop (default equalizes via dampen_pos_weights)")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()

    _assert_no_test_split(args.train_csv, args.val_csv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    spec_partial_dir = ckpt_dir / "_spec_partials"
    jsonl_path = out_dir / "val_pilot_rows.jsonl"

    raw_dir = Path(args.raw_img_dir)
    train_csv = Path(args.train_csv)
    val_csv = Path(args.val_csv)
    dedup_mask = _get_val_dedup_mask(train_csv, val_csv, raw_dir)

    if args.pilot in ("precache", "all"):
        info = prewarm_pa_cache([train_csv, val_csv], raw_dir, Path(args.cache_dir), workers=args.precache_workers)
        print("[PRECACHE SUMMARY]", json.dumps(info), flush=True)
        if args.pilot == "precache":
            return

    run_track_m = args.pilot in ("p1_track_m", "p1", "all")
    run_track_c_1x = args.pilot in ("p1_track_c_1x", "p1_track_c", "p1", "all")
    run_track_c_5x = args.pilot in ("p1_track_c_5x", "p1_track_c", "p1", "all")
    run_p2_oof = args.pilot in ("p2_oof", "p2", "all")
    run_p2_main = args.pilot in ("p2_main", "p2_m4_only", "p2", "all")
    run_p2_spec = args.pilot in ("p2_spec", "p2", "all")
    run_primary_ablation_cal = args.pilot in ("primary_ablation_crossfit_cal", "primary_ablation_7arm")
    run_primary_ablation_7arm = args.pilot == "primary_ablation_7arm"

    val_df = pd.read_csv(val_csv)

    existing_rows: Dict[Tuple[str, int], Dict[str, object]] = {}
    if jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                existing_rows[(str(r["arm"]), int(r["seed"]))] = r

    def _already_done(arm: str, seed: int) -> bool:
        p_npz = ckpt_dir / f"{arm}_seed{seed}_val_preds.npz"
        return p_npz.exists() and (not args.overwrite)

    def _record_result(arm: str, seed: int, res: Dict[str, object], extra: Optional[Dict[str, object]] = None) -> Dict[str, object]:
        m_off = compute_val_metrics(res["val_logits"], res["val_labels"])
        m_dedup = compute_val_metrics(res["val_logits"][dedup_mask], res["val_labels"][dedup_mask])
        row: Dict[str, object] = {
            "arm": arm,
            "seed": seed,
            "val_off_macro_f1": m_off["macro_f1_05"],
            "val_off_macro_auroc": m_off["macro_auroc"],
            "val_off_macro_map": m_off["macro_map"],
            "val_dedup_macro_f1": m_dedup["macro_f1_05"],
            "val_dedup_macro_auroc": m_dedup["macro_auroc"],
            "val_dedup_macro_map": m_dedup["macro_map"],
            "val_off_rd_fpr_isome": m_off["rd_fpr_isome"],
            "val_off_per_class": m_off["per_class"],
            "mean_gate": res.get("mean_gate"),
            "snapshot_epochs": res.get("snapshot_epochs"),
            "elapsed_s": res.get("elapsed_s"),
        }
        if extra:
            row.update(extra)
        np.savez_compressed(
            ckpt_dir / f"{arm}_seed{seed}_val_preds.npz",
            logits=res["val_logits"],
            labels=res["val_labels"],
            dedup_mask=dedup_mask,
        )
        if seed == 0 and arm in KEY_CKPT_ARMS and isinstance(res.get("model"), PolarAcousticNet):
            save_key_fp16_checkpoint(
                ckpt_dir / f"{arm}_seed0_fp16.pt",
                arm=arm,
                model=res["model"],  # type: ignore[arg-type]
                ema_bank=res.get("ema_bank"),  # type: ignore[arg-type]
                seed=seed,
            )
        existing_rows[(arm, seed)] = row
        sorted_rows = sorted(existing_rows.values(), key=lambda x: (str(x["arm"]), int(x["seed"])))
        tmp_jsonl = jsonl_path.with_name(f"{jsonl_path.stem}.tmp_{os.getpid()}.jsonl")
        tmp_jsonl.write_text("".join(json.dumps(r) + "\n" for r in sorted_rows), encoding="utf-8")
        tmp_jsonl.replace(jsonl_path)
        print(
            f"[VAL {arm} | s={seed}] off_F1={m_off['macro_f1_05']:.4f} | dedup_F1={m_dedup['macro_f1_05']:.4f} "
            f"| AUROC={m_off['macro_auroc']:.4f} | mAP={m_off['macro_map']:.4f} | RD_FPR_isoME={m_off['rd_fpr_isome']:.4f} "
            f"| {res.get('elapsed_s', '?')}s",
            flush=True,
        )
        return row

    if run_track_m:
        m_1x_needed = any(not _already_done("P1_EffNetB0_1x_LegacyCrop_BCE", s) for s in args.seeds)
        m_5x_needed = any(not _already_done("P1_EffNetB0_5x_LegacyCrop_Spec", s) for s in args.spec_seeds)
        if m_1x_needed or m_5x_needed:
            tr_legacy_store = InMemoryLegacyStore(train_csv, raw_dir, workers=args.precache_workers, storage_device=device)
            va_legacy_store = InMemoryLegacyStore(val_csv, raw_dir, workers=args.precache_workers, storage_device=device)
            raw_pw_m = tr_legacy_store.get_pos_weights()
            pos_w_m = raw_pw_m if args.raw_legacy_pos_weights else dampen_pos_weights(raw_pw_m)
            va_m_loader = InMemoryLegacyLoader(va_legacy_store, batch_size=args.batch_size, shuffle=False, augment=False, device=device, seed=0, pad_to_batch=False)

            arm_1x = "P1_EffNetB0_1x_LegacyCrop_BCE"
            for seed in args.seeds:
                if _already_done(arm_1x, seed):
                    print(f"[SKIP] {arm_1x} seed={seed} already exists", flush=True)
                    continue
                tr_m_loader = InMemoryLegacyLoader(tr_legacy_store, batch_size=args.batch_size, shuffle=True, augment=True, device=device, seed=seed, pad_to_batch=(device.type == "cuda"))
                _set_seed(seed)
                m = PolarAcousticNet("efficientnet_b0", 5, "joint", True, use_pc_arp=False, use_az_q=False, use_safe_oof=False)
                res = train_and_eval_arm(arm_1x, m, tr_m_loader, va_m_loader, device, epochs=args.epochs, lr=args.lr, pos_weight=pos_w_m, seed=seed, need_final_model=True, compile_model=args.compile)
                extra = run_stability_controls(res["model"], val_df, raw_dir, device, use_legacy_crop=True, batch_size=args.batch_size)
                _record_result(arm_1x, seed, res, extra=extra)
                del res
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            arm_5x = "P1_EffNetB0_5x_LegacyCrop_Spec"
            for seed in args.spec_seeds:
                if _already_done(arm_5x, seed):
                    print(f"[SKIP] {arm_5x} seed={seed} already exists", flush=True)
                    continue
                tr_m_loader = InMemoryLegacyLoader(tr_legacy_store, batch_size=args.batch_size, shuffle=True, augment=True, device=device, seed=seed, pad_to_batch=(device.type == "cuda"))
                res5 = _train_5x_specialists(
                    arm_5x,
                    lambda: PolarAcousticNet("efficientnet_b0", 1, "specialist", True, use_pc_arp=False, use_az_q=False, use_safe_oof=False),
                    tr_m_loader, va_m_loader, device, args.epochs, args.lr, pos_w_m, len(val_df), seed,
                    partial_dir=spec_partial_dir, overwrite=args.overwrite, compile_model=args.compile,
                )
                _record_result(arm_5x, seed, res5)

            del tr_legacy_store, va_legacy_store, va_m_loader
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        else:
            print("[SKIP] All p1_track_m arms already exist", flush=True)

    c_1x_tags = ("P1_EffNetB0_1x_Clean_BCE", "P1_CNXT_M0_Clean_BCE", "P1_CNXT_C_ASL", "P1_CNXT_C_Q2L")
    c_5x_tags = ("P1_EffNetB0_5x_Clean_Spec", "P1_CNXT_M0_5x_Clean_Spec")
    p2_main_tags = (
        ("M4_Full_1x",)
        if args.pilot == "p2_m4_only"
        else ("M1_PCARP_1x", "M2_AZQ_1x", "M2_Unrestricted_1x", "C_PCGrad_M2", "C_OOF_Distill_M2", "M4_Full_1x")
    )

    need_c_1x = run_track_c_1x and any(not _already_done(a, s) for s in args.seeds for a in c_1x_tags)
    need_c_5x = run_track_c_5x and any(not _already_done(a, s) for s in args.spec_seeds for a in c_5x_tags)
    oof_overwrite = bool(args.overwrite and args.pilot in ("p2_oof", "p2", "all"))
    oof_cached = (out_dir / "oof_donors_train1222.pt").exists() and (out_dir / "oof_fold_report.json").exists() and (not oof_overwrite)
    need_p2_oof = run_p2_oof and (not oof_cached)
    need_p2_main = run_p2_main and any(not _already_done(a, s) for s in args.seeds for a in p2_main_tags)
    need_p2_spec = run_p2_spec and any(not _already_done("M4_Full_5x_Specialist", s) for s in args.spec_seeds)
    primary_ablation_specs = build_primary_ablation_7arm_specs() if (run_primary_ablation_cal or run_primary_ablation_7arm) else []
    need_primary_ablation_arms = run_primary_ablation_7arm and any(not _already_done(str(sp["arm_tag"]), s) for s in args.seeds for sp in primary_ablation_specs)

    train_pa_store: Optional[InMemoryPAStore] = None
    val_pa_store: Optional[InMemoryPAStore] = None
    va_loader: Optional[InMemoryPALoader] = None
    pos_w: Optional[torch.Tensor] = None

    if need_c_1x or need_c_5x or need_p2_oof or need_p2_main or need_p2_spec or run_primary_ablation_cal or need_primary_ablation_arms:
        need_polar = bool(need_p2_oof or need_p2_main or need_p2_spec or run_primary_ablation_cal or need_primary_ablation_arms)
        train_pa_store = InMemoryPAStore(train_csv, raw_dir, cache_dir=args.cache_dir, include_polar=need_polar, workers=args.precache_workers, storage_device=device)
        val_pa_store = InMemoryPAStore(val_csv, raw_dir, cache_dir=args.cache_dir, include_polar=need_polar, workers=args.precache_workers, storage_device=device)
        pos_w = dampen_pos_weights(train_pa_store.get_pos_weights())
        va_loader = InMemoryPALoader(val_pa_store, batch_size=args.batch_size, shuffle=False, augment=False, device=device, seed=0, pad_to_batch=False)
    elif run_track_c_1x or run_track_c_5x or run_p2_oof or run_p2_main or run_p2_spec:
        print(f"[SKIP] All requested Stage 2 phases for --pilot {args.pilot} already completed", flush=True)

    if need_c_1x:
        assert train_pa_store is not None and va_loader is not None and pos_w is not None
        for seed in args.seeds:
            tr_loader = InMemoryPALoader(train_pa_store, batch_size=args.batch_size, shuffle=True, augment=True, device=device, seed=seed, pad_to_batch=(device.type == "cuda"))

            for arm_tag, builder, lmode in [
                ("P1_EffNetB0_1x_Clean_BCE", lambda: PolarAcousticNet("efficientnet_b0", 5, "joint", True, use_pc_arp=False, use_az_q=False, use_safe_oof=False), "bce_pw"),
                ("P1_CNXT_M0_Clean_BCE", lambda: PolarAcousticNet("convnext_tiny", 5, "joint", True, use_pc_arp=False, use_az_q=False, use_safe_oof=False), "bce_pw"),
                ("P1_CNXT_C_ASL", lambda: PolarAcousticNet("convnext_tiny", 5, "joint", True, use_pc_arp=False, use_az_q=False, use_safe_oof=False), "asl"),
                ("P1_CNXT_C_Q2L", lambda: Query2LabelWrapper("convnext_tiny", 5, pretrained=True), "bce_pw"),
            ]:
                if _already_done(arm_tag, seed):
                    print(f"[SKIP] {arm_tag} seed={seed} already exists", flush=True)
                    continue
                _set_seed(seed)
                need_m = arm_tag in KEY_CKPT_ARMS
                res = train_and_eval_arm(arm_tag, builder(), tr_loader, va_loader, device, epochs=args.epochs, lr=args.lr, loss_mode=lmode, pos_weight=pos_w, seed=seed, need_final_model=need_m, compile_model=args.compile)
                extra = (
                    run_stability_controls(res["model"], val_df, raw_dir, device, ema_bank=res.get("ema_bank"), use_legacy_crop=False, cache_dir=args.cache_dir, batch_size=args.batch_size, prewarm_workers=args.precache_workers)
                    if need_m else None
                )
                _record_result(arm_tag, seed, res, extra=extra)
                del res
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    if need_c_5x:
        assert train_pa_store is not None and va_loader is not None and pos_w is not None
        for seed in args.spec_seeds:
            tr_loader = InMemoryPALoader(train_pa_store, batch_size=args.batch_size, shuffle=True, augment=True, device=device, seed=seed, pad_to_batch=(device.type == "cuda"))
            for sp_tag, sp_builder in [
                ("P1_EffNetB0_5x_Clean_Spec", lambda: PolarAcousticNet("efficientnet_b0", 1, "specialist", True, use_pc_arp=False, use_az_q=False, use_safe_oof=False)),
                ("P1_CNXT_M0_5x_Clean_Spec", lambda: PolarAcousticNet("convnext_tiny", 1, "specialist", True, use_pc_arp=False, use_az_q=False, use_safe_oof=False)),
            ]:
                if _already_done(sp_tag, seed):
                    print(f"[SKIP] {sp_tag} seed={seed} already exists", flush=True)
                    continue
                res_sp = _train_5x_specialists(
                    sp_tag, sp_builder, tr_loader, va_loader, device, args.epochs, args.lr, pos_w, len(val_df), seed,
                    partial_dir=spec_partial_dir, overwrite=args.overwrite, compile_model=args.compile,
                )
                _record_result(sp_tag, seed, res_sp)

    u_oof: Optional[torch.Tensor] = None
    b_oof: Optional[torch.Tensor] = None
    t_best: Optional[torch.Tensor] = None
    reg_oof = bool(run_primary_ablation_cal or run_primary_ablation_7arm)
    if need_p2_oof or need_p2_main or reg_oof:
        assert train_pa_store is not None and pos_w is not None
        u_oof, v_oof, _ = generate_or_load_3fold_oof_donors(
            train_pa_store, raw_dir, train_csv, out_dir, "convnext_tiny", device,
            epochs=args.oof_epochs, batch_size=args.batch_size, lr=args.lr,
            num_workers=args.num_workers, seed=100, overwrite=oof_overwrite,
            compile_model=args.compile,
            regularize_specialists=reg_oof,
        )
        b_oof, t_best = compute_oof_benefit_targets(
            u_oof, v_oof, torch.tensor(train_pa_store.df[TARGET_5_COLS].values, dtype=torch.float32), pos_weight=pos_w
        )

    if run_primary_ablation_cal:
        assert train_pa_store is not None and pos_w is not None
        primary_ablation_calibrators = build_model_matched_oof_calibrators(
            primary_ablation_specs,
            train_pa_store=train_pa_store,
            raw_img_dir=raw_dir,
            train_csv=train_csv,
            out_dir=out_dir,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            base_lr=args.lr,
            pos_w=pos_w,
            u_oof=u_oof,
            b_oof=b_oof,
            t_best=t_best,
            overwrite=args.overwrite,
            compile_model=args.compile,
            oof_epochs=args.oof_epochs,
            regularized_u_oof=reg_oof,
        )
    else:
        primary_ablation_calibrators = {}

    if run_primary_ablation_7arm and primary_ablation_specs:
        assert train_pa_store is not None and va_loader is not None and pos_w is not None
        for seed in args.seeds:
            tr_loader = InMemoryPALoader(train_pa_store, batch_size=args.batch_size, shuffle=True, augment=True, device=device, seed=seed, pad_to_batch=(device.type == "cuda"))
            for sp in primary_ablation_specs:
                arm_tag = str(sp["arm_tag"])
                if _already_done(arm_tag, seed):
                    print(f"[SKIP] {arm_tag} seed={seed} already exists", flush=True)
                    continue
                _set_seed(seed)
                arm_lr = float(args.lr) * float(sp.get("lr_mult", 1.0))  # type: ignore[arg-type]
                if sp["mode"] == "specialist":
                    res_a = _train_5x_specialists(
                        arm_tag,
                        sp["builder"],  # type: ignore[arg-type]
                        tr_loader, va_loader, device, args.epochs, arm_lr, pos_w, len(val_df), seed,
                        partial_dir=spec_partial_dir, overwrite=args.overwrite, compile_model=args.compile,
                        selection_metric=str(sp.get("selection_metric", "ap_bce")),
                        grad_accum_steps=int(sp.get("grad_accum_steps", 1)),  # type: ignore[arg-type]
                    )
                    need_m = False
                else:
                    need_m = arm_tag in KEY_CKPT_ARMS
                    res_a = train_and_eval_arm(
                        arm_tag,
                        sp["builder"](),  # type: ignore[operator]
                        tr_loader, va_loader, device, epochs=args.epochs, lr=arm_lr,
                        loss_mode=str(sp["loss_mode"]), pos_weight=pos_w,
                        u_oof_bank=u_oof, b_oof_bank=b_oof, teacher_bank=t_best, teacher_safe_bank=t_best,
                        use_async_ema=bool(sp["use_async_ema"]), seed=seed, need_final_model=need_m,
                        compile_model=args.compile,
                        selection_metric=str(sp.get("selection_metric", "ap_bce")),
                        grad_accum_steps=int(sp.get("grad_accum_steps", 1)),  # type: ignore[arg-type]
                    )

                extra_a: Dict[str, object] = {}
                cal_obj = primary_ablation_calibrators.get(arm_tag)
                if cal_obj is not None:
                    extra_a["calibrated_val"] = cal_obj.compute_ece_brier_summary(res_a["val_logits"], res_a["val_labels"])
                    taus = cal_obj.get_thresholds("f1")
                else:
                    taus = np.full(len(TARGET_5_COLS), 0.5, dtype=np.float32)

                if seed == 0 and need_m and res_a.get("model") is not None:
                    extra_a["two_tier_perturbation"] = run_two_tier_perturbation_eval(
                        res_a["model"],  # type: ignore[arg-type]
                        val_df, raw_dir, device, thresholds=taus,
                        ema_bank=res_a.get("ema_bank"),  # type: ignore[arg-type]
                        cache_dir=args.cache_dir, batch_size=args.batch_size,
                        prewarm_workers=args.precache_workers,
                        calibrator=cal_obj,
                    )
                _record_result(arm_tag, seed, res_a, extra=extra_a if extra_a else None)
                del res_a
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    if need_p2_main:
        assert train_pa_store is not None and va_loader is not None and pos_w is not None
        for seed in args.seeds:
            tr_loader = InMemoryPALoader(train_pa_store, batch_size=args.batch_size, shuffle=True, augment=True, device=device, seed=seed, pad_to_batch=(device.type == "cuda"))

            p2_arms = [
                ("M1_PCARP_1x", lambda: PolarAcousticNet("convnext_tiny", 5, "joint", True, use_pc_arp=True, use_az_q=False, use_safe_oof=False), "bce_pw", False, False, None),
                ("M2_AZQ_1x", lambda: PolarAcousticNet("convnext_tiny", 5, "joint", True, use_pc_arp=True, use_az_q=True, use_safe_oof=False), "bce_pw", False, False, None),
                ("M2_Unrestricted_1x", lambda: PolarAcousticNet("convnext_tiny", 5, "joint", True, use_pc_arp=True, use_az_q=True, use_safe_oof=True), "bce_pw", False, False, 1.0),
                ("C_PCGrad_M2", lambda: PolarAcousticNet("convnext_tiny", 5, "joint", True, use_pc_arp=True, use_az_q=True, use_safe_oof=False), "bce_pw", True, False, None),
                ("C_OOF_Distill_M2", lambda: PolarAcousticNet("convnext_tiny", 5, "joint", True, use_pc_arp=True, use_az_q=True, use_safe_oof=False), "oof_distill", False, False, None),
                ("M4_Full_1x", lambda: PolarAcousticNet("convnext_tiny", 5, "joint", True, use_pc_arp=True, use_az_q=True, use_safe_oof=True), "safe_oof", False, True, None),
            ]
            p2_arms = [item for item in p2_arms if item[0] in p2_main_tags]
            for arm_tag, builder, lmode, use_pcg, use_ema, g_ovr in p2_arms:
                if _already_done(arm_tag, seed):
                    print(f"[SKIP] {arm_tag} seed={seed} already exists", flush=True)
                    continue
                _set_seed(seed)
                need_m = arm_tag in KEY_CKPT_ARMS
                res = train_and_eval_arm(
                    arm_tag, builder(), tr_loader, va_loader, device,
                    epochs=args.epochs, lr=args.lr, loss_mode=lmode, pos_weight=pos_w,
                    use_pcgrad=use_pcg, u_oof_bank=u_oof, b_oof_bank=b_oof, teacher_bank=t_best,
                    teacher_safe_bank=t_best, use_async_ema=use_ema, gate_override_val=g_ovr,
                    seed=seed, need_final_model=need_m, compile_model=args.compile,
                )
                extra = (
                    run_stability_controls(res["model"], val_df, raw_dir, device, ema_bank=res.get("ema_bank"), use_legacy_crop=False, cache_dir=args.cache_dir, batch_size=args.batch_size, prewarm_workers=args.precache_workers)
                    if need_m else None
                )
                _record_result(arm_tag, seed, res, extra=extra)
                del res
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    if need_p2_spec:
        assert train_pa_store is not None and va_loader is not None and pos_w is not None
        for seed in args.spec_seeds:
            tr_loader = InMemoryPALoader(train_pa_store, batch_size=args.batch_size, shuffle=True, augment=True, device=device, seed=seed, pad_to_batch=(device.type == "cuda"))
            arm_spec = "M4_Full_5x_Specialist"
            if _already_done(arm_spec, seed):
                print(f"[SKIP] {arm_spec} seed={seed} already exists", flush=True)
                continue
            res_sp = _train_5x_specialists(
                arm_spec,
                lambda: PolarAcousticNet("convnext_tiny", 1, "specialist", True, use_pc_arp=True, use_az_q=True, use_safe_oof=False),
                tr_loader, va_loader, device, args.epochs, args.lr, pos_w, len(val_df), seed,
                partial_dir=spec_partial_dir, overwrite=args.overwrite, compile_model=args.compile,
            )
            _record_result(arm_spec, seed, res_sp)

    summary_list = sorted(existing_rows.values(), key=lambda x: (str(x["arm"]), int(x["seed"])))
    (out_dir / f"val_pilot_{args.pilot}_summary.json").write_text(json.dumps(summary_list, indent=2), encoding="utf-8")
    print(f"Saved Stage 2 Val Pilot summary -> {out_dir / f'val_pilot_{args.pilot}_summary.json'} ({len(summary_list)} rows)", flush=True)


if __name__ == "__main__":
    main()
