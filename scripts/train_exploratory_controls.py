#!/usr/bin/env python3
"""
Post-Hoc Mechanistic Cross-Scanner Diagnostic Controls (Colab NVIDIA L4 Runner)
===============================================================================
STRICT PROVENANCE RULE:
- NEVER modifies, overwrites, or deletes any existing file in
  `outputs/benchmark_suite/`, `outputs/primary_ablation/`, or `docs/`.
- Saves ALL outputs strictly into `outputs/exploratory_controls/`
  (with optional `--backup-dir` mirror to Google Drive for crash-safe sync).

Executes exactly TWO targeted, unconfounded 3-seed diagnostic controls
(seeds 0, 1, 2; 32 epochs; trained strictly on Oculo N=1,222 training split;
evaluated strictly zero-shot on ERDES 1,269 clips / 6,345 frames):

1. `C_HFlip` (Spatial ConvNeXt-Tiny on M_fan + Dual-Axis Flips):
   - Identical to frozen `E1_M0_Clean` in EVERY setting (ConvNeXt-Tiny, M_fan 512x512,
     sqrt-damped BCE capped at 3.5, AdamW lr=1e-4 / head 2.5e-4, batch_size=8,
     VFlip p=0.5, similarity warp +-10 deg / 0.92-1.08 / +-4% p=0.75, gamma 0.85-1.18 p=0.6,
     gain 0.85-1.15 p=0.6, speckle sigma=0.025 p=0.4, (Macro-AP, -BCE) selection,
     duplicate-clustered 3-fold OOF Platt calibration & F1/Youden threshold lock inside train.csv).
   - Changes ONLY ONE variable: enables horizontal flip (p=0.5).

2. `C_EffMfan` (Compact EfficientNet-B0 on M_fan + Dual-Axis Flips):
   - Identical to frozen `P1_EffNetB0_1x_LegacyCrop_BCE` in EVERY setting (EfficientNet-B0 3.60M,
     sqrt-damped BCE capped at 3.5, AdamW lr=1e-4 / head 2.5e-4, batch_size=8,
     HFlip p=0.5 + VFlip p=0.5 + gain 0.85-1.15 p=0.6, 32 epochs, seeds 0-2,
     duplicate-clustered 3-fold OOF Platt calibration & F1/Youden threshold lock inside train.csv).
   - Changes ONLY ONE variable: replaces fixed border cropping with deterministic M_fan 512x512.

Produces complete Benchmark-parity evaluation JSON (`posthoc_controls_complete_summary.json`),
locked calibrators (`posthoc_calibrators.json`), per-seed prediction archives (`.npz`),
paired nonparametric bootstrap contrasts (B=10,000, seed 20261117) against frozen `E1_M0_Clean`
and `P1_EffNetB0_1x_LegacyCrop_BCE`, and measured NVIDIA L4 B=1 / B=16 / VRAM / cold latency.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import beta as beta_dist
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_oculo_core import (  # noqa: E402
    SHORT_NAMES,
    InMemoryPALoader,
    InMemoryPAStore,
    _file_sha256,
    _set_seed,
    prewarm_pa_cache,
    save_key_fp16_checkpoint,
    train_and_eval_arm,
)
from scripts.train_benchmark_suite import (  # noqa: E402
    BackupMirror,
    _atomic_save_npz,
    _eval_model_on_erdes,
    _eval_model_on_loader,
    compute_test_dedup_masks,
    prepare_erdes_bundle,
)
from src.calibration_and_stress import CrossFittedCalibrator  # noqa: E402
from src.oof_safe_trainer import build_leakfree_train_oof_folds, dampen_pos_weights  # noqa: E402
from src.polar_acoustic_net import TARGET_5_COLS, PolarAcousticNet  # noqa: E402
from src.polar_acoustic import de_render_console_overlays, detect_sector_cone  # noqa: E402

N_BOOT = 10_000
BOOT_SEED = 20261117
CONTROL_ARMS = ("C_HFlip", "C_EffMfan")


class DualFlipSpatialPALoader:
    """
    Zero-copy GPU batch slicer over `InMemoryPAStore(include_polar=False)` supporting:
      - `mode="e1_hflip"`: EXACT `InMemoryPALoader` E1 Spatial augmentations + HFlip (p=0.5).
      - `mode="eff_mfan"`: EXACT `InMemoryLegacyLoader` augmentations (HFlip p=0.5, VFlip p=0.5,
        gain 0.85..1.15 p=0.6 masked inside M_fan) on deterministic M_fan 512x512 inputs.
    """

    def __init__(
        self,
        store: InMemoryPAStore,
        aug_mode: str = "e1_hflip",
        batch_size: int = 8,
        shuffle: bool = False,
        augment: bool = False,
        device: torch.device = torch.device("cpu"),
        seed: int = 42,
        indices: Optional[Sequence[int]] = None,
        pad_to_batch: bool = False,
    ):
        assert aug_mode in ("e1_hflip", "eff_mfan")
        self.store = store
        self.aug_mode = aug_mode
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

            if self.augment:
                bsz = len(row_idx)
                if self.aug_mode == "eff_mfan":
                    # EXACT Legacy EffNet-1x augmentations (HFlip p=0.5, VFlip p=0.5, Gain 0.85..1.15 p=0.6)
                    # applied identically to M_fan 512x512 inputs (masking exterior pixels to 0).
                    hf_cpu = torch.rand(bsz, generator=gen) < 0.5
                    if hf_cpu.any():
                        hf = hf_cpu.to(self.device)
                        bscan[hf] = torch.flip(bscan[hf], dims=[3])
                        m_fan[hf] = torch.flip(m_fan[hf], dims=[3])
                    vf_cpu = torch.rand(bsz, generator=gen) < 0.5
                    if vf_cpu.any():
                        vf = vf_cpu.to(self.device)
                        bscan[vf] = torch.flip(bscan[vf], dims=[2])
                        m_fan[vf] = torch.flip(m_fan[vf], dims=[2])
                    gf_cpu = torch.rand(bsz, generator=gen) < 0.6
                    if gf_cpu.any():
                        gf = gf_cpu.to(self.device)
                        gains = (0.85 + 0.30 * torch.rand((int(gf_cpu.sum().item()), 1, 1, 1), generator=gen)).to(self.device)
                        bscan[gf] = (bscan[gf] * gains).clamp(0.0, 1.0) * m_fan[gf]
                else:
                    # EXACT E1_M0_Clean augmentations + ONLY ONE CHANGE: HFlip p=0.5!
                    hf_cpu = torch.rand(bsz, generator=gen) < 0.5
                    if hf_cpu.any():
                        hf = hf_cpu.to(self.device)
                        bscan[hf] = torch.flip(bscan[hf], dims=[3])
                        m_fan[hf] = torch.flip(m_fan[hf], dims=[3])
                    vf_cpu = torch.rand(bsz, generator=gen) < 0.5
                    if vf_cpu.any():
                        vf = vf_cpu.to(self.device)
                        bscan[vf] = torch.flip(bscan[vf], dims=[2])
                        m_fan[vf] = torch.flip(m_fan[vf], dims=[2])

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
                        pack = torch.cat([bscan[wm] * m_w, m_w], dim=1)
                        grid_w = F.affine_grid(theta, pack.shape, align_corners=False)
                        warped = F.grid_sample(pack, grid_w, mode="bilinear", padding_mode="zeros", align_corners=False)
                        m_den = warped[:, 3:4]
                        m_new = (m_den > 0.5).float()
                        denom = m_den.clamp_min(1e-4)
                        bscan[wm] = torch.where(
                            m_new > 0.5, (warped[:, :3] / denom).clamp(0.0, 1.0), torch.zeros_like(bscan[wm])
                        )
                        m_fan[wm] = m_new

                    gm_cpu = torch.rand(bsz, generator=gen) < 0.6
                    if gm_cpu.any():
                        gm = gm_cpu.to(self.device)
                        gam = (0.85 + 0.33 * torch.rand((int(gm_cpu.sum().item()), 1, 1, 1), generator=gen)).to(self.device)
                        bscan[gm] = (bscan[gm].clamp_min(1e-6).pow(gam) * m_fan[gm]).clamp(0.0, 1.0)
                    gf_cpu = torch.rand(bsz, generator=gen) < 0.6
                    if gf_cpu.any():
                        gf = gf_cpu.to(self.device)
                        gains = (0.85 + 0.30 * torch.rand((int(gf_cpu.sum().item()), 1, 1, 1), generator=gen)).to(self.device)
                        bscan[gf] = (bscan[gf] * gains).clamp(0.0, 1.0) * m_fan[gf]
                    sp_cpu = torch.rand(bsz, generator=gen) < 0.4
                    if sp_cpu.any():
                        sp = sp_cpu.to(self.device)
                        n_s = int(sp_cpu.sum().item())
                        noise_b = (1.0 + 0.025 * torch.randn((n_s, 1, bscan.shape[2], bscan.shape[3]), generator=gen)).to(self.device)
                        bscan[sp] = (bscan[sp] * noise_b).clamp(0.0, 1.0) * m_fan[sp]

            bscan = (bscan - self._mean) / self._std
            if self.device.type == "cuda":
                bscan = bscan.contiguous(memory_format=torch.channels_last)
            yield {"bscan": bscan, "m_fan": m_fan, "labels": labels, "row_idx": row_idx}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _safe_logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p.astype(np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc))


def _clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return (round(lo, 4), round(hi, 4))


def _ece_10bin(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if np.any(m):
            ece += (m.sum() / n) * abs(float(p[m].mean()) - float(y[m].mean()))
    return float(ece)


def _van_calster_weak_cal(y: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    y = y.astype(np.float64)
    lp = _safe_logit(p)

    def nll_citl(params: np.ndarray) -> float:
        z = params[0] + lp
        return float(np.mean(np.logaddexp(0.0, z) - y * z))

    citl = float(minimize(nll_citl, x0=np.array([0.0]), method="BFGS").x[0])

    def nll_ab(params: np.ndarray) -> float:
        a, b = params[0], params[1]
        z = a + b * lp
        return float(np.mean(np.logaddexp(0.0, z) - y * z) + 1e-6 * (a * a + (b - 1.0) ** 2))

    res_ab = minimize(nll_ab, x0=np.array([citl, 1.0]), method="BFGS")
    return {
        "citl_intercept": round(citl, 4),
        "cal_intercept": round(float(res_ab.x[0]), 4),
        "cal_slope": round(float(res_ab.x[1]), 4),
        "mean_pred": round(float(np.mean(p)), 4),
        "obs_prev": round(float(np.mean(y)), 4),
    }


def _saerens_em(p_src: np.ndarray, pi_src: float, max_iter: int = 500, tol: float = 1e-7) -> Tuple[np.ndarray, float]:
    p_s = np.clip(p_src.astype(np.float64), 1e-6, 1.0 - 1e-6)
    pi_t = float(pi_src)
    for _ in range(max_iter):
        r1 = (pi_t / pi_src) * p_s
        r0 = ((1.0 - pi_t) / (1.0 - pi_src)) * (1.0 - p_s)
        p_new = r1 / np.clip(r1 + r0, 1e-12, None)
        pi_new = float(np.clip(p_new.mean(), 1e-6, 1.0 - 1e-6))
        if abs(pi_new - pi_t) < tol:
            pi_t = pi_new
            break
        pi_t = pi_new
    r1 = (pi_t / pi_src) * p_s
    r0 = ((1.0 - pi_t) / (1.0 - pi_src)) * (1.0 - p_s)
    return (r1 / np.clip(r1 + r0, 1e-12, None)), round(pi_t, 4)


def _fast_auroc_matrix(y_boot: np.ndarray, p_boot: np.ndarray) -> np.ndarray:
    n_b, n_s = y_boot.shape
    out = np.full(n_b, np.nan, dtype=np.float64)
    for st in range(0, n_b, 500):
        yb = y_boot[st : st + 500]
        pb = p_boot[st : st + 500]
        n_pos = yb.sum(axis=1)
        n_neg = n_s - n_pos
        valid = (n_pos > 0) & (n_neg > 0)
        if not np.any(valid):
            continue
        ranks = rankdata(pb[valid], method="average", axis=1)
        pos_rank_sum = (ranks * yb[valid]).sum(axis=1)
        np_v = n_pos[valid].astype(np.float64)
        nn_v = n_neg[valid].astype(np.float64)
        out[st : st + 500][valid] = (pos_rank_sum - np_v * (np_v + 1.0) / 2.0) / (np_v * nn_v)
    return out


def _paired_binary_boot(
    y: np.ndarray, p_a: np.ndarray, tau_a: float, p_b: np.ndarray, tau_b: float, boot_idx: np.ndarray
) -> Dict[str, object]:
    def _summarize(obs: float, arr: np.ndarray) -> Dict[str, object]:
        p_lo = float(np.mean(arr < 0.0) + 0.5 * np.mean(arr == 0.0))
        p_hi = float(np.mean(arr > 0.0) + 0.5 * np.mean(arr == 0.0))
        return {
            "obs_delta": round(obs, 4),
            "ci95": [round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4)],
            "two_sided_mid_p": round(min(1.0, 2.0 * min(p_lo, p_hi)), 6),
        }

    yb = y[boot_idx]
    au_a = _fast_auroc_matrix(yb, p_a[boot_idx])
    au_b = _fast_auroc_matrix(yb, p_b[boot_idx])
    va = (~np.isnan(au_a)) & (~np.isnan(au_b))
    obs_auc = float(roc_auc_score(y, p_a) - roc_auc_score(y, p_b))

    yha = (p_a >= tau_a).astype(np.int64)
    yhb = (p_b >= tau_b).astype(np.int64)
    obs_f1 = float(f1_score(y, yha, zero_division=0) - f1_score(y, yhb, zero_division=0))
    ya_b = yha[boot_idx]
    yb_b = yhb[boot_idx]

    def _mat_f1(y_m: np.ndarray, yh_m: np.ndarray) -> np.ndarray:
        tp = ((yh_m == 1) & (y_m == 1)).sum(axis=1).astype(np.float64)
        fp = ((yh_m == 1) & (y_m == 0)).sum(axis=1).astype(np.float64)
        fn = ((yh_m == 0) & (y_m == 1)).sum(axis=1).astype(np.float64)
        den = 2.0 * tp + fp + fn
        return np.where(den > 0, (2.0 * tp) / np.where(den > 0, den, 1.0), 0.0)

    f1_diff = _mat_f1(yb, ya_b) - _mat_f1(yb, yb_b)
    return {
        "delta_auroc": _summarize(obs_auc, au_a[va] - au_b[va]),
        "delta_f1_tau": _summarize(obs_f1, f1_diff),
        "delta_map_obs": round(float(average_precision_score(y, p_a) - average_precision_score(y, p_b)), 4),
    }


def _eval_oculo_subset(
    y: np.ndarray,
    ens_cal_p: np.ndarray,
    ens_raw_p: np.ndarray,
    taus: np.ndarray,
    boot_idx: np.ndarray,
) -> Dict[str, object]:
    n_cls = y.shape[1]
    yhat_tau = (ens_cal_p >= taus[None, :]).astype(np.int64)
    yhat_c50 = (ens_cal_p >= 0.5).astype(np.int64)
    yhat_r50 = (ens_raw_p >= 0.5).astype(np.int64)

    f1_tau = float(np.mean([f1_score(y[:, k], yhat_tau[:, k], zero_division=0) for k in range(n_cls)]))
    f1_c50 = float(np.mean([f1_score(y[:, k], yhat_c50[:, k], zero_division=0) for k in range(n_cls)]))
    f1_r50 = float(np.mean([f1_score(y[:, k], yhat_r50[:, k], zero_division=0) for k in range(n_cls)]))
    auc_m = float(np.mean([roc_auc_score(y[:, k], ens_cal_p[:, k]) for k in range(n_cls)]))
    ap_m = float(np.mean([average_precision_score(y[:, k], ens_cal_p[:, k]) for k in range(n_cls)]))
    ece_m = float(np.mean([_ece_10bin(y[:, k], ens_cal_p[:, k]) for k in range(n_cls)]))
    brier_m = float(np.mean([float(np.mean((ens_cal_p[:, k] - y[:, k]) ** 2)) for k in range(n_cls)]))

    isome_mask = (y[:, 2] == 1) & (y[:, 3] == 0)
    rd_fpr_isome = float(yhat_tau[isome_mask, 3].mean()) if isome_mask.any() else 0.0
    rd_fpr_isome_50 = float(yhat_c50[isome_mask, 3].mean()) if isome_mask.any() else 0.0

    # Bootstrap 95% CIs on locked F1 and Macro-AUROC
    f1_mat = np.zeros((boot_idx.shape[0], n_cls), dtype=np.float64)
    auc_mat = np.zeros((boot_idx.shape[0], n_cls), dtype=np.float64)
    for k in range(n_cls):
        yb = y[:, k][boot_idx]
        yhb = yhat_tau[:, k][boot_idx]
        tp = ((yhb == 1) & (yb == 1)).sum(axis=1).astype(np.float64)
        fp = ((yhb == 1) & (yb == 0)).sum(axis=1).astype(np.float64)
        fn = ((yhb == 0) & (yb == 1)).sum(axis=1).astype(np.float64)
        den = 2.0 * tp + fp + fn
        f1_mat[:, k] = np.where(den > 0, (2.0 * tp) / np.where(den > 0, den, 1.0), 0.0)
        auc_mat[:, k] = _fast_auroc_matrix(yb, ens_cal_p[:, k][boot_idx])
    mf1_b = f1_mat.mean(axis=1)
    v_auc = ~np.any(np.isnan(auc_mat), axis=1)
    mauc_b = auc_mat[v_auc].mean(axis=1)

    per_class = {}
    for k, cname in enumerate(SHORT_NAMES):
        yt, yh, yp = y[:, k], yhat_tau[:, k], ens_cal_p[:, k]
        tp = int(((yh == 1) & (yt == 1)).sum())
        fp = int(((yh == 1) & (yt == 0)).sum())
        fn = int(((yh == 0) & (yt == 1)).sum())
        tn = int(((yh == 0) & (yt == 0)).sum())
        per_class[cname] = {
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "sens": round(tp / max(1, tp + fn), 4),
            "sens_cp_ci95": list(_clopper_pearson_ci(tp, tp + fn)),
            "spec": round(tn / max(1, tn + fp), 4),
            "spec_cp_ci95": list(_clopper_pearson_ci(tn, tn + fp)),
            "ppv": round(tp / max(1, tp + fp), 4),
            "ppv_cp_ci95": list(_clopper_pearson_ci(tp, tp + fp)),
            "npv": round(tn / max(1, tn + fn), 4),
            "npv_cp_ci95": list(_clopper_pearson_ci(tn, tn + fn)),
            "f1": round(float(f1_score(yt, yh, zero_division=0)), 4),
            "auroc": round(float(roc_auc_score(yt, yp)), 4),
            "ap": round(float(average_precision_score(yt, yp)), 4),
        }

    return {
        "n_eval": int(len(y)),
        "macro_f1_locked": round(f1_tau, 4),
        "macro_f1_locked_ci95": [round(float(np.percentile(mf1_b, 2.5)), 4), round(float(np.percentile(mf1_b, 97.5)), 4)],
        "macro_f1_cal_05": round(f1_c50, 4),
        "macro_f1_raw_05": round(f1_r50, 4),
        "macro_auroc": round(auc_m, 4),
        "macro_auroc_ci95": [round(float(np.percentile(mauc_b, 2.5)), 4), round(float(np.percentile(mauc_b, 97.5)), 4)],
        "macro_map": round(ap_m, 4),
        "macro_ece": round(ece_m, 4),
        "macro_brier": round(brier_m, 4),
        "rd_fpr_isome": round(rd_fpr_isome, 4),
        "rd_fpr_isome_count": f"{int(yhat_tau[isome_mask, 3].sum())}/{int(isome_mask.sum())}",
        "rd_fpr_isome_05": round(rd_fpr_isome_50, 4),
        "rd_weak_cal": _van_calster_weak_cal(y[:, 3], ens_cal_p[:, 3]),
        "per_class": per_class,
    }


def _eval_binary_erdes(
    y: np.ndarray, p: np.ndarray, tau: float, boot_idx: np.ndarray, pi_src: float = 139.0 / 1222.0
) -> Dict[str, object]:
    yhat = (p >= tau).astype(np.int64)
    yhat50 = (p >= 0.5).astype(np.int64)
    tp = int(((yhat == 1) & (y == 1)).sum())
    fp = int(((yhat == 1) & (y == 0)).sum())
    fn = int(((yhat == 0) & (y == 1)).sum())
    tn = int(((yhat == 0) & (y == 0)).sum())

    aucs = _fast_auroc_matrix(y[boot_idx], p[boot_idx])
    aucs = aucs[~np.isnan(aucs)]

    p_em, pi_em = _saerens_em(p, pi_src=pi_src)
    return {
        "n_clips": int(len(y)),
        "n_pos": int(y.sum()),
        "auroc": round(float(roc_auc_score(y, p)), 4),
        "auroc_ci95": [round(float(np.percentile(aucs, 2.5)), 4), round(float(np.percentile(aucs, 97.5)), 4)],
        "map": round(float(average_precision_score(y, p)), 4),
        "ece": round(_ece_10bin(y, p), 4),
        "brier": round(float(np.mean((p - y) ** 2)), 4),
        "tau_rd": round(float(tau), 4),
        "f1_tau": round(float(f1_score(y, yhat, zero_division=0)), 4),
        "f1_05": round(float(f1_score(y, yhat50, zero_division=0)), 4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "sens": round(tp / max(1, tp + fn), 4),
        "sens_cp_ci95": list(_clopper_pearson_ci(tp, tp + fn)),
        "spec": round(tn / max(1, tn + fp), 4),
        "spec_cp_ci95": list(_clopper_pearson_ci(tn, tn + fp)),
        "weak_cal": _van_calster_weak_cal(y, p),
        "saerens_em": {
            "pi_hat": pi_em,
            "ece": round(_ece_10bin(y, p_em), 4),
            "brier": round(float(np.mean((p_em - y) ** 2)), 4),
            "f1_05": round(float(f1_score(y, (p_em >= 0.5).astype(int), zero_division=0)), 4),
            "f1_tau": round(float(f1_score(y, (p_em >= tau).astype(int), zero_division=0)), 4),
        },
    }


def _benchmark_gpu_latency(model: nn.Module, device: torch.device, cpu_mfan_ms: float) -> Dict[str, object]:
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    out: Dict[str, object] = {"params": int(n_params), "params_m": round(n_params / 1e6, 2)}
    if device.type != "cuda":
        out["note"] = "CPU run; GPU latency skipped"
        return out

    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    for bsz, n_it in ((1, 60), (16, 30)):
        x = torch.randn((bsz, 3, 512, 512), device=device).contiguous(memory_format=torch.channels_last)
        mf = torch.ones((bsz, 1, 512, 512), device=device)
        torch.cuda.reset_peak_memory_stats(device)
        with torch.no_grad():
            for _ in range(10):
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    _ = model(x, m_fan=mf)
            torch.cuda.synchronize()
            times_ms = []
            for _ in range(n_it):
                st = torch.cuda.Event(enable_timing=True)
                ed = torch.cuda.Event(enable_timing=True)
                st.record()
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    _ = model(x, m_fan=mf)
                ed.record()
                torch.cuda.synchronize()
                times_ms.append(float(st.elapsed_time(ed)))
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        out[f"b{bsz}_mean_ms"] = round(float(np.mean(times_ms)), 3)
        out[f"b{bsz}_p50_ms"] = round(float(np.median(times_ms)), 3)
        out[f"b{bsz}_p95_ms"] = round(float(np.percentile(times_ms, 95)), 3)
        out[f"b{bsz}_peak_vram_mb"] = round(peak_mb, 2)
        if bsz == 1:
            out["cold_b1_wall_ms"] = round(cpu_mfan_ms + float(np.mean(times_ms)), 2)
    return out


def _measure_cpu_mfan_prep_ms(raw_dir: Path, img_ids: Sequence[int], n_sample: int = 50) -> float:
    cv2.setNumThreads(1)
    times = []
    for iid in list(img_ids)[:n_sample]:
        p = raw_dir / f"{int(iid)}.png"
        t0 = time.perf_counter()
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        g_clean, _ = de_render_console_overlays(rgb)
        det = detect_sector_cone(g_clean)
        _ = cv2.resize(g_clean, (512, 512), interpolation=cv2.INTER_AREA)
        _ = cv2.resize(det["m_fan"].astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST)
        times.append((time.perf_counter() - t0) * 1000.0)
    return round(float(np.mean(times)), 2)


def _fit_control_oof_calibrator(
    arm_tag: str,
    aug_mode: str,
    backbone: str,
    train_store: InMemoryPAStore,
    train_csv: Path,
    raw_dir: Path,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    pos_w: torch.Tensor,
    cal_json_path: Path,
    mirror: BackupMirror,
    pretrained: bool = True,
) -> CrossFittedCalibrator:
    existing = json.loads(cal_json_path.read_text(encoding="utf-8")) if cal_json_path.exists() else {}
    if arm_tag in existing:
        print(f"[CAL SKIP] Loaded locked OOF calibrator for {arm_tag}", flush=True)
        return CrossFittedCalibrator.from_frozen_dict(existing[arm_tag])

    fold_ids, fold_rep = build_leakfree_train_oof_folds(train_csv, raw_dir, n_splits=3, seed=42)
    assert fold_rep["cross_fold_duplicate_pairs"] == 0
    y_tr = train_store.df[TARGET_5_COLS].to_numpy(dtype=np.float32)
    oof_logits = np.zeros((len(train_store), len(TARGET_5_COLS)), dtype=np.float32)

    for f in range(3):
        tr_idx = np.where(fold_ids != f)[0].tolist()
        ho_idx = np.where(fold_ids == f)[0].tolist()
        tr_loader = DualFlipSpatialPALoader(
            train_store, aug_mode=aug_mode, batch_size=batch_size, shuffle=True, augment=True,
            device=device, seed=300 + f, indices=tr_idx, pad_to_batch=(device.type == "cuda"),
        )
        ho_loader = DualFlipSpatialPALoader(
            train_store, aug_mode=aug_mode, batch_size=batch_size, shuffle=False, augment=False,
            device=device, seed=0, indices=ho_idx, pad_to_batch=False,
        )
        _set_seed(300 + f)
        model = PolarAcousticNet(backbone, 5, "joint", pretrained, use_pc_arp=False, use_az_q=False, use_safe_oof=False)
        res_f = train_and_eval_arm(
            f"{arm_tag}_calF{f}", model, tr_loader, ho_loader, device,
            epochs=epochs, lr=lr, loss_mode="bce_pw", pos_weight=pos_w,
            seed=300 + f, need_final_model=False, selection_metric="ap_bce",
        )
        oof_logits[ho_idx] = np.asarray(res_f["val_logits"], dtype=np.float32)
        del model, res_f
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    cal = CrossFittedCalibrator(class_names=SHORT_NAMES).fit_oof(oof_logits, y_tr)
    existing[arm_tag] = cal.to_frozen_dict()
    cal_json_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    mirror.mirror_file(cal_json_path)
    print(f"[CAL LOCKED] {arm_tag}: tau_f1={existing[arm_tag]['tau_f1']}", flush=True)
    return cal


def _load_frozen_benchmark_arm(arm: str, seeds: Sequence[int], s3_dir: Path, cal_entry: Dict[str, object]) -> Dict[str, object]:
    ck = s3_dir / "checkpoints"
    a_sc = np.asarray(cal_entry["a_scales"], dtype=np.float64)
    b_bi = np.asarray(cal_entry["b_biases"], dtype=np.float64)
    taus = np.asarray(cal_entry["tau_f1"], dtype=np.float64)

    oc_probs, er_clip_probs = [], []
    y_oc = None
    er_meta = None
    for s in seeds:
        zt = np.load(ck / f"{arm}_seed{s}_test_preds.npz", allow_pickle=True)
        oc_probs.append(_sigmoid(zt["logits"].astype(np.float64) * a_sc[None, :] + b_bi[None, :]))
        if y_oc is None:
            y_oc = zt["labels"].astype(np.int64)
        ze = np.load(ck / f"{arm}_seed{s}_erdes_preds.npz", allow_pickle=True)
        fl = ze["frame_logits"]
        rd_lg = (fl if fl.ndim == 1 else fl[:, 3]).astype(np.float64)
        rd_p = _sigmoid(rd_lg * float(a_sc[3]) + float(b_bi[3]))
        slices = ze["clip_slices"]
        er_clip_probs.append(np.array([rd_p[st:en].mean() for st, en in slices], dtype=np.float64))
        if er_meta is None:
            er_meta = {
                "ordered_paths": [str(p) for p in ze["ordered_paths"].tolist()],
                "nonrd_idx": ze["nonrd_idx"].astype(np.int64),
                "nonrd_y": ze["nonrd_y"].astype(np.int64),
                "pvd_idx": ze["pvd_idx"].astype(np.int64),
                "pvd_y": ze["pvd_y"].astype(np.int64),
            }
    return {
        "oculo_cal_probs": np.mean(oc_probs, axis=0),
        "oculo_labels": y_oc,
        "taus": taus,
        "erdes_clip_probs": np.mean(er_clip_probs, axis=0),
        "tau_rd": float(taus[3]),
        **er_meta,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Post-hoc 3-seed cross-scanner controls (C_HFlip & C_EffMfan)")
    parser.add_argument("--train-csv", type=str, default=str(ROOT / "splits" / "train.csv"))
    parser.add_argument("--val-csv", type=str, default=str(ROOT / "splits" / "val.csv"))
    parser.add_argument("--test-csv", type=str, default=str(ROOT / "splits" / "test.csv"))
    parser.add_argument("--raw-img-dir", type=str, default=str(ROOT / "data" / "raw_hf" / "images"))
    parser.add_argument("--erdes-dir", type=str, required=True, help="Path to ERDES dataset directory")
    parser.add_argument("--cache-dir", type=str, default=str(ROOT / ".cache" / "polar_acoustic_512"))
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "outputs/exploratory_controls"))
    parser.add_argument("--backup-dir", type=str, default="", help="Optional persistent Drive mirror folder")
    parser.add_argument("--frozen-benchmark-dir", type=str, default=str(ROOT / "outputs/benchmark_suite"))
    parser.add_argument("--frozen-primary-ablation-cal", type=str, default=str(ROOT / "configs" / "calibrators_primary.json"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--precache-workers", type=int, default=max(2, min(8, (os.cpu_count() or 4) - 2)))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    mirror = BackupMirror(out_dir, Path(args.backup_dir) if args.backup_dir else None)
    n_restored = mirror.restore_if_missing()
    if n_restored:
        print(f"[BACKUP RESTORE] Restored {n_restored} files from {args.backup_dir}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_info = {"device": str(device), "platform": platform.platform(), "python": platform.python_version(), "torch": torch.__version__}
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        gpu_info["gpu_name"] = torch.cuda.get_device_name(0)
        gpu_info["vram_total_gb"] = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
        gpu_info["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
        try:
            gpu_info["nvidia_smi"] = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                text=True,
            ).strip()
        except Exception:
            pass
    print("[HARDWARE]", json.dumps(gpu_info), flush=True)

    train_csv, val_csv, test_csv = Path(args.train_csv), Path(args.val_csv), Path(args.test_csv)
    raw_dir = Path(args.raw_img_dir)
    cache_dir = Path(args.cache_dir)

    prewarm_pa_cache([train_csv, val_csv], raw_dir, cache_dir, workers=args.precache_workers, out_size=512)
    tr_store = InMemoryPAStore(train_csv, raw_dir, cache_dir=cache_dir, out_size=512, include_polar=False, workers=args.precache_workers, storage_device=device)
    va_store = InMemoryPAStore(val_csv, raw_dir, cache_dir=cache_dir, out_size=512, include_polar=False, workers=args.precache_workers, storage_device=device)
    te_store = InMemoryPAStore(test_csv, raw_dir, cache_dir=cache_dir, out_size=512, include_polar=False, workers=args.precache_workers, storage_device=device, allow_confirmatory_test=True)
    pos_w = dampen_pos_weights(tr_store.get_pos_weights())
    va_loader = InMemoryPALoader(va_store, batch_size=args.batch_size, shuffle=False, augment=False, device=device, seed=0, pad_to_batch=False)
    te_loader = InMemoryPALoader(te_store, batch_size=args.batch_size, shuffle=False, augment=False, device=device, seed=0, pad_to_batch=False)

    exact_dedup_mask, phash6_dedup_mask = compute_test_dedup_masks(train_csv, val_csv, test_csv, raw_dir)
    val_ids = pd.read_csv(val_csv)["image_id"].astype(int).to_numpy()
    test_ids = pd.read_csv(test_csv)["image_id"].astype(int).to_numpy()

    erdes_bundle = prepare_erdes_bundle(
        Path(args.erdes_dir), cache_dir=cache_dir / "erdes_s512",
        out_size=512, n_r=256, n_theta=128, workers=min(4, args.precache_workers), chunk_size=32,
    )
    print(f"[ERDES READY] clips={len(erdes_bundle['ordered_paths'])} nonrd={len(erdes_bundle['nonrd_y'])} pvd={len(erdes_bundle['pvd_y'])}", flush=True)

    cpu_mfan_ms = _measure_cpu_mfan_prep_ms(raw_dir, test_ids, n_sample=50)
    print(f"[CPU M_fan PREP (polar-free, 50 scans)] {cpu_mfan_ms:.2f} ms", flush=True)

    control_specs = {
        "C_HFlip": {"backbone": "convnext_tiny", "aug_mode": "e1_hflip"},
        "C_EffMfan": {"backbone": "efficientnet_b0", "aug_mode": "eff_mfan"},
    }
    cal_json_path = out_dir / "posthoc_calibrators.json"
    calibrators: Dict[str, CrossFittedCalibrator] = {}
    latency_report: Dict[str, object] = {"cpu_mfan_prep_ms": cpu_mfan_ms}
    pretrained = not args.no_pretrained

    for arm_tag in CONTROL_ARMS:
        sp = control_specs[arm_tag]
        cal_obj = _fit_control_oof_calibrator(
            arm_tag, sp["aug_mode"], sp["backbone"], tr_store, train_csv, raw_dir, device,
            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, pos_w=pos_w,
            cal_json_path=cal_json_path, mirror=mirror, pretrained=pretrained,
        )
        calibrators[arm_tag] = cal_obj

        # Benchmark L4 latency once per control arm
        bench_m = PolarAcousticNet(sp["backbone"], 5, "joint", False, use_pc_arp=False, use_az_q=False, use_safe_oof=False).to(device)
        if device.type == "cuda":
            bench_m = bench_m.to(memory_format=torch.channels_last)
        latency_report[arm_tag] = _benchmark_gpu_latency(bench_m, device, cpu_mfan_ms)
        del bench_m
        if device.type == "cuda":
            torch.cuda.empty_cache()

        for seed in args.seeds:
            v_npz = ckpt_dir / f"{arm_tag}_seed{seed}_val_preds.npz"
            t_npz = ckpt_dir / f"{arm_tag}_seed{seed}_test_preds.npz"
            e_npz = ckpt_dir / f"{arm_tag}_seed{seed}_erdes_preds.npz"
            if (not args.overwrite) and v_npz.exists() and t_npz.exists() and e_npz.exists():
                print(f"[SKIP] {arm_tag} seed={seed} already complete", flush=True)
                continue

            _set_seed(seed)
            tr_loader = DualFlipSpatialPALoader(
                tr_store, aug_mode=sp["aug_mode"], batch_size=args.batch_size,
                shuffle=True, augment=True, device=device, seed=seed, pad_to_batch=(device.type == "cuda"),
            )
            model = PolarAcousticNet(sp["backbone"], 5, "joint", pretrained, use_pc_arp=False, use_az_q=False, use_safe_oof=False)
            res = train_and_eval_arm(
                arm_tag, model, tr_loader, va_loader, device,
                epochs=args.epochs, lr=args.lr, loss_mode="bce_pw", pos_weight=pos_w,
                seed=seed, need_final_model=True, selection_metric="ap_bce",
            )
            m_final = res["model"]
            assert m_final is not None
            t_lg, t_lb = _eval_model_on_loader(m_final, te_loader, device)
            e_lg = _eval_model_on_erdes(m_final, erdes_bundle, device, batch_size=args.batch_size, is_legacy=False)

            _atomic_save_npz(v_npz, logits=np.asarray(res["val_logits"], dtype=np.float32), labels=np.asarray(res["val_labels"], dtype=np.float32), image_ids=val_ids)
            _atomic_save_npz(t_npz, logits=t_lg.astype(np.float32), labels=t_lb.astype(np.float32), image_ids=test_ids, exact_dedup_mask=exact_dedup_mask, phash6_dedup_mask=phash6_dedup_mask)
            _atomic_save_npz(
                e_npz, frame_logits=e_lg.astype(np.float32), clip_slices=erdes_bundle["clip_slices"],
                ordered_paths=erdes_bundle["ordered_paths"], nonrd_idx=erdes_bundle["nonrd_idx"],
                nonrd_y=erdes_bundle["nonrd_y"], pvd_idx=erdes_bundle["pvd_idx"], pvd_y=erdes_bundle["pvd_y"],
            )
            fp16_pt = ckpt_dir / f"{arm_tag}_seed{seed}_fp16.pt"
            save_key_fp16_checkpoint(fp16_pt, arm_tag, m_final, None, seed)  # type: ignore[arg-type]
            for f_out in (v_npz, t_npz, e_npz, fp16_pt):
                mirror.mirror_file(f_out)

            print(f"[DONE] {arm_tag} seed={seed} elapsed={res['elapsed_s']}s", flush=True)
            del model, m_final, res
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # =========================================================================
    # COMPLETE STAGE-3-PARITY EVALUATION & PAIRED BOOTSTRAP CONTRASTS
    # =========================================================================
    cal_all = json.loads(cal_json_path.read_text(encoding="utf-8"))
    rng = np.random.default_rng(BOOT_SEED)
    oc_boot_245 = rng.integers(0, len(test_ids), size=(N_BOOT, len(test_ids)))
    oc_boot_238 = rng.integers(0, int(exact_dedup_mask.sum()), size=(N_BOOT, int(exact_dedup_mask.sum())))
    nr_boot = rng.integers(0, len(erdes_bundle["nonrd_y"]), size=(N_BOOT, len(erdes_bundle["nonrd_y"])))
    pvd_boot = rng.integers(0, len(erdes_bundle["pvd_y"]), size=(N_BOOT, len(erdes_bundle["pvd_y"])))

    shared_set = set(erdes_bundle["nonrd_idx"].tolist()) & set(erdes_bundle["pvd_idx"].tolist())
    keep_disj = np.array([int(i) not in shared_set for i in erdes_bundle["pvd_idx"]], dtype=bool)
    disj_idx = erdes_bundle["pvd_idx"][keep_disj]
    disj_y = erdes_bundle["pvd_y"][keep_disj]
    disj_boot = rng.integers(0, len(disj_y), size=(N_BOOT, len(disj_y)))

    subcats = np.array([str(p).replace("\\", "/").split("/")[-2] for p in erdes_bundle["ordered_paths"].tolist()])
    neg_mask = np.isin(subcats, ["Normal", "Posterior_Vitreous_Detachment"])
    pvd_neg_mask = subcats == "Posterior_Vitreous_Detachment"

    arm_summaries: Dict[str, object] = {}
    ctrl_cache: Dict[str, Dict[str, object]] = {}

    for arm_tag in CONTROL_ARMS:
        c = cal_all[arm_tag]
        a_sc = np.asarray(c["a_scales"], dtype=np.float64)
        b_bi = np.asarray(c["b_biases"], dtype=np.float64)
        taus = np.asarray(c["tau_f1"], dtype=np.float64)

        oc_cal_seeds, oc_raw_seeds, er_clip_seeds = [], [], []
        seed_f1s, seed_aucs, seed_maps, seed_isomes = [], [], [], []
        er_nr_seed_aucs, er_pvd_seed_aucs = [], []
        y_oc = None

        for s in args.seeds:
            zt = np.load(ckpt_dir / f"{arm_tag}_seed{s}_test_preds.npz", allow_pickle=True)
            lg = zt["logits"].astype(np.float64)
            y_oc = zt["labels"].astype(np.int64)
            p_cal = _sigmoid(lg * a_sc[None, :] + b_bi[None, :])
            p_raw = _sigmoid(lg)
            oc_cal_seeds.append(p_cal)
            oc_raw_seeds.append(p_raw)

            yh = (p_cal >= taus[None, :]).astype(np.int64)
            seed_f1s.append(float(np.mean([f1_score(y_oc[:, k], yh[:, k], zero_division=0) for k in range(5)])))
            seed_aucs.append(float(np.mean([roc_auc_score(y_oc[:, k], p_cal[:, k]) for k in range(5)])))
            seed_maps.append(float(np.mean([average_precision_score(y_oc[:, k], p_cal[:, k]) for k in range(5)])))
            im = (y_oc[:, 2] == 1) & (y_oc[:, 3] == 0)
            seed_isomes.append(float(yh[im, 3].mean()))

            ze = np.load(ckpt_dir / f"{arm_tag}_seed{s}_erdes_preds.npz", allow_pickle=True)
            rd_p = _sigmoid(ze["frame_logits"][:, 3].astype(np.float64) * float(a_sc[3]) + float(b_bi[3]))
            cp = np.array([rd_p[st:en].mean() for st, en in ze["clip_slices"]], dtype=np.float64)
            er_clip_seeds.append(cp)
            er_nr_seed_aucs.append(float(roc_auc_score(erdes_bundle["nonrd_y"], cp[erdes_bundle["nonrd_idx"]])))
            er_pvd_seed_aucs.append(float(roc_auc_score(erdes_bundle["pvd_y"], cp[erdes_bundle["pvd_idx"]])))

        ens_cal = np.mean(oc_cal_seeds, axis=0)
        ens_raw = np.mean(oc_raw_seeds, axis=0)
        ens_erdes = np.mean(er_clip_seeds, axis=0)
        ctrl_cache[arm_tag] = {
            "oculo_cal_probs": ens_cal,
            "oculo_labels": y_oc,
            "taus": taus,
            "erdes_clip_probs": ens_erdes,
            "tau_rd": float(taus[3]),
        }

        subtypes_all, subtypes_pvd = {}, {}
        for sub in ("TD", "Bilateral", "ND"):
            pm = subcats == sub
            ia = np.where(pm | neg_mask)[0]
            ip = np.where(pm | pvd_neg_mask)[0]
            subtypes_all[sub] = round(float(roc_auc_score((subcats[ia] == sub).astype(int), ens_erdes[ia])), 4)
            subtypes_pvd[sub] = round(float(roc_auc_score((subcats[ip] == sub).astype(int), ens_erdes[ip])), 4)

        arm_summaries[arm_tag] = {
            "seeds": list(args.seeds),
            "calibrator": c,
            "seed_dispersion": {
                "oculo_f1_mean": round(float(np.mean(seed_f1s)), 4),
                "oculo_f1_sd": round(float(np.std(seed_f1s, ddof=1)), 4),
                "oculo_f1_range": [round(min(seed_f1s), 4), round(max(seed_f1s), 4)],
                "oculo_auroc_mean": round(float(np.mean(seed_aucs)), 4),
                "oculo_auroc_sd": round(float(np.std(seed_aucs, ddof=1)), 4),
                "oculo_isome_mean": round(float(np.mean(seed_isomes)), 4),
                "oculo_isome_sd": round(float(np.std(seed_isomes, ddof=1)), 4),
                "erdes_nr_auroc_mean": round(float(np.mean(er_nr_seed_aucs)), 4),
                "erdes_nr_auroc_sd": round(float(np.std(er_nr_seed_aucs, ddof=1)), 4),
                "erdes_pvd_auroc_mean": round(float(np.mean(er_pvd_seed_aucs)), 4),
                "erdes_pvd_auroc_sd": round(float(np.std(er_pvd_seed_aucs, ddof=1)), 4),
            },
            "oculo_official_245": _eval_oculo_subset(y_oc, ens_cal, ens_raw, taus, oc_boot_245),
            "oculo_exact_dedup_238": _eval_oculo_subset(
                y_oc[exact_dedup_mask], ens_cal[exact_dedup_mask], ens_raw[exact_dedup_mask], taus, oc_boot_238
            ),
            "erdes_nonrd_1077": _eval_binary_erdes(
                erdes_bundle["nonrd_y"], ens_erdes[erdes_bundle["nonrd_idx"]], float(taus[3]), nr_boot
            ),
            "erdes_pvd_230": _eval_binary_erdes(
                erdes_bundle["pvd_y"], ens_erdes[erdes_bundle["pvd_idx"]], float(taus[3]), pvd_boot
            ),
            "erdes_disjoint_pvd_192": _eval_binary_erdes(disj_y, ens_erdes[disj_idx], float(taus[3]), disj_boot),
            "erdes_subtypes": {"vs_all_non_rd": subtypes_all, "vs_pvd_only": subtypes_pvd},
        }

    # Paired bootstrap contrasts vs frozen E1_M0_Clean and P1_EffNetB0_1x_LegacyCrop_BCE (strictly read-only!)
    contrasts: Dict[str, object] = {}
    s3_dir = Path(args.frozen_benchmark_dir)
    cal_pa_p = Path(args.frozen_primary_ablation_cal)
    cal_ex_p = s3_dir / "benchmark_extra_calibrators.json"
    if (s3_dir / "checkpoints" / "E1_M0_Clean_seed0_erdes_preds.npz").exists() and cal_pa_p.exists() and cal_ex_p.exists():
        cals_frozen = {
            **json.loads(cal_pa_p.read_text(encoding="utf-8")),
            **json.loads(cal_ex_p.read_text(encoding="utf-8")),
        }
        ref_e1 = _load_frozen_benchmark_arm("E1_M0_Clean", [0, 1, 2, 3, 4], s3_dir, cals_frozen["E1_M0_Clean"])
        ref_eff = _load_frozen_benchmark_arm("P1_EffNetB0_1x_LegacyCrop_BCE", [0, 1, 2], s3_dir, cals_frozen["P1_EffNetB0_1x_LegacyCrop_BCE"])
        # Verify identical ERDES clip ordering before pairing
        assert ref_e1["ordered_paths"] == erdes_bundle["ordered_paths"].tolist()
        assert ref_eff["ordered_paths"] == erdes_bundle["ordered_paths"].tolist()

        pairs = [
            ("C_HFlip_minus_E1_Spatial", ctrl_cache["C_HFlip"], ref_e1),
            ("C_EffMfan_minus_Legacy_EffNet1x", ctrl_cache["C_EffMfan"], ref_eff),
            ("C_EffMfan_minus_C_HFlip", ctrl_cache["C_EffMfan"], ctrl_cache["C_HFlip"]),
        ]
        for cname, a_d, b_d in pairs:
            contrasts[cname] = {
                "erdes_nonrd_1077": _paired_binary_boot(
                    erdes_bundle["nonrd_y"],
                    a_d["erdes_clip_probs"][erdes_bundle["nonrd_idx"]], a_d["tau_rd"],
                    b_d["erdes_clip_probs"][erdes_bundle["nonrd_idx"]], b_d["tau_rd"],
                    nr_boot,
                ),
                "erdes_pvd_230": _paired_binary_boot(
                    erdes_bundle["pvd_y"],
                    a_d["erdes_clip_probs"][erdes_bundle["pvd_idx"]], a_d["tau_rd"],
                    b_d["erdes_clip_probs"][erdes_bundle["pvd_idx"]], b_d["tau_rd"],
                    pvd_boot,
                ),
                "erdes_disjoint_192": _paired_binary_boot(
                    disj_y,
                    a_d["erdes_clip_probs"][disj_idx], a_d["tau_rd"],
                    b_d["erdes_clip_probs"][disj_idx], b_d["tau_rd"],
                    disj_boot,
                ),
            }
    else:
        contrasts["note"] = "Frozen Benchmark checkpoints not present at runtime; compute paired contrasts locally after pulling NPZs."

    # SHA-256 provenance manifest for every output NPZ
    sha_manifest = {
        p.name: _file_sha256(p)
        for p in sorted(ckpt_dir.glob("*.npz"))
    }
    summary = {
        "provenance": "Post-hoc mechanistic cross-scanner controls (trained strictly on Oculo train.csv N=1,222; zero holdout/ERDES exposure)",
        "boot_seed": BOOT_SEED,
        "n_boot": N_BOOT,
        "hardware": gpu_info,
        "latency": latency_report,
        "arms": arm_summaries,
        "paired_contrasts": contrasts,
        "artifact_sha256": sha_manifest,
    }
    sum_path = out_dir / "posthoc_controls_complete_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    mirror.mirror_file(sum_path)
    print(f"\n[COMPLETE] Summary written to {sum_path}", flush=True)


if __name__ == "__main__":
    main()
