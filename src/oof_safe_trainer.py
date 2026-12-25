"""
Leak-Free 3-Fold OOF Benefit Supervision & Synchronized Polar-Cartesian Dataset
(`src/oof_safe_trainer.py`)
=============================================================================
Implements:
1. `build_leakfree_train_oof_folds`: Groups exact SHA-256 image duplicate
   clusters strictly inside `splits/train.csv` (`N = 1,222`) into `F = 3`
   multi-label stratified folds with zero duplicate leakage and zero access
   to `val.csv` or `test.csv`.
2. `compute_oof_benefit_targets`: Converts out-of-fold private (`u_oof`) and
   unrestricted (`v_oof`) teacher logits into soft instance-level sharing-benefit
   targets `b_{ik} in (0, 1)`.
3. `SafeOOFLoss`: Joint classification loss + private direct-head calibration +
   OOF benefit gate BCE + worst-case safety margin penalty against private OOF loss.
4. `PolarAcousticDataset`: Caches canonical `512x512` polar-acoustic representations and
   applies physically synchronized superior-inferior reflection & acoustic gain
   augmentation during training.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset

from src.polar_acoustic_net import TARGET_5_COLS
from src.polar_acoustic import prepare_polar_acoustic_inputs


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_leakfree_train_oof_folds(
    train_csv_path: Path | str,
    raw_img_dir: Path | str,
    n_splits: int = 3,
    seed: int = 42,
    label_cols: Sequence[str] = TARGET_5_COLS,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """
    Partition `splits/train.csv` into `n_splits` group-stratified folds such that
    any images sharing an exact SHA-256 raw PNG hash reside in the exact same fold.
    """
    csv_path = Path(train_csv_path)
    assert "test" not in csv_path.name.lower(), f"FORBIDDEN split in OOF fold builder: {csv_path}"
    assert "val" not in csv_path.name.lower(), f"OOF builder must touch train.csv only: {csv_path}"

    df = pd.read_csv(csv_path)
    img_dir = Path(raw_img_dir)
    n_rows = len(df)
    sha_list: list[str] = []
    sha_to_indices: dict[str, list[int]] = {}

    for idx, img_id in enumerate(df["image_id"].astype(int).tolist()):
        p = img_dir / f"{img_id}.png"
        if not p.exists():
            raise FileNotFoundError(f"Missing train image for OOF fold hashing: {p}")
        sha = _file_sha256(p)
        sha_list.append(sha)
        sha_to_indices.setdefault(sha, []).append(idx)

    clusters = list(sha_to_indices.values())
    y_mat = df[list(label_cols)].to_numpy(dtype=np.float64)
    total_pos = y_mat.sum(axis=0) + 1e-6

    rng = np.random.default_rng(seed)
    # Sort clusters so multi-positive / rarest-class clusters assign first (balanced rare counts)
    inv_freq = 1.0 / total_pos
    cluster_records = []
    for idxs in clusters:
        c_pos = y_mat[idxs].sum(axis=0)
        rarity_score = float((c_pos * inv_freq).sum())
        cluster_records.append((rarity_score + 1e-4 * float(rng.random()), idxs, c_pos))
    cluster_records.sort(key=lambda rec: rec[0], reverse=True)

    fold_pos = np.zeros((n_splits, len(label_cols)), dtype=np.float64)
    fold_sizes = np.zeros(n_splits, dtype=np.float64)
    target_pos_per_fold = total_pos / float(n_splits)
    target_size_per_fold = float(n_rows) / float(n_splits)

    fold_ids = np.full(n_rows, -1, dtype=np.int64)
    for _, idxs, c_pos in cluster_records:
        best_fold = 0
        best_cost = float("inf")
        order = rng.permutation(n_splits)
        for f in order:
            cur_pos = fold_pos[f]
            cur_sz = fold_sizes[f]
            next_pos = cur_pos + c_pos
            next_sz = cur_sz + len(idxs)
            # Minimize global L2 imbalance delta: E(after) - E(before)
            pos_delta = float(
                (
                    ((next_pos - target_pos_per_fold) / target_pos_per_fold) ** 2
                    - ((cur_pos - target_pos_per_fold) / target_pos_per_fold) ** 2
                ).sum()
            )
            size_delta = float(
                ((next_sz - target_size_per_fold) / target_size_per_fold) ** 2
                - ((cur_sz - target_size_per_fold) / target_size_per_fold) ** 2
            )
            cost = pos_delta + 0.50 * size_delta
            if cost < best_cost:
                best_cost = cost
                best_fold = int(f)
        for row_i in idxs:
            fold_ids[row_i] = best_fold
        fold_pos[best_fold] += c_pos
        fold_sizes[best_fold] += len(idxs)

    # Audit zero cross-fold duplicate clusters
    cross_fold_dups = 0
    for idxs in clusters:
        if len(idxs) > 1:
            unique_folds = {int(fold_ids[i]) for i in idxs}
            if len(unique_folds) > 1:
                cross_fold_dups += 1

    report = {
        "n_train": n_rows,
        "n_unique_clusters": len(clusters),
        "n_duplicate_clusters": sum(1 for idxs in clusters if len(idxs) > 1),
        "cross_fold_duplicate_pairs": cross_fold_dups,
        "fold_sizes": [int(s) for s in fold_sizes],
        "fold_pos_counts": {col: [int(fold_pos[f, k]) for f in range(n_splits)] for k, col in enumerate(label_cols)},
    }
    return fold_ids, report


def dampen_pos_weights(
    raw_pos_weights: torch.Tensor,
    power: float = 0.5,
    max_weight: float = 3.5,
) -> torch.Tensor:
    """Square-root damped positive weights capped to prevent tau=0.5 false-positive collapse."""
    return raw_pos_weights.float().clamp_min(1.0).pow(float(power)).clamp_max(float(max_weight))


def compute_oof_benefit_targets(
    u_oof_logits: torch.Tensor,
    v_oof_logits: torch.Tensor,
    labels: torch.Tensor,
    tau: float = 0.2,
    pos_weight: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute instance-level binary sharing benefit target `b_ik in (0, 1)`:
      `b_ik = sigmoid((loss(u_ik, y_ik) - loss(v_ik, y_ik)) / tau)`
    plus smooth benefit-routed safe OOF teacher logits.
    """
    pw = pos_weight.to(device=u_oof_logits.device, dtype=u_oof_logits.dtype) if pos_weight is not None else None
    loss_u = F.binary_cross_entropy_with_logits(u_oof_logits, labels, pos_weight=pw, reduction="none")
    loss_v = F.binary_cross_entropy_with_logits(v_oof_logits, labels, pos_weight=pw, reduction="none")
    benefit = torch.sigmoid((loss_u - loss_v) / max(tau, 1e-4))
    teacher_safe = benefit * v_oof_logits + (1.0 - benefit) * u_oof_logits
    return benefit.detach(), teacher_safe.detach()


class SafeOOFLoss(nn.Module):
    """
    Composite Safe-OOF training objective:
      L = (1 - alpha_kd) * ((1 - alpha_dir) * L_cls(z_joint, y) + alpha_dir * L_cls(z_dir, y))
          + alpha_kd * (0.65 * KD(z_joint, t_safe) + 0.35 * KD(z_dir, u_oof))
          + lambda_gate * BCE(gate, b_oof)
          + lambda_safe * mean(relu(loss_joint_pw - loss_u_oof_pw - margin))
    """

    def __init__(
        self,
        lambda_gate: float = 0.20,
        lambda_safe: float = 0.20,
        alpha_dir: float = 0.35,
        alpha_kd: float = 0.35,
        kd_temp: float = 1.5,
        safe_margin: float = 0.03,
        pos_weight: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.lambda_gate = float(lambda_gate)
        self.lambda_safe = float(lambda_safe)
        self.alpha_dir = float(alpha_dir)
        self.alpha_kd = float(alpha_kd)
        self.kd_temp = float(kd_temp)
        self.safe_margin = float(safe_margin)
        self.register_buffer("pos_weight", pos_weight)

    def forward(
        self,
        logits: torch.Tensor,
        z_dir: torch.Tensor,
        gate: torch.Tensor,
        labels: torch.Tensor,
        u_oof_logits: Optional[torch.Tensor] = None,
        benefit_targets: Optional[torch.Tensor] = None,
        teacher_safe_logits: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        with torch.amp.autocast(logits.device.type, enabled=False):
            logits = logits.float()
            z_dir = z_dir.float()
            gate = gate.float()
            labels = labels.float()
            pw = self.pos_weight.to(device=logits.device, dtype=torch.float32) if self.pos_weight is not None else None
            per_elem_joint = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=pw, reduction="none")
            loss_cls = per_elem_joint.mean()
            loss_dir = F.binary_cross_entropy_with_logits(z_dir, labels, pos_weight=pw)
            hard_loss = (1.0 - self.alpha_dir) * loss_cls + self.alpha_dir * loss_dir

            loss_kd_val = 0.0
            if teacher_safe_logits is not None and self.alpha_kd > 0.0:
                t = max(self.kd_temp, 1e-4)
                t_safe = teacher_safe_logits.detach().float()
                kd_joint = F.binary_cross_entropy_with_logits(logits / t, torch.sigmoid(t_safe / t)) * (t * t)
                if u_oof_logits is not None:
                    u_f = u_oof_logits.detach().float()
                    kd_dir = F.binary_cross_entropy_with_logits(z_dir / t, torch.sigmoid(u_f / t)) * (t * t)
                else:
                    kd_dir = kd_joint
                loss_kd = 0.65 * kd_joint + 0.35 * kd_dir
                total = (1.0 - self.alpha_kd) * hard_loss + self.alpha_kd * loss_kd
                loss_kd_val = float(loss_kd.item())
            else:
                total = hard_loss

            loss_gate_val = 0.0
            loss_safe_val = 0.0

            if benefit_targets is not None and self.lambda_gate > 0.0:
                loss_gate = F.binary_cross_entropy(gate.clamp(1e-5, 1.0 - 1e-5), benefit_targets.float())
                total = total + self.lambda_gate * loss_gate
                loss_gate_val = float(loss_gate.item())

            if u_oof_logits is not None and self.lambda_safe > 0.0:
                per_elem_u = F.binary_cross_entropy_with_logits(
                    u_oof_logits.detach().float(), labels, pos_weight=pw, reduction="none"
                )
                loss_safe = F.relu(per_elem_joint - per_elem_u - self.safe_margin).mean()
                total = total + self.lambda_safe * loss_safe
                loss_safe_val = float(loss_safe.item())

        return total, {
            "loss_cls": float(loss_cls.item()),
            "loss_dir": float(loss_dir.item()),
            "loss_kd": loss_kd_val,
            "loss_gate": loss_gate_val,
            "loss_safe": loss_safe_val,
        }


def _recompute_polar_channels_np(p_env: np.ndarray) -> np.ndarray:
    """Recompute [P, dP/dr, DistalShadow] cleanly after acoustic intensity transforms."""
    n_r = p_env.shape[0]
    dp_dr = np.zeros_like(p_env, dtype=np.float32)
    if n_r >= 3:
        dp_dr[1:-1, :] = 0.5 * (p_env[2:, :] - p_env[:-2, :])
        dp_dr[0, :] = p_env[1, :] - p_env[0, :]
        dp_dr[-1, :] = p_env[-1, :] - p_env[-2, :]
    rev_cumsum = np.cumsum(p_env[::-1, :], axis=0)[::-1, :]
    rev_counts = np.arange(n_r, 0, -1, dtype=np.float32)[:, None]
    distal_shadow = (p_env - (rev_cumsum / rev_counts)).astype(np.float32)
    return np.stack([p_env, dp_dr, distal_shadow], axis=0).astype(np.float32)


class PolarAcousticDataset(Dataset):
    """
    Dataset loading raw ultrasound frames and preparing synchronized canonical
    Cartesian & Polar-Acoustic tensors with optional on-disk NPZ caching.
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
        cache_dir: Optional[Path | str] = None,
        seed: int = 42,
    ):
        self.csv_path = Path(csv_path)
        self.df = pd.read_csv(self.csv_path)
        self.raw_img_dir = Path(raw_img_dir)
        self.label_cols = list(label_cols)
        self.out_size = out_size
        self.n_r = n_r
        self.n_theta = n_theta
        self.augment = augment
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.rng = np.random.default_rng(seed)

        self._mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
        self._std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]

    def __len__(self) -> int:
        return len(self.df)

    def _load_or_prepare(self, img_id: int) -> Dict[str, np.ndarray]:
        cache_file = None
        if self.cache_dir is not None:
            cache_file = self.cache_dir / f"{img_id}_s{self.out_size}_r{self.n_r}_t{self.n_theta}.npz"
            if cache_file.exists():
                with np.load(cache_file) as z:
                    return {
                        "bscan_3ch": z["bscan_3ch"].astype(np.float32),
                        "m_fan_512": z["m_fan_512"].astype(np.float32),
                        "s_polar": z["s_polar"].astype(np.float32),
                        "polar_coords_512": z["polar_coords_512"].astype(np.float32),
                        "c2p_grid_512": z["c2p_grid_512"].astype(np.float32),
                    }

        img_path = self.raw_img_dir / f"{img_id}.png"
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Could not read image: {img_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        prep = prepare_polar_acoustic_inputs(rgb, out_size=self.out_size, n_r=self.n_r, n_theta=self.n_theta)
        payload = {
            "bscan_3ch": np.asarray(prep["bscan_3ch"], dtype=np.float32),
            "m_fan_512": np.asarray(prep["m_fan_512"], dtype=np.float32),
            "s_polar": np.asarray(prep["s_polar"], dtype=np.float32),
            "polar_coords_512": np.asarray(prep["polar_coords_512"], dtype=np.float32),
            "c2p_grid_512": np.asarray(prep["c2p_grid_512"], dtype=np.float32),
        }
        if cache_file is not None:
            tmp_file = cache_file.with_name(f"{cache_file.stem}.tmp_{os.getpid()}.npz")
            np.savez(tmp_file, **payload)
            tmp_file.replace(cache_file)
        return payload

    def __getitem__(self, idx: int) -> Dict[str, object]:
        row = self.df.iloc[idx]
        img_id = int(row["image_id"])
        data = self._load_or_prepare(img_id)

        bscan = data["bscan_3ch"].copy()
        m_fan = data["m_fan_512"].copy()
        s_polar = data["s_polar"].copy()
        polar_coords = data["polar_coords_512"].copy()
        c2p_grid = data["c2p_grid_512"].copy()

        if self.augment:
            winfo = torch.utils.data.get_worker_info()
            if winfo is not None and getattr(self, "_worker_seed", None) != winfo.seed:
                self.rng = np.random.default_rng(winfo.seed)
                self._worker_seed = winfo.seed
            # 1) Synchronized superior-inferior globe reflection (vertical flip in canonical left coords)
            if float(self.rng.random()) < 0.5:
                bscan = bscan[:, ::-1, :].copy()
                m_fan = m_fan[:, ::-1, :].copy()
                polar_coords = polar_coords[:, ::-1, :].copy()
                polar_coords[1] = -polar_coords[1]  # theta_hat -> -theta_hat
                polar_coords[2] = -polar_coords[2]  # sin(pi * theta_hat) -> -sin(...)
                c2p_grid = c2p_grid[::-1, :, :].copy()
                inside = m_fan[0] > 0.5
                c2p_grid[inside, 0] = -c2p_grid[inside, 0]
                s_polar = s_polar[:, :, ::-1].copy()

            # 2) Synchronized acoustic gamma & gain jitter inside active fan cone
            intensity_changed = False
            p_env = s_polar[0]
            if float(self.rng.random()) < 0.6:
                gamma = float(self.rng.uniform(0.85, 1.18))
                bscan = np.power(np.clip(bscan, 1e-6, 1.0), gamma) * m_fan
                p_env = np.power(np.clip(p_env, 1e-6, 1.0), gamma) * (s_polar[0] > 0.0)
                intensity_changed = True
            if float(self.rng.random()) < 0.6:
                gain = float(self.rng.uniform(0.85, 1.15))
                bscan = np.clip(bscan * gain, 0.0, 1.0) * m_fan
                p_env = np.clip(p_env * gain, 0.0, 1.0)
                intensity_changed = True
            if intensity_changed:
                s_polar = _recompute_polar_channels_np(p_env.astype(np.float32))

        bscan_norm = (bscan - self._mean) / self._std
        labels = torch.tensor([float(row[c]) for c in self.label_cols], dtype=torch.float32)

        return {
            "image_id": img_id,
            "bscan": torch.from_numpy(bscan_norm.astype(np.float32)),
            "m_fan": torch.from_numpy(m_fan),
            "s_polar": torch.from_numpy(s_polar),
            "polar_coords": torch.from_numpy(polar_coords),
            "c2p_grid": torch.from_numpy(c2p_grid),
            "labels": labels,
            "row_idx": idx,
        }

    def get_pos_weights(self) -> torch.Tensor:
        counts = self.df[self.label_cols].sum().to_numpy(dtype=np.float32)
        neg = float(len(self.df)) - counts
        return torch.tensor(neg / (counts + 1e-6), dtype=torch.float32)
