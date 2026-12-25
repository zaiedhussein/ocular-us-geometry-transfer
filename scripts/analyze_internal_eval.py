#!/usr/bin/env python3
"""
Benchmark Suite Analyzer (Oculo Internal Test + External ERDES Video Clips)
================================================================================
Computes pre-registered multi-seed Mean +/- SD and ensemble metrics from saved
`outputs/benchmark_suite/checkpoints/` predictions:
  - Oculo internal test across `official`, `exact_dedup`, and `phash6_dedup`
    subsets, including per-class 2x2 clinical confusion tables and Decision Curve
    Analysis (`DCA`) net benefit over pt in [0.05..0.80].
  - ERDES external video-clip metrics (`non_rd_vs_rd` and `pvd_vs_rd`, 5-frame
    mean calibrated RD probability) and Saerens-Latinne-Decaestecker (2002) EM
    prior-shift recalibration without touching target labels.
  - Family A (Oculo image-level B=10,000 paired bootstrap, 7 contrasts) and
    Family B (ERDES video-clip-level B=10,000 paired bootstrap, 4 tests), both
    with Holm-Bonferroni (`p_holm`) multiplicity control.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.analyze_validation_utils import (  # noqa: E402
    PHASE_A_ARMS,
    _calibration_error_fields,
    apply_holm_bonferroni,
)
from scripts.analyze_oof_utils import (  # noqa: E402
    _aggregate_seed_dicts,
    _fast_ap_1d,
    _sigmoid_logits,
    compute_metrics_from_probs,
)
from scripts.train_oculo_core import SHORT_NAMES  # noqa: E402
from src.calibration_and_stress import CrossFittedCalibrator, _ece_1d  # noqa: E402
from src.polar_acoustic_net import TARGET_5_COLS  # noqa: E402

FAMILY_A_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("E3_M2_AZQ", "E1_M0_Clean"),
    ("E2_M1_PCARP", "E1_M0_Clean"),
    ("E3_M2_AZQ", "E2_M1_PCARP"),
    ("E4_M3a_SafeOOF_Only", "E3_M2_AZQ"),
    ("E5_M3b_AsyncEMA_Only", "E3_M2_AZQ"),
    ("E6_M4_Full", "E3_M2_AZQ"),
    ("E3_M2_AZQ", "E7_Spec5x_Tuned"),
)

FAMILY_B_SPECS: Tuple[Tuple[str, str, str], ...] = (
    ("non_rd_vs_rd", "E3_M2_AZQ", "E1_M0_Clean"),
    ("non_rd_vs_rd", "E3_M2_AZQ", "E7_Spec5x_Tuned"),
    ("pvd_vs_rd", "E3_M2_AZQ", "E1_M0_Clean"),
    ("pvd_vs_rd", "E3_M2_AZQ", "E7_Spec5x_Tuned"),
)


def fast_auroc_1d(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """C-accelerated tie-aware Mann-Whitney AUROC matching sklearn.metrics.roc_auc_score."""
    pos = y_true > 0.5
    n_pos = int(pos.sum())
    n_neg = int(len(y_true) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(y_score, method="average")
    return float((ranks[pos].sum() - 0.5 * n_pos * (n_pos + 1)) / float(n_pos * n_neg))


def _fast_vector_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    idx: np.ndarray,
    thresholds: np.ndarray,
) -> Tuple[float, float, float, float]:
    p = probs[idx]
    y = labels[idx]
    preds = p >= thresholds[None, :]
    yt_b = y > 0.5
    f1s, aucs, aps = [], [], []
    for k in range(labels.shape[1]):
        yk = yt_b[:, k]
        pk = preds[:, k]
        tp = int((yk & pk).sum())
        fp = int((~yk & pk).sum())
        fn = int((yk & ~pk).sum())
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
        if yk.any() and (~yk).any():
            aucs.append(fast_auroc_1d(y[:, k], p[:, k]))
        if yk.any():
            aps.append(_fast_ap_1d(y[:, k], p[:, k]))
    disc_mask = yt_b[:, 2] & (~yt_b[:, 3])
    rd_fpr = float(preds[disc_mask, 3].mean()) if disc_mask.any() else 0.0
    return (
        float(np.mean(f1s)),
        float(np.nanmean(aucs)) if aucs else float("nan"),
        float(np.nanmean(aps)) if aps else float("nan"),
        rd_fpr,
    )


def paired_bootstrap_multilabel_fast(
    probs_a: np.ndarray,
    tau_a: np.ndarray,
    probs_b: np.ndarray,
    tau_b: np.ndarray,
    labels: np.ndarray,
    boot_indices: np.ndarray,
    name_a: str,
    name_b: str,
) -> Dict[str, object]:
    """Paired bootstrap across Oculo multilabel metrics using C-speed tie-aware AUROC."""
    n_boot = boot_indices.shape[0]
    full_idx = np.arange(labels.shape[0])
    f1_a0, auc_a0, map_a0, fpr_a0 = _fast_vector_metrics(probs_a, labels, full_idx, tau_a)
    f1_b0, auc_b0, map_b0, fpr_b0 = _fast_vector_metrics(probs_b, labels, full_idx, tau_b)

    d_f1 = np.empty(n_boot, dtype=np.float64)
    d_auc = np.empty(n_boot, dtype=np.float64)
    d_map = np.empty(n_boot, dtype=np.float64)
    d_fpr = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = boot_indices[b]
        f1a, auca, mapa, fpra = _fast_vector_metrics(probs_a, labels, idx, tau_a)
        f1b, aucb, mapb, fprb = _fast_vector_metrics(probs_b, labels, idx, tau_b)
        d_f1[b] = f1a - f1b
        d_auc[b] = auca - aucb
        d_map[b] = mapa - mapb
        d_fpr[b] = fpra - fprb

    def _sum(obs: float, arr: np.ndarray, lower_is_better: bool = False) -> Dict[str, object]:
        valid = arr[~np.isnan(arr)]
        if len(valid) == 0:
            return {"obs_delta": round(float(obs), 4) if np.isfinite(obs) else 0.0, "ci95": [0.0, 0.0], "p_one_sided": 1.0, "p_two_sided": 1.0}
        ci_lo, ci_hi = np.percentile(valid, [2.5, 97.5])
        p_one = float((valid >= 0.0).mean()) if lower_is_better else float((valid <= 0.0).mean())
        p_two = float(min(1.0, 2.0 * min(float((valid >= 0.0).mean()), float((valid <= 0.0).mean()))))
        return {
            "obs_delta": round(float(obs), 4),
            "ci95": [round(float(ci_lo), 4), round(float(ci_hi), 4)],
            "p_one_sided": round(p_one, 4),
            "p_two_sided": round(p_two, 4),
        }

    return {
        "contrast": f"{name_a} - {name_b}",
        "macro_f1": _sum(f1_a0 - f1_b0, d_f1, lower_is_better=False),
        "macro_auroc": _sum(auc_a0 - auc_b0, d_auc, lower_is_better=False),
        "macro_map": _sum(map_a0 - map_b0, d_map, lower_is_better=False),
        "rd_fpr_isome": _sum(fpr_a0 - fpr_b0, d_fpr, lower_is_better=True),
    }


def compute_confusion_2x2(
    probs: np.ndarray,
    labels: np.ndarray,
    thresholds: float | np.ndarray,
) -> Dict[str, Dict[str, object]]:
    """Compute per-class 2x2 clinical operating metrics (TP, FP, TN, FN, Sens, Spec, PPV, NPV)."""
    thr = np.broadcast_to(np.asarray(thresholds, dtype=np.float64), (labels.shape[1],))
    preds = probs >= thr[None, :]
    yt = labels > 0.5
    out: Dict[str, Dict[str, object]] = {}
    for k, short in enumerate(SHORT_NAMES):
        yk = yt[:, k]
        pk = preds[:, k]
        tp = int((yk & pk).sum())
        fp = int((~yk & pk).sum())
        tn = int((~yk & ~pk).sum())
        fn = int((yk & ~pk).sum())
        out[short] = {
            "tau": round(float(thr[k]), 4),
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "sens": round(tp / (tp + fn), 4) if (tp + fn) > 0 else None,
            "spec": round(tn / (tn + fp), 4) if (tn + fp) > 0 else None,
            "ppv": round(tp / (tp + fp), 4) if (tp + fp) > 0 else None,
            "npv": round(tn / (tn + fn), 4) if (tn + fn) > 0 else None,
        }
    return out


def compute_dca(
    probs: np.ndarray,
    y_true: np.ndarray,
    pt_grid: Optional[Sequence[float]] = None,
) -> List[Dict[str, float]]:
    """Compute Vickers-Elkin (2006) Decision Curve net benefit across risk thresholds `pt_grid`."""
    if pt_grid is None:
        pt_grid = [round(0.05 * i, 2) for i in range(1, 17)]
    y_b = y_true > 0.5
    n = float(len(y_b))
    prev = float(y_b.mean()) if n > 0 else 0.0
    rows: List[Dict[str, float]] = []
    for pt in pt_grid:
        pt_f = float(pt)
        if not (0.0 <= pt_f < 1.0):
            raise ValueError(f"DCA threshold pt must lie in [0, 1), got {pt_f}")
        pred = probs >= pt_f
        tp = float((y_b & pred).sum())
        fp = float((~y_b & pred).sum())
        weight = pt_f / (1.0 - pt_f)
        nb_model = (tp / n) - (fp / n) * weight
        nb_all = prev - (1.0 - prev) * weight
        rows.append(
            {
                "pt": round(pt_f, 4),
                "net_benefit_model": round(float(nb_model), 5),
                "net_benefit_treat_all": round(float(nb_all), 5),
                "net_benefit_treat_none": 0.0,
            }
        )
    return rows


def saerens_em_prior_shift(
    probs: np.ndarray,
    pi_source: float,
    max_iter: int = 200,
    tol: float = 1e-7,
) -> Tuple[np.ndarray, float, int]:
    """
    Saerens, Latinne, Decaestecker (2002) EM prior-shift posterior adjustment.
    Estimates target prior prevalence without accessing target labels.
    """
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    pi_s = float(np.clip(pi_source, 1e-6, 1.0 - 1e-6))
    pi_t = pi_s
    n_iter = 0
    post = p.copy()
    for it in range(1, max_iter + 1):
        n_iter = it
        w1 = pi_t / pi_s
        w0 = (1.0 - pi_t) / (1.0 - pi_s)
        num = w1 * p
        den = num + w0 * (1.0 - p)
        post = num / np.clip(den, 1e-12, None)
        pi_new = float(np.clip(np.mean(post), 1e-6, 1.0 - 1e-6))
        if abs(pi_new - pi_t) < tol:
            pi_t = pi_new
            break
        pi_t = pi_new
    return np.clip(post, 0.0, 1.0), float(pi_t), int(n_iter)


def _binary_clip_metrics(
    probs: np.ndarray,
    y: np.ndarray,
    tau_frozen: float,
    pi_source: float,
) -> Dict[str, object]:
    """Compute binary RD discrimination, operating-point 2x2 metrics, and EM prior-shift check."""
    y_i = (y > 0.5).astype(int)
    auroc = float(roc_auc_score(y_i, probs)) if len(np.unique(y_i)) == 2 else float("nan")
    ap = float(average_precision_score(y_i, probs)) if int(y_i.sum()) > 0 else float("nan")
    brier = float(np.mean((y_i - probs) ** 2))
    ece = _ece_1d(y_i.astype(np.float64), probs.astype(np.float64))

    def _op_metrics(th: float) -> Dict[str, object]:
        yp = probs >= th
        yt = y_i > 0
        tp = int((yt & yp).sum())
        fp = int((~yt & yp).sum())
        tn = int((~yt & ~yp).sum())
        fn = int((yt & ~yp).sum())
        return {
            "tau": round(float(th), 4),
            "f1": round(float(f1_score(y_i, yp, zero_division=0)), 4),
            "sens": round(tp / (tp + fn), 4) if (tp + fn) > 0 else None,
            "spec": round(tn / (tn + fp), 4) if (tn + fp) > 0 else None,
            "ppv": round(tp / (tp + fp), 4) if (tp + fp) > 0 else None,
            "npv": round(tn / (tn + fn), 4) if (tn + fn) > 0 else None,
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
        }

    em_probs, pi_hat, em_iters = saerens_em_prior_shift(probs, pi_source=pi_source)
    return {
        "n_clips": int(len(y_i)),
        "n_pos": int(y_i.sum()),
        "n_neg": int((1 - y_i).sum()),
        "true_prevalence": round(float(y_i.mean()), 4),
        "auroc": round(auroc, 4) if not np.isnan(auroc) else None,
        "map": round(ap, 4) if not np.isnan(ap) else None,
        "brier": round(brier, 5),
        "ece": round(ece, 5),
        "at_frozen_tau": _op_metrics(tau_frozen),
        "at_05": _op_metrics(0.5),
        "saerens_em": {
            "pi_source": round(float(pi_source), 4),
            "pi_target_est": round(float(pi_hat), 4),
            "n_iter": int(em_iters),
            "em_brier": round(float(np.mean((y_i - em_probs) ** 2)), 5),
            "em_ece": round(_ece_1d(y_i.astype(np.float64), em_probs.astype(np.float64)), 5),
            "em_at_frozen_tau_f1": round(float(f1_score(y_i, em_probs >= tau_frozen, zero_division=0)), 4),
        },
    }


def _paired_bootstrap_binary_clip(
    probs_a: np.ndarray,
    tau_a: float,
    probs_b: np.ndarray,
    tau_b: float,
    y: np.ndarray,
    boot_indices: np.ndarray,
    split_label: str,
    name_a: str,
    name_b: str,
) -> Dict[str, object]:
    """Video-clip-level paired bootstrap for ERDES Family B."""
    y_f = y.astype(np.float64)
    n_boot = boot_indices.shape[0]

    def _m(pa: np.ndarray, ya: np.ndarray, tau: float) -> Tuple[float, float, float]:
        auc = fast_auroc_1d(ya, pa)
        ap = _fast_ap_1d(ya, pa)
        yt = ya > 0.5
        yp = pa >= tau
        tp = int((yt & yp).sum())
        fp = int((~yt & yp).sum())
        fn = int((yt & ~yp).sum())
        denom = 2 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        return auc, ap, f1

    auc_a0, ap_a0, f1_a0 = _m(probs_a, y_f, tau_a)
    auc_b0, ap_b0, f1_b0 = _m(probs_b, y_f, tau_b)
    d_auc = np.empty(n_boot, dtype=np.float64)
    d_ap = np.empty(n_boot, dtype=np.float64)
    d_f1 = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = boot_indices[b]
        yb = y_f[idx]
        aa, pa, fa = _m(probs_a[idx], yb, tau_a)
        ab, pb, fb = _m(probs_b[idx], yb, tau_b)
        d_auc[b] = aa - ab
        d_ap[b] = pa - pb
        d_f1[b] = fa - fb

    def _sum(obs: float, arr: np.ndarray) -> Dict[str, object]:
        valid = arr[~np.isnan(arr)]
        if len(valid) == 0:
            return {"obs_delta": round(float(obs), 4) if np.isfinite(obs) else 0.0, "ci95": [0.0, 0.0], "p_one_sided": 1.0, "p_two_sided": 1.0}
        ci_lo, ci_hi = np.percentile(valid, [2.5, 97.5])
        p_one = float((valid <= 0.0).mean())
        p_two = float(min(1.0, 2.0 * min(float((valid >= 0.0).mean()), float((valid <= 0.0).mean()))))
        return {
            "obs_delta": round(float(obs), 4),
            "ci95": [round(float(ci_lo), 4), round(float(ci_hi), 4)],
            "p_one_sided": round(p_one, 4),
            "p_two_sided": round(p_two, 4),
        }

    return {
        "erdes_split": split_label,
        "contrast": f"{name_a} - {name_b}",
        "auroc": _sum(auc_a0 - auc_b0, d_auc),
        "map": _sum(ap_a0 - ap_b0, d_ap),
        "f1_tau": _sum(f1_a0 - f1_b0, d_f1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Suite Analyzer (Oculo + ERDES)")
    parser.add_argument("--exp-dir", type=str, default=str(ROOT / "outputs/benchmark_suite"))
    parser.add_argument("--calibrators-json", type=str, default=str(ROOT / "configs" / "calibrators_primary.json"))
    parser.add_argument("--train-csv", type=str, default=str(ROOT / "splits" / "train.csv"))
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--boot-seed", type=int, default=20261117)
    args = parser.parse_args()

    exp_dir = Path(args.exp_dir)
    ckpt_dir = exp_dir / "checkpoints"
    cal_map: Dict[str, CrossFittedCalibrator] = {}
    for cp in [Path(args.calibrators_json), exp_dir / "benchmark_extra_calibrators.json"]:
        if cp.exists():
            raw = json.loads(cp.read_text(encoding="utf-8"))
            for arm_k, blob in raw.items():
                cal_map[arm_k] = CrossFittedCalibrator.from_frozen_dict(blob)

    pi_source_rd = 0.25
    train_csv_p = Path(args.train_csv)
    if train_csv_p.exists():
        df_tr = pd.read_csv(train_csv_p)
        if "retinal_detachment" in df_tr.columns:
            pi_source_rd = float(df_tr["retinal_detachment"].mean())

    jsonl_rows: Dict[Tuple[str, int], Dict[str, object]] = {}
    blocked_arms: Dict[str, Dict[str, object]] = {}
    jsonl_p = exp_dir / "benchmark_rows.jsonl"
    if jsonl_p.exists():
        for ln in jsonl_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                if r.get("status") == "REALITY_GATE_BLOCKED":
                    blocked_arms[str(r["arm"])] = r
                else:
                    jsonl_rows[(str(r["arm"]), int(r.get("seed", -1)))] = r

    # Discover all arms present in *_test_preds.npz
    discovered = sorted({
        sf.name.split("_seed")[0] for sf in ckpt_dir.glob("*_seed*_test_preds.npz")
    })
    ordered_arms = [a for a in PHASE_A_ARMS if a in discovered] + [a for a in discovered if a not in PHASE_A_ARMS]

    preds_test: Dict[str, Dict[int, Dict[str, np.ndarray]]] = {}
    ref_labels: Optional[np.ndarray] = None
    ref_exact: Optional[np.ndarray] = None
    ref_phash: Optional[np.ndarray] = None

    for arm in ordered_arms:
        seed_files = sorted(ckpt_dir.glob(f"{arm}_seed*_test_preds.npz"))
        if not seed_files:
            continue
        preds_test[arm] = {}
        cal = cal_map.get(arm)
        for sf in seed_files:
            stem = sf.stem
            seed_i = int(stem[len(arm) + len("_seed") : -len("_test_preds")])
            with np.load(sf) as z:
                logits = z["logits"].astype(np.float64)
                labels = z["labels"].astype(np.float64)
                exact_m = z["exact_dedup_mask"].astype(bool)
                phash_m = z["phash6_dedup_mask"].astype(bool)
            assert np.isfinite(logits).all(), f"Non-finite test logits in {sf}"
            if ref_labels is None:
                ref_labels, ref_exact, ref_phash = labels, exact_m, phash_m
            else:
                assert np.allclose(labels, ref_labels)
                assert np.array_equal(exact_m, ref_exact)
                assert np.array_equal(phash_m, ref_phash)
            raw_p = _sigmoid_logits(logits)
            cal_p = cal.predict_proba(logits).astype(np.float64) if cal is not None else raw_p
            preds_test[arm][seed_i] = {"logits": logits, "raw_probs": raw_p, "cal_probs": cal_p}

    assert ref_labels is not None and ref_exact is not None and ref_phash is not None and preds_test

    first_arm = next(iter(preds_test.keys()))
    first_s = sorted(preds_test[first_arm].keys())[0]
    p_chk = preds_test[first_arm][first_s]["raw_probs"][:, 0]
    if len(np.unique(ref_labels[:, 0])) == 2:
        assert abs(fast_auroc_1d(ref_labels[:, 0], p_chk) - roc_auc_score(ref_labels[:, 0], p_chk)) < 1e-9

    # Discover ERDES external clip predictions if present
    erdes_clip_by_arm: Dict[str, Dict[int, Dict[str, object]]] = {}
    erdes_ref: Optional[Dict[str, np.ndarray]] = None
    for arm in ordered_arms:
        efiles = sorted(ckpt_dir.glob(f"{arm}_seed*_erdes_preds.npz"))
        if not efiles:
            continue
        erdes_clip_by_arm[arm] = {}
        cal = cal_map.get(arm)
        for ef in efiles:
            seed_i = int(ef.stem[len(arm) + len("_seed") : -len("_erdes_preds")])
            with np.load(ef, allow_pickle=True) as z:
                fl = z["frame_logits"].astype(np.float64)
                slices = z["clip_slices"].astype(int)
                nonrd_idx = z["nonrd_idx"].astype(int)
                nonrd_y = z["nonrd_y"].astype(int)
                pvd_idx = z["pvd_idx"].astype(int)
                pvd_y = z["pvd_y"].astype(int)
            if erdes_ref is None:
                erdes_ref = {
                    "nonrd_idx": nonrd_idx,
                    "nonrd_y": nonrd_y,
                    "pvd_idx": pvd_idx,
                    "pvd_y": pvd_y,
                }
            if fl.ndim == 1 or fl.shape[1] == 1:
                fl_1d = fl.reshape(-1)
                if cal is not None:
                    fp_rd = _sigmoid_logits(cal.a_scales[3] * fl_1d + cal.b_biases[3])
                else:
                    fp_rd = _sigmoid_logits(fl_1d)
            else:
                if cal is not None:
                    fp_rd = cal.predict_proba(fl)[:, 3]
                else:
                    fp_rd = _sigmoid_logits(fl)[:, 3]
            clip_p = np.asarray([float(fp_rd[s:e].mean()) for s, e in slices], dtype=np.float64)
            erdes_clip_by_arm[arm][seed_i] = clip_p

    arms_summary: Dict[str, Dict[str, object]] = {}
    csv_rows: List[Dict[str, object]] = []
    any_y = (ref_labels.sum(axis=1) > 0.5).astype(np.float64)

    for arm in ordered_arms:
        seed_map = preds_test[arm]
        seeds = sorted(seed_map.keys())
        cal = cal_map.get(arm)
        tau_f1 = cal.get_thresholds("f1") if cal is not None else np.full(len(TARGET_5_COLS), 0.5)
        tau_youden = cal.get_thresholds("youden") if cal is not None else np.full(len(TARGET_5_COLS), 0.5)

        raw_seed_ms = [compute_metrics_from_probs(seed_map[s]["raw_probs"], ref_labels, 0.5) for s in seeds]
        cal_seed_ms = [compute_metrics_from_probs(seed_map[s]["cal_probs"], ref_labels, tau_f1) for s in seeds]
        ens_raw = np.mean([seed_map[s]["raw_probs"] for s in seeds], axis=0)
        ens_cal = np.mean([seed_map[s]["cal_probs"] for s in seeds], axis=0)

        subsets: Dict[str, Dict[str, object]] = {}
        for sub_name, mask in [
            ("official", np.ones(len(ref_labels), dtype=bool)),
            ("exact_dedup", ref_exact),
            ("phash6_dedup", ref_phash),
        ]:
            if not mask.any():
                continue
            m_cal_f1 = compute_metrics_from_probs(ens_cal[mask], ref_labels[mask], tau_f1)
            m_cal_f1.update(_calibration_error_fields(ens_cal[mask], ref_labels[mask]))
            m_cal_05 = compute_metrics_from_probs(ens_cal[mask], ref_labels[mask], 0.5)
            m_cal_05.update(_calibration_error_fields(ens_cal[mask], ref_labels[mask]))
            m_cal_yd = compute_metrics_from_probs(ens_cal[mask], ref_labels[mask], tau_youden)
            m_raw_05 = compute_metrics_from_probs(ens_raw[mask], ref_labels[mask], 0.5)
            m_raw_05.update(_calibration_error_fields(ens_raw[mask], ref_labels[mask]))
            subsets[sub_name] = {
                "ens_cal_tau_f1": m_cal_f1,
                "ens_cal_05": m_cal_05,
                "ens_cal_tau_youden": m_cal_yd,
                "ens_raw_05": m_raw_05,
                "confusion_2x2_tau_f1": compute_confusion_2x2(ens_cal[mask], ref_labels[mask], tau_f1),
            }

        dca_report = {
            "rd_official": compute_dca(ens_cal[:, 3], ref_labels[:, 3]),
            "any_pathology_official": compute_dca(np.max(ens_cal, axis=1), any_y),
        }

        jr0 = jsonl_rows.get((arm, seeds[0]), {})
        erdes_summary: Dict[str, object] = {}
        if arm in erdes_clip_by_arm and erdes_ref is not None:
            es_seeds = sorted(erdes_clip_by_arm[arm].keys())
            ens_clip_p = np.mean([erdes_clip_by_arm[arm][s] for s in es_seeds], axis=0)
            tau_rd = float(tau_f1[3])
            nonrd_p = ens_clip_p[erdes_ref["nonrd_idx"]]
            pvd_p = ens_clip_p[erdes_ref["pvd_idx"]]
            erdes_summary = {
                "non_rd_vs_rd": _binary_clip_metrics(nonrd_p, erdes_ref["nonrd_y"], tau_rd, pi_source=pi_source_rd),
                "pvd_vs_rd": _binary_clip_metrics(pvd_p, erdes_ref["pvd_y"], tau_rd, pi_source=pi_source_rd),
            }

        raw_agg = _aggregate_seed_dicts(raw_seed_ms)
        cal_agg = _aggregate_seed_dicts(cal_seed_ms)
        arms_summary[arm] = {
            "arm": arm,
            "seeds": seeds,
            "calibrated": cal is not None,
            "tau_f1_frozen": [round(float(x), 4) for x in tau_f1],
            "tau_youden_frozen": [round(float(x), 4) for x in tau_youden],
            "raw_seed_agg_05": raw_agg,
            "cal_seed_agg_tau_f1": cal_agg,
            "oculo_subsets": subsets,
            "dca": dca_report,
            "erdes": erdes_summary if erdes_summary else None,
            "two_tier_val_post_fix_seed0": jr0.get("two_tier_val_post_fix"),
            "two_tier_test_seed0": jr0.get("two_tier_test"),
            "multi_angle_test_seed0": jr0.get("multi_angle_test"),
        }

        off_cal = subsets["official"]["ens_cal_tau_f1"]  # type: ignore[index]
        ded_cal = subsets.get("exact_dedup", {}).get("ens_cal_tau_f1", {})
        ph6_cal = subsets.get("phash6_dedup", {}).get("ens_cal_tau_f1", {})
        er_nr = (erdes_summary.get("non_rd_vs_rd") or {}) if erdes_summary else {}
        er_pvd = (erdes_summary.get("pvd_vs_rd") or {}) if erdes_summary else {}
        t4a_cyan = (jr0.get("two_tier_test") or {}).get("translucent_cyan", {})

        csv_rows.append(
            {
                "arm": arm,
                "n_seeds": len(seeds),
                "cal_seed_f1_mean": cal_agg["macro_f1"]["mean"],
                "cal_seed_f1_sd": cal_agg["macro_f1"]["sd"],
                "off_cal_ens_f1_tau": off_cal["macro_f1"],
                "off_ens_auroc": off_cal["macro_auroc"],
                "off_ens_map": off_cal["macro_map"],
                "off_cal_ece": off_cal["macro_ece"],
                "off_cal_brier": off_cal["macro_brier"],
                "off_rd_fpr_isome": off_cal["rd_fpr_isome"],
                "exact_dedup_f1": ded_cal.get("macro_f1", ""),
                "phash6_dedup_f1": ph6_cal.get("macro_f1", ""),
                "erdes_nonrd_auroc": er_nr.get("auroc", ""),
                "erdes_nonrd_map": er_nr.get("map", ""),
                "erdes_nonrd_f1_tau": (er_nr.get("at_frozen_tau") or {}).get("f1", ""),
                "erdes_pvd_auroc": er_pvd.get("auroc", ""),
                "erdes_pvd_map": er_pvd.get("map", ""),
                "erdes_pvd_f1_tau": (er_pvd.get("at_frozen_tau") or {}).get("f1", ""),
                "t4a_test_cyan_flip_pct": t4a_cyan.get("flip_pct", ""),
                "t4a_test_cyan_f1": t4a_cyan.get("pert_macro_f1", ""),
            }
        )

    # Family A: Oculo image-level paired bootstrap + Holm-Bonferroni
    rng = np.random.default_rng(args.boot_seed)
    boot_off = rng.integers(0, ref_labels.shape[0], size=(args.n_boot, ref_labels.shape[0]))
    family_a: List[Dict[str, object]] = []
    for cand, ref in FAMILY_A_PAIRS:
        if cand in preds_test and ref in preds_test:
            c_s = sorted(preds_test[cand].keys())
            r_s = sorted(preds_test[ref].keys())
            pc = np.mean([preds_test[cand][s]["cal_probs"] for s in c_s], axis=0)
            pr = np.mean([preds_test[ref][s]["cal_probs"] for s in r_s], axis=0)
            tc = cal_map[cand].get_thresholds("f1") if cand in cal_map else np.full(5, 0.5)
            tr = cal_map[ref].get_thresholds("f1") if ref in cal_map else np.full(5, 0.5)
            family_a.append(paired_bootstrap_multilabel_fast(pc, tc, pr, tr, ref_labels, boot_off, cand, ref))
    apply_holm_bonferroni(family_a, ["macro_f1", "macro_auroc", "macro_map", "rd_fpr_isome"])

    # Family B: ERDES video-clip-level paired bootstrap + Holm-Bonferroni
    family_b: List[Dict[str, object]] = []
    if erdes_ref is not None and erdes_clip_by_arm:
        boot_erdes = {
            "non_rd_vs_rd": rng.integers(0, len(erdes_ref["nonrd_y"]), size=(args.n_boot, len(erdes_ref["nonrd_y"]))),
            "pvd_vs_rd": rng.integers(0, len(erdes_ref["pvd_y"]), size=(args.n_boot, len(erdes_ref["pvd_y"]))),
        }
        for sp_name, cand, ref in FAMILY_B_SPECS:
            if cand in erdes_clip_by_arm and ref in erdes_clip_by_arm:
                idx_key = "nonrd_idx" if sp_name == "non_rd_vs_rd" else "pvd_idx"
                y_key = "nonrd_y" if sp_name == "non_rd_vs_rd" else "pvd_y"
                pc = np.mean([erdes_clip_by_arm[cand][s] for s in sorted(erdes_clip_by_arm[cand].keys())], axis=0)[erdes_ref[idx_key]]
                pr = np.mean([erdes_clip_by_arm[ref][s] for s in sorted(erdes_clip_by_arm[ref].keys())], axis=0)[erdes_ref[idx_key]]
                tc = float(cal_map[cand].get_thresholds("f1")[3]) if cand in cal_map else 0.5
                tr = float(cal_map[ref].get_thresholds("f1")[3]) if ref in cal_map else 0.5
                family_b.append(
                    _paired_bootstrap_binary_clip(
                        pc, tc, pr, tr, erdes_ref[y_key], boot_erdes[sp_name], sp_name, cand, ref
                    )
                )
        apply_holm_bonferroni(family_b, ["auroc", "map", "f1_tau"])

    summary = {
        "n_test_official": int(ref_labels.shape[0]),
        "n_test_exact_dedup": int(ref_exact.sum()),
        "n_test_phash6_dedup": int(ref_phash.sum()),
        "n_boot": int(args.n_boot),
        "boot_seed": int(args.boot_seed),
        "pi_source_rd": round(pi_source_rd, 4),
        "arms": arms_summary,
        "blocked_foundation_arms": blocked_arms,
        "family_a_oculo_holm": family_a,
        "family_b_erdes_clip_holm": family_b,
    }
    (exp_dir / "benchmark_confirmatory_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    with (exp_dir / "benchmark_confirmatory_comparison_table.csv").open("w", newline="", encoding="utf-8") as fc:
        writer = csv.DictWriter(fc, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    print(f"Wrote benchmark_confirmatory_summary.json & benchmark_confirmatory_comparison_table.csv ({len(csv_rows)} arms)", flush=True)


if __name__ == "__main__":
    main()
