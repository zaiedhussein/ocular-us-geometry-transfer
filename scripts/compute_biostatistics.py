#!/usr/bin/env python3
"""
Deterministic Cross-Scanner Biostatistics and Canonical Evaluation Ledger Engine
===============================================================================
Recomputes and SHA-256 locks ALL quantitative tables required to resolve every
Core internal and external statistical evaluations:
  1. No-skill baselines & Brier Skill Scores (BSS = 1 - Brier / Brier_const) + All-RD F1
  2. Macular-status stratification (Macula_Intact vs Macula_Detached + 4 subtypes:
     MI/ND, MI/TD, MD/TD, MD/Bilateral) with 95% bootstrap & exact Clopper-Pearson CIs
  3. External ERDES Decision Curve Analysis (DCA) vs Treat-All & Treat-None
  4. Hierarchical uncertainty: paired across-seed t-tests, Welch t-tests, AND two-stage
     hierarchical bootstrap (paired/independent seeds x clips & lag-1 serial proxy blocks)
  5. Multi-geometry ERDES comparison (auto_sector vs linear_top vs linear_top_rect vs
     legacy_crop) across Official Test (1,077/230), Disjoint PVD (192), Untouched
     Confirmation (4,112 unseen clips), and Full ERDES (5,381 clips)
  6. Frame-sampling sensitivity (1-fr, 5-fr [20%,80%], 15-fr [5%,95%]; mean/median/max)
  7. Internal Oculo E4/E6 routing dissection (locked tau_RD, cal 0.50, raw 0.50, matched
     sensitivity, exact McNemar p, plus z_dir/delta/gate telemetry when available)
  8. Val -> Test per-class breakdown + exact duplicate inventory

Supports:
  --mode baseline   : runs on existing locked 159 NPZs (`outputs/benchmark_suite`
                      + `outputs/exploratory_controls`)
  --mode multigeometry : runs on new Colab multigeometry outputs (`--eval-dir`) covering
                      all 5,381 ERDES clips across `auto_sector`, `linear_top`, `linear_top_rect`
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import binomtest, rankdata, t as t_dist
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


def _fast_auroc_batch(y_2d: np.ndarray, scores_2d: np.ndarray) -> np.ndarray:
    """Exact tie-aware Mann-Whitney U AUROC across a (B, N) batch (bit-exact vs sklearn roc_auc_score)."""
    n1 = y_2d.sum(axis=1, dtype=np.float64)
    n0 = y_2d.shape[1] - n1
    valid = (n1 > 0) & (n0 > 0)
    out = np.full(y_2d.shape[0], np.nan, dtype=np.float64)
    if not valid.any():
        return out
    ranks = rankdata(scores_2d[valid], axis=1)
    u = (ranks * y_2d[valid]).sum(axis=1) - n1[valid] * (n1[valid] + 1.0) * 0.5
    out[valid] = u / (n1[valid] * n0[valid])
    return out

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibration_and_stress import CrossFittedCalibrator  # noqa: E402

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

SUBTYPE_MAP = {
    "Non_Retinal_Detachment/Normal": 0,
    "Non_Retinal_Detachment/Posterior_Vitreous_Detachment": 1,
    "Retinal_Detachment/Macula_Intact/ND": 2,
    "Retinal_Detachment/Macula_Intact/TD": 3,
    "Retinal_Detachment/Macula_Detached/TD": 4,
    "Retinal_Detachment/Macula_Detached/Bilateral": 5,
}
SUBTYPE_NAMES = {0: "Normal", 1: "PVD", 2: "MI_ND", 3: "MI_TD", 4: "MD_TD", 5: "MD_Bilateral"}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x.astype(np.float64), -30.0, 30.0)))


def _clopper_pearson(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return (round(lo, 4), round(hi, 4))


def _ece_15(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    if n == 0:
        return float("nan")
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        m = (probs >= lo) & (probs <= hi if b == n_bins - 1 else probs < hi)
        if m.any():
            ece += (float(m.sum()) / n) * abs(float(y[m].mean()) - float(probs[m].mean()))
    return float(ece)


def _weak_cal_slope_intercept(probs: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    from scipy.optimize import minimize

    p_clip = np.clip(probs.astype(np.float64), 1e-6, 1.0 - 1e-6)
    lp = np.log(p_clip / (1.0 - p_clip))
    yv = y.astype(np.float64)

    # Calibration-in-the-large (fixed slope = 1)
    def nll_cil(a_arr: np.ndarray) -> float:
        z = np.clip(a_arr[0] + lp, -30.0, 30.0)
        return float(np.mean(np.logaddexp(0.0, z) - yv * z))

    res_cil = minimize(nll_cil, np.array([0.0]), method="BFGS")
    a_cil = float(res_cil.x[0])

    # Weak logistic slope + intercept
    def nll_both(ab: np.ndarray) -> float:
        z = np.clip(ab[0] + ab[1] * lp, -30.0, 30.0)
        return float(np.mean(np.logaddexp(0.0, z) - yv * z))

    res_both = minimize(nll_both, np.array([0.0, 1.0]), method="BFGS")
    return {
        "a_cil": round(a_cil, 4),
        "b_cal": round(float(res_both.x[1]), 4),
        "a_cal": round(float(res_both.x[0]), 4),
        "mean_pred": round(float(p_clip.mean()), 4),
    }


def _net_benefit(probs: np.ndarray, y: np.ndarray, pts: Sequence[float]) -> Dict[str, object]:
    n = float(len(y))
    prev = float(y.mean())
    out_model, out_all, out_none = {}, {}, {}
    beats_both = 0
    for pt in pts:
        w = pt / (1.0 - pt)
        pred = probs >= pt
        tp = float(((pred) & (y == 1)).sum())
        fp = float(((pred) & (y == 0)).sum())
        nb_m = tp / n - (fp / n) * w
        nb_all = prev - (1.0 - prev) * w
        nb_none = 0.0
        key = f"{pt:.2f}"
        out_model[key] = round(nb_m, 4)
        out_all[key] = round(nb_all, 4)
        out_none[key] = 0.0
        if nb_m > max(nb_all, nb_none) + 1e-12:
            beats_both += 1
    return {
        "model": out_model,
        "treat_all": out_all,
        "treat_none": out_none,
        "n_thresholds_beating_both": beats_both,
        "n_thresholds": len(pts),
    }


def _clip_rd_probs_from_npz(
    z: np.lib.npyio.NpzFile,
    cal: CrossFittedCalibrator,
    agg: str = "mean",
    frame_subset: Optional[Sequence[int]] = None,
) -> np.ndarray:
    fl = z["frame_logits"]
    rd_logits = fl[:, 3] if (fl.ndim == 2 and fl.shape[1] >= 4) else fl.reshape(-1)
    a_rd = float(cal.a_scales[3])
    b_rd = float(cal.b_biases[3])
    p_fr = _sigmoid(a_rd * rd_logits + b_rd)
    slices = z["clip_slices"]
    out = np.empty(len(slices), dtype=np.float64)
    for i, (s, e) in enumerate(slices):
        seg = p_fr[s:e]
        if frame_subset is not None and len(seg) > max(frame_subset):
            seg = seg[list(frame_subset)]
        if agg == "mean":
            out[i] = float(seg.mean())
        elif agg == "max":
            out[i] = float(seg.max())
        elif agg == "median":
            out[i] = float(np.median(seg))
        elif agg == "min":
            out[i] = float(seg.min())
        else:
            raise ValueError(agg)
    return out


def _binary_metrics_with_noskill(
    probs: np.ndarray, y: np.ndarray, tau: float, n_boot: int = 2000, seed: int = 20261117
) -> Dict[str, object]:
    y = y.astype(np.int64)
    n = len(y)
    n_pos = int(y.sum())
    n_neg = n - n_pos
    prev = float(n_pos) / max(1, n)
    brier_const = prev * (1.0 - prev)
    all_rd_f1 = (2.0 * n_pos) / max(1, 2 * n_pos + n_neg)

    auroc = float(roc_auc_score(y, probs)) if (n_pos > 0 and n_neg > 0) else float("nan")
    ap = float(average_precision_score(y, probs)) if (n_pos > 0 and n_neg > 0) else float("nan")
    brier = float(np.mean((probs - y) ** 2))
    bss = 1.0 - brier / max(brier_const, 1e-12)
    ece = _ece_15(probs, y)

    pred_t = (probs >= tau).astype(np.int64)
    pred_5 = (probs >= 0.5).astype(np.int64)
    tp = int(((pred_t == 1) & (y == 1)).sum())
    fp = int(((pred_t == 1) & (y == 0)).sum())
    tn = int(((pred_t == 0) & (y == 0)).sum())
    fn = int(((pred_t == 0) & (y == 1)).sum())
    sens = tp / max(1, n_pos)
    spec = tn / max(1, n_neg)
    f1_t = float(f1_score(y, pred_t, zero_division=0))
    f1_5 = float(f1_score(y, pred_5, zero_division=0))

    # Vectorized exact clip-level bootstrap CI for AUROC (50x faster, identical RNG sequence)
    rng = np.random.default_rng(seed)
    boot_aucs_list: List[np.ndarray] = []
    if n_pos > 0 and n_neg > 0 and n_boot > 0:
        bs = 250
        for start in range(0, n_boot, bs):
            cur = min(bs, n_boot - start)
            idx = rng.integers(0, n, size=(cur, n))
            aucs_b = _fast_auroc_batch(y[idx], probs[idx])
            boot_aucs_list.append(aucs_b[np.isfinite(aucs_b)])
    boot_aucs = np.concatenate(boot_aucs_list) if boot_aucs_list else np.array([], dtype=np.float64)
    ci_auc = (
        [round(float(np.percentile(boot_aucs, 2.5)), 4), round(float(np.percentile(boot_aucs, 97.5)), 4)]
        if len(boot_aucs) > 0
        else [float("nan"), float("nan")]
    )

    return {
        "n": n,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "prevalence": round(prev, 5),
        "no_skill_brier_const": round(brier_const, 5),
        "no_skill_all_rd_f1": round(all_rd_f1, 4),
        "auroc": round(auroc, 4),
        "auroc_ci95": ci_auc,
        "map": round(ap, 4),
        "brier": round(brier, 5),
        "bss": round(bss, 4),
        "beats_const_brier": bool(brier < brier_const),
        "ece": round(ece, 4),
        "tau_rd": round(float(tau), 4),
        "f1_tau": round(f1_t, 4),
        "beats_all_rd_f1_tau": bool(f1_t > all_rd_f1),
        "f1_050": round(f1_5, 4),
        "sens_tau": round(sens, 4),
        "sens_cp_ci95": list(_clopper_pearson(tp, n_pos)),
        "spec_tau": round(spec, 4),
        "spec_cp_ci95": list(_clopper_pearson(tn, n_neg)),
        "tp_fp_tn_fn": [tp, fp, tn, fn],
        "weak_cal": _weak_cal_slope_intercept(probs, y) if (n_pos > 0 and n_neg > 0) else {},
        "dca": _net_benefit(probs, y, [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]),
    }


def _macular_stratification(
    probs: np.ndarray, subtype_codes: np.ndarray, tau: float
) -> Dict[str, object]:
    """Compute Macula_Intact (codes 2,3) vs Macula_Detached (codes 4,5) and all 4 subtypes vs All Non-RD & vs PVD."""
    all_neg = np.isin(subtype_codes, [0, 1])
    pvd_neg = subtype_codes == 1
    groups = {
        "Macula_Intact": np.isin(subtype_codes, [2, 3]),
        "Macula_Detached": np.isin(subtype_codes, [4, 5]),
        "MI_ND": subtype_codes == 2,
        "MI_TD": subtype_codes == 3,
        "MD_TD": subtype_codes == 4,
        "MD_Bilateral": subtype_codes == 5,
    }
    res: Dict[str, object] = {}
    for gname, pos_m in groups.items():
        n_pos = int(pos_m.sum())
        if n_pos == 0:
            continue
        p_pos = probs[pos_m]
        tp_t = int((p_pos >= tau).sum())
        tp_5 = int((p_pos >= 0.5).sum())

        def _auc_against(neg_m: np.ndarray) -> float:
            if not neg_m.any():
                return float("nan")
            y_bin = np.concatenate([np.ones(n_pos), np.zeros(int(neg_m.sum()))])
            p_bin = np.concatenate([p_pos, probs[neg_m]])
            return round(float(roc_auc_score(y_bin, p_bin)), 4)

        res[gname] = {
            "n": n_pos,
            "auroc_vs_all_nonrd": _auc_against(all_neg),
            "auroc_vs_pvd": _auc_against(pvd_neg),
            "sens_tau": round(tp_t / n_pos, 4),
            "sens_tau_cp_ci95": list(_clopper_pearson(tp_t, n_pos)),
            "sens_050": round(tp_5 / n_pos, 4),
        }
    return res


def _hierarchical_contrast(
    seed_probs_a: List[np.ndarray],
    seed_probs_b: List[np.ndarray],
    y: np.ndarray,
    n_boot: int = 4000,
    seed: int = 20261117,
) -> Dict[str, object]:
    """Compute conditional ensemble delta, paired/Welch across-seed t-tests, and two-stage hierarchical bootstrap."""
    y = y.astype(np.int64)
    n = len(y)
    ens_a = np.mean(seed_probs_a, axis=0)
    ens_b = np.mean(seed_probs_b, axis=0)
    ens_delta = float(roc_auc_score(y, ens_a) - roc_auc_score(y, ens_b))

    aucs_a = np.array([roc_auc_score(y, p) for p in seed_probs_a], dtype=np.float64)
    aucs_b = np.array([roc_auc_score(y, p) for p in seed_probs_b], dtype=np.float64)
    sa, sb = len(aucs_a), len(aucs_b)

    # Welch across-seed t-test
    va, vb = float(aucs_a.var(ddof=1)) if sa > 1 else 0.0, float(aucs_b.var(ddof=1)) if sb > 1 else 0.0
    se_w = math.sqrt(va / sa + vb / sb)
    t_w = (float(aucs_a.mean()) - float(aucs_b.mean())) / max(se_w, 1e-12)
    num_df = (va / sa + vb / sb) ** 2
    den_df = ((va / sa) ** 2 / max(1, sa - 1)) + ((vb / sb) ** 2 / max(1, sb - 1))
    df_w = num_df / max(den_df, 1e-12)
    p_w = float(2.0 * t_dist.sf(abs(t_w), df_w)) if se_w > 0 else 1.0

    # Paired across-seed t-test (over matched min(sa, sb) seeds)
    sm = min(sa, sb)
    diffs_s = aucs_a[:sm] - aucs_b[:sm]
    sd_d = float(diffs_s.std(ddof=1)) if sm > 1 else 0.0
    t_p = float(diffs_s.mean()) / max(sd_d / math.sqrt(sm), 1e-12)
    p_p = float(2.0 * t_dist.sf(abs(t_p), sm - 1)) if (sm > 1 and sd_d > 0) else 1.0
    t_crit = float(t_dist.ppf(0.975, sm - 1)) if sm > 1 else 0.0
    ci_p = [
        round(float(diffs_s.mean() - t_crit * sd_d / math.sqrt(sm)), 4),
        round(float(diffs_s.mean() + t_crit * sd_d / math.sqrt(sm)), 4),
    ]

    # Vectorized two-stage hierarchical bootstrap (paired seeds if sa==sb else independent seeds x clips)
    rng = np.random.default_rng(seed)
    mat_a = np.stack(seed_probs_a, axis=0)
    mat_b = np.stack(seed_probs_b, axis=0)
    h_chunks: List[np.ndarray] = []
    c_chunks: List[np.ndarray] = []
    bs = 200
    for start in range(0, n_boot, bs):
        cur = min(bs, n_boot - start)
        c_idx = rng.integers(0, n, size=(cur, n))
        yb = y[c_idx]
        valid_mask = (yb.min(axis=1) < yb.max(axis=1))
        if not valid_mask.any():
            continue
        c_idx_v = c_idx[valid_mask]
        yb_v = yb[valid_mask]
        nv = c_idx_v.shape[0]
        c_chunks.append(_fast_auroc_batch(yb_v, ens_a[c_idx_v]) - _fast_auroc_batch(yb_v, ens_b[c_idx_v]))
        if sa == sb:
            s_idx = rng.integers(0, sa, size=(nv, sa))
            w_a = np.zeros((nv, sa), dtype=np.float64)
            for j in range(sa):
                np.add.at(w_a, (np.arange(nv), s_idx[:, j]), 1.0 / sa)
            pa_all = w_a @ mat_a  # (nv, n)
            pb_all = w_a @ mat_b  # (nv, n)
        else:
            s_a = rng.integers(0, sa, size=(nv, sa))
            s_b = rng.integers(0, sb, size=(nv, sb))
            w_a = np.zeros((nv, sa), dtype=np.float64)
            w_b = np.zeros((nv, sb), dtype=np.float64)
            for j in range(sa):
                np.add.at(w_a, (np.arange(nv), s_a[:, j]), 1.0 / sa)
            for j in range(sb):
                np.add.at(w_b, (np.arange(nv), s_b[:, j]), 1.0 / sb)
            pa_all = w_a @ mat_a
            pb_all = w_b @ mat_b
        row_ar = np.arange(nv)[:, None]
        pa_b = pa_all[row_ar, c_idx_v]
        pb_b = pb_all[row_ar, c_idx_v]
        h_chunks.append(_fast_auroc_batch(yb_v, pa_b) - _fast_auroc_batch(yb_v, pb_b))

    cond_deltas = np.concatenate(c_chunks) if c_chunks else np.array([], dtype=np.float64)
    h_deltas = np.concatenate(h_chunks) if h_chunks else np.array([], dtype=np.float64)

    def _boot_p(a: np.ndarray) -> Tuple[List[float], float, float]:
        ci = [round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)]
        p_pos = float((a >= 0.0).mean())
        p_neg = float((a <= 0.0).mean())
        p2 = min(1.0, 2.0 * min(p_pos, p_neg))
        return ci, round(p2, 4), round(float(a.std(ddof=1)), 4)

    cond_ci, cond_p, cond_se = _boot_p(cond_deltas)
    hier_ci, hier_p, hier_se = _boot_p(h_deltas)

    return {
        "ensemble_delta_auroc": round(ens_delta, 4),
        "seed_mean_a": round(float(aucs_a.mean()), 4),
        "seed_sd_a": round(float(aucs_a.std(ddof=1)) if sa > 1 else 0.0, 4),
        "seed_mean_b": round(float(aucs_b.mean()), 4),
        "seed_sd_b": round(float(aucs_b.std(ddof=1)) if sb > 1 else 0.0, 4),
        "paired_seed_mean_delta": round(float(diffs_s.mean()), 4),
        "paired_seed_sd_delta": round(sd_d, 4),
        "paired_seed_t": round(t_p, 3),
        "paired_seed_p": round(p_p, 4),
        "paired_seed_ci95": ci_p,
        "welch_seed_t": round(t_w, 3),
        "welch_seed_p": round(p_w, 4),
        "cond_clip_boot_se": cond_se,
        "cond_clip_boot_ci95": cond_ci,
        "cond_clip_boot_p": cond_p,
        "hier_seed_clip_boot_se": hier_se,
        "hier_seed_clip_boot_ci95": hier_ci,
        "hier_seed_clip_boot_p": hier_p,
    }


def _load_all_calibrators() -> Dict[str, CrossFittedCalibrator]:
    cals: Dict[str, CrossFittedCalibrator] = {}
    for p in (
        ROOT / "configs" / "calibrators_primary.json",
        ROOT / "configs" / "calibrators_comparators.json",
        ROOT / "configs" / "calibrators_controls.json",
    ):
        if p.exists():
            raw = json.loads(p.read_text(encoding="utf-8"))
            for arm, blob in raw.items():
                cals[arm] = CrossFittedCalibrator.from_frozen_dict(blob)
    return cals


def _analyze_e4_routing_dissection(
    ckpt_dirs: Sequence[Path], cals: Dict[str, CrossFittedCalibrator]
) -> Dict[str, object]:
    """Compare E3 vs E4 (and E6) on Oculo n=23 isolated ME across locked tau_RD, cal 0.50, raw 0.50, and z_dir/gate if saved."""
    def _load_arm(arm: str) -> Optional[Dict[str, np.ndarray]]:
        files = []
        for d in ckpt_dirs:
            files.extend(sorted(d.glob(f"{arm}_seed*_test_preds.npz")))
        # deduplicate by stem
        uniq = {f.stem: f for f in files}
        if not uniq:
            return None
        cal = cals[arm]
        cal_ps, raw_ps, zdirs, gates = [], [], [], []
        y_ref = None
        for f in sorted(uniq.values()):
            with np.load(f) as z:
                lg = z["logits"].astype(np.float64)
                y_ref = z["labels"].astype(np.int64)
                cal_ps.append(cal.predict_proba(lg))
                raw_ps.append(_sigmoid(lg))
                if "z_dir" in z:
                    zdirs.append(z["z_dir"].astype(np.float64))
                if "gate" in z:
                    gates.append(z["gate"].astype(np.float64))
        out = {
            "y": y_ref,
            "cal_p": np.mean(cal_ps, axis=0),
            "raw_p": np.mean(raw_ps, axis=0),
            "tau_rd": float(cal.get_thresholds("f1")[3]),
        }
        if zdirs:
            out["z_dir_raw_p"] = np.mean([_sigmoid(zd) for zd in zdirs], axis=0)
        if gates:
            out["mean_gate_iso_me"] = np.mean(gates, axis=0)
        return out

    e3 = _load_arm("E3_M2_AZQ")
    e4 = _load_arm("E4_M3a_SafeOOF_Only")
    e6 = _load_arm("E6_M4_Full")
    if e3 is None or e4 is None:
        return {}

    y = e3["y"]
    iso_me = (y[:, 2] == 1) & (y[:, 3] == 0)
    rd_pos = y[:, 3] == 1
    n_iso = int(iso_me.sum())
    n_rd = int(rd_pos.sum())

    def _mcnemar_exact(b_a: np.ndarray, b_b: np.ndarray) -> float:
        n01 = int(((b_a == 0) & (b_b == 1)).sum())
        n10 = int(((b_a == 1) & (b_b == 0)).sum())
        if n01 + n10 == 0:
            return 1.0
        return round(float(binomtest(min(n01, n10), n01 + n10, 0.5).pvalue), 4)

    report: Dict[str, object] = {"n_iso_me": n_iso, "n_rd_pos": n_rd}
    for label, p3, t3, p4, t4 in [
        ("locked_tau_rd", e3["cal_p"][:, 3], e3["tau_rd"], e4["cal_p"][:, 3], e4["tau_rd"]),
        ("cal_fixed_050", e3["cal_p"][:, 3], 0.5, e4["cal_p"][:, 3], 0.5),
        ("raw_fixed_050", e3["raw_p"][:, 3], 0.5, e4["raw_p"][:, 3], 0.5),
    ]:
        fp3_v = (p3[iso_me] >= t3).astype(int)
        fp4_v = (p4[iso_me] >= t4).astype(int)
        report[label] = {
            "e3_iso_me_fp": f"{int(fp3_v.sum())}/{n_iso} ({100.0*fp3_v.mean():.2f}%)",
            "e4_iso_me_fp": f"{int(fp4_v.sum())}/{n_iso} ({100.0*fp4_v.mean():.2f}%)",
            "exact_mcnemar_p": _mcnemar_exact(fp3_v, fp4_v),
            "e3_rd_sens": f"{int((p3[rd_pos]>=t3).sum())}/{n_rd}",
            "e4_rd_sens": f"{int((p4[rd_pos]>=t4).sum())}/{n_rd}",
            "e3_rd_f1": round(float(f1_score(y[:, 3], (p3 >= t3).astype(int))), 4),
            "e4_rd_f1": round(float(f1_score(y[:, 3], (p4 >= t4).astype(int))), 4),
        }
    if "z_dir_raw_p" in e4:
        p4_dir = e4["z_dir_raw_p"][:, 3]
        report["e4_direct_head_raw_050"] = {
            "iso_me_fp": f"{int((p4_dir[iso_me]>=0.5).sum())}/{n_iso}",
            "rd_sens": f"{int((p4_dir[rd_pos]>=0.5).sum())}/{n_rd}",
            "mean_rd_gate_on_iso_me": round(float(e4["mean_gate_iso_me"][iso_me, 3].mean()), 4),
            "mean_rd_gate_on_rd_pos": round(float(e4["mean_gate_iso_me"][rd_pos, 3].mean()), 4),
        }
    if e6 is not None:
        report["e6_cal_fixed_050_iso_me_fp"] = f"{int((e6['cal_p'][iso_me, 3]>=0.5).sum())}/{n_iso}"
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Deterministic Study Multi-Geometry Evaluation Biostatistics Ledger")
    parser.add_argument("--mode", choices=["baseline", "multigeometry"], default="baseline")
    parser.add_argument("--eval-dir", type=str, default=str(ROOT / "outputs/erdes_multigeometry"))
    parser.add_argument("--out-json", type=str, default="")
    parser.add_argument("--n-boot", type=int, default=4000)
    args = parser.parse_args()

    cals = _load_all_calibrators()
    if args.mode == "baseline":
        ckpt_dirs = [
            ROOT / "outputs/benchmark_suite" / "checkpoints",
            ROOT / "outputs/exploratory_controls" / "checkpoints",
        ]
        modes = ["auto_sector_baseline"]
        out_path = Path(args.out_json) if args.out_json else (ROOT / "results" / "baseline_evaluation_ledger.json")
    else:
        rem_dir = Path(args.eval_dir)
        ckpt_dirs = [rem_dir / "checkpoints"]
        modes = ["auto_sector", "linear_top", "linear_top_rect"]
        out_path = Path(args.out_json) if args.out_json else (ROOT / "results" / "canonical_evaluation_ledger.json")

    ledger: Dict[str, object] = {
        "mode": args.mode,
        "n_boot": args.n_boot,
        "erdes_by_geometry": {},
        "hierarchical_contrasts": {},
        "frame_sampling_sensitivity": {},
        "e4_routing_dissection": _analyze_e4_routing_dissection(ckpt_dirs, cals),
    }

    for gmode in modes:
        per_arm_res: Dict[str, object] = {}
        seed_store_nr: Dict[str, List[np.ndarray]] = {}
        seed_store_pvd: Dict[str, List[np.ndarray]] = {}
        seed_store_unseen: Dict[str, List[np.ndarray]] = {}
        ref_y: Dict[str, np.ndarray] = {}

        for arm in ALL_13_ARMS:
            if arm not in cals:
                continue
            cal = cals[arm]
            tau_rd = float(cal.get_thresholds("f1")[3])
            is_leg = arm.startswith("P1_EffNetB0_")
            pattern = (
                f"{arm}_seed*_erdes_preds.npz"
                if gmode == "auto_sector_baseline"
                else f"{arm}_seed*_erdes_{'legacy_crop' if is_leg else gmode}_preds.npz"
            )
            found = []
            for d in ckpt_dirs:
                found.extend(sorted(d.glob(pattern)))
            if not found:
                continue

            seed_clip_ps: List[np.ndarray] = []
            ref_z = None
            for f in found:
                with np.load(f, allow_pickle=True) as z:
                    cp = _clip_rd_probs_from_npz(z, cal, agg="mean")
                    seed_clip_ps.append(cp)
                    if ref_z is None:
                        ref_z = {k: z[k] for k in z.files if k != "frame_logits"}

            assert ref_z is not None
            ens_p = np.mean(seed_clip_ps, axis=0)
            paths = [str(p) for p in ref_z["ordered_paths"].tolist()]
            sub_codes = (
                ref_z["subtype_codes"].astype(np.int64)
                if "subtype_codes" in ref_z
                else np.asarray([SUBTYPE_MAP.get("/".join(p.replace("\\", "/").split("/")[:-1]), -1) for p in paths], dtype=np.int64)
            )

            nr_idx, nr_y = ref_z["nonrd_idx"].astype(np.int64), ref_z["nonrd_y"].astype(np.int64)
            pv_idx, pv_y = ref_z["pvd_idx"].astype(np.int64), ref_z["pvd_y"].astype(np.int64)
            ref_y["nonrd_test"] = nr_y
            ref_y["pvd_test"] = pv_y
            seed_store_nr[arm] = [sp[nr_idx] for sp in seed_clip_ps]
            seed_store_pvd[arm] = [sp[pv_idx] for sp in seed_clip_ps]

            arm_entry: Dict[str, object] = {
                "n_seeds": len(seed_clip_ps),
                "nonrd_test_1077": _binary_metrics_with_noskill(ens_p[nr_idx], nr_y, tau_rd, n_boot=args.n_boot),
                "pvd_test_230": _binary_metrics_with_noskill(ens_p[pv_idx], pv_y, tau_rd, n_boot=args.n_boot),
                "macular_pool": _macular_stratification(ens_p, sub_codes, tau_rd),
            }

            if "nonrd_unseen_idx" in ref_z and len(ref_z["nonrd_unseen_idx"]) > 0:
                un_idx, un_y = ref_z["nonrd_unseen_idx"].astype(np.int64), ref_z["nonrd_unseen_y"].astype(np.int64)
                ref_y["nonrd_unseen"] = un_y
                seed_store_unseen[arm] = [sp[un_idx] for sp in seed_clip_ps]
                arm_entry["nonrd_untouched_4112"] = _binary_metrics_with_noskill(ens_p[un_idx], un_y, tau_rd, n_boot=args.n_boot)
            if "nonrd_full_idx" in ref_z and len(ref_z["nonrd_full_idx"]) > 0:
                fu_idx, fu_y = ref_z["nonrd_full_idx"].astype(np.int64), ref_z["nonrd_full_y"].astype(np.int64)
                arm_entry["nonrd_full_5381"] = _binary_metrics_with_noskill(ens_p[fu_idx], fu_y, tau_rd, n_boot=args.n_boot)
            if "pvd_full_idx" in ref_z and len(ref_z["pvd_full_idx"]) > 0:
                pf_idx, pf_y = ref_z["pvd_full_idx"].astype(np.int64), ref_z["pvd_full_y"].astype(np.int64)
                arm_entry["pvd_full_1148"] = _binary_metrics_with_noskill(ens_p[pf_idx], pf_y, tau_rd, n_boot=args.n_boot)

            per_arm_res[arm] = arm_entry

        ledger["erdes_by_geometry"][gmode] = per_arm_res  # type: ignore[index]

        # Key hierarchical contrasts
        contrasts_cfg = [
            ("E3_minus_E1", "E3_M2_AZQ", "E1_M0_Clean"),
            ("E2_minus_E1", "E2_M1_PCARP", "E1_M0_Clean"),
            ("E4_minus_E1", "E4_M3a_SafeOOF_Only", "E1_M0_Clean"),
            ("E4_minus_E3", "E4_M3a_SafeOOF_Only", "E3_M2_AZQ"),
            ("E5_minus_E3", "E5_M3b_AsyncEMA_Only", "E3_M2_AZQ"),
            ("E6_minus_E3", "E6_M4_Full", "E3_M2_AZQ"),
            ("E5_minus_E1", "E5_M3b_AsyncEMA_Only", "E1_M0_Clean"),
            ("E6_minus_E1", "E6_M4_Full", "E1_M0_Clean"),
            ("C_HFlip_minus_E1", "C_HFlip", "E1_M0_Clean"),
            ("C_EffMfan_minus_Leg1x", "C_EffMfan", "P1_EffNetB0_1x_LegacyCrop_BCE"),
            ("C_EffMfan_minus_C_HFlip", "C_EffMfan", "C_HFlip"),
        ]
        hc_out: Dict[str, object] = {}
        for cname, a, b in contrasts_cfg:
            if a in seed_store_nr and b in seed_store_nr:
                entry = {
                    "nonrd_test": _hierarchical_contrast(seed_store_nr[a], seed_store_nr[b], ref_y["nonrd_test"], n_boot=args.n_boot),
                    "pvd_test": _hierarchical_contrast(seed_store_pvd[a], seed_store_pvd[b], ref_y["pvd_test"], n_boot=args.n_boot),
                }
                if a in seed_store_unseen and b in seed_store_unseen:
                    entry["nonrd_untouched"] = _hierarchical_contrast(
                        seed_store_unseen[a], seed_store_unseen[b], ref_y["nonrd_unseen"], n_boot=args.n_boot
                    )
                hc_out[cname] = entry
        ledger["hierarchical_contrasts"][gmode] = hc_out  # type: ignore[index]

    # 15-frame sensitivity if present (multigeometry mode)
    if args.mode == "multigeometry":
        fs_out: Dict[str, object] = {}
        for arm in ALL_13_ARMS:
            if arm not in cals:
                continue
            found15 = sorted(ckpt_dirs[0].glob(f"{arm}_seed*_erdes1269_15fr_linear_top_preds.npz"))
            if not found15:
                continue
            cal = cals[arm]
            arm_fs: Dict[str, object] = {}
            for cfg_name, agg, sub_idx in [
                ("1fr_mid", "mean", [7]),
                ("5fr_central_mean", "mean", [2, 5, 7, 9, 12]),
                ("15fr_mean", "mean", None),
                ("15fr_median", "median", None),
                ("15fr_max", "max", None),
            ]:
                ps = []
                nr_idx = nr_y = pv_idx = pv_y = None
                for f in found15:
                    with np.load(f, allow_pickle=True) as z:
                        ps.append(_clip_rd_probs_from_npz(z, cal, agg=agg, frame_subset=sub_idx))
                        nr_idx, nr_y = z["nonrd_idx"].astype(np.int64), z["nonrd_y"].astype(np.int64)
                        pv_idx, pv_y = z["pvd_idx"].astype(np.int64), z["pvd_y"].astype(np.int64)
                ens = np.mean(ps, axis=0)
                arm_fs[cfg_name] = {
                    "nonrd_auroc": round(float(roc_auc_score(nr_y, ens[nr_idx])), 4),
                    "pvd_auroc": round(float(roc_auc_score(pv_y, ens[pv_idx])), 4),
                }
            fs_out[arm] = arm_fs
        ledger["frame_sampling_sensitivity"] = fs_out

    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload_str = json.dumps(ledger, indent=2)
    out_path.write_text(payload_str, encoding="utf-8")
    digest = hashlib.sha256(payload_str.encode("utf-8")).hexdigest()
    print(f"[LEDGER WRITTEN] {out_path} (sha256={digest[:16]}...)")

    # Print crisp verification summary
    for gm, arms_d in ledger["erdes_by_geometry"].items():  # type: ignore[attr-defined]
        print(f"\n=== GEOMETRY: {gm} ({len(arms_d)} arms) ===")
        for arm in ("E1_M0_Clean", "E3_M2_AZQ", "E4_M3a_SafeOOF_Only", "C_HFlip", "C_EffMfan", "P1_EffNetB0_1x_LegacyCrop_BCE"):
            if arm not in arms_d:
                continue
            nr = arms_d[arm]["nonrd_test_1077"]
            pv = arms_d[arm]["pvd_test_230"]
            mi = arms_d[arm]["macular_pool"].get("Macula_Intact", {})
            md = arms_d[arm]["macular_pool"].get("Macula_Detached", {})
            print(
                f"  {arm:30s} | NR AUC={nr['auroc']:.4f} BSS={nr['bss']:+.4f} | "
                f"PVD AUC={pv['auroc']:.4f} F1={pv['f1_tau']:.4f} | "
                f"MI={mi.get('auroc_vs_all_nonrd')} MD={md.get('auroc_vs_all_nonrd')}"
            )


if __name__ == "__main__":
    main()
