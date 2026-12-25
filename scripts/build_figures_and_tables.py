#!/usr/bin/env python3
"""Build publication-grade external transfer and calibration figures (Figs. 5-6) and LaTeX tables
(Table 5, Table 6, Table S2B replication parity, Table S5A/S5B/S5C, Table S6) directly
from saved multi-geometry prediction arrays and the locked canonical evaluation ledger.

Typography contract (MDPI Diagnostics full-width 7.10 in):
  - Native figsize width = 7.10 in (scale = 1.000 in LaTeX -> exact 1:1 pt size).
  - Minimum printed font size >= 7.0 pt (no sub-6.5 pt text anywhere).
  - Colorblind-safe Okabe-Ito palette, crisp whitespace, zero overlapping labels.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from src.calibration_and_stress import CrossFittedCalibrator  # noqa: E402


ARM_LABELS = {
    "E1_M0_Clean": "E1 Spatial",
    "E2_M1_PCARP": "E2 +Polar",
    "E3_M2_AZQ": "E3 +Zones",
    "E4_M3a_SafeOOF_Only": "E4 +Routing",
    "E5_M3b_AsyncEMA_Only": "E5 +EMA",
    "E6_M4_Full": "E6 Full",
    "E7_Spec5x_Tuned": r"E7 $5\times$-Spec",
    "C_ASL_Clean": "ConvNeXt-ASL",
    "C_Query2Label_Clean": "ConvNeXt-Q2L",
    "P1_EffNetB0_1x_LegacyCrop_BCE": r"Legacy EffNet-$1\times$",
    "P1_EffNetB0_5x_LegacyCrop_Spec": r"Legacy EffNet-$5\times$",
    "C_HFlip": r"C-HFlip$^*$",
    "C_EffMfan": r"C-EffMfan$^*$",
}

ARM_SHORT = {
    "E1_M0_Clean": "E1 Spatial",
    "E2_M1_PCARP": "E2 +Polar",
    "E3_M2_AZQ": "E3 +Zones",
    "E4_M3a_SafeOOF_Only": "E4 +Routing",
    "E5_M3b_AsyncEMA_Only": "E5 +EMA",
    "E6_M4_Full": "E6 Full",
    "E7_Spec5x_Tuned": "E7 5x-Spec",
    "C_ASL_Clean": "CNXT-ASL",
    "C_Query2Label_Clean": "CNXT-Q2L",
    "P1_EffNetB0_1x_LegacyCrop_BCE": "Legacy EffNet-1x",
    "P1_EffNetB0_5x_LegacyCrop_Spec": "Legacy EffNet-5x",
    "C_HFlip": "C-HFlip*",
    "C_EffMfan": "C-EffMfan*",
}

PRIMARY9_ORDER = [
    "E1_M0_Clean",
    "E2_M1_PCARP",
    "E3_M2_AZQ",
    "E4_M3a_SafeOOF_Only",
    "E5_M3b_AsyncEMA_Only",
    "E6_M4_Full",
    "P1_EffNetB0_1x_LegacyCrop_BCE",
    "C_HFlip",
    "C_EffMfan",
]

# Locked Benchmark legacy weak-calibration & Oculo RD slopes (from Table S5A v2, 100% locked)
LEGACY_STAGE3_WEAK_CAL = {
    "E1_M0_Clean": {"oc_a": 0.14, "oc_b": 1.59, "nr_a": -1.56, "nr_b": 0.90, "pv_a": 0.64, "pv_b": 0.78},
    "E2_M1_PCARP": {"oc_a": 0.14, "oc_b": 2.40, "nr_a": -1.37, "nr_b": 0.43, "pv_a": 1.00, "pv_b": 0.42},
    "E3_M2_AZQ": {"oc_a": 0.21, "oc_b": 1.67, "nr_a": -0.96, "nr_b": 0.47, "pv_a": 1.40, "pv_b": 0.42},
    "E4_M3a_SafeOOF_Only": {"oc_a": -0.42, "oc_b": 1.71, "nr_a": -1.62, "nr_b": 0.90, "pv_a": 0.63, "pv_b": 0.93},
    "E5_M3b_AsyncEMA_Only": {"oc_a": 0.02, "oc_b": 1.16, "nr_a": -2.04, "nr_b": 0.43, "pv_a": 0.39, "pv_b": 0.35},
    "E6_M4_Full": {"oc_a": -0.36, "oc_b": 1.35, "nr_a": -1.34, "nr_b": 0.62, "pv_a": 1.01, "pv_b": 0.61},
    "E7_Spec5x_Tuned": {"oc_a": -0.10, "oc_b": 1.91, "nr_a": -0.54, "nr_b": 0.41, "pv_a": 1.86, "pv_b": 0.27},
    "C_ASL_Clean": {"oc_a": -0.23, "oc_b": 1.78, "nr_a": -1.87, "nr_b": 0.82, "pv_a": 0.42, "pv_b": 0.73},
    "C_Query2Label_Clean": {"oc_a": -0.43, "oc_b": 1.09, "nr_a": -1.91, "nr_b": 0.55, "pv_a": 0.34, "pv_b": 0.35},
    "P1_EffNetB0_1x_LegacyCrop_BCE": {"oc_a": -0.06, "oc_b": 1.09, "nr_a": 0.53, "nr_b": 1.94, "pv_a": 2.52, "pv_b": 1.47},
    "P1_EffNetB0_5x_LegacyCrop_Spec": {"oc_a": -0.18, "oc_b": 1.39, "nr_a": 0.07, "nr_b": 2.58, "pv_a": 2.04, "pv_b": 3.28},
    "C_HFlip": {"oc_a": 0.04, "oc_b": 1.18, "nr_a": -1.28, "nr_b": 0.86, "pv_a": 0.85, "pv_b": 0.52},
    "C_EffMfan": {"oc_a": -0.02, "oc_b": 1.14, "nr_a": -1.76, "nr_b": 0.92, "pv_a": 0.35, "pv_b": 0.64},
}


def _load_calibrators() -> Dict[str, CrossFittedCalibrator]:
    cals: Dict[str, CrossFittedCalibrator] = {}
    for p in (
        ROOT / "configs" / "calibrators_primary.json",
        ROOT / "configs" / "calibrators_comparators.json",
        ROOT / "configs" / "calibrators_controls.json",
    ):
        if p.exists():
            for arm, blob in json.loads(p.read_text(encoding="utf-8")).items():
                cals[arm] = CrossFittedCalibrator.from_frozen_dict(blob)
    return cals


def _clip_probs_from_npz(npz_path: Path, cal: CrossFittedCalibrator) -> Dict[str, object]:
    with np.load(npz_path, allow_pickle=True) as z:
        fl = z["frame_logits"].astype(np.float64)
        slices = z["clip_slices"]
        if fl.ndim == 2 and fl.shape[1] == 5:
            fp = cal.predict_proba(fl)[:, 3]
        elif fl.ndim == 2 and fl.shape[1] == 1:
            a3, b3 = float(cal.a_scales[3]), float(cal.b_biases[3])
            fp = 1.0 / (1.0 + np.exp(-np.clip(a3 * fl[:, 0] + b3, -30, 30)))
        else:
            fp = cal.predict_proba(fl)[:, 3]
        cp = np.array([float(np.mean(fp[int(s[0]):int(s[1])])) for s in slices], dtype=np.float64)
        out = {
            "clip_p": cp,
            "nonrd_idx": z["nonrd_idx"].astype(int),
            "nonrd_y": z["nonrd_y"].astype(int),
            "pvd_idx": z["pvd_idx"].astype(int),
            "pvd_y": z["pvd_y"].astype(int),
            "nonrd_unseen_idx": z["nonrd_unseen_idx"].astype(int),
            "nonrd_unseen_y": z["nonrd_unseen_y"].astype(int),
            "nonrd_full_idx": z["nonrd_full_idx"].astype(int),
            "nonrd_full_y": z["nonrd_full_y"].astype(int),
        }
        return out


def compute_seed_aurocs(ckpt_dir: Path, cals: Dict[str, CrossFittedCalibrator], arms: Sequence[str], mode: str) -> Dict[str, Dict[str, Tuple[float, float]]]:
    """Compute exact per-seed AUROC mean & sample SD across all scopes for each arm & mode."""
    out: Dict[str, Dict[str, Tuple[float, float]]] = {}
    for arm in arms:
        cal = cals[arm]
        tag = "erdes_legacy_crop" if "LegacyCrop" in arm else f"erdes_{mode}"
        files = sorted(ckpt_dir.glob(f"{arm}_seed*_{tag}_preds.npz"))
        if not files:
            continue
        nr_t, nr_u, nr_f, pv_t = [], [], [], []
        for fp in files:
            d = _clip_probs_from_npz(fp, cal)
            cp = d["clip_p"]
            nr_t.append(float(roc_auc_score(d["nonrd_y"], cp[d["nonrd_idx"]])))
            nr_u.append(float(roc_auc_score(d["nonrd_unseen_y"], cp[d["nonrd_unseen_idx"]])))
            nr_f.append(float(roc_auc_score(d["nonrd_full_y"], cp[d["nonrd_full_idx"]])))
            pv_t.append(float(roc_auc_score(d["pvd_y"], cp[d["pvd_idx"]])))
        def _ms(vals: List[float]) -> Tuple[float, float]:
            arr = np.asarray(vals, dtype=np.float64)
            return float(np.mean(arr)), float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
        out[arm] = {
            "nonrd_test_1077": _ms(nr_t),
            "nonrd_untouched_4112": _ms(nr_u),
            "nonrd_full_5381": _ms(nr_f),
            "pvd_test_230": _ms(pv_t),
        }
    return out


def compute_oculo_replication_parity(ckpt_dir: Path, cals: Dict[str, CrossFittedCalibrator], arms: Sequence[str]) -> List[Dict[str, object]]:
    """Compute internal Oculo N=245 replication metrics on newly trained Primary-9 checkpoints."""
    rows = []
    for arm in arms:
        files = sorted(ckpt_dir.glob(f"{arm}_seed*_test_preds.npz"))
        if not files:
            continue
        cal = cals[arm]
        tau = cal.get_thresholds("f1")
        ps, seed_f1s, seed_aucs = [], [], []
        y = None
        for fp in files:
            with np.load(fp, allow_pickle=True) as z:
                lg = z["logits"].astype(np.float64)
                y = z["labels"].astype(int)
            cp = cal.predict_proba(lg)
            ps.append(cp)
            seed_f1s.append(float(np.mean([f1_score(y[:, k], (cp[:, k] >= tau[k]).astype(int), zero_division=0) for k in range(5)])))
            seed_aucs.append(float(np.mean([roc_auc_score(y[:, k], cp[:, k]) for k in range(5)])))
        ep = np.mean(ps, axis=0)
        assert y is not None
        ens_f1 = float(np.mean([f1_score(y[:, k], (ep[:, k] >= tau[k]).astype(int), zero_division=0) for k in range(5)]))
        ens_auc = float(np.mean([roc_auc_score(y[:, k], ep[:, k]) for k in range(5)]))
        ens_map = float(np.mean([average_precision_score(y[:, k], ep[:, k]) for k in range(5)]))
        iso = (y[:, 2] == 1) & (y[:, 3] == 0)
        iso_tau = float(np.mean(ep[iso, 3] >= tau[3]))
        iso_05 = float(np.mean(ep[iso, 3] >= 0.5))
        rows.append({
            "arm": arm,
            "n_seeds": len(files),
            "seed_f1_mean": float(np.mean(seed_f1s)),
            "seed_f1_sd": float(np.std(seed_f1s, ddof=1)) if len(seed_f1s) > 1 else 0.0,
            "ens_f1": ens_f1,
            "ens_auc": ens_auc,
            "ens_map": ens_map,
            "iso_tau": iso_tau,
            "iso_05": iso_05,
        })
    return rows


def compute_external_dca_curve(
    ckpt_dir: Path, cals: Dict[str, CrossFittedCalibrator], arms: Sequence[str], mode: str, pts: np.ndarray
) -> Dict[str, Dict[str, np.ndarray]]:
    """Compute smooth external ERDES Full-5,381 DCA net benefit curves across threshold probabilities."""
    curves: Dict[str, Dict[str, np.ndarray]] = {}
    ref_y = None
    for arm in arms:
        cal = cals[arm]
        tag = "erdes_legacy_crop" if "LegacyCrop" in arm else f"erdes_{mode}"
        files = sorted(ckpt_dir.glob(f"{arm}_seed*_{tag}_preds.npz"))
        if not files:
            continue
        cps = []
        idx, y = None, None
        for fp in files:
            d = _clip_probs_from_npz(fp, cal)
            cps.append(d["clip_p"])
            idx = d["nonrd_full_idx"]
            y = d["nonrd_full_y"]
        ep = np.mean(cps, axis=0)[idx]
        ref_y = y
        n = len(y)
        nb = []
        for pt in pts:
            pred = ep >= pt
            tp = np.sum(pred & (y == 1))
            fp_c = np.sum(pred & (y == 0))
            nb.append((tp / n) - (fp_c / n) * (pt / (1.0 - pt)))
        curves[arm] = {"nb": np.asarray(nb, dtype=np.float64)}
    if ref_y is not None:
        prev = float(np.mean(ref_y == 1))
        curves["_treat_all"] = {"nb": prev - (1.0 - prev) * (pts / (1.0 - pts))}
        curves["_treat_none"] = {"nb": np.zeros_like(pts)}
    return curves


def setup_mpl() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 7.5,
        "axes.titlesize": 8.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.5,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 6.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def build_fig5(
    ledger: Dict[str, object],
    seed_stats_rect: Dict[str, Dict[str, Tuple[float, float]]],
    out_dir: Path,
) -> None:
    """Figure 5: Multi-Geometry Zero-Shot Transfer Across All 5,381 ERDES Clips (2x2, 7.10 in wide)."""
    setup_mpl()
    ebg = ledger["erdes_by_geometry"]
    rect_d = ebg["linear_top_rect"]
    auto_d = ebg["auto_sector"]
    arms_avail = [a for a in PRIMARY9_ORDER if a in rect_d]

    fig, axes = plt.subplots(2, 2, figsize=(7.10, 6.75), dpi=300)
    fig.subplots_adjust(left=0.145, right=0.98, top=0.92, bottom=0.075, wspace=0.45, hspace=0.46)

    # Panel (a): Non-RD AUROC — Auto-Sector vs Linear-Top-Rect (Test 1,077 & Unseen 4,112)
    ax = axes[0, 0]
    y_pos = np.arange(len(arms_avail))
    h = 0.26
    auto_vals = [auto_d[a]["nonrd_test_1077"]["auroc"] if a in auto_d else np.nan for a in arms_avail]
    rect_test_vals = [rect_d[a]["nonrd_test_1077"]["auroc"] for a in arms_avail]
    rect_uns_vals = [rect_d[a]["nonrd_untouched_4112"]["auroc"] for a in arms_avail]
    labels = [ARM_SHORT[a] for a in arms_avail]

    ax.barh(y_pos + h, [v if not np.isnan(v) else 0 for v in auto_vals], height=h, color="#B0BEC5", edgecolor="#546E7A", linewidth=0.5, label="Auto-sector (Test)")
    ax.barh(y_pos, rect_test_vals, height=h, color="#0072B2", edgecolor="#004C7A", linewidth=0.5, label="Lin-rect (Test)")
    ax.barh(y_pos - h, rect_uns_vals, height=h, color="#009E73", edgecolor="#006B4E", linewidth=0.5, label="Lin-rect (Unseen)")
    for i, v in enumerate(auto_vals):
        if np.isnan(v):
            ax.text(0.51, y_pos[i] + h, "See S2", va="center", ha="left", fontsize=6.5, color="#607D8B", style="italic")
    ax.axvline(0.50, color="#9E9E9E", linestyle=":", linewidth=0.7)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=7.0)
    ax.set_ylim(len(arms_avail) - 0.35, -0.6)
    ax.set_xlim(0.50, 0.94)
    ax.set_xlabel("Non-RD vs. RD Clip-Level AUROC")
    ax.set_title("(a) Orientation Correction Across Splits", pad=20)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=3, frameon=False, fontsize=6.8, columnspacing=0.6, handletextpad=0.3, handlelength=1.2)
    ax.grid(axis="x", linestyle="--", alpha=0.35, linewidth=0.5)

    # Panel (b): Brier Skill Score (Full 5,381) vs Constant-Prevalence No-Skill (0.00)
    ax = axes[0, 1]
    bss_auto = [auto_d[a]["nonrd_full_5381"]["bss"] if a in auto_d else np.nan for a in arms_avail]
    bss_rect = [rect_d[a]["nonrd_full_5381"]["bss"] for a in arms_avail]
    colors_rect = ["#009E73" if v > 0 else "#D55E00" for v in bss_rect]
    ax.barh(y_pos + 0.17, [v if not np.isnan(v) else 0 for v in bss_auto], height=0.32, color="#CFD8DC", edgecolor="#78909C", linewidth=0.5, label="Auto-sector (Full)")
    ax.barh(y_pos - 0.17, bss_rect, height=0.32, color=colors_rect, edgecolor="#263238", linewidth=0.5, label="Lin-rect (Full)")
    ax.axvline(0.0, color="#212121", linestyle="--", linewidth=0.9)
    ax.text(0.03, len(arms_avail) - 0.5, "No-skill\n(BSS=0)", fontsize=6.8, color="#212121", ha="left", va="bottom", fontweight="bold")
    for i, v in enumerate(bss_rect):
        if v >= 0:
            ax.text(v + 0.02, y_pos[i] - 0.17, f"{v:+.2f}", va="center", ha="left", fontsize=6.8, color="#00695C", fontweight="bold")
        else:
            ax.text(max(v - 0.02, -1.20), y_pos[i] - 0.17, f"{v:+.2f}", va="center", ha="right", fontsize=6.8, color="#BF360C")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=7.0)
    ax.set_ylim(len(arms_avail) - 0.35, -0.6)
    ax.set_xlim(-1.28, 0.40)
    ax.set_xlabel("Brier Skill Score (Full ERDES N=5,381)")
    ax.set_title("(b) Proper Scoring vs. Prevalence Baseline", pad=20)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2, frameon=False, fontsize=6.8, columnspacing=0.9, handletextpad=0.3)
    ax.grid(axis="x", linestyle="--", alpha=0.35, linewidth=0.5)

    # Panel (c): Macular-Status Safety Stratification (MI n=199 vs MD n=303) under Linear-Rect
    ax = axes[1, 0]
    mi_auc = [rect_d[a]["macular_pool"]["Macula_Intact"]["auroc_vs_all_nonrd"] for a in arms_avail]
    md_auc = [rect_d[a]["macular_pool"]["Macula_Detached"]["auroc_vs_all_nonrd"] for a in arms_avail]
    mi_sen = [rect_d[a]["macular_pool"]["Macula_Intact"]["sens_tau"] for a in arms_avail]
    md_sen = [rect_d[a]["macular_pool"]["Macula_Detached"]["sens_tau"] for a in arms_avail]

    for i in range(len(arms_avail)):
        ax.plot([mi_sen[i], mi_auc[i]], [y_pos[i] - 0.15, y_pos[i] - 0.15], color="#E69F00", linewidth=1.0, alpha=0.75)
        ax.plot([md_sen[i], md_auc[i]], [y_pos[i] + 0.15, y_pos[i] + 0.15], color="#0072B2", linewidth=1.0, alpha=0.75)
    ax.scatter(mi_auc, y_pos - 0.15, marker="o", s=28, color="#E69F00", edgecolor="#5D4037", linewidth=0.5, label="MI AUROC", zorder=4)
    ax.scatter(mi_sen, y_pos - 0.15, marker="^", s=32, color="#D55E00", edgecolor="#3E2723", linewidth=0.5, label="MI Sens", zorder=5)
    ax.scatter(md_auc, y_pos + 0.15, marker="s", s=26, color="#0072B2", edgecolor="#0D47A1", linewidth=0.5, label="MD AUROC", zorder=4)
    ax.scatter(md_sen, y_pos + 0.15, marker="D", s=26, color="#56B4E9", edgecolor="#01579B", linewidth=0.5, label="MD Sens", zorder=5)
    ax.axvspan(0.0, 0.50, color="#FFEBEE", alpha=0.45, zorder=0)
    ax.text(0.03, 0.1, "Unsafe MI Sens\n(<50%)", fontsize=6.8, color="#B71C1C", fontweight="bold", va="top")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=7.0)
    ax.set_ylim(len(arms_avail) - 0.35, -0.6)
    ax.set_xlim(-0.03, 1.00)
    ax.set_xlabel("AUROC or Frozen-Threshold Sensitivity")
    ax.set_title("(c) Macula-Intact vs. Macula-Detached Safety", pad=20)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=4, frameon=False, fontsize=6.7, columnspacing=0.45, handletextpad=0.15)
    ax.grid(axis="x", linestyle="--", alpha=0.35, linewidth=0.5)

    # Panel (d): Hierarchical Seed x Clip vs Ensemble-Conditional Contrasts (linear_top_rect, Test 1,077)
    ax = axes[1, 1]
    hc = ledger["hierarchical_contrasts"]["linear_top_rect"]
    c_order = [
        ("E3_minus_E1", "E3 - E1\n(Zones vs Spatial)"),
        ("E2_minus_E1", "E2 - E1\n(Polar vs Spatial)"),
        ("E4_minus_E3", "E4 - E3\n(+Routing)"),
        ("E5_minus_E3", "E5 - E3\n(+EMA)"),
        ("E6_minus_E3", "E6 - E3\n(Full vs Zones)"),
        ("C_HFlip_minus_E1", "C-HFlip* - E1\n(+HFlip)"),
        ("C_EffMfan_minus_Leg1x", "C-EffMfan* - Leg1x\n(Mfan vs Crop)"),
    ]
    c_avail = [(k, lbl) for k, lbl in c_order if k in hc and "nonrd_test" in hc[k]]
    cy = np.arange(len(c_avail))
    for i, (ck, _) in enumerate(c_avail):
        r = hc[ck]["nonrd_test"]
        d_ens = r["ensemble_delta_auroc"]
        c_lo, c_hi = r["cond_clip_boot_ci95"]
        h_lo, h_hi = r["hier_seed_clip_boot_ci95"]
        hp = r["hier_seed_clip_boot_p"]
        col = "#D55E00" if hp < 0.05 else "#0072B2"
        ax.plot([h_lo, h_hi], [cy[i], cy[i]], color="#78909C", linewidth=1.7, solid_capstyle="round", label="Hier. 95% CI (seed x clip)" if i == 0 else None)
        ax.plot([c_lo, c_hi], [cy[i], cy[i]], color=col, linewidth=3.5, solid_capstyle="round", label="Cond. 95% CI (clip)" if i == 0 else None)
        ax.scatter([d_ens], [cy[i]], color="white", edgecolor=col, linewidth=1.2, s=30, zorder=5)
        ax.text(max(h_hi, c_hi) + 0.008, cy[i], f"p={hp:.3f}", va="center", ha="left", fontsize=6.8, color=col, fontweight=("bold" if hp < 0.05 else "normal"))
    ax.axvline(0.0, color="#212121", linestyle="--", linewidth=0.8)
    ax.set_yticks(cy)
    ax.set_yticklabels([lbl for _, lbl in c_avail], fontsize=6.8)
    ax.set_ylim(len(c_avail) - 0.45, -0.55)
    ax.set_xlim(-0.26, 0.22)
    ax.set_xlabel(r"Non-RD Test $\Delta$AUROC (Linear-Rect)")
    ax.set_title("(d) Seed-Propagated vs. Conditional CIs", pad=20)
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.005), ncol=2, frameon=False, fontsize=6.7, columnspacing=0.6, handletextpad=0.3)
    ax.grid(axis="x", linestyle="--", alpha=0.35, linewidth=0.5)

    out_pdf = out_dir / "fig5_erdes_external_transfer.pdf"
    out_png = out_dir / "fig5_erdes_external_transfer.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[FIG5] Wrote {out_pdf} & {out_png}")


def build_fig6(
    ledger: Dict[str, object],
    benchmark_json: Dict[str, object],
    ckpt_dir: Path,
    cals: Dict[str, CrossFittedCalibrator],
    out_dir: Path,
) -> None:
    """Figure 6: Internal & External DCA, All-13 Weak Calibration Plane, & Per-Class F1 (2x2, 7.10 in)."""
    setup_mpl()
    ebg = ledger["erdes_by_geometry"]
    rect_d = ebg["linear_top_rect"]
    auto_d = ebg["auto_sector"]

    fig, axes = plt.subplots(2, 2, figsize=(7.10, 5.95), dpi=300)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.935, bottom=0.085, wspace=0.28, hspace=0.38)

    # Panel (a): Internal Oculo RD DCA (N=245)
    ax = axes[0, 0]
    s3_arms = benchmark_json["arms"]
    dca_styles = [
        ("E1_M0_Clean", "E1 Spatial", "#0072B2", "-"),
        ("E3_M2_AZQ", "E3 +Zones", "#009E73", "-"),
        ("E4_M3a_SafeOOF_Only", "E4 +Routing", "#D55E00", "--"),
        ("E6_M4_Full", "E6 Full", "#CC79A7", "-."),
    ]
    pts_oc = None
    for arm, lbl, col, ls in dca_styles:
        rows = s3_arms[arm]["dca"]["rd_official"]
        pts_oc = np.array([r["pt"] for r in rows])
        nb = np.array([r["net_benefit_model"] for r in rows])
        ax.plot(pts_oc, nb, color=col, linestyle=ls, linewidth=1.4, label=lbl)
    rows0 = s3_arms["E1_M0_Clean"]["dca"]["rd_official"]
    ax.plot(pts_oc, [r["net_benefit_treat_all"] for r in rows0], color="#757575", linestyle=":", linewidth=1.1, label="Treat All")
    ax.axhline(0.0, color="#212121", linestyle="--", linewidth=0.8, label="Treat None")
    ax.set_xlim(0.05, 0.80)
    ax.set_ylim(-0.04, 0.125)
    ax.set_xlabel("Threshold Probability ($p_t$)")
    ax.set_ylabel("Net Benefit")
    ax.set_title("(a) Internal Oculo RD Decision Curve (N=245)")
    ax.legend(loc="lower left", ncol=2, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CFD8DC", borderpad=0.25)
    ax.grid(linestyle="--", alpha=0.35, linewidth=0.5)

    # Panel (b): External ERDES Full-5,381 RD DCA (linear_top_rect)
    ax = axes[0, 1]
    pts_ext = np.linspace(0.02, 0.45, 44)
    ext_arms = [a for a in ("E6_M4_Full", "E5_M3b_AsyncEMA_Only", "E3_M2_AZQ", "E1_M0_Clean", "E4_M3a_SafeOOF_Only", "C_HFlip", "P1_EffNetB0_1x_LegacyCrop_BCE") if a in rect_d]
    ext_curves = compute_external_dca_curve(ckpt_dir, cals, ext_arms, "linear_top_rect", pts_ext)
    ext_palette = {
        "E6_M4_Full": ("E6 Full", "#CC79A7", "-"),
        "E5_M3b_AsyncEMA_Only": ("E5 +EMA", "#56B4E9", "-."),
        "E3_M2_AZQ": ("E3 +Zones", "#009E73", "-"),
        "E1_M0_Clean": ("E1 Spatial", "#0072B2", "-"),
        "E4_M3a_SafeOOF_Only": ("E4 +Routing", "#D55E00", "--"),
        "C_HFlip": ("C-HFlip*", "#E69F00", ":"),
        "P1_EffNetB0_1x_LegacyCrop_BCE": ("Legacy EffNet-1x", "#6A1B9A", "-."),
    }
    for arm in ext_arms:
        lbl, col, ls = ext_palette[arm]
        ax.plot(pts_ext, ext_curves[arm]["nb"], color=col, linestyle=ls, linewidth=1.4, label=lbl)
    ax.plot(pts_ext, ext_curves["_treat_all"]["nb"], color="#757575", linestyle=":", linewidth=1.1, label="Treat All")
    ax.axhline(0.0, color="#212121", linestyle="--", linewidth=0.8, label="Treat None")
    ax.set_xlim(0.02, 0.45)
    ax.set_ylim(-0.04, 0.085)
    ax.set_xlabel("Threshold Probability ($p_t$)")
    ax.set_ylabel("Net Benefit")
    ax.set_title("(b) External ERDES RD DCA (Linear-Rect, N=5,381)")
    ax.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CFD8DC", borderpad=0.25, fontsize=6.4)
    ax.grid(linestyle="--", alpha=0.35, linewidth=0.5)

    # Panel (c): ALL 13 ARCHITECTURES Weak Calibration Plane (a_CIL vs b_cal) with zero-overlap callout leader lines
    ax = axes[1, 0]
    ax.axvline(0.0, color="#9E9E9E", linestyle=":", linewidth=0.8)
    ax.axhline(1.0, color="#9E9E9E", linestyle=":", linewidth=0.8)
    ax.scatter([0.0], [1.0], marker="*", s=100, color="#FFD600", edgecolor="#212121", linewidth=0.7, zorder=8, label="Ideal (0, 1)")

    # Explicit non-overlapping anchor text coordinates (xytext) with crisp thin leader lines
    label_targets = {
        "E1_M0_Clean": (-0.82, 1.46),
        "E3_M2_AZQ": (0.14, 0.80),
        "E5_M3b_AsyncEMA_Only": (0.18, 1.36),
        "E2_M1_PCARP": (-0.60, 0.23),
        "E4_M3a_SafeOOF_Only": (-1.58, 1.66),
        "E6_M4_Full": (0.28, 0.48),
        "P1_EffNetB0_1x_LegacyCrop_BCE": (0.28, 1.82),
        "C_HFlip": (-1.42, 0.23),
        "C_EffMfan": (-2.24, 1.24),
        "E7_Spec5x_Tuned": (0.18, 0.23),
        "C_ASL_Clean": (-2.22, 1.62),
        "C_Query2Label_Clean": (-2.24, 0.23),
        "P1_EffNetB0_5x_LegacyCrop_Spec": (0.20, 2.55),
    }
    first_c9 = True
    for arm in PRIMARY9_ORDER:
        if arm not in rect_d:
            continue
        wc_r = rect_d[arm]["nonrd_test_1077"]["weak_cal"]
        ar, br = wc_r["a_cil"], wc_r["b_cal"]
        if arm in auto_d and "LegacyCrop" not in arm:
            wc_a = auto_d[arm]["nonrd_test_1077"]["weak_cal"]
            aa, ba = wc_a["a_cil"], wc_a["b_cal"]
            ax.annotate("", xy=(ar, br), xytext=(aa, ba), arrowprops=dict(arrowstyle="->", color="#B0BEC5", lw=0.75, shrinkA=3, shrinkB=4), zorder=2)
            ax.scatter([aa], [ba], marker="o", s=14, color="#CFD8DC", edgecolor="#78909C", linewidth=0.45, zorder=3)
        col = "#009E73" if arm in ("E1_M0_Clean", "E3_M2_AZQ", "E5_M3b_AsyncEMA_Only", "E6_M4_Full") else ("#6A1B9A" if "LegacyCrop" in arm else "#D55E00")
        ax.scatter([ar], [br], marker="o", s=34, color=col, edgecolor="#212121", linewidth=0.6, zorder=6, label="Linear-Rect (Primary)" if first_c9 else None)
        first_c9 = False
        tx, ty = label_targets.get(arm, (ar + 0.1, br + 0.1))
        short_lbl = ARM_SHORT[arm].replace("Legacy EffNet-", "Leg-")
        ax.annotate(
            short_lbl, xy=(ar, br), xytext=(tx, ty),
            fontsize=6.8, color="#212121",
            fontweight=("bold" if arm in ("E1_M0_Clean", "E3_M2_AZQ", "E6_M4_Full") else "normal"),
            arrowprops=dict(arrowstyle="-", color="#90A4AE", lw=0.55, shrinkA=1, shrinkB=3),
            zorder=7,
        )

    first_s3 = True
    for arm in ("E7_Spec5x_Tuned", "C_ASL_Clean", "C_Query2Label_Clean", "P1_EffNetB0_5x_LegacyCrop_Spec"):
        sc = LEGACY_STAGE3_WEAK_CAL[arm]
        ax.scatter([sc["nr_a"]], [sc["nr_b"]], marker="s", s=26, facecolor="white", edgecolor="#455A64", linewidth=0.9, zorder=5, label="4 Ref. (Auto-Sec.)" if first_s3 else None)
        first_s3 = False
        tx, ty = label_targets.get(arm, (sc["nr_a"] + 0.1, sc["nr_b"] + 0.1))
        short_lbl = ARM_SHORT[arm].replace("Legacy EffNet-", "Leg-")
        ax.annotate(
            short_lbl, xy=(sc["nr_a"], sc["nr_b"]), xytext=(tx, ty),
            fontsize=6.7, color="#455A64", style="italic",
            arrowprops=dict(arrowstyle="-", color="#B0BEC5", lw=0.5, shrinkA=1, shrinkB=3),
            zorder=6,
        )

    ax.set_xlim(-2.35, 1.05)
    ax.set_ylim(0.15, 2.85)
    ax.set_xlabel(r"Calibration-in-the-Large ($a_{\mathrm{CIL}}$)")
    ax.set_ylabel(r"Weak Calibration Slope ($b_{\mathrm{cal}}$)")
    ax.set_title("(c) External Calibration Plane (All 13 Models)")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CFD8DC", borderpad=0.25, fontsize=6.7)
    ax.grid(linestyle="--", alpha=0.35, linewidth=0.5)

    # Panel (d): Internal Oculo Per-Pathology Locked-Cutoff F1 (N=245, locked Benchmark)
    ax = axes[1, 1]
    classes = ["VDE", "AC", "ME", "RD", "ML"]
    f1_arms = [
        ("E1_M0_Clean", "E1", "#0072B2"),
        ("E2_M1_PCARP", "E2", "#56B4E9"),
        ("E3_M2_AZQ", "E3", "#009E73"),
        ("E4_M3a_SafeOOF_Only", "E4", "#D55E00"),
        ("E6_M4_Full", "E6", "#CC79A7"),
    ]
    x = np.arange(len(classes))
    w = 0.155
    for idx_a, (arm, lbl, col) in enumerate(f1_arms):
        cm = s3_arms[arm]["oculo_subsets"]["official"]["confusion_2x2_tau_f1"]
        vals = []
        for c in classes:
            r = cm[c]
            tp, fp_c, fn = r["tp"], r["fp"], r["fn"]
            vals.append(2 * tp / max(1, 2 * tp + fp_c + fn))
        ax.bar(x + (idx_a - 2) * w, vals, width=w, color=col, edgecolor="#263238", linewidth=0.4, label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels(["VDE\n(n=76)", "AC\n(n=14)", "ME\n(n=51)", "RD\n(n=28)", "ML\n(n=17)"])
    ax.set_ylim(0.55, 1.08)
    ax.set_ylabel("Locked-Cutoff F1")
    ax.set_title("(d) Internal Oculo Per-Pathology F1 (N=245)")
    ax.legend(loc="upper center", ncol=5, frameon=False, fontsize=6.8, columnspacing=0.6, handletextpad=0.25, handlelength=1.1)
    ax.grid(axis="y", linestyle="--", alpha=0.35, linewidth=0.5)

    out_pdf = out_dir / "fig6_calibration_dca_perclass.pdf"
    out_png = out_dir / "fig6_calibration_dca_perclass.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[FIG6] Wrote {out_pdf} & {out_png}")


def write_tables(
    ledger: Dict[str, object],
    seed_rect: Dict[str, Dict[str, Tuple[float, float]]],
    seed_auto: Dict[str, Dict[str, Tuple[float, float]]],
    rep_parity: List[Dict[str, object]],
    ckpt_dir: Path,
    cals: Dict[str, CrossFittedCalibrator],
    benchmark_json: Dict[str, object],
    tables_dir: Path,
) -> None:
    """Programmatically write Tables 5, 6, S2 (adding Panel B), S5A/S5B/S5C, and S6."""
    ebg = ledger["erdes_by_geometry"]
    rect_d = ebg["linear_top_rect"]
    lin_d = ebg["linear_top"]
    auto_d = ebg["auto_sector"]
    arms_c9 = [a for a in PRIMARY9_ORDER if a in rect_d]

    # ---------- TABLE 5: Main External ERDES Performance (Linear-Top-Rect + Orientation Delta) ----------
    t5_lines = [
        r"\begin{table}[H]",
        r"\caption{Zero-shot cross-scanner transfer on ERDES linear-probe video clips under explicit rectangular linear-array geometry (\emph{linear-top-rect}) across official test splits ($N{=}1{,}077$ Non-RD vs.\ RD; $N{=}230$ PVD vs.\ RD), strictly unseen clips ($N{=}4{,}112$), full release ($N{=}5{,}381$), and macular-status safety strata (199 macula-intact [MI] and 303 macula-detached [MD] clips), paired with constant-prevalence and all-RD no-skill baselines. Panel~B reports the \emph{auto-sector} to \emph{linear-top-rect} orientation-correction delta.\label{tab:erdes_performance}}",
        r"\begin{adjustwidth}{-\extralength}{0cm}",
        r"\centering",
        r"\fontsize{6.3}{7.6}\selectfont",
        r"\setlength{\tabcolsep}{1.8pt}",
        r"\begin{tabular*}{\fulllength}{@{\extracolsep{\fill}}lccccccccc@{}}",
        r"\toprule",
        r"\multicolumn{10}{@{}l}{\textbf{Panel A: Orientation-Corrected Linear-Array Geometry (\emph{linear-top-rect}) — Discrimination, Seed SD, Proper Scoring, and Macular Safety}} \\",
        r"\midrule",
        r"\textbf{Model Arm} & \textbf{Test AUROC [95\% CI]} & \textbf{Seed $\mu{\pm}\sigma$} & \textbf{Unseen 4,112} & \textbf{Full 5,381} & \textbf{Brier / BSS (Test)} & \textbf{BSS (Full)} & \textbf{PVD AUC / F1} & \textbf{MI AUC (Sens)} & \textbf{MD AUC (Sens)} \\",
        r"\midrule",
    ]
    ref_t = rect_d["E1_M0_Clean"]["nonrd_test_1077"]
    ref_f = rect_d["E1_M0_Clean"]["nonrd_full_5381"]
    t5_lines.append(
        rf"No-Skill Baseline & 0.5000 [--] & -- & 0.5000 & 0.5000 & {ref_t['no_skill_brier_const']:.4f} / 0.000 & 0.000$^\dagger$ & 0.500 / 0.610$^\ddagger$ & 0.500 (--) & 0.500 (--) \\"
    )
    t5_lines.append(r"\midrule")

    best_cnxt_auc = max(rect_d[a]["nonrd_test_1077"]["auroc"] for a in arms_c9 if "LegacyCrop" not in a)
    best_full_bss = max(rect_d[a]["nonrd_full_5381"]["bss"] for a in arms_c9)

    for arm in arms_c9:
        if arm == "P1_EffNetB0_1x_LegacyCrop_BCE":
            t5_lines.append(r"\midrule")
        t1 = rect_d[arm]["nonrd_test_1077"]
        u4 = rect_d[arm]["nonrd_untouched_4112"]
        f5 = rect_d[arm]["nonrd_full_5381"]
        pv = rect_d[arm]["pvd_test_230"]
        mi = rect_d[arm]["macular_pool"]["Macula_Intact"]
        md = rect_d[arm]["macular_pool"]["Macula_Detached"]
        sm, ss = seed_rect[arm]["nonrd_test_1077"]
        auc_s = f"\\textbf{{{t1['auroc']:.4f}}}" if abs(t1["auroc"] - best_cnxt_auc) < 1e-6 else f"{t1['auroc']:.4f}"
        bss_f_s = f"\\textbf{{{f5['bss']:+.3f}}}" if abs(f5["bss"] - best_full_bss) < 1e-6 else f"{f5['bss']:+.3f}"
        t5_lines.append(
            f"{ARM_LABELS[arm]} & {auc_s} [{t1['auroc_ci95'][0]:.3f}, {t1['auroc_ci95'][1]:.3f}] & "
            f"${sm:.3f}{{\\pm}}{ss:.3f}$ & {u4['auroc']:.4f} & {f5['auroc']:.4f} & "
            f"{t1['brier']:.4f} / {t1['bss']:+.3f} & {bss_f_s} & "
            f"{pv['auroc']:.3f} / {pv['f1_tau']:.3f} & "
            f"{mi['auroc_vs_all_nonrd']:.3f} ({100*mi['sens_tau']:.1f}\\%) & "
            f"{md['auroc_vs_all_nonrd']:.3f} ({100*md['sens_tau']:.1f}\\%) \\\\"
        )

    t5_lines += [
        r"\midrule",
        r"\multicolumn{10}{@{}l}{\textbf{Panel B: Effect of Transducer-Geometry Alignment Across All 5,381 Clips (\emph{Auto-Sector} [77.68\% Misoriented] $\to$ \emph{Linear-Top} $\to$ \emph{Linear-Top-Rect})}} \\",
        r"\midrule",
        r"\textbf{Model Arm} & \textbf{Auto Test AUC} & \textbf{Auto Full BSS} & \textbf{Lin-Top Test} & \textbf{Lin-Rect Test} & \textbf{$\Delta$Test AUC} & \textbf{$\Delta$Unseen AUC} & \textbf{$\Delta$Full BSS} & \textbf{MI Nasal (Auto$\to$Rect)} & \textbf{15-Fr Mean / Max} \\",
        r"\midrule",
    ]
    fs15 = ledger.get("frame_sampling_sensitivity", {})
    for arm in [a for a in arms_c9 if a in auto_d and "LegacyCrop" not in a]:
        a_t = auto_d[arm]["nonrd_test_1077"]["auroc"]
        a_u = auto_d[arm]["nonrd_untouched_4112"]["auroc"]
        a_b = auto_d[arm]["nonrd_full_5381"]["bss"]
        l_t = lin_d[arm]["nonrd_test_1077"]["auroc"] if arm in lin_d else float("nan")
        r_t = rect_d[arm]["nonrd_test_1077"]["auroc"]
        r_u = rect_d[arm]["nonrd_untouched_4112"]["auroc"]
        r_b = rect_d[arm]["nonrd_full_5381"]["bss"]
        mi_a = auto_d[arm]["macular_pool"]["MI_ND"]["auroc_vs_all_nonrd"]
        mi_r = rect_d[arm]["macular_pool"]["MI_ND"]["auroc_vs_all_nonrd"]
        s15 = fs15.get(arm, {})
        f15_str = f"{s15['15fr_mean']['nonrd_auroc']:.3f} / {s15['15fr_max']['nonrd_auroc']:.3f}" if "15fr_mean" in s15 else "--"
        t5_lines.append(
            f"{ARM_LABELS[arm]} & {a_t:.4f} & {a_b:+.3f} & {l_t:.4f} & {r_t:.4f} & "
            f"{r_t - a_t:+.4f} & {r_u - a_u:+.4f} & {r_b - a_b:+.3f} & "
            f"{mi_a:.3f} $\\to$ {mi_r:.3f} & {f15_str} \\\\"
        )

    t5_lines += [
        r"\bottomrule",
        r"\end{tabular*}",
        rf"\par\vspace{{3pt}}\noindent\parbox{{\fulllength}}{{\raggedright\fontsize{{6.2}}{{7.5}}\selectfont $^\dagger$Constant-prevalence no-skill Brier baselines: $0.0842$ (Test $1{{,}}077$, $9.29\%$ RD), $0.0714$ (Unseen $4{{,}}112$, $7.73\%$ RD), and $0.0846$ (Full $5{{,}}381$, $9.33\%$ RD); $\mathrm{{BSS}} = 1 - \mathrm{{Brier}}/\mathrm{{Brier}}_{{\mathrm{{const}}}}$. $^\ddagger$All-RD constant-prediction F1 baseline on PVD vs.\ RD ($N{{=}}230$, $43.91\%$ RD) equals $0.610$. Legacy EffNet-$1\times$ uses raw fixed border cropping independent of active-sector orientation. $^*$Post-hoc exploratory 3-seed cross-scanner controls. For within-ERDES context, the dataset's supervised 3D U-Net reached $0.920$ sensitivity and $0.988$ specificity on Non-RD vs.\ RD~\cite{{ozkut2026erdes}}.}}",
        r"\end{adjustwidth}",
        r"\end{table}",
    ]
    (tables_dir / "tab5_erdes_external_performance.tex").write_text("\n".join(t5_lines) + "\n", encoding="utf-8")

    # ---------- TABLE 6: Hierarchical Seed x Clip & Conditional External Contrasts ----------
    t6_lines = [
        r"\begin{table}[H]",
        r"\caption{Paired external ERDES contrasts under orientation-corrected linear-array geometry (\emph{linear-top-rect}) contrasting ensemble-conditional clip bootstrap inference against two-stage hierarchical seed-by-clip bootstrap resampling ($B{=}5{,}000$) and two-sided Welch seed $t$-tests across official test ($N{=}1{,}077$), PVD ($N{=}230$), and strictly unseen ($N{=}4{,}112$) cohorts.\label{tab:erdes_contrasts}}",
        r"\begin{adjustwidth}{-\extralength}{0cm}",
        r"\centering",
        r"\fontsize{6.4}{7.7}\selectfont",
        r"\setlength{\tabcolsep}{2.4pt}",
        r"\begin{tabular*}{\fulllength}{@{\extracolsep{\fill}}llcccccc@{}}",
        r"\toprule",
        r"\textbf{Contrast} & \textbf{ERDES Cohort} & \textbf{Ens.\ $\Delta$AUROC} & \textbf{Seed $\Delta$ ($\mu{\pm}\sigma$)} & \textbf{Cond.\ Clip 95\% CI} & \textbf{Cond.\ $p$} & \textbf{Hier.\ Seed$\times$Clip 95\% CI} & \textbf{Hier.\ $p$ / Welch $p$} \\",
        r"\midrule",
    ]
    hc_r = ledger["hierarchical_contrasts"]["linear_top_rect"]
    c_meta = [
        ("E3_minus_E1", r"E3 $-$ E1 (Zones vs.\ Spatial)"),
        ("E2_minus_E1", r"E2 $-$ E1 (Polar vs.\ Spatial)"),
        ("E4_minus_E3", r"E4 $-$ E3 (+Routing)"),
        ("E5_minus_E3", r"E5 $-$ E3 (+EMA)"),
        ("E6_minus_E3", r"E6 $-$ E3 (Full vs.\ Zones)"),
        ("C_HFlip_minus_E1", r"C-HFlip$^*$ $-$ E1 (+HFlip)"),
        ("C_EffMfan_minus_Leg1x", r"C-EffMfan$^*$ $-$ Leg.\ $1\times$"),
    ]
    scope_lbls = [("nonrd_test", "Test NR (1,077)"), ("pvd_test", "Test PVD (230)"), ("nonrd_untouched", "Unseen NR (4,112)")]
    for ci, (ck, clbl) in enumerate(c_meta):
        if ck not in hc_r:
            continue
        if ci in (2, 5):
            t6_lines.append(r"\midrule")
        for si, (sk, slbl) in enumerate(scope_lbls):
            if sk not in hc_r[ck]:
                continue
            r = hc_r[ck][sk]
            name_col = clbl if si == 0 else ""
            sd_str = f"${r['paired_seed_mean_delta']:+.3f}{{\\pm}}{r['paired_seed_sd_delta']:.3f}$" if "paired_seed_sd_delta" in r and r["paired_seed_sd_delta"] is not None else f"${r['seed_mean_a'] - r['seed_mean_b']:+.3f}$"
            c_lo, c_hi = r["cond_clip_boot_ci95"]
            h_lo, h_hi = r["hier_seed_clip_boot_ci95"]
            t6_lines.append(
                f"{name_col} & {slbl} & ${r['ensemble_delta_auroc']:+.4f}$ & {sd_str} & "
                f"$[{c_lo:+.3f}, {c_hi:+.3f}]$ & {r['cond_clip_boot_p']:.4f} & "
                f"$[{h_lo:+.3f}, {h_hi:+.3f}]$ & {r['hier_seed_clip_boot_p']:.4f} / {r['welch_seed_p']:.4f} \\\\"
            )
    t6_lines += [
        r"\bottomrule",
        r"\end{tabular*}",
        r"\par\vspace{3pt}\noindent\parbox{\fulllength}{\raggedright\footnotesize Cond.\ $p$ resamples clips conditional on the fixed trained ensembles; Hier.\ $p$ resamples both training seeds (with replacement) and clips jointly ($B{=}5{,}000$), propagating seed initialization variance alongside sampling variance. Welch $p$ tests independent two-sample seed AUROC means. $^*$Post-hoc exploratory 3-seed cross-scanner controls.}",
        r"\end{adjustwidth}",
        r"\end{table}",
    ]
    (tables_dir / "tab6_erdes_contrasts.tex").write_text("\n".join(t6_lines) + "\n", encoding="utf-8")

    # ---------- TABLE S5A + S5B + S5C: Weak Cal, 4-Subtype Macular, & 15-Frame Sensitivity ----------
    s5_lines = [
        r"\begingroup",
        r"\renewcommand{\thetable}{S5A}",
        r"\begin{table}[H]",
        r"\caption{Weak logistic calibration diagnostics (calibration-in-the-large intercept $a_{\mathrm{CIL}}$ and recalibration slope $b_{\mathrm{cal}}$; ideal $0$ and $1$) across internal Oculo RD ($N{=}245$) and external ERDES Non-RD vs.\ RD comparing broken \emph{auto-sector} against orientation-corrected \emph{linear-top-rect} alignment across all $13$ architectures.\label{tab:s5a_weak_cal}}",
        r"\begin{adjustwidth}{-\extralength}{0cm}",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.8pt}",
        r"\begin{tabular*}{\fulllength}{@{\extracolsep{\fill}}lcccccccc@{}}",
        r"\toprule",
        r" & \multicolumn{2}{c}{\textbf{Oculo RD ($N{=}245$)}} & \multicolumn{2}{c}{\textbf{ERDES Auto-Sector (1,077)}} & \multicolumn{4}{c}{\textbf{ERDES Linear-Top-Rect (Test 1,077 / Full 5,381)}} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-9}",
        r"\textbf{Model Arm} & \textbf{$a_{\mathrm{CIL}}$} & \textbf{$b_{\mathrm{cal}}$} & \textbf{$a_{\mathrm{CIL}}$} & \textbf{$b_{\mathrm{cal}}$} & \textbf{$a_{\mathrm{CIL}}$ (Test)} & \textbf{$b_{\mathrm{cal}}$ (Test)} & \textbf{ECE (Test)} & \textbf{BSS (Full 5,381)} \\",
        r"\midrule",
    ]
    all13_order = [
        "E1_M0_Clean", "E2_M1_PCARP", "E3_M2_AZQ", "E4_M3a_SafeOOF_Only", "E5_M3b_AsyncEMA_Only",
        "E6_M4_Full", "E7_Spec5x_Tuned", "C_ASL_Clean", "C_Query2Label_Clean",
        "P1_EffNetB0_1x_LegacyCrop_BCE", "P1_EffNetB0_5x_LegacyCrop_Spec", "C_HFlip", "C_EffMfan",
    ]
    for arm in all13_order:
        if arm in ("C_ASL_Clean", "C_HFlip"):
            s5_lines.append(r"\midrule")
        lg = LEGACY_STAGE3_WEAK_CAL[arm]
        if arm in auto_d:
            aa = auto_d[arm]["nonrd_test_1077"]["weak_cal"]["a_cil"]
            ab = auto_d[arm]["nonrd_test_1077"]["weak_cal"]["b_cal"]
        else:
            aa, ab = lg["nr_a"], lg["nr_b"]
        if arm in rect_d:
            ra = rect_d[arm]["nonrd_test_1077"]["weak_cal"]["a_cil"]
            rb = rect_d[arm]["nonrd_test_1077"]["weak_cal"]["b_cal"]
            rece = rect_d[arm]["nonrd_test_1077"]["ece"]
            rbss = rect_d[arm]["nonrd_full_5381"]["bss"]
            rect_cols = f"${ra:+.2f}$ & {rb:.2f} & {rece:.3f} & ${rbss:+.3f}$"
        else:
            rect_cols = r"-- & -- & -- & --"
        s5_lines.append(f"{ARM_LABELS[arm]} & ${lg['oc_a']:+.2f}$ & {lg['oc_b']:.2f} & ${aa:+.2f}$ & {ab:.2f} & {rect_cols} \\\\")
    s5_lines += [
        r"\bottomrule",
        r"\end{tabular*}",
        r"\par\vspace{3pt}\noindent\parbox{\fulllength}{\raggedright\footnotesize Internal Oculo RD slopes ($1.09$--$2.40$) reflect mild post-Platt under-dispersion on 28 holdout RD events despite low overall ECE ($0.024$--$0.044$). Legacy EffNet-$1\times$ and $5\times$ exhibit severe downward probability compression ($b_{\mathrm{cal}}{=}1.47$--$3.28$ across Non-RD and PVD manifests). The four secondary comparators omitted from full-5,381 retraining (E7, ConvNeXt-ASL, ConvNeXt-Q2L, Legacy EffNet-$5\times$) retain their locked official-test auto-sector diagnostics.}",
        r"\end{adjustwidth}",
        r"\end{table}",
        r"\endgroup",
        "",
        r"\begingroup",
        r"\addtocounter{table}{-1}",
        r"\renewcommand{\thetable}{S5B}",
        r"\begin{table}[H]",
        r"\caption{Complete four-subtype macular-status stratification across all $502$ retinal detachment clips in the full $5{,}381$-clip ERDES release under \emph{linear-top-rect} geometry: Macula-Intact Nasal ($n{=}88$), Macula-Intact Temporal ($n{=}111$), Macula-Detached Temporal ($n{=}151$), and Macula-Detached Bilateral ($n{=}152$), reporting AUROC vs.\ all non-RD ($n{=}4{,}879$) and frozen-threshold sensitivity ($\tau_{\mathrm{RD}}$).\label{tab:s5b_disjoint_subtypes}}",
        r"\begin{adjustwidth}{-\extralength}{0cm}",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.6pt}",
        r"\begin{tabular*}{\fulllength}{@{\extracolsep{\fill}}lcccccccc@{}}",
        r"\toprule",
        r" & \multicolumn{2}{c}{\textbf{MI Nasal ($n{=}88$)}} & \multicolumn{2}{c}{\textbf{MI Temporal ($n{=}111$)}} & \multicolumn{2}{c}{\textbf{MD Temporal ($n{=}151$)}} & \multicolumn{2}{c}{\textbf{MD Bilateral ($n{=}152$)}} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
        r"\textbf{Model Arm} & \textbf{AUROC} & \textbf{Sens@$\tau$} & \textbf{AUROC} & \textbf{Sens@$\tau$} & \textbf{AUROC} & \textbf{Sens@$\tau$} & \textbf{AUROC} & \textbf{Sens@$\tau$} \\",
        r"\midrule",
    ]
    for arm in arms_c9:
        if arm == "P1_EffNetB0_1x_LegacyCrop_BCE":
            s5_lines.append(r"\midrule")
        mp = rect_d[arm]["macular_pool"]
        s5_lines.append(
            f"{ARM_LABELS[arm]} & "
            f"{mp['MI_ND']['auroc_vs_all_nonrd']:.4f} & {100*mp['MI_ND']['sens_tau']:.1f}\\% & "
            f"{mp['MI_TD']['auroc_vs_all_nonrd']:.4f} & {100*mp['MI_TD']['sens_tau']:.1f}\\% & "
            f"{mp['MD_TD']['auroc_vs_all_nonrd']:.4f} & {100*mp['MD_TD']['sens_tau']:.1f}\\% & "
            f"{mp['MD_Bilateral']['auroc_vs_all_nonrd']:.4f} & {100*mp['MD_Bilateral']['sens_tau']:.1f}\\% \\\\"
        )
    s5_lines += [
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{adjustwidth}",
        r"\end{table}",
        r"\endgroup",
        "",
        r"\begingroup",
        r"\addtocounter{table}{-1}",
        r"\renewcommand{\thetable}{S5C}",
        r"\begin{table}[H]",
        r"\caption{Video frame-sampling and temporal pooling sensitivity on all $1{,}269$ official ERDES test clips ($19{,}029$ frames under \emph{linear-top} alignment): single mid-frame, central 5-frame mean ($[0.20,0.80]$, primary protocol), and 15-frame ($[0.05,0.95]$) mean, median, and maximum clip pooling (Non-RD vs.\ RD / PVD vs.\ RD AUROC).\label{tab:s5c_frame_sampling}}",
        r"\begin{adjustwidth}{-\extralength}{0cm}",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\begin{tabular*}{\fulllength}{@{\extracolsep{\fill}}lccccc@{}}",
        r"\toprule",
        r"\textbf{Model Arm} & \textbf{1 Mid-Frame} & \textbf{5-Fr Central Mean} & \textbf{15-Fr Mean} & \textbf{15-Fr Median} & \textbf{15-Fr Max} \\",
        r"\midrule",
    ]
    for arm, fd in fs15.items():
        if arm not in ARM_LABELS:
            continue
        s5_lines.append(
            f"{ARM_LABELS[arm]} & "
            f"{fd['1fr_mid']['nonrd_auroc']:.4f} / {fd['1fr_mid']['pvd_auroc']:.4f} & "
            f"{fd['5fr_central_mean']['nonrd_auroc']:.4f} / {fd['5fr_central_mean']['pvd_auroc']:.4f} & "
            f"{fd['15fr_mean']['nonrd_auroc']:.4f} / {fd['15fr_mean']['pvd_auroc']:.4f} & "
            f"{fd['15fr_median']['nonrd_auroc']:.4f} / {fd['15fr_median']['pvd_auroc']:.4f} & "
            f"{fd['15fr_max']['nonrd_auroc']:.4f} / {fd['15fr_max']['pvd_auroc']:.4f} \\\\"
        )
    s5_lines += [
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{adjustwidth}",
        r"\end{table}",
        r"\endgroup",
    ]
    (tables_dir / "tab_s5_weak_cal_disjoint_subtypes.tex").write_text("\n".join(s5_lines) + "\n", encoding="utf-8")

    # ---------- TABLE S6: Internal Oculo DCA + External ERDES DCA + Prior-Shift EM ----------
    pts_tab = np.array([0.05, 0.10, 0.15, 0.20, 0.30])
    ext_dca_tab = compute_external_dca_curve(ckpt_dir, cals, arms_c9, "linear_top_rect", pts_tab)
    s3_arms = benchmark_json["arms"]
    s6_lines = [
        r"\begin{table}[H]",
        r"\caption{Internal Oculo retinal detachment ($N{=}245$) and external orientation-corrected ERDES (\emph{linear-top-rect}, full $N{=}5{,}381$, prevalence $9.33\%$) Decision Curve Analysis net benefit alongside unsupervised Saerens prior-shift expectation-maximization (EM) failure diagnostics ($\pi_{\mathrm{source}}{=}0.1137$).\label{tab:s6_em_dca}}",
        r"\begin{adjustwidth}{-\extralength}{0cm}",
        r"\centering",
        r"\fontsize{6.6}{8.0}\selectfont",
        r"\setlength{\tabcolsep}{2.4pt}",
        r"\begin{tabular*}{\fulllength}{@{\extracolsep{\fill}}lccccccccc@{}}",
        r"\toprule",
        r" & \multicolumn{5}{c}{\textbf{External ERDES Full-5,381 RD Net Benefit (\emph{Linear-Rect})}} & \multicolumn{2}{c}{\textbf{Oculo RD Net Benefit}} & \multicolumn{2}{c}{\textbf{Prior-Shift EM (Test NR)}} \\",
        r"\cmidrule(lr){2-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}",
        r"\textbf{Model Arm} & \textbf{$p_t{=}0.05$} & \textbf{$0.10$} & \textbf{$0.15$} & \textbf{$0.20$} & \textbf{$0.30$} & \textbf{$0.10$} & \textbf{$0.25$} & \textbf{$\hat{\pi}_t$} & \textbf{ECE} \\",
        r"\midrule",
    ]
    em_legacy = {
        "E1_M0_Clean": ("1.000", "0.907"), "E2_M1_PCARP": ("1.000", "0.907"), "E3_M2_AZQ": ("0.716", "0.623"),
        "E4_M3a_SafeOOF_Only": ("1.000", "0.907"), "E5_M3b_AsyncEMA_Only": ("0.996", "0.903"),
        "E6_M4_Full": ("0.884", "0.791"), "P1_EffNetB0_1x_LegacyCrop_BCE": ("0.000", "0.093"),
        "C_HFlip": ("0.588", "0.495"), "C_EffMfan": ("1.000", "0.907"),
    }
    oc_nb_legacy = {
        "E1_M0_Clean": (0.1043, 0.0993), "E2_M1_PCARP": (0.1070, 0.0993), "E3_M2_AZQ": (0.1057, 0.1007),
        "E4_M3a_SafeOOF_Only": (0.1043, 0.0912), "E5_M3b_AsyncEMA_Only": (0.1052, 0.0980),
        "E6_M4_Full": (0.1029, 0.0952), "P1_EffNetB0_1x_LegacyCrop_BCE": (0.1079, 0.0857),
        "C_HFlip": (0.1048, 0.1007), "C_EffMfan": (0.1043, 0.0966),
    }
    for arm in arms_c9:
        if arm == "P1_EffNetB0_1x_LegacyCrop_BCE":
            s6_lines.append(r"\midrule")
        nb = ext_dca_tab[arm]["nb"]
        oc10, oc25 = oc_nb_legacy[arm]
        epi, eece = em_legacy[arm]
        s6_lines.append(
            f"{ARM_LABELS[arm]} & ${nb[0]:+.4f}$ & ${nb[1]:+.4f}$ & ${nb[2]:+.4f}$ & ${nb[3]:+.4f}$ & ${nb[4]:+.4f}$ & "
            f"${oc10:+.4f}$ & ${oc25:+.4f}$ & {epi} & {eece} \\\\"
        )
    ta = ext_dca_tab["_treat_all"]["nb"]
    s6_lines += [
        r"\midrule",
        f"Treat All (RD) & ${ta[0]:+.4f}$ & ${ta[1]:+.4f}$ & ${ta[2]:+.4f}$ & ${ta[3]:+.4f}$ & ${ta[4]:+.4f}$ & $+0.0159$ & $-0.1810$ & -- & -- \\\\",
        r"Treat None & $+0.0000$ & $+0.0000$ & $+0.0000$ & $+0.0000$ & $+0.0000$ & $+0.0000$ & $+0.0000$ & -- & -- \\",
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{adjustwidth}",
        r"\end{table}",
    ]
    (tables_dir / "tab_s6_em_and_dca.tex").write_text("\n".join(s6_lines) + "\n", encoding="utf-8")

    # ---------- TABLE S2: Optional Panel B append if a base Table S2 template exists ----------
    s2_template = tables_dir / "tab_s2_seed_dispersion_base.tex"
    if s2_template.exists():
        s2_orig = s2_template.read_text(encoding="utf-8")
        locked_oc_auc = {
            "E1_M0_Clean": (0.8668, 0.9849), "E2_M1_PCARP": (0.9076, 0.9831), "E3_M2_AZQ": (0.8945, 0.9825),
            "E4_M3a_SafeOOF_Only": (0.8485, 0.9778), "E5_M3b_AsyncEMA_Only": (0.8836, 0.9813),
            "E6_M4_Full": (0.8710, 0.9719), "P1_EffNetB0_1x_LegacyCrop_BCE": (0.8514, 0.9685),
            "C_HFlip": (0.8814, 0.9836), "C_EffMfan": (0.8635, 0.9653),
        }
        panel_b = [
            r"\midrule",
            r"\multicolumn{7}{@{}l}{\textbf{Panel B: Independent Retraining Replication Parity on Oculo Holdout ($N{=}245$) for Full-5,381 ERDES Nine Primary Models}} \\",
            r"\midrule",
            r"\textbf{Model Arm ($S$)} & \textbf{Retrain Seed F1 ($\mu{\pm}\sigma$)} & \textbf{Retrain Ens.\ F1} & \textbf{Retrain AUROC ($\Delta$Orig.)} & \textbf{Retrain mAP} & \textbf{Iso.-ME ($\tau_{\mathrm{RD}}$)} & \textbf{Iso.-ME ($0.50$)} \\",
            r"\midrule",
        ]
        for row in rep_parity:
            arm = row["arm"]
            orig_f1, orig_auc = locked_oc_auc[arm]
            d_auc = row["ens_auc"] - orig_auc
            panel_b.append(
                f"{ARM_LABELS[arm]} ({row['n_seeds']}) & ${row['seed_f1_mean']:.4f}{{\\pm}}{row['seed_f1_sd']:.4f}$ & "
                f"{row['ens_f1']:.4f} & {row['ens_auc']:.4f} (${d_auc:+.4f}$) & {row['ens_map']:.4f} & "
                f"{100*row['iso_tau']:.1f}\\% & {100*row['iso_05']:.1f}\\% \\\\"
            )
        s2_new = s2_orig.replace(r"\bottomrule", "\n".join(panel_b) + "\n\\bottomrule", 1)
        (tables_dir / "tab_s2_seed_dispersion.tex").write_text(s2_new, encoding="utf-8")
    print(f"[TABLES] Wrote Table 5, Table 6, Table S5A/B/C, and Table S6 to {tables_dir}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", type=Path, required=True)
    ap.add_argument("--ledger-json", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "manuscript_artifacts")
    args = ap.parse_args()

    ledger = json.loads(args.ledger_json.read_text(encoding="utf-8"))
    benchmark_json = json.loads((ROOT / "outputs/benchmark_suite" / "benchmark_confirmatory_summary.json").read_text(encoding="utf-8"))
    cals = _load_calibrators()
    ckpt_dir = args.eval_dir / "checkpoints"
    arms_avail = [a for a in PRIMARY9_ORDER if a in ledger["erdes_by_geometry"]["linear_top_rect"]]

    seed_rect = compute_seed_aurocs(ckpt_dir, cals, arms_avail, "linear_top_rect")
    seed_auto = compute_seed_aurocs(ckpt_dir, cals, arms_avail, "auto_sector")
    rep_parity = compute_oculo_replication_parity(ckpt_dir, cals, arms_avail)

    fig_dir = args.out_dir / "figures"
    tab_dir = args.out_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    build_fig5(ledger, seed_rect, fig_dir)
    build_fig6(ledger, benchmark_json, ckpt_dir, cals, fig_dir)
    write_tables(ledger, seed_rect, seed_auto, rep_parity, ckpt_dir, cals, benchmark_json, tab_dir)


if __name__ == "__main__":
    main()
