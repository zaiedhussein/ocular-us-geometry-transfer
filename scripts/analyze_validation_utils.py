#!/usr/bin/env python3
"""
Primary-Ablation Validation Analyzer & Outcome-Independent Validity Gate (`splits/val.csv` ONLY)
=======================================================================================
Computes 3-seed Mean ± SD and 3-seed Ensemble metrics across E1..E7 (plus matched
LegacyCrop controls if present) under raw `@0.5` and model-matched cross-fitted Platt
(`a_k, b_k`) + separately fitted (`tau_f1`, `tau_youden`) thresholds on official (N=163)
and exact-SHA dedup (N=156) `splits/val.csv`.

Computes B=10,000 paired bootstrap contrasts with Holm-Bonferroni adjustment,
summarizes Two-Tier (`4A` plausible vs. `4B` destructive) perturbations, verifies
FP16 reload determinism, and checks strict outcome-independent validity gates.
Never opens or accesses `splits/test.csv`.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.analyze_oof_utils import (  # noqa: E402
    _aggregate_seed_dicts,
    _fast_ap_1d,
    _sigmoid_logits,
    compute_metrics_from_probs,
    verify_fp16_checkpoints,
)
from scripts.train_oculo_core import KEY_CKPT_ARMS, SHORT_NAMES, _assert_no_test_split  # noqa: E402
from src.calibration_and_stress import CrossFittedCalibrator, _ece_1d  # noqa: E402

PHASE_A_ARMS: Tuple[str, ...] = (
    "E1_M0_Clean",
    "E2_M1_PCARP",
    "E3_M2_AZQ",
    "E4_M3a_SafeOOF_Only",
    "E5_M3b_AsyncEMA_Only",
    "E6_M4_Full",
    "E7_Spec5x_Tuned",
)
LEGACY_CTRL_ARMS: Tuple[str, ...] = (
    "P1_EffNetB0_1x_LegacyCrop_BCE",
    "P1_EffNetB0_5x_LegacyCrop_Spec",
)


def _fast_auroc_1d(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact tie-aware Mann-Whitney AUROC matching sklearn.metrics.roc_auc_score."""
    pos = y_true > 0.5
    n_pos = int(pos.sum())
    n_neg = int(len(y_true) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score, kind="mergesort")
    ys = y_score[order]
    ranks = np.empty(len(ys), dtype=np.float64)
    i = 0
    while i < len(ys):
        j = i + 1
        while j < len(ys) and ys[j] == ys[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[i:j] = avg_rank
        i = j
    pos_sorted = pos[order]
    sum_pos_ranks = float(ranks[pos_sorted].sum())
    return (sum_pos_ranks - 0.5 * n_pos * (n_pos + 1)) / float(n_pos * n_neg)


def _vector_metrics_with_tau(
    probs: np.ndarray,
    labels: np.ndarray,
    idx: np.ndarray,
    thresholds: np.ndarray,
) -> Tuple[float, float, float, float]:
    """Compute (macro_f1@tau, macro_auroc, macro_map, rd_fpr_isome) for paired bootstrap."""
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
            aucs.append(_fast_auroc_1d(y[:, k], p[:, k]))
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


def paired_bootstrap_calibrated(
    probs_a: np.ndarray,
    tau_a: np.ndarray,
    probs_b: np.ndarray,
    tau_b: np.ndarray,
    labels: np.ndarray,
    boot_indices: np.ndarray,
    name_a: str,
    name_b: str,
) -> Dict[str, object]:
    """B-draw paired bootstrap over calibrated F1, AUROC, mAP, and RD_FPR_isoME."""
    n_boot = boot_indices.shape[0]
    full_idx = np.arange(labels.shape[0])
    f1_a0, auc_a0, map_a0, fpr_a0 = _vector_metrics_with_tau(probs_a, labels, full_idx, tau_a)
    f1_b0, auc_b0, map_b0, fpr_b0 = _vector_metrics_with_tau(probs_b, labels, full_idx, tau_b)

    d_f1 = np.empty(n_boot, dtype=np.float64)
    d_auc = np.empty(n_boot, dtype=np.float64)
    d_map = np.empty(n_boot, dtype=np.float64)
    d_fpr = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = boot_indices[b]
        f1a, auca, mapa, fpra = _vector_metrics_with_tau(probs_a, labels, idx, tau_a)
        f1b, aucb, mapb, fprb = _vector_metrics_with_tau(probs_b, labels, idx, tau_b)
        d_f1[b] = f1a - f1b
        d_auc[b] = auca - aucb
        d_map[b] = mapa - mapb
        d_fpr[b] = fpra - fprb

    def _sum_arr(obs: float, arr: np.ndarray, lower_is_better: bool = False) -> Dict[str, object]:
        valid = arr[~np.isnan(arr)]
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
        "macro_f1": _sum_arr(f1_a0 - f1_b0, d_f1, lower_is_better=False),
        "macro_auroc": _sum_arr(auc_a0 - auc_b0, d_auc, lower_is_better=False),
        "macro_map": _sum_arr(map_a0 - map_b0, d_map, lower_is_better=False),
        "rd_fpr_isome": _sum_arr(fpr_a0 - fpr_b0, d_fpr, lower_is_better=True),
    }


def apply_holm_bonferroni(contrasts: List[Dict[str, object]], metric_keys: Sequence[str]) -> None:
    """In-place Holm-Bonferroni family-wise adjustment over primary contrasts per metric."""
    m = len(contrasts)
    if m == 0:
        return
    for mk in metric_keys:
        pvals = [(i, float(contrasts[i][mk]["p_two_sided"])) for i in range(m)]  # type: ignore[index]
        pvals.sort(key=lambda t: t[1])
        running_max = 0.0
        for rank, (orig_i, p_raw) in enumerate(pvals):
            adj = min(1.0, (m - rank) * p_raw)
            running_max = max(running_max, adj)
            contrasts[orig_i][mk]["p_holm"] = round(running_max, 4)  # type: ignore[index]


def _calibration_error_fields(probs: np.ndarray, labels: np.ndarray) -> Dict[str, object]:
    briers = [float(np.mean((labels[:, k] - probs[:, k]) ** 2)) for k in range(labels.shape[1])]
    eces = [_ece_1d(labels[:, k], probs[:, k]) for k in range(labels.shape[1])]
    return {
        "macro_brier": round(float(np.mean(briers)), 5),
        "macro_ece": round(float(np.mean(eces)), 5),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Primary-Ablation val-only matrix, calibration & two-tier stress")
    parser.add_argument("--exp-dir", type=str, default=str(ROOT / "outputs/primary_ablation"))
    parser.add_argument("--train-csv", type=str, default=str(ROOT / "splits" / "train.csv"))
    parser.add_argument("--val-csv", type=str, default=str(ROOT / "splits" / "val.csv"))
    parser.add_argument("--raw-img-dir", type=str, default=str(ROOT / "data" / "raw_hf" / "images"))
    parser.add_argument("--cache-dir", type=str, default=str(ROOT / ".cache" / "polar_acoustic_512"))
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--boot-seed", type=int, default=20261116)
    parser.add_argument("--skip-ckpt-reload", action="store_true")
    args = parser.parse_args()

    _assert_no_test_split(args.train_csv, args.val_csv, args.exp_dir)
    exp_dir = Path(args.exp_dir)
    ckpt_dir = exp_dir / "checkpoints"

    oof_rep_p = exp_dir / "oof_fold_report.json"
    assert oof_rep_p.exists(), f"Missing {oof_rep_p}"
    oof_report = json.loads(oof_rep_p.read_text(encoding="utf-8"))
    assert int(oof_report["cross_fold_duplicate_pairs"]) == 0, f"OOF duplicate leak: {oof_report}"

    cal_json_p = exp_dir / "frozen_primary_ablation_calibrators.json"
    calibrators: Dict[str, CrossFittedCalibrator] = {}
    if cal_json_p.exists():
        raw_cal = json.loads(cal_json_p.read_text(encoding="utf-8"))
        calibrators = {arm: CrossFittedCalibrator.from_frozen_dict(blob) for arm, blob in raw_cal.items()}

    jsonl_rows: Dict[Tuple[str, int], Dict[str, object]] = {}
    jsonl_p = exp_dir / "val_pilot_rows.jsonl"
    if jsonl_p.exists():
        for ln in jsonl_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                jsonl_rows[(str(r["arm"]), int(r["seed"]))] = r

    preds_by_arm: Dict[str, Dict[int, Dict[str, np.ndarray]]] = {}
    ref_labels: Optional[np.ndarray] = None
    ref_dedup: Optional[np.ndarray] = None

    for arm in PHASE_A_ARMS + LEGACY_CTRL_ARMS:
        seed_files = sorted(ckpt_dir.glob(f"{arm}_seed*_val_preds.npz"))
        if not seed_files:
            continue
        preds_by_arm[arm] = {}
        cal = calibrators.get(arm)
        for sf in seed_files:
            stem = sf.stem
            seed_str = stem[len(arm) + len("_seed") : -len("_val_preds")]
            seed_i = int(seed_str)
            d = np.load(sf)
            logits = d["logits"].astype(np.float64)
            labels = d["labels"].astype(np.float64)
            dedup_mask = d["dedup_mask"].astype(bool)
            assert np.isfinite(logits).all(), f"Non-finite logits in {sf}"
            if ref_labels is None:
                ref_labels, ref_dedup = labels, dedup_mask
            else:
                assert np.allclose(labels, ref_labels)
                assert np.array_equal(dedup_mask, ref_dedup)
            raw_probs = _sigmoid_logits(logits)
            cal_probs = cal.predict_proba(logits).astype(np.float64) if cal is not None else raw_probs
            preds_by_arm[arm][seed_i] = {"logits": logits, "raw_probs": raw_probs, "cal_probs": cal_probs}

    assert ref_labels is not None and ref_dedup is not None and preds_by_arm, "No prediction files found!"

    # Sanity-check fast AUROC helper against sklearn on real data
    first_arm = next(iter(preds_by_arm.keys()))
    first_s = sorted(preds_by_arm[first_arm].keys())[0]
    p_chk = preds_by_arm[first_arm][first_s]["raw_probs"][:, 0]
    assert abs(_fast_auroc_1d(ref_labels[:, 0], p_chk) - roc_auc_score(ref_labels[:, 0], p_chk)) < 1e-9

    arms_summary: Dict[str, Dict[str, object]] = {}
    csv_rows: List[Dict[str, object]] = []
    min_ema_snapshot_seen: Optional[int] = None

    for arm, seed_map in preds_by_arm.items():
        seeds = sorted(seed_map.keys())
        cal = calibrators.get(arm)
        tau_f1 = cal.get_thresholds("f1").astype(np.float64) if cal is not None else np.full(len(SHORT_NAMES), 0.5)
        tau_youden = cal.get_thresholds("youden").astype(np.float64) if cal is not None else np.full(len(SHORT_NAMES), 0.5)

        raw_seed_ms, cal_seed_f1_ms = [], []
        elapseds, gates = [], []
        snap_epochs_by_seed: Dict[str, object] = {}

        for s in seeds:
            pr_raw = seed_map[s]["raw_probs"]
            pr_cal = seed_map[s]["cal_probs"]
            raw_seed_ms.append(compute_metrics_from_probs(pr_raw, ref_labels, 0.5))
            cal_seed_f1_ms.append(compute_metrics_from_probs(pr_cal, ref_labels, tau_f1))
            jr = jsonl_rows.get((arm, s), {})
            if jr.get("elapsed_s") is not None:
                elapseds.append(float(jr["elapsed_s"]))
            if jr.get("mean_gate") is not None:
                gates.append(float(jr["mean_gate"]))
            if jr.get("snapshot_epochs") is not None:
                snap_epochs_by_seed[str(s)] = jr["snapshot_epochs"]
                for ep_v in jr["snapshot_epochs"].values():  # type: ignore[attr-defined]
                    ep_i = int(ep_v)
                    min_ema_snapshot_seen = ep_i if min_ema_snapshot_seen is None else min(min_ema_snapshot_seen, ep_i)

        ens_raw = np.mean([seed_map[s]["raw_probs"] for s in seeds], axis=0)
        ens_cal = np.mean([seed_map[s]["cal_probs"] for s in seeds], axis=0)

        off_raw_05 = compute_metrics_from_probs(ens_raw, ref_labels, 0.5)
        off_raw_05.update(_calibration_error_fields(ens_raw, ref_labels))
        ded_raw_05 = compute_metrics_from_probs(ens_raw[ref_dedup], ref_labels[ref_dedup], 0.5)

        off_cal_05 = compute_metrics_from_probs(ens_cal, ref_labels, 0.5)
        off_cal_05.update(_calibration_error_fields(ens_cal, ref_labels))
        off_cal_f1 = compute_metrics_from_probs(ens_cal, ref_labels, tau_f1)
        off_cal_f1.update(_calibration_error_fields(ens_cal, ref_labels))
        off_cal_youden = compute_metrics_from_probs(ens_cal, ref_labels, tau_youden)
        ded_cal_f1 = compute_metrics_from_probs(ens_cal[ref_dedup], ref_labels[ref_dedup], tau_f1)

        jr0 = jsonl_rows.get((arm, seeds[0]), {})
        two_tier = jr0.get("two_tier_perturbation")
        legacy_stab = {
            k: jr0.get(k)
            for k in ("ctrl_caliper_flip_pct", "ctrl_heldout_cyan_flip_pct", "ctrl_90deg_rot_flip_pct")
            if jr0.get(k) is not None
        }

        off_raw_agg = _aggregate_seed_dicts(raw_seed_ms)
        off_cal_agg = _aggregate_seed_dicts(cal_seed_f1_ms)

        arms_summary[arm] = {
            "arm": arm,
            "seeds": seeds,
            "calibrated": cal is not None,
            "tau_f1_frozen": [round(float(x), 4) for x in tau_f1],
            "tau_youden_frozen": [round(float(x), 4) for x in tau_youden],
            "raw_seed_agg_05": off_raw_agg,
            "cal_seed_agg_tau_f1": off_cal_agg,
            "official_ens_raw_05": off_raw_05,
            "dedup_ens_raw_05": ded_raw_05,
            "official_ens_cal_05": off_cal_05,
            "official_ens_cal_tau_f1": off_cal_f1,
            "official_ens_cal_tau_youden": off_cal_youden,
            "dedup_ens_cal_tau_f1": ded_cal_f1,
            "snapshot_epochs_by_seed": snap_epochs_by_seed,
            "mean_gate": round(float(np.mean(gates)), 4) if gates else None,
            "mean_elapsed_s": round(float(np.mean(elapseds)), 2) if elapseds else None,
            "two_tier_perturbation_seed0": two_tier,
            "legacy_stability_seed0": legacy_stab if legacy_stab else None,
        }

        t4a_cyan = two_tier.get("translucent_cyan", {}) if isinstance(two_tier, dict) else {}
        t4a_rot = two_tier.get("rot", {}) if isinstance(two_tier, dict) else {}
        t4b_15 = two_tier.get("occ_15", {}) if isinstance(two_tier, dict) else {}
        row_csv = {
            "arm": arm,
            "seeds": ",".join(str(s) for s in seeds),
            "raw_seed_f1_mean": off_raw_agg["macro_f1"]["mean"],
            "raw_seed_f1_sd": off_raw_agg["macro_f1"]["sd"],
            "raw_ens_f1_05": off_raw_05["macro_f1"],
            "cal_seed_f1_mean": off_cal_agg["macro_f1"]["mean"],
            "cal_seed_f1_sd": off_cal_agg["macro_f1"]["sd"],
            "cal_ens_f1_05": off_cal_05["macro_f1"],
            "cal_ens_f1_tau": off_cal_f1["macro_f1"],
            "cal_ens_youden_f1": off_cal_youden["macro_f1"],
            "dedup_cal_ens_f1_tau": ded_cal_f1["macro_f1"],
            "ens_auroc": off_cal_f1["macro_auroc"],
            "ens_map": off_cal_f1["macro_map"],
            "raw_ece": off_raw_05["macro_ece"],
            "cal_ece": off_cal_f1["macro_ece"],
            "raw_brier": off_raw_05["macro_brier"],
            "cal_brier": off_cal_f1["macro_brier"],
            "cal_rd_fpr_isome": off_cal_f1["rd_fpr_isome"],
            "t4a_cyan_flip_pct": t4a_cyan.get("flip_pct", ""),
            "t4a_cyan_f1": t4a_cyan.get("pert_macro_f1", ""),
            "t4a_rot90_flip_pct": t4a_rot.get("flip_pct", ""),
            "t4a_rot90_f1": t4a_rot.get("pert_macro_f1", ""),
            "t4b_occ15_flip_pct": t4b_15.get("flip_pct", ""),
            "t4b_occ15_f1": t4b_15.get("pert_macro_f1", ""),
            "mean_gate": arms_summary[arm]["mean_gate"] if arms_summary[arm]["mean_gate"] is not None else "",
            "mean_elapsed_s": arms_summary[arm]["mean_elapsed_s"] if arms_summary[arm]["mean_elapsed_s"] is not None else "",
        }
        for s in SHORT_NAMES:
            row_csv[f"cal_f1_{s}"] = off_cal_f1["per_class"][s]["f1"]
        csv_rows.append(row_csv)

    # Paired bootstrap contrasts across primary factorial comparisons
    rng = np.random.default_rng(args.boot_seed)
    boot_off = rng.integers(0, ref_labels.shape[0], size=(args.n_boot, ref_labels.shape[0]))
    n_ded = int(ref_dedup.sum())
    boot_ded = rng.integers(0, n_ded, size=(args.n_boot, n_ded))

    def _ens_cal(a: str) -> Tuple[np.ndarray, np.ndarray]:
        sm = preds_by_arm[a]
        p = np.mean([sm[s]["cal_probs"] for s in sorted(sm)], axis=0)
        cal = calibrators.get(a)
        t = cal.get_thresholds("f1").astype(np.float64) if cal is not None else np.full(len(SHORT_NAMES), 0.5)
        return p, t

    primary_pairs = [
        ("E2_M1_PCARP", "E1_M0_Clean"),
        ("E3_M2_AZQ", "E2_M1_PCARP"),
        ("E4_M3a_SafeOOF_Only", "E3_M2_AZQ"),
        ("E5_M3b_AsyncEMA_Only", "E3_M2_AZQ"),
        ("E6_M4_Full", "E3_M2_AZQ"),
        ("E6_M4_Full", "E4_M3a_SafeOOF_Only"),
        ("E6_M4_Full", "E5_M3b_AsyncEMA_Only"),
        ("E6_M4_Full", "E1_M0_Clean"),
        ("E6_M4_Full", "E7_Spec5x_Tuned"),
    ]
    contrasts_off, contrasts_ded = [], []
    for a, b in primary_pairs:
        if a in preds_by_arm and b in preds_by_arm:
            pa, ta = _ens_cal(a)
            pb, tb = _ens_cal(b)
            contrasts_off.append(paired_bootstrap_calibrated(pa, ta, pb, tb, ref_labels, boot_off, a, b))
            contrasts_ded.append(
                paired_bootstrap_calibrated(pa[ref_dedup], ta, pb[ref_dedup], tb, ref_labels[ref_dedup], boot_ded, a, b)
            )
    apply_holm_bonferroni(contrasts_off, ("macro_f1", "macro_auroc", "macro_map", "rd_fpr_isome"))
    apply_holm_bonferroni(contrasts_ded, ("macro_f1", "macro_auroc", "macro_map", "rd_fpr_isome"))

    ckpt_arms = sorted(
        a for a in (set(PHASE_A_ARMS) & KEY_CKPT_ARMS)
        if (ckpt_dir / f"{a}_seed0_fp16.pt").exists()
    )
    ckpt_rep = None
    if (not args.skip_ckpt_reload) and ckpt_arms:
        ckpt_rep = verify_fp16_checkpoints(exp_dir, Path(args.val_csv), Path(args.raw_img_dir), Path(args.cache_dir), arms=ckpt_arms)
        (exp_dir / "primary_ablation_ckpt_reload_verification.json").write_text(json.dumps(ckpt_rep, indent=2), encoding="utf-8")
    elif (exp_dir / "primary_ablation_ckpt_reload_verification.json").exists():
        ckpt_rep = json.loads((exp_dir / "primary_ablation_ckpt_reload_verification.json").read_text(encoding="utf-8"))

    all_7_done = all(arm in preds_by_arm and set(preds_by_arm[arm].keys()) >= {0, 1, 2} for arm in PHASE_A_ARMS)
    all_7_cal = all(arm in calibrators for arm in PHASE_A_ARMS)
    two_tier_arms = [a for a in PHASE_A_ARMS[:6] if a in arms_summary]
    two_tier_ok = len(two_tier_arms) == 6 and all(
        isinstance(arms_summary[a].get("two_tier_perturbation_seed0"), dict)
        and "translucent_cyan" in arms_summary[a]["two_tier_perturbation_seed0"]
        and "occ_15" in arms_summary[a]["two_tier_perturbation_seed0"]
        for a in two_tier_arms
    )
    ema_ok = (min_ema_snapshot_seen is not None) and (min_ema_snapshot_seen >= 16)
    oof_ok = int(oof_report.get("cross_fold_duplicate_pairs", -1)) == 0
    ckpt_ok = True if (args.skip_ckpt_reload or ckpt_rep is None) else bool(ckpt_rep.get("all_passed", False))

    validity_gate = {
        "gate_type": "OUTCOME_INDEPENDENT_METHODOLOGICAL_VALIDITY",
        "all_7_arms_x_3_seeds_done": all_7_done,
        "all_7_calibrators_frozen": all_7_cal,
        "zero_ema_epoch_lt_16": ema_ok,
        "min_ema_snapshot_epoch_observed": min_ema_snapshot_seen,
        "two_tier_perturbation_complete": two_tier_ok,
        "oof_donor_duplicate_zero": oof_ok,
        "fp16_reload_passed": ckpt_rep.get("all_passed") if ckpt_rep is not None else "SKIPPED",
        "ready_for_phase_b_prereg_freeze": bool(all_7_done and all_7_cal and ema_ok and two_tier_ok and oof_ok and ckpt_ok),
    }

    cuda_bench_p = exp_dir / "cuda_complexity_benchmark.json"
    cuda_bench = json.loads(cuda_bench_p.read_text(encoding="utf-8")) if cuda_bench_p.exists() else None

    summary = {
        "n_val_official": int(ref_labels.shape[0]),
        "n_val_dedup": n_ded,
        "n_boot": args.n_boot,
        "boot_seed": args.boot_seed,
        "oof_fold_report": oof_report,
        "arms": arms_summary,
        "bootstrap_official_holm": contrasts_off,
        "bootstrap_dedup_holm": contrasts_ded,
        "validity_gate": validity_gate,
        "cuda_complexity_benchmark": cuda_bench,
    }
    (exp_dir / "primary_ablation_val_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    with (exp_dir / "primary_ablation_val_comparison_table.csv").open("w", newline="", encoding="utf-8") as fc:
        writer = csv.DictWriter(fc, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    print(f"Wrote primary_ablation_val_summary.json & primary_ablation_val_comparison_table.csv ({len(csv_rows)} arms)", flush=True)
    print("VALIDITY_GATE:", json.dumps(validity_gate, indent=2), flush=True)


if __name__ == "__main__":
    main()
