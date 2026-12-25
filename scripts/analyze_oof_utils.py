#!/usr/bin/env python3
"""
Stage 2 Validation-Only Analyzer & FP16 Checkpoint Verification (`splits/val.csv` ONLY).

Computes per-arm multi-seed Mean ± SD and 3-seed ensemble metrics on both official (N=163)
and exact-dedup (N=156) validation sets, runs B=10,000 paired bootstrap contrasts, evaluates
Section 2.2 Go/Drop/Pivot gates, and verifies all 5 KEY_CKPT_ARMS *_seed0_fp16.pt checkpoints
for strict loading, CUDA determinism, and validation prediction parity.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_oculo_core import (  # noqa: E402
    KEY_CKPT_ARMS,
    SHORT_NAMES,
    InMemoryPALoader,
    InMemoryPAStore,
    _assert_no_test_split,
    _file_sha256,
    _move_batch,
)
from src.polar_acoustic_net import AsyncEMAShadowHeadBank, PolarAcousticNet  # noqa: E402

ARMS_1X: Tuple[str, ...] = (
    "P1_EffNetB0_1x_LegacyCrop_BCE",
    "P1_EffNetB0_1x_Clean_BCE",
    "P1_CNXT_M0_Clean_BCE",
    "P1_CNXT_C_ASL",
    "P1_CNXT_C_Q2L",
    "M1_PCARP_1x",
    "M2_AZQ_1x",
    "M2_Unrestricted_1x",
    "C_PCGrad_M2",
    "C_OOF_Distill_M2",
    "M4_Full_1x",
)

ARMS_5X: Tuple[str, ...] = (
    "P1_EffNetB0_5x_LegacyCrop_Spec",
    "P1_EffNetB0_5x_Clean_Spec",
    "P1_CNXT_M0_5x_Clean_Spec",
    "M4_Full_5x_Specialist",
)

ALL_ARMS: Tuple[str, ...] = ARMS_1X + ARMS_5X


def _sigmoid_logits(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(logits.astype(np.float64), -30.0, 30.0)))


def _fast_ap_1d(y_true: np.ndarray, y_score: np.ndarray) -> float:
    n_pos = int(y_true.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-y_score, kind="mergesort")
    ys = y_score[order]
    yt = y_true[order]
    distinct = np.r_[np.nonzero(np.diff(ys))[0], ys.size - 1]
    tps = np.cumsum(yt)[distinct]
    fps = (1 + distinct) - tps
    prec = tps / (tps + fps)
    rec = tps / float(n_pos)
    d_rec = np.r_[rec[0], np.diff(rec)]
    return float(np.sum(prec * d_rec))


def _find_optimal_thresholds(probs: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Exploratory val.csv per-class F1-maximizing thresholds in [0.05, 0.95]."""
    grid = np.linspace(0.05, 0.95, 181)
    taus = np.full(labels.shape[1], 0.5, dtype=np.float64)
    for k in range(labels.shape[1]):
        yt = labels[:, k] > 0.5
        best_f1, best_t = -1.0, 0.5
        for t in grid:
            yp = probs[:, k] >= t
            tp = int((yt & yp).sum())
            fp = int((~yt & yp).sum())
            fn = int((yt & ~yp).sum())
            denom = 2 * tp + fp + fn
            f1 = (2.0 * tp / denom) if denom > 0 else 0.0
            if f1 > best_f1 + 1e-12:
                best_f1, best_t = f1, float(t)
        taus[k] = round(best_t, 4)
    return taus


def compute_metrics_from_probs(
    probs: np.ndarray,
    labels: np.ndarray,
    thresholds: float | np.ndarray = 0.5,
) -> Dict[str, object]:
    """Compute exact Macro-F1, Macro-AUROC, Macro-mAP, per-class breakdown, and RD_FPR_isoME."""
    thr = np.broadcast_to(np.asarray(thresholds, dtype=np.float64), (labels.shape[1],))
    preds = (probs >= thr[None, :]).astype(int)
    per_cls: Dict[str, Dict[str, float]] = {}
    f1s, aucs, aps = [], [], []
    for k, short in enumerate(SHORT_NAMES):
        yt, yp, ypr = labels[:, k], preds[:, k], probs[:, k]
        f1 = float(f1_score(yt, yp, zero_division=0))
        auc = float(roc_auc_score(yt, ypr)) if yt.sum() > 0 and (1 - yt).sum() > 0 else float("nan")
        ap = float(average_precision_score(yt, ypr)) if yt.sum() > 0 else float("nan")
        per_cls[short] = {
            "f1": round(f1, 4),
            "auroc": round(auc, 4) if not np.isnan(auc) else None,
            "ap": round(ap, 4) if not np.isnan(ap) else None,
            "tau": round(float(thr[k]), 4),
        }
        f1s.append(f1)
        if not np.isnan(auc):
            aucs.append(auc)
        if not np.isnan(ap):
            aps.append(ap)

    disc_mask = (labels[:, 2] > 0.5) & (labels[:, 3] < 0.5)
    rd_fpr_isome = float(preds[disc_mask, 3].mean()) if disc_mask.any() else 0.0
    return {
        "macro_f1": round(float(np.mean(f1s)), 4),
        "macro_auroc": round(float(np.mean(aucs)), 4) if aucs else None,
        "macro_map": round(float(np.mean(aps)), 4) if aps else None,
        "rd_fpr_isome": round(rd_fpr_isome, 4),
        "n_eval": int(labels.shape[0]),
        "n_isome_rdneg": int(disc_mask.sum()),
        "per_class": per_cls,
    }


def _vector_metrics_subset(probs: np.ndarray, labels: np.ndarray, idx: np.ndarray) -> Tuple[float, float, float]:
    """Fast paired-bootstrap summary (macro_f1@0.5, macro_map, rd_fpr_isome) matching sklearn exactly."""
    p = probs[idx]
    y = labels[idx]
    preds = p >= 0.5
    yt_b = y > 0.5
    f1s = []
    aps = []
    for k in range(y.shape[1]):
        yk = yt_b[:, k]
        pk = preds[:, k]
        tp = int((yk & pk).sum())
        fp = int((~yk & pk).sum())
        fn = int((yk & ~pk).sum())
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
        ap = _fast_ap_1d(y[:, k], p[:, k])
        if not np.isnan(ap):
            aps.append(ap)
    disc = yt_b[:, 2] & (~yt_b[:, 3])
    rd_fpr = float(preds[disc, 3].mean()) if disc.any() else float("nan")
    return float(np.mean(f1s)), (float(np.mean(aps)) if aps else float("nan")), rd_fpr


def paired_bootstrap_contrast(
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    labels: np.ndarray,
    boot_indices: np.ndarray,
    name_a: str,
    name_b: str,
) -> Dict[str, object]:
    """Compute paired bootstrap mean diff + 95% percentile CI + two-sided p-value (A - B)."""
    n_boot = boot_indices.shape[0]
    full_idx = np.arange(labels.shape[0])
    f1_a0, map_a0, fpr_a0 = _vector_metrics_subset(probs_a, labels, full_idx)
    f1_b0, map_b0, fpr_b0 = _vector_metrics_subset(probs_b, labels, full_idx)

    d_f1 = np.empty(n_boot, dtype=np.float64)
    d_map = np.empty(n_boot, dtype=np.float64)
    d_fpr = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = boot_indices[b]
        f1a, mapa, fpra = _vector_metrics_subset(probs_a, labels, idx)
        f1b, mapb, fprb = _vector_metrics_subset(probs_b, labels, idx)
        d_f1[b] = f1a - f1b
        d_map[b] = mapa - mapb
        d_fpr[b] = fpra - fprb

    def _summarize(obs_diff: float, arr: np.ndarray, lower_is_better: bool = False) -> Dict[str, object]:
        valid = arr[~np.isnan(arr)]
        ci_lo, ci_hi = np.percentile(valid, [2.5, 97.5])
        if lower_is_better:
            p_one = float((valid >= 0.0).mean())
        else:
            p_one = float((valid <= 0.0).mean())
        p_two = float(min(1.0, 2.0 * min(float((valid >= 0.0).mean()), float((valid <= 0.0).mean()))))
        return {
            "obs_delta": round(float(obs_diff), 4),
            "ci95": [round(float(ci_lo), 4), round(float(ci_hi), 4)],
            "p_one_sided": round(p_one, 4),
            "p_two_sided": round(p_two, 4),
        }

    return {
        "contrast": f"{name_a} - {name_b}",
        "macro_f1": _summarize(f1_a0 - f1_b0, d_f1, lower_is_better=False),
        "macro_map": _summarize(map_a0 - map_b0, d_map, lower_is_better=False),
        "rd_fpr_isome": _summarize(fpr_a0 - fpr_b0, d_fpr, lower_is_better=True),
    }


def _aggregate_seed_dicts(seed_metrics: List[Dict[str, object]]) -> Dict[str, object]:
    out: Dict[str, object] = {"n_seeds": len(seed_metrics)}
    for key in ("macro_f1", "macro_auroc", "macro_map", "rd_fpr_isome"):
        vals = [float(m[key]) for m in seed_metrics if m.get(key) is not None]
        out[key] = {
            "mean": round(float(np.mean(vals)), 4) if vals else None,
            "sd": round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else 0.0,
        }
    per_cls = {}
    for short in SHORT_NAMES:
        f1s = [float(m["per_class"][short]["f1"]) for m in seed_metrics]
        per_cls[short] = {
            "f1_mean": round(float(np.mean(f1s)), 4),
            "f1_sd": round(float(np.std(f1s, ddof=1)), 4) if len(f1s) > 1 else 0.0,
        }
    out["per_class"] = per_cls
    return out


def verify_fp16_checkpoints(
    out_dir: Path,
    val_csv: Path,
    raw_dir: Path,
    cache_dir: Path,
    arms: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    """Strict fp16 checkpoint reload + 2x CUDA eval determinism + logit/F1 parity check."""
    _assert_no_test_split(val_csv)
    if not torch.cuda.is_available():
        return {"skipped": True, "reason": "CUDA unavailable"}

    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    val_store = InMemoryPAStore(
        val_csv, raw_dir, cache_dir=cache_dir, include_polar=True, workers=4, storage_device=device
    )
    val_loader = InMemoryPALoader(
        val_store, batch_size=16, shuffle=False, augment=False, device=device, seed=0, pad_to_batch=False
    )

    ckpt_dir = out_dir / "checkpoints"
    report: Dict[str, object] = {"device": torch.cuda.get_device_name(0), "amp_dtype": str(amp_dtype), "arms": {}}
    all_passed = True

    target_arms = sorted(arms) if arms is not None else sorted(KEY_CKPT_ARMS)
    for arm in target_arms:
        pt_path = ckpt_dir / f"{arm}_seed0_fp16.pt"
        npz_path = ckpt_dir / f"{arm}_seed0_val_preds.npz"
        assert pt_path.exists(), f"Missing checkpoint {pt_path}"
        assert npz_path.exists(), f"Missing val_preds {npz_path}"

        ckpt = torch.load(pt_path, map_location="cpu", weights_only=True)
        m = PolarAcousticNet(pretrained=False, **ckpt["spec"]).float().to(device=device)
        m = m.to(memory_format=torch.channels_last)
        m.load_state_dict(
            {k: (v.float() if v.is_floating_point() else v) for k, v in ckpt["model_state"].items()},
            strict=True,
        )
        m.eval()

        ema_bank: Optional[AsyncEMAShadowHeadBank] = None
        if ckpt.get("ema_snapshots") is not None:
            ema_bank = AsyncEMAShadowHeadBank(m, beta=0.99)
            ema_bank.snapshots = {
                int(c): {
                    attr: {
                        k: (v.float().to(device) if v.is_floating_point() else v.to(device))
                        for k, v in sd.items()
                    }
                    for attr, sd in hmap.items()
                }
                for c, hmap in ckpt["ema_snapshots"].items()
            }
            ema_bank.snapshot_epochs = {int(c): int(e) for c, e in ckpt["snapshot_epochs"].items()}

        def _run_pass() -> np.ndarray:
            outs = []
            with torch.no_grad():
                for raw_b in val_loader:
                    b = _move_batch(raw_b, device)
                    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=True):
                        if ema_bank is not None:
                            out = ema_bank.predict_consolidated_single_trunk(
                                m, b["bscan"],
                                s_polar=b.get("s_polar"),
                                polar_coords=b.get("polar_coords"),
                                c2p_grid=b.get("c2p_grid"),
                                m_fan=b.get("m_fan"),
                            )
                        else:
                            out = m(
                                b["bscan"],
                                s_polar=b.get("s_polar"),
                                polar_coords=b.get("polar_coords"),
                                c2p_grid=b.get("c2p_grid"),
                                m_fan=b.get("m_fan"),
                            )
                    outs.append(out["logits"].float().cpu())
            return torch.cat(outs, dim=0).numpy()

        logits_1 = _run_pass()
        logits_2 = _run_pass()
        rep_diff = float(np.max(np.abs(logits_1 - logits_2)))
        all_finite = bool(np.isfinite(logits_1).all() and np.isfinite(logits_2).all())

        npz = np.load(npz_path)
        saved_logits = npz["logits"]
        labels = npz["labels"]
        logit_max_diff = float(np.max(np.abs(logits_1 - saved_logits)))
        logit_mean_diff = float(np.mean(np.abs(logits_1 - saved_logits)))

        f1_reload = compute_metrics_from_probs(_sigmoid_logits(logits_1), labels, 0.5)["macro_f1"]
        f1_saved = compute_metrics_from_probs(_sigmoid_logits(saved_logits), labels, 0.5)["macro_f1"]
        f1_diff = abs(float(f1_reload) - float(f1_saved))

        arm_ok = all_finite and (rep_diff == 0.0) and (f1_diff <= 0.01)
        all_passed = all_passed and arm_ok
        report["arms"][arm] = {
            "pt_file": pt_path.name,
            "pt_size_mb": round(pt_path.stat().st_size / (1024.0 * 1024.0), 3),
            "pt_sha256": _file_sha256(pt_path),
            "has_ema_snapshots": ema_bank is not None,
            "snapshot_epochs": ckpt.get("snapshot_epochs"),
            "all_finite": all_finite,
            "repeatability_max_abs_diff": rep_diff,
            "saved_vs_reload_logit_max_abs_diff": round(logit_max_diff, 5),
            "saved_vs_reload_logit_mean_abs_diff": round(logit_mean_diff, 6),
            "saved_macro_f1": f1_saved,
            "reload_macro_f1": f1_reload,
            "macro_f1_abs_diff": round(f1_diff, 4),
            "passed": arm_ok,
        }
        del m, ema_bank
        torch.cuda.empty_cache()

    report["all_passed"] = all_passed
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Stage 2 val-only results & verify fp16 checkpoints")
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "experiments_pilot_val"))
    parser.add_argument("--train-csv", type=str, default=str(ROOT / "splits" / "train.csv"))
    parser.add_argument("--val-csv", type=str, default=str(ROOT / "splits" / "val.csv"))
    parser.add_argument("--raw-img-dir", type=str, default=str(ROOT / "data" / "raw_hf" / "images"))
    parser.add_argument("--cache-dir", type=str, default=str(ROOT / ".cache" / "polar_acoustic_512"))
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--boot-seed", type=int, default=20261114)
    parser.add_argument("--skip-ckpt-reload", action="store_true")
    args = parser.parse_args()

    _assert_no_test_split(args.train_csv, args.val_csv, args.out_dir)
    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"

    oof_rep_p = out_dir / "oof_fold_report.json"
    assert oof_rep_p.exists(), f"Missing {oof_rep_p}"
    oof_report = json.loads(oof_rep_p.read_text(encoding="utf-8"))
    assert int(oof_report["cross_fold_duplicate_pairs"]) == 0, f"OOF duplicate leak: {oof_report}"

    jsonl_rows: Dict[Tuple[str, int], Dict[str, object]] = {}
    jsonl_p = out_dir / "val_pilot_rows.jsonl"
    if jsonl_p.exists():
        for ln in jsonl_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                jsonl_rows[(str(r["arm"]), int(r["seed"]))] = r

    # Load all 37 validation prediction arrays
    preds_by_arm: Dict[str, Dict[int, Dict[str, np.ndarray]]] = {}
    ref_labels: Optional[np.ndarray] = None
    ref_dedup: Optional[np.ndarray] = None
    loaded_files = 0
    for arm in ALL_ARMS:
        expected_seeds = (0, 1, 2) if arm in ARMS_1X else (0,)
        preds_by_arm[arm] = {}
        for s in expected_seeds:
            p = ckpt_dir / f"{arm}_seed{s}_val_preds.npz"
            assert p.exists(), f"Missing {p}"
            d = np.load(p)
            logits = d["logits"].astype(np.float64)
            labels = d["labels"].astype(np.float64)
            dedup_mask = d["dedup_mask"].astype(bool)
            assert np.isfinite(logits).all(), f"Non-finite logits in {p}"
            if ref_labels is None:
                ref_labels, ref_dedup = labels, dedup_mask
            else:
                assert np.allclose(labels, ref_labels)
                assert np.array_equal(dedup_mask, ref_dedup)
            preds_by_arm[arm][s] = {"logits": logits, "probs": _sigmoid_logits(logits)}
            loaded_files += 1

    assert ref_labels is not None and ref_dedup is not None and loaded_files == 37, f"Loaded {loaded_files}"

    # Verify fast AP helper matches sklearn on real data
    s_test = preds_by_arm["P1_CNXT_M0_Clean_BCE"][0]["probs"][:, 0]
    assert abs(_fast_ap_1d(ref_labels[:, 0], s_test) - average_precision_score(ref_labels[:, 0], s_test)) < 1e-6

    arms_summary: Dict[str, Dict[str, object]] = {}
    csv_rows: List[Dict[str, object]] = []

    for arm in ALL_ARMS:
        seeds = sorted(preds_by_arm[arm].keys())
        off_seed_metrics, ded_seed_metrics = [], []
        seed_elapseds, seed_gates = [], []
        for s in seeds:
            pr = preds_by_arm[arm][s]["probs"]
            off_seed_metrics.append(compute_metrics_from_probs(pr, ref_labels, 0.5))
            ded_seed_metrics.append(compute_metrics_from_probs(pr[ref_dedup], ref_labels[ref_dedup], 0.5))
            jr = jsonl_rows.get((arm, s), {})
            if jr.get("elapsed_s") is not None:
                seed_elapseds.append(float(jr["elapsed_s"]))
            if jr.get("mean_gate") is not None:
                seed_gates.append(float(jr["mean_gate"]))

        ens_probs = np.mean([preds_by_arm[arm][s]["probs"] for s in seeds], axis=0)
        off_ens_05 = compute_metrics_from_probs(ens_probs, ref_labels, 0.5)
        ded_ens_05 = compute_metrics_from_probs(ens_probs[ref_dedup], ref_labels[ref_dedup], 0.5)
        tau_star = _find_optimal_thresholds(ens_probs, ref_labels)
        off_ens_tstar = compute_metrics_from_probs(ens_probs, ref_labels, tau_star)

        jr0 = jsonl_rows.get((arm, 0), {})
        stab = {
            k: jr0.get(k)
            for k in ("ctrl_caliper_flip_pct", "ctrl_heldout_cyan_flip_pct", "ctrl_90deg_rot_flip_pct", "snapshot_epochs")
            if jr0.get(k) is not None
        }
        off_agg = _aggregate_seed_dicts(off_seed_metrics)
        ded_agg = _aggregate_seed_dicts(ded_seed_metrics)

        arms_summary[arm] = {
            "arm": arm,
            "is_5x": arm in ARMS_5X,
            "seeds": seeds,
            "official_seed_agg": off_agg,
            "dedup_seed_agg": ded_agg,
            "official_ens_tau05": off_ens_05,
            "dedup_ens_tau05": ded_ens_05,
            "official_ens_taustar_exploratory": off_ens_tstar,
            "seed0_official_tau05": off_seed_metrics[0],
            "mean_elapsed_s": round(float(np.mean(seed_elapseds)), 2) if seed_elapseds else None,
            "mean_gate": round(float(np.mean(seed_gates)), 4) if seed_gates else None,
            "stability_seed0": stab,
        }

    # Add Delta_min worst-pathology deltas vs CNXT M0 1x & CNXT M0 5x
    ref_m0_1x = arms_summary["P1_CNXT_M0_Clean_BCE"]["official_ens_tau05"]["per_class"]
    ref_m0_5x = arms_summary["P1_CNXT_M0_5x_Clean_Spec"]["seed0_official_tau05"]["per_class"]
    for arm in ALL_ARMS:
        cur_ens = arms_summary[arm]["official_ens_tau05"]["per_class"]
        cur_s0 = arms_summary[arm]["seed0_official_tau05"]["per_class"]
        arms_summary[arm]["delta_min_vs_CNXT_M0_1x_ens"] = round(
            min(float(cur_ens[s]["f1"]) - float(ref_m0_1x[s]["f1"]) for s in SHORT_NAMES), 4
        )
        arms_summary[arm]["delta_min_vs_CNXT_M0_5x_seed0"] = round(
            min(float(cur_s0[s]["f1"]) - float(ref_m0_5x[s]["f1"]) for s in SHORT_NAMES), 4
        )
        agg = arms_summary[arm]["official_seed_agg"]
        ens = arms_summary[arm]["official_ens_tau05"]
        ded_ens = arms_summary[arm]["dedup_ens_tau05"]
        stab = arms_summary[arm]["stability_seed0"]
        row_csv = {
            "arm": arm,
            "seeds": ",".join(str(s) for s in arms_summary[arm]["seeds"]),
            "off_f1_mean": agg["macro_f1"]["mean"],
            "off_f1_sd": agg["macro_f1"]["sd"],
            "off_map_mean": agg["macro_map"]["mean"],
            "off_auroc_mean": agg["macro_auroc"]["mean"],
            "off_rd_fpr_mean": agg["rd_fpr_isome"]["mean"],
            "off_ens_f1": ens["macro_f1"],
            "off_ens_map": ens["macro_map"],
            "off_ens_auroc": ens["macro_auroc"],
            "off_ens_rd_fpr": ens["rd_fpr_isome"],
            "dedup_ens_f1": ded_ens["macro_f1"],
            "dedup_ens_map": ded_ens["macro_map"],
            "off_ens_taustar_f1": arms_summary[arm]["official_ens_taustar_exploratory"]["macro_f1"],
            "delta_min_vs_m0_1x": arms_summary[arm]["delta_min_vs_CNXT_M0_1x_ens"],
            "delta_min_vs_m0_5x_s0": arms_summary[arm]["delta_min_vs_CNXT_M0_5x_seed0"],
            "ctrl_cal_pct": stab.get("ctrl_caliper_flip_pct", ""),
            "ctrl_cyan_pct": stab.get("ctrl_heldout_cyan_flip_pct", ""),
            "ctrl_rot90_pct": stab.get("ctrl_90deg_rot_flip_pct", ""),
            "mean_gate": arms_summary[arm]["mean_gate"] if arms_summary[arm]["mean_gate"] is not None else "",
            "mean_elapsed_s": arms_summary[arm]["mean_elapsed_s"] if arms_summary[arm]["mean_elapsed_s"] is not None else "",
        }
        for s in SHORT_NAMES:
            row_csv[f"f1_{s}"] = ens["per_class"][s]["f1"]
        csv_rows.append(row_csv)

    # Paired bootstrap contrasts (B=10,000, shared seed=20261114)
    rng = np.random.default_rng(args.boot_seed)
    boot_off = rng.integers(0, ref_labels.shape[0], size=(args.n_boot, ref_labels.shape[0]))
    n_ded = int(ref_dedup.sum())
    boot_ded = rng.integers(0, n_ded, size=(args.n_boot, n_ded))

    def _ens_p(arm: str) -> np.ndarray:
        return np.mean([preds_by_arm[arm][s]["probs"] for s in sorted(preds_by_arm[arm])], axis=0)

    def _s0_p(arm: str) -> np.ndarray:
        return preds_by_arm[arm][0]["probs"]

    contrast_pairs = [
        ("M1_PCARP_1x_ens", _ens_p("M1_PCARP_1x"), "P1_CNXT_M0_Clean_BCE_ens", _ens_p("P1_CNXT_M0_Clean_BCE")),
        ("M2_AZQ_1x_ens", _ens_p("M2_AZQ_1x"), "M1_PCARP_1x_ens", _ens_p("M1_PCARP_1x")),
        ("M2_AZQ_1x_ens", _ens_p("M2_AZQ_1x"), "P1_CNXT_C_Q2L_ens", _ens_p("P1_CNXT_C_Q2L")),
        ("M4_Full_1x_ens", _ens_p("M4_Full_1x"), "M2_Unrestricted_1x_ens", _ens_p("M2_Unrestricted_1x")),
        ("M4_Full_1x_ens", _ens_p("M4_Full_1x"), "C_PCGrad_M2_ens", _ens_p("C_PCGrad_M2")),
        ("M4_Full_1x_ens", _ens_p("M4_Full_1x"), "C_OOF_Distill_M2_ens", _ens_p("C_OOF_Distill_M2")),
        ("M4_Full_1x_ens", _ens_p("M4_Full_1x"), "M2_AZQ_1x_ens", _ens_p("M2_AZQ_1x")),
        ("M4_Full_1x_ens", _ens_p("M4_Full_1x"), "P1_CNXT_M0_Clean_BCE_ens", _ens_p("P1_CNXT_M0_Clean_BCE")),
        ("M4_Full_1x_ens", _ens_p("M4_Full_1x"), "P1_CNXT_C_ASL_ens", _ens_p("P1_CNXT_C_ASL")),
        ("M4_Full_1x_ens", _ens_p("M4_Full_1x"), "P1_CNXT_C_Q2L_ens", _ens_p("P1_CNXT_C_Q2L")),
        ("M4_Full_1x_s0", _s0_p("M4_Full_1x"), "M4_Full_5x_Specialist_s0", _s0_p("M4_Full_5x_Specialist")),
        ("M4_Full_1x_ens", _ens_p("M4_Full_1x"), "M4_Full_5x_Specialist_s0", _s0_p("M4_Full_5x_Specialist")),
        ("M4_Full_1x_s0", _s0_p("M4_Full_1x"), "P1_CNXT_M0_5x_Clean_Spec_s0", _s0_p("P1_CNXT_M0_5x_Clean_Spec")),
        ("M4_Full_1x_ens", _ens_p("M4_Full_1x"), "P1_CNXT_M0_5x_Clean_Spec_s0", _s0_p("P1_CNXT_M0_5x_Clean_Spec")),
    ]

    bootstrap_official = [
        paired_bootstrap_contrast(pa, pb, ref_labels, boot_off, na, nb)
        for na, pa, nb, pb in contrast_pairs
    ]
    bootstrap_dedup = [
        paired_bootstrap_contrast(pa[ref_dedup], pb[ref_dedup], ref_labels[ref_dedup], boot_ded, na, nb)
        for na, pa, nb, pb in contrast_pairs
    ]

    # Pre-registered Section 2.2 Gate Evaluation
    def _ens_val(arm: str, metric: str) -> float:
        return float(arms_summary[arm]["official_ens_tau05"][metric])

    def _mean_val(arm: str, metric: str) -> float:
        return float(arms_summary[arm]["official_seed_agg"][metric]["mean"])

    m1_rot = arms_summary["M1_PCARP_1x"]["stability_seed0"].get("ctrl_90deg_rot_flip_pct", 999.0)
    m0_rot = arms_summary["P1_CNXT_M0_Clean_BCE"]["stability_seed0"].get("ctrl_90deg_rot_flip_pct", 999.0)
    pcarp_go = (
        (_ens_val("M1_PCARP_1x", "macro_f1") > _ens_val("P1_CNXT_M0_Clean_BCE", "macro_f1"))
        or (_ens_val("M1_PCARP_1x", "macro_map") > _ens_val("P1_CNXT_M0_Clean_BCE", "macro_map"))
        or (_mean_val("M1_PCARP_1x", "macro_f1") > _mean_val("P1_CNXT_M0_Clean_BCE", "macro_f1"))
        or (_mean_val("M1_PCARP_1x", "macro_map") > _mean_val("P1_CNXT_M0_Clean_BCE", "macro_map"))
        or (float(m1_rot) < float(m0_rot))
    )

    azq_vs_m1 = (
        (_ens_val("M2_AZQ_1x", "macro_f1") >= _ens_val("M1_PCARP_1x", "macro_f1") - 0.005)
        or (_ens_val("M2_AZQ_1x", "macro_map") >= _ens_val("M1_PCARP_1x", "macro_map") - 0.005)
    )
    azq_vs_q2l = (
        (_ens_val("M2_AZQ_1x", "macro_f1") >= _ens_val("P1_CNXT_C_Q2L", "macro_f1") - 0.005)
        or (_ens_val("M2_AZQ_1x", "macro_map") >= _ens_val("P1_CNXT_C_Q2L", "macro_map") - 0.005)
    )
    azq_strict_beat_both = (
        (
            (_ens_val("M2_AZQ_1x", "macro_f1") >= _ens_val("M1_PCARP_1x", "macro_f1"))
            or (_ens_val("M2_AZQ_1x", "macro_map") >= _ens_val("M1_PCARP_1x", "macro_map"))
        )
        and (
            (_ens_val("M2_AZQ_1x", "macro_f1") >= _ens_val("P1_CNXT_C_Q2L", "macro_f1"))
            or (_ens_val("M2_AZQ_1x", "macro_map") >= _ens_val("P1_CNXT_C_Q2L", "macro_map"))
        )
    )

    comps_safe = ("M2_Unrestricted_1x", "C_PCGrad_M2", "C_OOF_Distill_M2")
    m4_f1_ens, m4_map_ens, m4_fpr_ens = (
        _ens_val("M4_Full_1x", "macro_f1"),
        _ens_val("M4_Full_1x", "macro_map"),
        _ens_val("M4_Full_1x", "rd_fpr_isome"),
    )
    m4_f1_mean, m4_map_mean, m4_fpr_mean = (
        _mean_val("M4_Full_1x", "macro_f1"),
        _mean_val("M4_Full_1x", "macro_map"),
        _mean_val("M4_Full_1x", "rd_fpr_isome"),
    )
    safe_oof_beats_ens = all(
        ((m4_f1_ens > _ens_val(c, "macro_f1")) or (m4_map_ens > _ens_val(c, "macro_map")))
        and (m4_fpr_ens <= _ens_val(c, "rd_fpr_isome"))
        for c in comps_safe
    )
    safe_oof_beats_mean = all(
        ((m4_f1_mean > _mean_val(c, "macro_f1")) or (m4_map_mean > _mean_val(c, "macro_map")))
        and (m4_fpr_mean <= _mean_val(c, "rd_fpr_isome"))
        for c in comps_safe
    )
    safe_oof_drop_trigger = (
        (m4_f1_ens <= _ens_val("C_OOF_Distill_M2", "macro_f1") and m4_map_ens <= _ens_val("C_OOF_Distill_M2", "macro_map"))
        and (m4_f1_ens <= _ens_val("M2_Unrestricted_1x", "macro_f1") and m4_map_ens <= _ens_val("M2_Unrestricted_1x", "macro_map"))
    )

    gates = {
        "P1_calibration_complete": {"verdict": "GO", "n_arms": len(ALL_ARMS), "n_val_pred_files": loaded_files},
        "C02_PC_ARP_gate": {
            "verdict": "GO" if pcarp_go else "DROP",
            "m1_ens_f1": _ens_val("M1_PCARP_1x", "macro_f1"),
            "m0_ens_f1": _ens_val("P1_CNXT_M0_Clean_BCE", "macro_f1"),
            "m1_ens_map": _ens_val("M1_PCARP_1x", "macro_map"),
            "m0_ens_map": _ens_val("P1_CNXT_M0_Clean_BCE", "macro_map"),
            "m1_mean_f1": _mean_val("M1_PCARP_1x", "macro_f1"),
            "m0_mean_f1": _mean_val("P1_CNXT_M0_Clean_BCE", "macro_f1"),
            "m1_rot90_flip_pct": m1_rot,
            "m0_rot90_flip_pct": m0_rot,
        },
        "AZ_Q_gate": {
            "verdict": "GO" if azq_strict_beat_both else ("PIVOT_CHECK" if (azq_vs_m1 and azq_vs_q2l) else "DROP"),
            "strict_beat_both_ens": azq_strict_beat_both,
            "m2_ens_f1": _ens_val("M2_AZQ_1x", "macro_f1"),
            "m1_ens_f1": _ens_val("M1_PCARP_1x", "macro_f1"),
            "q2l_ens_f1": _ens_val("P1_CNXT_C_Q2L", "macro_f1"),
            "m2_ens_map": _ens_val("M2_AZQ_1x", "macro_map"),
            "m1_ens_map": _ens_val("M1_PCARP_1x", "macro_map"),
            "q2l_ens_map": _ens_val("P1_CNXT_C_Q2L", "macro_map"),
        },
        "C03_Safe_OOF_Async_EMA_gate": {
            "verdict": "DROP" if safe_oof_drop_trigger else ("GO" if (safe_oof_beats_ens or safe_oof_beats_mean) else "PIVOT_CHECK"),
            "beats_all3_ens_and_fpr": safe_oof_beats_ens,
            "beats_all3_mean_and_fpr": safe_oof_beats_mean,
            "drop_trigger_hit": safe_oof_drop_trigger,
            "m4_ens_f1": m4_f1_ens,
            "m4_ens_map": m4_map_ens,
            "m4_ens_rd_fpr": m4_fpr_ens,
            "comparators_ens": {
                c: {"f1": _ens_val(c, "macro_f1"), "map": _ens_val(c, "macro_map"), "rd_fpr": _ens_val(c, "rd_fpr_isome")}
                for c in comps_safe
            },
        },
        "specialist_ceiling_check": {
            "m4_1x_ens_f1": m4_f1_ens,
            "m4_1x_s0_f1": float(arms_summary["M4_Full_1x"]["seed0_official_tau05"]["macro_f1"]),
            "m4_5x_s0_f1": float(arms_summary["M4_Full_5x_Specialist"]["seed0_official_tau05"]["macro_f1"]),
            "cnxt_m0_5x_s0_f1": float(arms_summary["P1_CNXT_M0_5x_Clean_Spec"]["seed0_official_tau05"]["macro_f1"]),
        },
    }

    summary = {
        "n_val_official": int(ref_labels.shape[0]),
        "n_val_dedup": n_ded,
        "n_boot": args.n_boot,
        "boot_seed": args.boot_seed,
        "oof_fold_report": oof_report,
        "arms": arms_summary,
        "bootstrap_official": bootstrap_official,
        "bootstrap_dedup": bootstrap_dedup,
        "gates": gates,
    }
    (out_dir / "stage2_val_aggregate_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    with (out_dir / "stage2_val_comparison_table.csv").open("w", newline="", encoding="utf-8") as fc:
        writer = csv.DictWriter(fc, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    print(f"Wrote stage2_val_aggregate_summary.json & stage2_val_comparison_table.csv ({len(csv_rows)} arms)", flush=True)
    print("GATES:", json.dumps(gates, indent=2), flush=True)

    if not args.skip_ckpt_reload:
        ckpt_rep = verify_fp16_checkpoints(out_dir, Path(args.val_csv), Path(args.raw_img_dir), Path(args.cache_dir))
        (out_dir / "stage2_ckpt_reload_verification.json").write_text(json.dumps(ckpt_rep, indent=2), encoding="utf-8")
        print("CKPT_VERIFY all_passed=", ckpt_rep.get("all_passed"), flush=True)
        for arm_k, info in ckpt_rep.get("arms", {}).items():
            print(
                f"  CKPT {arm_k}: finite={info['all_finite']} rep_diff={info['repeatability_max_abs_diff']} "
                f"f1_diff={info['macro_f1_abs_diff']} sha={info['pt_sha256'][:12]}",
                flush=True,
            )


if __name__ == "__main__":
    main()
