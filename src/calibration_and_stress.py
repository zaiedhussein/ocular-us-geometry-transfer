"""
Cross-Fitted Calibration & Two-Tier Overlay Perturbation Suite (`src/calibration_and_stress.py`)
=================================================================================================
Implements Methodological Corrections 3 & 4 from the critical review audit:
1. `CrossFittedCalibrator`: Model-matched out-of-fold Platt scaling (`p = sigmoid(a*z + b)`)
   or temperature scaling (`p = sigmoid(z / T)`) paired with explicitly separated per-class
   threshold fitting (`tau_f1`, `tau_youden`), acknowledging mathematically that pure positive
   temperature scaling `sigmoid(z / T) >= 0.5 <=> z >= 0` leaves F1@0.5 strictly invariant.
2. Two-Tier Overlay Perturbation Suite:
   - Experiment 4A (`build_translucent_tint_variant`): Physically plausible alpha-preserving
     translucent color-tint shifts (cyan, magenta, green) and peripheral calipers that retain
     underlying B-scan speckle variance inside active `M_fan`.
   - Experiment 4B (`build_destructive_occlusion_variant`): Controlled opaque active-cone
     occlusions (`5%`, `15%`, `25%` of `M_fan`) measuring failure limits cleanly without
     any arbitrary `<= 1%` pass/fail heuristic.
   - `compute_region_preservation_metrics` & `evaluate_perturbation_suite`: Reports consistency
     (flip rate + 95% CI), perturbed diagnostic performance (Macro-F1, mAP, AUROC), paired
     performance degradation (`delta_macro_f1`, `delta_macro_map` + 95% CIs), and active-cone
     signal preservation (`PSNR`, `SSIM`, `MAE`).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _ece_1d(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(y))
    for i in range(n_bins):
        if i == n_bins - 1:
            m = (p >= bins[i]) & (p <= bins[i + 1])
        else:
            m = (p >= bins[i]) & (p < bins[i + 1])
        if m.any():
            ece += (float(m.sum()) / float(n)) * abs(float(y[m].mean()) - float(p[m].mean()))
    return float(ece)


def _fit_platt_1d(
    logits: np.ndarray,
    labels: np.ndarray,
    l2_reg: float = 1e-3,
    temperature_only: bool = False,
    max_iter: int = 40,
) -> Tuple[float, float]:
    """
    Fit regularized 1D Platt scaling p = sigmoid(a * z + b) via damped Newton steps.
    If `temperature_only=True`, fixes b = 0.0 and optimizes scale a > 0 (i.e. T = 1 / a).
    """
    z = logits.astype(np.float64).reshape(-1)
    y = labels.astype(np.float64).reshape(-1)
    n = max(1, len(z))
    a = 1.0
    b = 0.0 if temperature_only else 0.0

    for _ in range(max_iter):
        eta = np.clip(a * z + b, -40.0, 40.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        w = p * (1.0 - p) + 1e-8
        diff = p - y

        ga = float(np.dot(diff, z) / n + l2_reg * (a - 1.0))
        haa = float(np.dot(w, z * z) / n + l2_reg + 1e-6)
        if temperature_only:
            step_a = ga / haa
            a_new = min(20.0, max(0.05, a - step_a))
            if abs(a_new - a) < 1e-8:
                a = a_new
                break
            a = a_new
        else:
            gb = float(diff.mean() + l2_reg * b)
            hab = float(np.dot(w, z) / n)
            hbb = float(w.mean() + l2_reg + 1e-6)
            det = haa * hbb - hab * hab
            if abs(det) < 1e-12:
                break
            da = (hbb * ga - hab * gb) / det
            db = (-hab * ga + haa * gb) / det
            step_scale = 1.0
            a_new = a - step_scale * da
            b_new = b - step_scale * db
            while a_new <= 0.05 and step_scale > 1e-3:
                step_scale *= 0.5
                a_new = a - step_scale * da
                b_new = b - step_scale * db
            a_new = min(20.0, max(0.05, a_new))
            b_new = min(10.0, max(-10.0, b_new))
            if max(abs(a_new - a), abs(b_new - b)) < 1e-8:
                a, b = a_new, b_new
                break
            a, b = a_new, b_new
    return float(a), float(0.0 if temperature_only else b)


class CrossFittedCalibrator:
    """
    Model-matched cross-fitted probability calibrator + threshold selector.
    Fits strictly on OOF logits from a model's own training protocol before freezing.
    """

    def __init__(
        self,
        class_names: Optional[Sequence[str]] = None,
        temperature_only: bool = False,
        l2_reg: float = 1e-3,
    ):
        self.class_names = list(class_names) if class_names is not None else ["VDE", "AC", "ME", "RD", "ML"]
        self.temperature_only = bool(temperature_only)
        self.l2_reg = float(l2_reg)
        self.a_scales: List[float] = []
        self.b_biases: List[float] = []
        self.tau_f1: List[float] = []
        self.tau_youden: List[float] = []
        self.fitted: bool = False

    def fit_oof(self, logits_oof: np.ndarray, labels_oof: np.ndarray) -> "CrossFittedCalibrator":
        z_arr = np.asarray(logits_oof, dtype=np.float64)
        y_arr = np.asarray(labels_oof, dtype=np.float64)
        if z_arr.shape != y_arr.shape or z_arr.ndim != 2:
            raise ValueError(f"Expected identical 2D (N, K) arrays, got {z_arr.shape} vs {y_arr.shape}")

        k_cls = z_arr.shape[1]
        if len(self.class_names) != k_cls:
            self.class_names = [f"C{k}" for k in range(k_cls)]

        self.a_scales, self.b_biases, self.tau_f1, self.tau_youden = [], [], [], []
        grid = np.linspace(0.05, 0.95, 181)

        for k in range(k_cls):
            yk = y_arr[:, k]
            zk = z_arr[:, k]
            a_k, b_k = _fit_platt_1d(zk, yk, l2_reg=self.l2_reg, temperature_only=self.temperature_only)
            pk = _sigmoid(a_k * zk + b_k)

            # Fit F1-maximizing threshold (tie-break closest to 0.50)
            best_f1_key: Optional[Tuple[float, float]] = None
            best_tf1 = 0.5
            best_j_key: Optional[Tuple[float, float]] = None
            best_tj = 0.5
            has_pos = (yk > 0.5).any()
            has_neg = (yk <= 0.5).any()

            for g in grid:
                pred_g = pk >= g
                tp = float(((yk > 0.5) & pred_g).sum())
                fp = float(((yk <= 0.5) & pred_g).sum())
                fn = float(((yk > 0.5) & (~pred_g)).sum())
                tn = float(((yk <= 0.5) & (~pred_g)).sum())
                f1_g = (2.0 * tp / (2.0 * tp + fp + fn)) if (2.0 * tp + fp + fn) > 0 else 0.0
                k_f1 = (round(f1_g, 6), -abs(float(g) - 0.5))
                if best_f1_key is None or k_f1 > best_f1_key:
                    best_f1_key = k_f1
                    best_tf1 = float(g)

                sens_g = tp / (tp + fn) if has_pos else 0.0
                spec_g = tn / (tn + fp) if has_neg else 0.0
                j_g = sens_g + spec_g - 1.0
                k_j = (round(j_g, 6), -abs(float(g) - 0.5))
                if best_j_key is None or k_j > best_j_key:
                    best_j_key = k_j
                    best_tj = float(g)

            self.a_scales.append(round(a_k, 6))
            self.b_biases.append(round(b_k, 6))
            self.tau_f1.append(round(best_tf1, 4))
            self.tau_youden.append(round(best_tj, 4))

        self.fitted = True
        return self

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("CrossFittedCalibrator must be fitted or loaded before predict_proba")
        z_arr = np.asarray(logits, dtype=np.float64)
        a = np.asarray(self.a_scales, dtype=np.float64)[None, :]
        b = np.asarray(self.b_biases, dtype=np.float64)[None, :]
        return _sigmoid(z_arr * a + b).astype(np.float32)

    def get_thresholds(self, mode: str = "f1") -> np.ndarray:
        if mode == "f1":
            return np.asarray(self.tau_f1, dtype=np.float32)
        if mode == "youden":
            return np.asarray(self.tau_youden, dtype=np.float32)
        if mode == "fixed_05":
            return np.full(len(self.class_names), 0.5, dtype=np.float32)
        raise ValueError(f"Unsupported threshold mode: {mode}")

    def predict_binary(self, logits: np.ndarray, mode: str = "f1") -> np.ndarray:
        probs = self.predict_proba(logits)
        tau = self.get_thresholds(mode=mode)[None, :]
        return (probs >= tau).astype(np.int64)

    def compute_ece_brier_summary(self, logits: np.ndarray, labels: np.ndarray) -> Dict[str, object]:
        probs = self.predict_proba(logits)
        y = np.asarray(labels, dtype=np.float64)
        p_raw = _sigmoid(np.asarray(logits, dtype=np.float64))
        per_class: Dict[str, Dict[str, Optional[float]]] = {}
        eces_cal, briers_cal, eces_raw, briers_raw = [], [], [], []
        f1s_tau, f1s_cal05, f1s_raw05 = [], [], []
        taus = self.get_thresholds("f1")

        for k, cname in enumerate(self.class_names):
            yk = y[:, k]
            pk = probs[:, k].astype(np.float64)
            rk = p_raw[:, k]
            ec = _ece_1d(yk, pk)
            bc = float(np.mean((yk - pk) ** 2))
            er = _ece_1d(yk, rk)
            br = float(np.mean((yk - rk) ** 2))
            f_tau = float(f1_score(yk, (pk >= float(taus[k])).astype(int), zero_division=0))
            f_cal05 = float(f1_score(yk, (pk >= 0.5).astype(int), zero_division=0))
            f_raw05 = float(f1_score(yk, (rk >= 0.5).astype(int), zero_division=0))
            eces_cal.append(ec)
            briers_cal.append(bc)
            eces_raw.append(er)
            briers_raw.append(br)
            f1s_tau.append(f_tau)
            f1s_cal05.append(f_cal05)
            f1s_raw05.append(f_raw05)
            per_class[cname] = {
                "a_scale": self.a_scales[k],
                "b_bias": self.b_biases[k],
                "tau_f1": self.tau_f1[k],
                "tau_youden": self.tau_youden[k],
                "ece_cal": round(ec, 4),
                "brier_cal": round(bc, 4),
                "ece_raw": round(er, 4),
                "brier_raw": round(br, 4),
                "f1_tau": round(f_tau, 4),
                "f1_cal_05": round(f_cal05, 4),
                "f1_raw_05": round(f_raw05, 4),
            }

        return {
            "mean_ece_cal": round(float(np.mean(eces_cal)), 4),
            "mean_brier": round(float(np.mean(briers_cal)), 4),
            "mean_ece_raw": round(float(np.mean(eces_raw)), 4),
            "mean_brier_raw": round(float(np.mean(briers_raw)), 4),
            "macro_f1_oof_tau": round(float(np.mean(f1s_tau)), 4),
            "macro_f1_cal_05": round(float(np.mean(f1s_cal05)), 4),
            "macro_f1_raw_05": round(float(np.mean(f1s_raw05)), 4),
            "per_class": per_class,
        }

    def to_frozen_dict(self) -> Dict[str, object]:
        if not self.fitted:
            raise RuntimeError("Cannot serialize unfitted calibrator")
        return {
            "schema_version": "1.0",
            "class_names": list(self.class_names),
            "temperature_only": self.temperature_only,
            "l2_reg": self.l2_reg,
            "a_scales": list(self.a_scales),
            "b_biases": list(self.b_biases),
            "tau_f1": list(self.tau_f1),
            "tau_youden": list(self.tau_youden),
        }

    @classmethod
    def from_frozen_dict(cls, payload: Dict[str, object]) -> "CrossFittedCalibrator":
        inst = cls(
            class_names=list(payload["class_names"]),  # type: ignore[arg-type]
            temperature_only=bool(payload.get("temperature_only", False)),
            l2_reg=float(payload.get("l2_reg", 1e-3)),
        )
        inst.a_scales = [float(x) for x in payload["a_scales"]]  # type: ignore[attr-defined]
        inst.b_biases = [float(x) for x in payload["b_biases"]]  # type: ignore[attr-defined]
        inst.tau_f1 = [float(x) for x in payload["tau_f1"]]  # type: ignore[attr-defined]
        inst.tau_youden = [float(x) for x in payload["tau_youden"]]  # type: ignore[attr-defined]
        inst.fitted = True
        return inst


_TINT_RGB_MAP: Dict[str, Tuple[int, int, int]] = {
    "cyan": (10, 210, 245),
    "magenta": (240, 15, 225),
    "green": (25, 230, 55),
}


def build_translucent_tint_variant(
    rgb_u8: np.ndarray,
    tint: str = "cyan",
    alpha: float = 0.35,
    chroma_thresh: int = 25,
    brightness_thresh: int = 45,
) -> np.ndarray:
    """
    Experiment 4A: Construct a physically plausible translucent console-tint shift that
    preserves underlying grayscale ultrasound speckle rather than overwriting pixels flatly.
    """
    if tint not in _TINT_RGB_MAP:
        raise ValueError(f"Unsupported tint '{tint}'; choose from {sorted(_TINT_RGB_MAP)}")
    if rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB uint8, got {rgb_u8.shape}")

    h, w = rgb_u8.shape[:2]
    arr = rgb_u8.astype(np.int16)
    col_mask = (arr.max(axis=2) - arr.min(axis=2) > chroma_thresh) & (arr.max(axis=2) > brightness_thresh)
    v_img = rgb_u8.copy()
    tint_vec = np.array(_TINT_RGB_MAP[tint], dtype=np.float32).reshape(1, 3)

    if int(col_mask.sum()) >= 16:
        # Estimate underlying grayscale envelope inside chromatic pixels from boundary ratio
        gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
        min_ch = arr.min(axis=2).astype(np.float32)
        k5 = np.ones((5, 5), np.uint8)
        outer_ring = (cv2.dilate(col_mask.astype(np.uint8), k5) > 0) & (~col_mask) & (gray > 12.0)
        inner_ring = col_mask & (cv2.erode(col_mask.astype(np.uint8), k5) == 0)
        gain = 1.0
        if int(outer_ring.sum()) >= 8 and int(inner_ring.sum()) >= 8:
            med_in = float(np.median(min_ch[inner_ring]))
            med_out = float(np.median(gray[outer_ring]))
            if med_in > 4.0 and med_out > med_in:
                gain = min(2.4, max(1.0, med_out / med_in))
        base_gray = np.clip(min_ch * gain, 0.0, 255.0)
        blended = (1.0 - float(alpha)) * base_gray[col_mask, None] + float(alpha) * tint_vec
        v_img[col_mask] = np.clip(np.round(blended), 0.0, 255.0).astype(np.uint8)
        return v_img

    # If the scan had no native overlays, inject a canonical translucent trace swath inside lower center
    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    y_lo, y_hi = int(0.70 * h), int(0.84 * h)
    x_lo, x_hi = int(0.24 * w), int(0.76 * w)
    patch = gray[y_lo:y_hi, x_lo:x_hi, None]
    blended = (1.0 - float(alpha)) * patch + float(alpha) * tint_vec.reshape(1, 1, 3)
    v_img[y_lo:y_hi, x_lo:x_hi] = np.clip(np.round(blended), 0.0, 255.0).astype(np.uint8)
    return v_img


def build_destructive_occlusion_variant(
    rgb_u8: np.ndarray,
    m_fan: np.ndarray,
    occlusion_frac: float = 0.15,
    fill_rgb: Tuple[int, int, int] = (0, 225, 255),
) -> np.ndarray:
    """
    Experiment 4B: Explicitly destructive opaque occlusion covering `occlusion_frac`
    of active sector-cone pixels (`M_fan`), measuring degradation limits fairly.
    """
    if rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB uint8, got {rgb_u8.shape}")
    fan = m_fan.astype(bool)
    ys, xs = np.where(fan)
    v_img = rgb_u8.copy()
    n_fan = len(ys)
    if n_fan == 0 or occlusion_frac <= 0.0:
        return v_img

    n_occ = max(1, min(n_fan, int(round(float(occlusion_frac) * n_fan))))
    # Deterministic central row-major contiguous window inside the active acoustic fan
    start_idx = max(0, (n_fan - n_occ) // 2)
    end_idx = min(n_fan, start_idx + n_occ)
    v_img[ys[start_idx:end_idx], xs[start_idx:end_idx]] = np.array(fill_rgb, dtype=np.uint8)
    return v_img


def compute_region_preservation_metrics(
    ref_gray_u8: np.ndarray,
    rec_gray_u8: np.ndarray,
    mask: np.ndarray,
) -> Dict[str, float]:
    """Compute PSNR (dB), SSIM, and MAE inside `mask` over the restored grayscale plane."""
    m = mask.astype(bool)
    if not m.any():
        return {"psnr_db": 0.0, "ssim": 0.0, "mae_u8": 255.0, "n_pixels": 0}
    ref = ref_gray_u8.astype(np.float64)[m]
    rec = rec_gray_u8.astype(np.float64)[m]
    diff = rec - ref
    mse = float(np.mean(diff * diff))
    mae = float(np.mean(np.abs(diff)))
    psnr = 20.0 * math.log10(255.0 / max(math.sqrt(mse), 1e-4))

    mu_x, mu_y = float(ref.mean()), float(rec.mean())
    var_x, var_y = float(ref.var()), float(rec.var())
    cov_xy = float(np.mean((ref - mu_x) * (rec - mu_y)))
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    denom = (mu_x * mu_x + mu_y * mu_y + c1) * (var_x + var_y + c2)
    ssim = float(((2.0 * mu_x * mu_y + c1) * (2.0 * cov_xy + c2)) / max(denom, 1e-8))
    return {
        "psnr_db": round(float(psnr), 3),
        "ssim": round(float(ssim), 4),
        "mae_u8": round(float(mae), 3),
        "n_pixels": int(m.sum()),
    }


def _macro_metrics_with_tau(y_true: np.ndarray, probs: np.ndarray, thresholds: np.ndarray) -> Tuple[float, float, float]:
    k_cls = y_true.shape[1]
    f1s, aps, aucs = [], [], []
    for k in range(k_cls):
        yk = y_true[:, k]
        pk = probs[:, k]
        f1s.append(float(f1_score(yk, (pk >= float(thresholds[k])).astype(int), zero_division=0)))
        if (yk > 0.5).any():
            aps.append(float(average_precision_score(yk, pk)))
        if len(np.unique(yk)) == 2:
            aucs.append(float(roc_auc_score(yk, pk)))
    return (
        float(np.mean(f1s)) if f1s else 0.0,
        float(np.mean(aps)) if aps else 0.0,
        float(np.mean(aucs)) if aucs else 0.0,
    )


def evaluate_perturbation_suite(
    y_true: np.ndarray,
    base_probs: np.ndarray,
    pert_probs: np.ndarray,
    thresholds: np.ndarray,
    n_boot: int = 2000,
    seed: int = 20261116,
) -> Dict[str, object]:
    """
    Evaluate a perturbation jointly across decision consistency (flip rate) AND
    diagnostic accuracy / paired degradation CIs (never using a binary pass/fail gate).
    """
    y = np.asarray(y_true, dtype=np.float32)
    pb = np.asarray(base_probs, dtype=np.float64)
    pp = np.asarray(pert_probs, dtype=np.float64)
    tau = np.asarray(thresholds, dtype=np.float64).reshape(1, -1)

    base_bin = (pb >= tau).astype(np.int64)
    pert_bin = (pp >= tau).astype(np.int64)
    flips_per_row = (base_bin != pert_bin).mean(axis=1)
    flip_pct = 100.0 * float(flips_per_row.mean())

    base_f1, base_map, base_auc = _macro_metrics_with_tau(y, pb, tau[0])
    pert_f1, pert_map, pert_auc = _macro_metrics_with_tau(y, pp, tau[0])
    df1 = pert_f1 - base_f1
    dmap = pert_map - base_map
    dauc = pert_auc - base_auc

    rng = np.random.default_rng(seed)
    n = len(y)
    boot_flips, boot_df1, boot_dmap = [], [], []
    for _ in range(int(n_boot)):
        idx = rng.integers(0, n, size=n)
        boot_flips.append(100.0 * float(flips_per_row[idx].mean()))
        f_b, m_b, _ = _macro_metrics_with_tau(y[idx], pb[idx], tau[0])
        f_p, m_p, _ = _macro_metrics_with_tau(y[idx], pp[idx], tau[0])
        boot_df1.append(f_p - f_b)
        boot_dmap.append(m_p - m_b)

    return {
        "n_samples": int(n),
        "flip_pct": round(flip_pct, 3),
        "flip_pct_ci95": [round(float(x), 3) for x in np.percentile(boot_flips, [2.5, 97.5])],
        "base_macro_f1": round(base_f1, 4),
        "pert_macro_f1": round(pert_f1, 4),
        "delta_macro_f1": round(df1, 4),
        "delta_macro_f1_ci95": [round(float(x), 4) for x in np.percentile(boot_df1, [2.5, 97.5])],
        "base_macro_map": round(base_map, 4),
        "pert_macro_map": round(pert_map, 4),
        "delta_macro_map": round(dmap, 4),
        "delta_macro_map_ci95": [round(float(x), 4) for x in np.percentile(boot_dmap, [2.5, 97.5])],
        "base_macro_auroc": round(base_auc, 4),
        "pert_macro_auroc": round(pert_auc, 4),
        "delta_macro_auroc": round(dauc, 4),
    }
