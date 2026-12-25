"""
Polar-Acoustic Preprocessing, Adaptive Sector-Cone Isolation & Differentiable
Polar-Cartesian Ray Transform (`src/polar_acoustic.py`).

Implements:
1. `de_render_console_overlays`: Chrominance + 3-px anti-aliased fringe + dark-halo
   Telea inpainting (`T1`) combined with `M_crease` anisotropic harmonic restoration
   to eliminate burned-in A-scan traces, beam vectors, and peripheral calipers.
2. `detect_sector_cone`: Morphological connected-component convex-hull sector cone
   isolation (`M_fan`) that bridges anechoic vitreous cavities (`gray == 0/1`),
   rejects disconnected outer console UI/calipers, detects transducer orientation
   (`left`, `right`, `top`, `bottom`), and fits the virtual apex `(x_apex, y_apex)`.
3. `prepare_polar_acoustic_inputs`: Produces aspect-preserving clean `512x512`
   sector-masked B-scans, normalized 3-channel registered pseudo-A-scanograms
   `[P(r, theta), dP/dr, DistalShadow]`, canonical `(4, H, W)` polar coordinate maps,
   and inverse Cartesian-to-Polar sampling grids for `PC-ARP`.
4. `DifferentiablePolarUnwrapper`: PyTorch `nn.Module` wrapper for differentiable
   grid-sampled polar transformations.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def _odd(val: float, minimum: int = 3) -> int:
    k = max(minimum, int(round(val)))
    return k if (k % 2 == 1) else k + 1


def de_render_console_overlays(
    rgb_u8: np.ndarray,
    chroma_thresh: int = 25,
    brightness_thresh: int = 45,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Remove burned-in console overlays (green/orange/cyan/magenta/yellow traces,
    blue beam vectors, yellow crosshairs) and smooth the horizontal reference
    crease (`M_crease`) without corrupting clean underlying B-scan tissue.

    Uses closed-form `(6:2:1)` algebraic chromatic de-rendering inside large
    translucent orange area-fills (`std(B) > 2.5`) plus fine envelope-crease
    harmonic restoration, and multi-grid/local Telea for thin curves and
    opaque solid overlays.
    """
    if rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB uint8 image, got {rgb_u8.shape}")

    h, w = rgb_u8.shape[:2]
    scale = max(1.0, h / 224.0)
    ell_k = 5 if h == 224 else _odd(min(9.0, 2.5 * scale), 5)
    med_k = 5 if h == 224 else _odd(min(9.0, 2.5 * scale), 5)
    dil_k = 3 if h == 224 else _odd(min(5.0, 1.5 * scale), 3)
    inpaint_r = 3 if h == 224 else min(5, max(3, int(round(1.5 * scale))))

    arr = rgb_u8.astype(np.int16)
    rc, gc, bc = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY)

    color = ((arr.max(axis=2) - arr.min(axis=2)) > chroma_thresh) & (arr.max(axis=2) > brightness_thresh)
    m_orange = (rc - bc > 30) & (rc > 45) & (gc >= bc - 10)
    m_green = (gc - rc > 15) & (gc >= bc - 10) & (gc > 40)
    orange_fill = m_orange & color
    is_translucent_orange = int(orange_fill.sum()) > int(0.02 * h * w) and float(bc[orange_fill].std()) > 2.5
    min_ch = arr.min(axis=2)
    is_translucent_general = (
        (not is_translucent_orange)
        and int(color.sum()) > int(0.02 * h * w)
        and float(min_ch[color].std()) > 2.5
    )

    gray_work = gray.copy()
    m_env_crease = np.zeros((h, w), dtype=bool)
    general_fill = np.zeros((h, w), dtype=bool)
    if is_translucent_orange:
        rb_excess = np.maximum(0.0, (rc - bc).astype(np.float32))
        b_derendered = np.clip(bc.astype(np.float32) - 0.168 * rb_excess, 0.0, 255.0)
        gray_work[orange_fill] = np.round(b_derendered[orange_fill]).astype(np.uint8)
        # Mark upper trace boundary saturation crease [y_top - 2 : y_top + 3] vectorized
        col_has = orange_fill.any(axis=0)
        y_tops = orange_fill.argmax(axis=0)
        for dy in range(-2, 3):
            ys_c = np.clip(y_tops[col_has] + dy, 0, h - 1)
            xs_c = np.where(col_has)[0]
            m_env_crease[ys_c, xs_c] = True
        curve_color = color & ~orange_fill
    elif is_translucent_general:
        # Keep only the largest contiguous chromatic region (avoid thin curves)
        n_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(color.astype(np.uint8), connectivity=8)
        for cid in range(1, n_cc):
            if int(cc_stats[cid, cv2.CC_STAT_AREA]) > int(0.015 * h * w):
                general_fill |= (cc_labels == cid)
        if general_fill.any():
            k5 = np.ones((5, 5), np.uint8)
            outer_all = (cv2.dilate(general_fill.astype(np.uint8), k5) > 0) & (~general_fill)
            outer_dark = outer_all & (gray <= 4)
            outer_ring = outer_all & (gray > 12)
            inner_ring = general_fill & (cv2.erode(general_fill.astype(np.uint8), k5) == 0)
            p_dark = 0.0
            if int(outer_dark.sum()) >= 8:
                inner_adj_dark = inner_ring & (cv2.dilate(outer_dark.astype(np.uint8), k5) > 0)
                if int(inner_adj_dark.sum()) >= 4:
                    p_dark = min(45.0, float(np.median(min_ch[inner_adj_dark])))
            mc_clean = np.maximum(0.0, min_ch.astype(np.float32) - p_dark)
            if p_dark > 0.5:
                mc_clean[min_ch <= int(math.ceil(p_dark)) + 1] = 0.0
            gain = 1.0
            if int(outer_ring.sum()) >= 8:
                inner_adj_bright = inner_ring & (cv2.dilate(outer_ring.astype(np.uint8), k5) > 0)
                ref_in = inner_adj_bright if int(inner_adj_bright.sum()) >= 8 else (inner_ring & (mc_clean > 2.0))
                if int(ref_in.sum()) >= 8:
                    med_in = float(np.median(mc_clean[ref_in]))
                    med_out = float(np.median(gray[outer_ring]))
                    if med_in > 2.0 and med_out > med_in:
                        gain = min(2.4, max(1.0, med_out / med_in))
            g_derendered = np.clip(mc_clean * gain, 0.0, 255.0)
            gray_work[general_fill] = np.round(g_derendered[general_fill]).astype(np.uint8)
            col_has = general_fill.any(axis=0)
            y_tops = general_fill.argmax(axis=0)
            for dy in range(-2, 3):
                ys_c = np.clip(y_tops[col_has] + dy, 0, h - 1)
                xs_c = np.where(col_has)[0]
                m_env_crease[ys_c, xs_c] = True
        curve_color = color & ~general_fill
    else:
        curve_color = color

    # Detect fringe around curve overlays (not entire translucent interior)
    if curve_color.any():
        nearby = (
            cv2.dilate(curve_color.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ell_k, ell_k)))
            > 0
        )
        local_med = cv2.medianBlur(gray_work, med_k)
        fringe = nearby & ~curve_color & ((gray_work.astype(np.int16) < local_med.astype(np.int16) - 6) | (gray_work < 32))
        curve_ovl = cv2.dilate((curve_color | fringe).astype(np.uint8), np.ones((dil_k, dil_k), np.uint8)) > 0
    else:
        curve_ovl = np.zeros((h, w), dtype=bool)

    # Detect horizontal baseline reference crease M_crease for harmonic step-edge smoothing
    m_crease = m_env_crease.copy()
    crease_step_before = 0.0
    crease_step_after = 0.0

    if int(m_orange.sum()) > 30 or int(m_green.sum()) > 30 or int(general_fill.sum()) > 30:
        if int(m_orange.sum()) >= int(m_green.sum()) and int(m_orange.sum()) > 30:
            primary_trace = m_orange
        elif int(m_green.sum()) > 30:
            primary_trace = m_green
        else:
            primary_trace = general_fill
        ys_tr = np.where(primary_trace)[0]
        if len(ys_tr) > 20:
            y_base = int(np.percentile(ys_tr, 98))
            yb_lo = max(0, y_base - max(3, int(round(2 * scale))))
            yb_hi = min(h, y_base + max(4, int(round(3 * scale))))
            band_active = primary_trace[yb_lo:yb_hi, :].any(axis=0) | (
                gray[max(0, yb_lo - 6) : max(1, yb_lo), :].mean(axis=0) > 12.0
            )
            local_band = gray[yb_lo:yb_hi, :]
            m_crease[yb_lo:yb_hi, :] |= (local_band < 22) & band_active[None, :]
            if int(m_crease.sum()) > 10:
                gy_raw = np.abs(np.diff(gray.astype(np.float32), axis=0, prepend=gray[:1, :]))
                crease_step_before = float(gy_raw[m_crease].mean())

    inpaint_mask = curve_ovl | m_crease
    gray_out = gray_work.copy()
    if inpaint_mask.any():
        n_inp = int(inpaint_mask.sum())
        if n_inp <= 25000:
            inp = cv2.inpaint(gray_work, inpaint_mask.astype(np.uint8) * 255, inpaint_r, cv2.INPAINT_TELEA)
            gray_out[inpaint_mask] = inp[inpaint_mask]
        else:
            # Multi-grid 0.5x Telea for large opaque solid overlays
            gray_half = cv2.resize(gray_work, (max(32, w // 2), max(32, h // 2)), interpolation=cv2.INTER_AREA)
            msk_half = cv2.resize(inpaint_mask.astype(np.uint8) * 255, (max(32, w // 2), max(32, h // 2)), interpolation=cv2.INTER_NEAREST)
            inp_half = cv2.inpaint(gray_half, msk_half, 3, cv2.INPAINT_TELEA)
            inp_up = cv2.resize(inp_half, (w, h), interpolation=cv2.INTER_LINEAR)
            gray_out[inpaint_mask] = inp_up[inpaint_mask]

        if m_crease.any():
            work = gray_out.astype(np.float32)
            for _ in range(8):
                up = np.roll(work, -1, axis=0)
                dn = np.roll(work, 1, axis=0)
                lf = np.roll(work, -1, axis=1)
                rt = np.roll(work, 1, axis=1)
                work[m_crease] = (0.35 * (up + dn) + 0.15 * (lf + rt))[m_crease]
            gray_out[m_crease] = np.clip(np.round(work[m_crease]), 0, 255).astype(np.uint8)
            if crease_step_before > 0.0:
                gy_after = np.abs(np.diff(gray_out.astype(np.float32), axis=0, prepend=gray_out[:1, :]))
                crease_step_after = float(gy_after[m_crease].mean())

    return gray_out, {
        "overlay_pixels": int((color | inpaint_mask).sum()),
        "crease_pixels": int(m_crease.sum()),
        "crease_step_before": crease_step_before,
        "crease_step_after": crease_step_after,
    }


def _strip_span_stats(m_fan: np.ndarray, axis: int, lo_frac: float, hi_frac: float) -> float:
    """Vectorized median active extent orthogonal to `axis` inside relative slice [lo_frac, hi_frac]."""
    row_has = m_fan.any(axis=1)
    col_has = m_fan.any(axis=0)
    if not (row_has.any() and col_has.any()):
        return 0.0
    h, w = m_fan.shape
    if axis == 1:
        c0 = int(np.argmax(col_has))
        c1 = int(w - 1 - np.argmax(col_has[::-1]))
        s0 = c0 + int(round(lo_frac * (c1 - c0)))
        s1 = max(s0 + 1, min(w, c0 + int(round(hi_frac * (c1 - c0)))))
        sub = m_fan[:, s0:s1]
        active = sub.any(axis=0)
        if not active.any():
            return 0.0
        y_top = sub[:, active].argmax(axis=0)
        y_bot = h - 1 - sub[::-1, active].argmax(axis=0)
        return float(np.median(y_bot - y_top + 1))
    else:
        r0 = int(np.argmax(row_has))
        r1 = int(h - 1 - np.argmax(row_has[::-1]))
        s0 = r0 + int(round(lo_frac * (r1 - r0)))
        s1 = max(s0 + 1, min(h, r0 + int(round(hi_frac * (r1 - r0)))))
        sub = m_fan[s0:s1, :]
        active = sub.any(axis=1)
        if not active.any():
            return 0.0
        x_left = sub[active, :].argmax(axis=1)
        x_right = w - 1 - sub[active, ::-1].argmax(axis=1)
        return float(np.median(x_right - x_left + 1))


def detect_sector_cone(gray_clean: np.ndarray) -> Dict[str, object]:
    """
    Isolate the active convex ultrasound sector mask `M_fan`, bridge any anechoic
    vitreous interior (`gray == 0/1`), reject outer UI islands/calipers, and
    identify canonical probe orientation (`left`, `right`, `top`, `bottom`).
    """
    if gray_clean.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got {gray_clean.shape}")

    h, w = gray_clean.shape
    total_area = float(h * w)

    # Clear thin 2-px console frame artifacts along outer corners without touching sector interior
    work_active = (gray_clean >= 1).astype(np.uint8)
    # Apply gentle morphological open to sever 1-2px hairline UI bridges before CC filtering
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    opened = cv2.morphologyEx(work_active, cv2.MORPH_OPEN, k_open)
    if opened.sum() < 0.05 * total_area:
        opened = work_active

    num_cc, labels, stats, centroids = cv2.connectedComponentsWithStats(opened)
    kept_mask = np.zeros((h, w), dtype=np.uint8)
    if num_cc > 1:
        areas = stats[1:, cv2.CC_STAT_AREA].astype(np.float64)
        max_idx = 1 + int(np.argmax(areas))
        max_area = float(areas[max_idx - 1])
        kept_mask[labels == max_idx] = 255
        # If an anechoic dark vitreous splits anterior probe & posterior sclera into >=2 acoustic arcs,
        # also keep secondary acoustic components >= 1.5% of image area near the main sector body.
        min_acoustic_area = max(400.0, 0.015 * total_area)
        if max_area < 0.35 * total_area:
            cx_main, cy_main = centroids[max_idx]
            for cid in range(1, num_cc):
                if cid == max_idx:
                    continue
                area_c = float(stats[cid, cv2.CC_STAT_AREA])
                if area_c >= min_acoustic_area:
                    dist = math.hypot(centroids[cid][0] - cx_main, centroids[cid][1] - cy_main)
                    if dist <= 0.85 * max(h, w):
                        kept_mask[labels == cid] = 255
        # Also include any border-touching low-intensity (gray == 1) fan pixels directly connected to kept components
        dil_k = _odd(0.025 * min(h, w), 7)
        dil = cv2.dilate(kept_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_k, dil_k))) > 0
        merged = ((gray_clean >= 1) & dil) | (kept_mask > 0)
    else:
        merged = gray_clean >= 1

    # Convex hull of kept acoustic sector bridges anechoic vitreous chambers cleanly
    contours, _ = cv2.findContours(merged.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        m_fan = np.ones((h, w), dtype=bool)
    else:
        all_pts = np.vstack(contours)
        if len(all_pts) < 10 and int(merged.sum()) < 30:
            m_fan = np.ones((h, w), dtype=bool)
        else:
            hull = cv2.convexHull(all_pts)
            hull_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillConvexPoly(hull_mask, hull, 255)
            m_fan = hull_mask > 0

    # Detect probe orientation via symmetric chord divergence across [0.10..0.22] vs [0.78..0.90]
    h_left = _strip_span_stats(m_fan, axis=1, lo_frac=0.10, hi_frac=0.22)
    h_right = _strip_span_stats(m_fan, axis=1, lo_frac=0.78, hi_frac=0.90)
    w_top = _strip_span_stats(m_fan, axis=0, lo_frac=0.10, hi_frac=0.22)
    w_bot = _strip_span_stats(m_fan, axis=0, lo_frac=0.78, hi_frac=0.90)

    # Secondary check at [0.10..0.20] vs [0.68..0.82] where posterior curvature still has max aperture
    h_left2 = _strip_span_stats(m_fan, axis=1, lo_frac=0.08, hi_frac=0.18)
    h_right2 = _strip_span_stats(m_fan, axis=1, lo_frac=0.68, hi_frac=0.80)
    w_top2 = _strip_span_stats(m_fan, axis=0, lo_frac=0.08, hi_frac=0.18)
    w_bot2 = _strip_span_stats(m_fan, axis=0, lo_frac=0.68, hi_frac=0.80)

    scores = {
        "left": (h_right - h_left) + 0.5 * (h_right2 - h_left2) - 0.5 * abs(w_bot - w_top),
        "right": (h_left - h_right) + 0.5 * (h_left2 - h_right2) - 0.5 * abs(w_bot - w_top),
        "top": (w_bot - w_top) + 0.5 * (w_bot2 - w_top2) - 0.5 * abs(h_right - h_left),
        "bottom": (w_top - w_bot) + 0.5 * (w_top2 - w_bot2) - 0.5 * abs(h_right - h_left),
    }
    orientation = max(scores.keys(), key=lambda k: scores[k])
    sorted_vals = sorted(scores.values(), reverse=True)
    score_margin = float(sorted_vals[0] - sorted_vals[1]) if len(sorted_vals) >= 2 else 0.0
    is_tie = bool(score_margin <= 1e-6)
    max_chord_div = float(max(abs(h_right - h_left), abs(w_bot - w_top)))
    is_near_rectangular = bool(max_chord_div < 0.05 * max(h, w))

    row_has = m_fan.any(axis=1)
    col_has = m_fan.any(axis=0)
    y0 = int(np.argmax(row_has))
    y1 = int(h - 1 - np.argmax(row_has[::-1]))
    x0 = int(np.argmax(col_has))
    x1 = int(w - 1 - np.argmax(col_has[::-1]))
    bbox = (x0, y0, x1, y1)
    return {
        "m_fan": m_fan,
        "orientation": orientation,
        "bbox_xyxy": bbox,
        "fan_area_ratio": float(m_fan.mean()),
        "orientation_scores": {k: round(float(v), 2) for k, v in scores.items()},
        "orientation_score_margin": round(score_margin, 3),
        "orientation_is_tie": is_tie,
        "is_near_rectangular": is_near_rectangular,
    }


def _canonicalize_to_left(arr: np.ndarray, orientation: str) -> np.ndarray:
    """Rotate/mirror canonical ultrasound propagation so transducer apex always sits on the LEFT."""
    if orientation == "left":
        return arr.copy()
    if orientation == "top":
        return np.rot90(arr, k=1).copy()
    if orientation == "bottom":
        return np.rot90(arr, k=3).copy()
    if orientation == "right":
        return np.fliplr(arr).copy()
    raise ValueError(f"Unknown orientation: {orientation}")


def _robust_line_fit(xs: np.ndarray, ys: np.ndarray) -> Tuple[float, float]:
    """2-stage trimmed linear fit y = m*x + c ignoring outliers."""
    m, c = np.polyfit(xs, ys, 1)
    res = np.abs(ys - (m * xs + c))
    med = float(np.median(res))
    keep = res <= max(3.0, 2.2 * med)
    if keep.sum() >= 6:
        m, c = np.polyfit(xs[keep], ys[keep], 1)
    return float(m), float(c)


def _estimate_left_apex_with_diag(m_fan_canon: np.ndarray) -> Tuple[float, float, bool]:
    """Estimate virtual transducer apex (x_apex, y_apex, used_fallback) in left-to-right coords."""
    h_c, w_c = m_fan_canon.shape
    row_has = m_fan_canon.any(axis=1)
    col_has = m_fan_canon.any(axis=0)
    if not row_has.any() or not col_has.any():
        return -0.5 * float(w_c), 0.5 * float(h_c), True
    y0 = int(np.argmax(row_has))
    y1 = int(h_c - 1 - np.argmax(row_has[::-1]))
    x0 = int(np.argmax(col_has))
    x1 = int(w_c - 1 - np.argmax(col_has[::-1]))
    w_f = max(1, x1 - x0 + 1)
    h_f = max(1, y1 - y0 + 1)

    col_lo = x0 + int(round(0.08 * w_f))
    col_hi = x0 + int(round(0.72 * w_f))
    sub = m_fan_canon[:, col_lo : col_hi + 1]
    valid = sub.sum(axis=0) >= 10
    if int(valid.sum()) >= 8:
        xs_arr = (col_lo + np.where(valid)[0]).astype(np.float64)
        sub_v = sub[:, valid]
        y_top_arr = sub_v.argmax(axis=0).astype(np.float64)
        y_bot_arr = (h_c - 1 - sub_v[::-1, :].argmax(axis=0)).astype(np.float64)
        mu, cu = _robust_line_fit(xs_arr, y_top_arr)
        ml, cl = _robust_line_fit(xs_arr, y_bot_arr)
        denom = ml - mu
        if denom > 0.05:
            x_ap = (cu - cl) / denom
            y_ap = 0.5 * ((mu * x_ap + cu) + (ml * x_ap + cl))
            x_ap = float(np.clip(x_ap, x0 - 1.2 * w_f, x0 - 4.0))
            y_ap = float(np.clip(y_ap, y0 - 0.5 * h_f, y1 + 0.5 * h_f))
            return x_ap, y_ap, False

    return float(x0 - 0.5 * w_f), float(0.5 * (y0 + y1)), True


def _estimate_left_apex(m_fan_canon: np.ndarray) -> Tuple[float, float]:
    """Estimate virtual transducer apex (x_apex, y_apex) in canonical left-to-right coords."""
    x_ap, y_ap, _ = _estimate_left_apex_with_diag(m_fan_canon)
    return x_ap, y_ap


class DifferentiablePolarUnwrapper(nn.Module):
    """Differentiable bilinear sampler unwrapping Cartesian feature maps onto polar grids."""

    def __init__(self, n_r: int = 256, n_theta: int = 128):
        super().__init__()
        self.n_r = n_r
        self.n_theta = n_theta

    def forward(self, x: torch.Tensor, p2c_grid: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W) Cartesian feature tensor
            p2c_grid: (B, n_r, n_theta, 2) normalized (x, y) coords in [-1, 1]
        Returns:
            (B, C, n_r, n_theta) polar-unwrapped features
        """
        return F.grid_sample(
            x,
            p2c_grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )


def _crop_and_pad_square_canonical(
    gray_canon: np.ndarray,
    m_fan_canon: np.ndarray,
    x_apex: float,
    y_apex: float,
    out_size: int,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """
    Aspect-preserving crop + zero-padding centered on the tight M_fan bounding box,
    masked strictly by M_fan, resized to (out_size, out_size) with transformed apex.
    """
    h_c, w_c = gray_canon.shape
    ys, xs = np.where(m_fan_canon)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    bw = x1 - x0 + 1
    bh = y1 - y0 + 1
    pad_margin = max(4, int(round(0.02 * max(bw, bh))))
    side = max(bw, bh) + 2 * pad_margin

    canvas_gray = np.zeros((side, side), dtype=np.uint8)
    canvas_mask = np.zeros((side, side), dtype=np.uint8)
    off_x = (side - bw) // 2
    off_y = (side - bh) // 2

    masked_src = np.where(m_fan_canon, gray_canon, 0).astype(np.uint8)
    canvas_gray[off_y : off_y + bh, off_x : off_x + bw] = masked_src[y0 : y1 + 1, x0 : x1 + 1]
    canvas_mask[off_y : off_y + bh, off_x : off_x + bw] = m_fan_canon[y0 : y1 + 1, x0 : x1 + 1].astype(np.uint8) * 255

    # Map apex from canonical image into [0, out_size - 1] resized square coords
    scale = (out_size - 1.0) / max(float(side - 1), 1.0)
    x_ap_out = (x_apex - float(x0) + float(off_x)) * scale
    y_ap_out = (y_apex - float(y0) + float(off_y)) * scale

    gray_sq = cv2.resize(canvas_gray, (out_size, out_size), interpolation=cv2.INTER_AREA)
    mask_sq = cv2.resize(canvas_mask, (out_size, out_size), interpolation=cv2.INTER_NEAREST) > 127
    gray_sq[~mask_sq] = 0
    return gray_sq, mask_sq, float(x_ap_out), float(y_ap_out)


def prepare_polar_acoustic_inputs(
    rgb_u8: np.ndarray,
    out_size: int = 512,
    n_r: int = 256,
    n_theta: int = 128,
    return_raw_mask: bool = False,
    probe_geometry: str = "auto_sector",
) -> Dict[str, object]:
    """
    Full Stage-P0/train/inference preparation for PolarAcousticNet:
    1. Chrominance + fringe Telea + harmonic M_crease de-rendering.
    2. Convex-hull active fan isolation (`M_fan`) + probe orientation detection.
    3. Orientation canonicalization to left-to-right propagation + apex estimation.
       Supported `probe_geometry` modes:
         - `"auto_sector"` (default): automatic chord-divergence sector orientation + polar unwrapping.
         - `"linear_top"`: explicit top-down linear-array canonicalization (`rot90(k=1)`) with
           standard apex-fallback polar coordinates (isolates orientation fix alone).
         - `"linear_top_rect"`: explicit top-down linear-array canonicalization (`rot90(k=1)`) with
           true parallel axial-lateral linear coordinates `(r_lin, theta_lin)` and parallel ray sampling.
    4. Aspect-preserving square `out_size x out_size` masked B-scan (`bscan_3ch`).
    5. Registered 3-channel dimensionless pseudo-A-scanogram (`s_polar`) [P, dP/dr, DistalShadow].
    6. Canonical normalized coordinates (`polar_coords_512`) and inverse
       Cartesian-to-Polar resampling grid (`c2p_grid_512`) for `PC-ARP`.
    """
    if probe_geometry not in ("auto_sector", "linear_top", "linear_top_rect"):
        raise ValueError(f"Unsupported probe_geometry: {probe_geometry}")

    gray_clean, ovl_diag = de_render_console_overlays(rgb_u8)
    cone = detect_sector_cone(gray_clean)
    m_fan_raw: np.ndarray = cone["m_fan"]  # type: ignore[assignment]
    auto_orientation: str = cone["orientation"]  # type: ignore[assignment]
    orientation: str = "top" if probe_geometry in ("linear_top", "linear_top_rect") else auto_orientation

    gray_canon = _canonicalize_to_left(gray_clean, orientation)
    m_fan_canon = _canonicalize_to_left(m_fan_raw.astype(np.uint8), orientation) > 0
    x_ap_c, y_ap_c, apex_fallback = _estimate_left_apex_with_diag(m_fan_canon)

    gray_sq, mask_sq, x_ap, y_ap = _crop_and_pad_square_canonical(
        gray_canon, m_fan_canon, x_ap_c, y_ap_c, out_size=out_size
    )

    yy, xx = np.mgrid[0:out_size, 0:out_size].astype(np.float32)

    if probe_geometry == "linear_top_rect":
        # Parallel linear-array coordinate system: depth runs left-to-right (x),
        # lateral beam index runs top-to-bottom (y) inside mask_sq.
        ys_m, xs_m = np.where(mask_sq)
        if len(xs_m) > 0:
            x_min = float(np.percentile(xs_m, 0.5))
            x_max = float(np.percentile(xs_m, 99.5))
            y_min = float(np.percentile(ys_m, 0.5))
            y_max = float(np.percentile(ys_m, 99.5))
        else:
            x_min, x_max, y_min, y_max = 0.0, float(out_size - 1), 0.0, float(out_size - 1)
        x_span = max(x_max - x_min, 1e-4)
        y_span = max(y_max - y_min, 1e-4)
        r_min, r_max = x_min, x_max
        t_min, t_max = y_min, y_max

        r_hat = np.clip((xx - x_min) / x_span, 0.0, 1.0).astype(np.float32)
        theta_hat = np.clip(2.0 * (yy - y_min) / y_span - 1.0, -1.0, 1.0).astype(np.float32)

        x_vec = np.linspace(x_min, x_max, n_r, dtype=np.float32)[:, None]
        y_vec = np.linspace(y_min, y_max, n_theta, dtype=np.float32)[None, :]
        x_samp = np.broadcast_to(x_vec, (n_r, n_theta))
        y_samp = np.broadcast_to(y_vec, (n_r, n_theta))
    else:
        # Polar field over out_size x out_size output square
        dx = xx - np.float32(x_ap)
        dy = yy - np.float32(y_ap)
        r_map = np.sqrt(dx * dx + dy * dy)
        theta_map = np.arctan2(dy, np.maximum(dx, 1e-4))

        r_active = r_map[mask_sq]
        t_active = theta_map[mask_sq]
        r_min = float(np.percentile(r_active, 0.5))
        r_max = float(np.percentile(r_active, 99.5))
        t_min = float(np.percentile(t_active, 0.5))
        t_max = float(np.percentile(t_active, 99.5))
        r_span = max(r_max - r_min, 1e-4)
        t_span = max(t_max - t_min, 1e-4)

        r_hat = np.clip((r_map - r_min) / r_span, 0.0, 1.0).astype(np.float32)
        theta_hat = np.clip(2.0 * (theta_map - t_min) / t_span - 1.0, -1.0, 1.0).astype(np.float32)

        r_vec = np.linspace(r_min, r_max, n_r, dtype=np.float32)[:, None]
        t_vec = np.linspace(t_min, t_max, n_theta, dtype=np.float32)[None, :]
        x_samp = x_ap + r_vec * np.cos(t_vec)
        y_samp = y_ap + r_vec * np.sin(t_vec)

    polar_coords = np.stack(
        [
            r_hat,
            theta_hat,
            np.sin(math.pi * theta_hat),
            np.cos(math.pi * theta_hat),
        ],
        axis=0,
    ).astype(np.float32)
    polar_coords[:, ~mask_sq] = 0.0

    # Build c2p_grid for F.grid_sample(R_s, c2p_grid, align_corners=True)
    # In R_s (B, D, n_r, n_theta): width axis is theta in [-1, 1], height axis is r in [-1, 1]
    r_signed = (2.0 * r_hat - 1.0).astype(np.float32)
    c2p_grid = np.stack([theta_hat, r_signed], axis=-1).astype(np.float32)
    c2p_grid[~mask_sq] = 2.0  # outside [-1, 1] -> zero padding

    # Build regular sampling grid (n_r, n_theta) and sample S_polar using differentiable grid_sample
    p2c_grid_np = np.stack(
        [
            (2.0 * x_samp / max(float(out_size - 1), 1.0)) - 1.0,
            (2.0 * y_samp / max(float(out_size - 1), 1.0)) - 1.0,
        ],
        axis=-1,
    ).astype(np.float32)

    img_01 = torch.from_numpy(gray_sq.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0)
    msk_01 = torch.from_numpy(mask_sq.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    grid_t = torch.from_numpy(p2c_grid_np).unsqueeze(0)

    p_env_t = F.grid_sample(img_01, grid_t, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0]
    p_msk_t = (F.grid_sample(msk_01, grid_t, mode="nearest", padding_mode="zeros", align_corners=True)[0, 0] > 0.5).float()
    p_env = (p_env_t * p_msk_t).numpy().astype(np.float32)

    # Channel 2: Central axial derivative dP/dr along each acoustic ray
    dp_dr = np.zeros_like(p_env, dtype=np.float32)
    if n_r >= 3:
        dp_dr[1:-1, :] = 0.5 * (p_env[2:, :] - p_env[:-2, :])
        dp_dr[0, :] = p_env[1, :] - p_env[0, :]
        dp_dr[-1, :] = p_env[-1, :] - p_env[-2, :]

    # Channel 3: Distal shadow / enhancement relative to distal ray suffix mean
    rev_cumsum = np.cumsum(p_env[::-1, :], axis=0)[::-1, :]
    rev_counts = np.arange(n_r, 0, -1, dtype=np.float32)[:, None]
    distal_mean = rev_cumsum / rev_counts
    distal_shadow = (p_env - distal_mean).astype(np.float32)

    s_polar = np.stack([p_env, dp_dr, distal_shadow], axis=0).astype(np.float32)

    bscan_u8 = np.repeat(gray_sq[:, :, None], 3, axis=2)
    bscan_3ch = (bscan_u8.astype(np.float32).transpose(2, 0, 1)) / 255.0
    m_fan_out = mask_sq.astype(np.float32)[None, :, :]

    result: Dict[str, object] = {
        "bscan_u8": bscan_u8,
        "bscan_3ch": bscan_3ch,
        "m_fan_512": m_fan_out,
        "s_polar": s_polar,
        "polar_coords_512": polar_coords,
        "c2p_grid_512": c2p_grid,
        "p2c_grid": p2c_grid_np,
        "meta": {
            "probe_geometry": probe_geometry,
            "orientation": orientation,
            "auto_orientation": auto_orientation,
            "orientation_scores": cone["orientation_scores"],
            "orientation_score_margin": cone["orientation_score_margin"],
            "orientation_is_tie": cone["orientation_is_tie"],
            "is_near_rectangular": cone["is_near_rectangular"],
            "apex_fallback": bool(apex_fallback),
            "apex_xy": (x_ap, y_ap),
            "r_bounds": (r_min, r_max),
            "theta_bounds": (t_min, t_max),
            "fan_area_ratio": float(cone["fan_area_ratio"]),
            "canonical_mask_area_ratio": float(mask_sq.mean()),
            "bbox_xyxy": cone["bbox_xyxy"],
            "overlay_diag": ovl_diag,
        },
    }
    if return_raw_mask:
        result["m_fan_raw"] = m_fan_raw
        result["gray_clean_raw"] = gray_clean
    return result
