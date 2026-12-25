"""TDD suite for Primary-Ablation methodological corrections (Corrections 1-4 & ERDES/P0 framing)."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest
from sklearn.metrics import average_precision_score, f1_score
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibration_and_stress import (  # noqa: E402
    CrossFittedCalibrator,
    build_destructive_occlusion_variant,
    build_translucent_tint_variant,
    compute_region_preservation_metrics,
    evaluate_perturbation_suite,
)
from src.polar_acoustic_net import (  # noqa: E402
    AsyncEMAShadowHeadBank,
    PolarAcousticNet,
    _binary_f1_and_ap,
)
from src.polar_acoustic import (  # noqa: E402
    de_render_console_overlays,
    detect_sector_cone,
    prepare_polar_acoustic_inputs,
)
from scripts.train_oculo_core import (  # noqa: E402
    _assert_no_test_split,
    build_primary_ablation_7arm_specs,
)


def _make_synthetic_cone_and_fill(
    size: int = 256,
    fill_kind: str = "orange",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic grayscale cone inside active fan + optional translucent fill."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    x0, y0 = -0.10 * size, 0.50 * size
    r = np.sqrt((xx - x0) ** 2 + (yy - y0) ** 2)
    theta = np.arctan2(yy - y0, np.maximum(xx - x0, 1.0))
    m_fan = (r >= 0.25 * size) & (r <= 0.92 * size) & (np.abs(theta) <= math.radians(30.0))

    rng = np.random.default_rng(19)
    speckle = 68.0 + rng.normal(0.0, 11.0, size=(size, size)).astype(np.float32)
    sclera = np.exp(-0.5 * ((r - 0.86 * size) / 5.0) ** 2) * 140.0
    gray_clean = np.zeros((size, size), dtype=np.float32)
    gray_clean[m_fan] = np.clip((speckle + sclera)[m_fan], 8.0, 225.0)
    gray_u8 = np.round(gray_clean).astype(np.uint8)
    rgb = np.repeat(gray_u8[:, :, None], 3, axis=2)

    if fill_kind == "none":
        return rgb, gray_u8, m_fan

    y_base = int(0.84 * size)
    xs = np.arange(int(0.22 * size), int(0.80 * size))
    trace_y = (y_base - 3 - 40.0 * np.exp(-0.5 * ((xs - 0.50 * size) / 22.0) ** 2)).astype(int)
    rgb[y_base - 1 : y_base + 2, int(0.22 * size) : int(0.80 * size)] = 8

    for xi, ty in zip(xs, trace_y):
        sl = slice(ty, y_base)
        base_g = gray_clean[sl, xi]
        if fill_kind == "orange":
            # Additive (6:2:1) console orange overlay where B - 0.168*(R - B) = base_g
            r_c = np.clip(base_g + 150.0, 0, 255)
            g_c = np.clip(base_g + 75.0, 0, 255)
            b_c = np.clip((base_g + 0.168 * r_c) / 1.168, 0, 255)
            rgb[sl, xi, 0] = np.round(r_c).astype(np.uint8)
            rgb[sl, xi, 1] = np.round(g_c).astype(np.uint8)
            rgb[sl, xi, 2] = np.round(b_c).astype(np.uint8)
        elif fill_kind == "translucent_cyan":
            # Pure cyan translucent fill keeps R unbiased (zero addend) with 0.65 acoustic gain
            rgb[sl, xi, 0] = np.clip(base_g * 0.65, 0, 255).astype(np.uint8)
            rgb[sl, xi, 1] = np.clip(base_g * 0.65 + 115.0, 0, 255).astype(np.uint8)
            rgb[sl, xi, 2] = np.clip(base_g * 0.65 + 140.0, 0, 255).astype(np.uint8)
        elif fill_kind == "translucent_magenta":
            # Pure magenta translucent fill keeps G unbiased (zero addend) with 0.65 acoustic gain
            rgb[sl, xi, 0] = np.clip(base_g * 0.65 + 135.0, 0, 255).astype(np.uint8)
            rgb[sl, xi, 1] = np.clip(base_g * 0.65, 0, 255).astype(np.uint8)
            rgb[sl, xi, 2] = np.clip(base_g * 0.65 + 125.0, 0, 255).astype(np.uint8)
        else:
            raise ValueError(fill_kind)

    return rgb, gray_u8, m_fan


def test_temperature_scaling_invariance_and_crossfit_calibrator():
    rng = np.random.default_rng(42)
    n, k_cls = 450, 5
    # Generate shifted/underconfident logits (negative bias mimicking dampened RD logits)
    y_oof = (rng.random((n, k_cls)) < np.array([0.30, 0.08, 0.22, 0.12, 0.09])).astype(np.float32)
    z_oof = (2.8 * y_oof - 2.9 + rng.normal(0.0, 0.55, size=(n, k_cls))).astype(np.float32)

    y_hold = (rng.random((n, k_cls)) < np.array([0.30, 0.08, 0.22, 0.12, 0.09])).astype(np.float32)
    z_hold = (2.8 * y_hold - 2.9 + rng.normal(0.0, 0.55, size=(n, k_cls))).astype(np.float32)

    # 1) Verify mathematical invariance of F1@0.5 under arbitrary T > 0 temperature scaling
    base_bin = (1.0 / (1.0 + np.exp(-z_hold)) >= 0.5).astype(int)
    for t_scale in (0.35, 1.0, 2.75):
        t_bin = (1.0 / (1.0 + np.exp(-z_hold / t_scale)) >= 0.5).astype(int)
        assert np.array_equal(base_bin, t_bin)

    # 2) Fit CrossFittedCalibrator on simulated OOF logits and evaluate on strictly held-out logits
    cal = CrossFittedCalibrator(class_names=["VDE", "AC", "ME", "RD", "ML"]).fit_oof(z_oof, y_oof)
    frozen = cal.to_frozen_dict()
    cal_reloaded = CrossFittedCalibrator.from_frozen_dict(frozen)

    p_raw = 1.0 / (1.0 + np.exp(-z_hold))
    p_cal = cal_reloaded.predict_proba(z_hold)
    pred_05 = cal_reloaded.predict_binary(z_hold, mode="fixed_05")
    pred_tau = cal_reloaded.predict_binary(z_hold, mode="f1")

    raw_f1 = float(np.mean([f1_score(y_hold[:, k], (p_raw[:, k] >= 0.5).astype(int), zero_division=0) for k in range(k_cls)]))
    cal_f1_05 = float(np.mean([f1_score(y_hold[:, k], pred_05[:, k], zero_division=0) for k in range(k_cls)]))
    cal_f1_tau = float(np.mean([f1_score(y_hold[:, k], pred_tau[:, k], zero_division=0) for k in range(k_cls)]))

    assert raw_f1 < 0.65
    assert cal_f1_05 > raw_f1 + 0.20
    assert cal_f1_tau > raw_f1 + 0.20
    assert cal_f1_tau > raw_f1 + 0.08
    cal_stats = cal_reloaded.compute_ece_brier_summary(z_hold, y_hold)
    raw_brier = float(np.mean((p_raw - y_hold) ** 2))
    assert cal_stats["mean_brier"] < raw_brier
    assert len(cal_stats["per_class"]) == k_cls


def test_async_ema_warmup_guard_and_smooth_ap_bce_consolidation():
    # 1) Bfloat16 tie grouping parity with sklearn AP
    y = np.array([1, 0, 1, 0, 1, 0, 0, 1], dtype=np.float32)
    probs = torch.tensor([0.85, 0.85, 0.62, 0.62, 0.62, 0.15, 0.15, 0.90], dtype=torch.bfloat16).float().numpy()
    _, ap_fast = _binary_f1_and_ap(y, probs, threshold=0.5)
    ap_skl = float(average_precision_score(y, probs))
    assert abs(ap_fast - ap_skl) < 1e-12

    # 2) AsyncEMAShadowHeadBank rejects ep=1 when min_candidate_epoch=16, avoids F1@0.5 overfit
    model = PolarAcousticNet("efficientnet_b0", num_classes=5, mode="joint", pretrained=False, hidden_dim=64)
    model.eval()
    ema_bank = AsyncEMAShadowHeadBank(model, beta=0.0)

    bscan = torch.randn(6, 3, 128, 128)
    m_fan = torch.ones(6, 1, 128, 128)
    s_polar = torch.randn(6, 3, 64, 32)
    polar_coords = torch.zeros(6, 4, 128, 128)
    c2p_grid = torch.zeros(6, 128, 128, 2)
    labels = torch.tensor(
        [
            [1, 0, 1, 0, 1],
            [0, 1, 0, 1, 0],
            [1, 0, 0, 1, 0],
            [0, 0, 1, 0, 1],
            [0, 1, 1, 0, 0],
            [1, 1, 0, 1, 1],
        ],
        dtype=torch.float32,
    )
    batch = {
        "bscan": bscan,
        "m_fan": m_fan,
        "s_polar": s_polar,
        "polar_coords": polar_coords,
        "c2p_grid": c2p_grid,
        "labels": labels,
    }

    with torch.no_grad():
        assert model.azq_head is not None
        model.azq_head.class_bias.fill_(-4.0)
    ema_bank.update(model)
    ema_bank.record_epoch_candidate(1)  # Must be ignored by min_candidate_epoch=16!

    with torch.no_grad():
        model.azq_head.class_bias.fill_(-0.2)
    ema_bank.update(model)
    ema_bank.record_epoch_candidate(20)

    ema_bank.consolidate_on_locked_trunk(
        model,
        [batch],
        device=torch.device("cpu"),
        default_epoch=20,
        amp_dtype=torch.float32,
        use_amp=False,
        min_candidate_epoch=16,
        selection_metric="ap_bce",
    )
    assert all(ep >= 16 for ep in ema_bank.snapshot_epochs.values())
    assert 1 not in set(ema_bank.snapshot_epochs.values())


def test_hue_general_derendering_and_two_tier_perturbation_suite():
    # 1) Native orange behavior preserved & clean no-overlay untouched
    rgb_clean, gray_gt, m_fan = _make_synthetic_cone_and_fill(256, fill_kind="none")
    out_clean, _ = de_render_console_overlays(rgb_clean)
    assert float(np.mean(np.abs(out_clean[m_fan].astype(float) - gray_gt[m_fan].astype(float)))) == 0.0

    # 2) Non-orange translucent cyan & magenta area fills recovered analytically (not blurred by Telea)
    for kind in ("orange", "translucent_cyan", "translucent_magenta"):
        rgb_k, _, _ = _make_synthetic_cone_and_fill(256, fill_kind=kind)
        gray_k, _ = de_render_console_overlays(rgb_k)
        # Active cone interior above 20% height should retain > 26 dB PSNR vs ground-truth clean B-scan
        interior = m_fan & (np.arange(256)[:, None] > int(0.65 * 256)) & (np.arange(256)[:, None] < int(0.83 * 256))
        metrics = compute_region_preservation_metrics(gray_gt, gray_k, interior)
        assert metrics["psnr_db"] > 26.0, f"{kind} recovery degraded PSNR={metrics['psnr_db']:.2f}"

    # 3) Two-tier perturbation generators (4A translucent tint vs 4B destructive occlusion)
    rgb_orange, _, _ = _make_synthetic_cone_and_fill(256, fill_kind="orange")
    rgb_4a_cyan = build_translucent_tint_variant(rgb_orange, tint="cyan")
    gray_4a, _ = de_render_console_overlays(rgb_4a_cyan)
    pres_4a = compute_region_preservation_metrics(gray_gt, gray_4a, m_fan)

    rgb_4b_5 = build_destructive_occlusion_variant(rgb_orange, m_fan=m_fan, occlusion_frac=0.05)
    rgb_4b_25 = build_destructive_occlusion_variant(rgb_orange, m_fan=m_fan, occlusion_frac=0.25)
    gray_4b_5, _ = de_render_console_overlays(rgb_4b_5)
    gray_4b_25, _ = de_render_console_overlays(rgb_4b_25)
    pres_4b_5 = compute_region_preservation_metrics(gray_gt, gray_4b_5, m_fan)
    pres_4b_25 = compute_region_preservation_metrics(gray_gt, gray_4b_25, m_fan)
    assert pres_4a["psnr_db"] > pres_4b_25["psnr_db"]
    assert pres_4b_5["psnr_db"] > pres_4b_25["psnr_db"]

    # 4) Statistical evaluation reports both flip consistency AND diagnostic delta CIs (no 1% gate)
    rng = np.random.default_rng(7)
    y = (rng.random((80, 5)) < 0.25).astype(np.float32)
    p_base = np.clip(y * 0.75 + (1 - y) * 0.15 + rng.normal(0, 0.05, size=y.shape), 0.01, 0.99)
    p_pert = np.clip(p_base + rng.normal(0, 0.02, size=y.shape), 0.01, 0.99)
    summary = evaluate_perturbation_suite(y, p_base, p_pert, thresholds=np.full(5, 0.5), n_boot=200)
    for req_key in ("flip_pct", "flip_pct_ci95", "base_macro_f1", "pert_macro_f1", "delta_macro_f1", "delta_macro_f1_ci95", "pert_macro_map"):
        assert req_key in summary


def test_primary_ablation_7arm_builders_and_specialist_regularization():
    specs = build_primary_ablation_7arm_specs()
    assert [s["arm_tag"] for s in specs] == [
        "E1_M0_Clean",
        "E2_M1_PCARP",
        "E3_M2_AZQ",
        "E4_M3a_SafeOOF_Only",
        "E5_M3b_AsyncEMA_Only",
        "E6_M4_Full",
        "E7_Spec5x_Tuned",
    ]
    assert specs[3]["use_safe_oof"] is True and specs[3]["use_async_ema"] is False
    assert specs[4]["use_safe_oof"] is False and specs[4]["use_async_ema"] is True
    assert specs[5]["use_safe_oof"] is True and specs[5]["use_async_ema"] is True
    assert specs[6]["mode"] == "specialist" and specs[6]["drop_path_rate"] >= 0.15

    spec_m = specs[6]["builder"](pretrained=False)
    assert isinstance(spec_m, PolarAcousticNet)
    with pytest.raises(PermissionError):
        _assert_no_test_split("splits/test.csv")


def test_translucent_tint_preserves_sector_orientation_on_bottom_trace():
    # 1) Standard bottom orange trace recolored via build_translucent_tint_variant (cyan / magenta)
    size = 256
    rgb_trace, _, _ = _make_synthetic_cone_and_fill(size, fill_kind="orange")
    prep_trace = prepare_polar_acoustic_inputs(rgb_trace, out_size=size)
    g_trace = np.round(prep_trace["bscan_3ch"][0] * 255.0).astype(np.uint8)
    m_trace = prep_trace["m_fan_512"][0] > 0.5
    c_trace = detect_sector_cone(de_render_console_overlays(rgb_trace)[0])
    assert c_trace["orientation"] == "left"

    for tint in ("cyan", "magenta"):
        rgb_tint = build_translucent_tint_variant(rgb_trace, tint=tint, alpha=0.35)
        c_tint = detect_sector_cone(de_render_console_overlays(rgb_tint)[0])
        assert c_tint["orientation"] == c_trace["orientation"], f"{tint} altered sector orientation"
        prep_tint = prepare_polar_acoustic_inputs(rgb_tint, out_size=size)
        g_tint = np.round(prep_tint["bscan_3ch"][0] * 255.0).astype(np.uint8)
        met = compute_region_preservation_metrics(g_trace, g_tint, m_trace)
        assert met["psnr_db"] > 30.0, f"{tint} PSNR too low: {met}"
        assert met["ssim"] > 0.98, f"{tint} SSIM too low: {met}"

    # 2) Wide bottom dark-background overlay (spanning black corners gray == 0) must not leak into M_fan
    rgb_clean, _, _ = _make_synthetic_cone_and_fill(size, fill_kind="none")
    y_lo, y_hi = int(0.84 * size), int(0.96 * size)
    x_lo, x_hi = int(0.08 * size), int(0.92 * size)
    rgb_wide = rgb_clean.copy()
    sub_g = rgb_wide[y_lo:y_hi, x_lo:x_hi, 0].astype(np.float32)
    r_c = np.clip(sub_g + 150.0, 0, 255)
    g_c = np.clip(sub_g + 75.0, 0, 255)
    b_c = np.clip((sub_g + 0.168 * r_c) / 1.168, 0, 255)
    rgb_wide[y_lo:y_hi, x_lo:x_hi, 0] = np.round(r_c).astype(np.uint8)
    rgb_wide[y_lo:y_hi, x_lo:x_hi, 1] = np.round(g_c).astype(np.uint8)
    rgb_wide[y_lo:y_hi, x_lo:x_hi, 2] = np.round(b_c).astype(np.uint8)
    c_wide_base = detect_sector_cone(de_render_console_overlays(rgb_wide)[0])
    assert c_wide_base["orientation"] == "left"
    area_base = int(c_wide_base["m_fan"].sum())

    for tint in ("cyan", "magenta"):
        rgb_wide_tint = build_translucent_tint_variant(rgb_wide, tint=tint, alpha=0.35)
        c_wide_tint = detect_sector_cone(de_render_console_overlays(rgb_wide_tint)[0])
        assert c_wide_tint["orientation"] == "left", f"Wide dark trace {tint} flipped orientation!"
        area_tint = int(c_wide_tint["m_fan"].sum())
        assert abs(area_tint - area_base) / max(1, area_base) < 0.05, f"Background pedestal leaked into M_fan: {area_base} -> {area_tint}"
