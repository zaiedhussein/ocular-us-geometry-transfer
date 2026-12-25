"""TDD geometry & polar-acoustic invariance tests for src/polar_acoustic.py."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.polar_acoustic import (  # noqa: E402
    DifferentiablePolarUnwrapper,
    de_render_console_overlays,
    detect_sector_cone,
    prepare_polar_acoustic_inputs,
)


def _make_synthetic_fan_scan(
    size: int = 512,
    orientation: str = "left",
    with_anechoic_vitreous: bool = False,
    with_overlays: bool = False,
    with_peripheral_caliper: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a deterministic synthetic ultrasound sector image in left orientation then orient it."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    x0 = -0.10 * size
    y0 = 0.50 * size
    dx = xx - x0
    dy = yy - y0
    r = np.sqrt(dx * dx + dy * dy)
    theta = np.arctan2(dy, dx)

    r_min = 0.28 * size
    r_max = 0.96 * size
    max_ang = math.radians(31.0)
    fan_gt = (r >= r_min) & (r <= r_max) & (np.abs(theta) <= max_ang)

    img = np.zeros((size, size), dtype=np.float32)
    # Anterior probe interface ring + posterior scleral wall arc
    anterior = np.exp(-0.5 * ((r - (r_min + 10.0)) / 5.0) ** 2) * 180.0
    sclera = np.exp(-0.5 * ((r - (r_max - 14.0)) / 7.0) ** 2) * 210.0
    # Discrete pinpoint VDE-like bright scatterer at r=0.60*size, theta=+8 deg
    vde_x = x0 + 0.60 * size * math.cos(math.radians(8.0))
    vde_y = y0 + 0.60 * size * math.sin(math.radians(8.0))
    vde_dot = np.exp(-0.5 * (((xx - vde_x) ** 2 + (yy - vde_y) ** 2) / 9.0)) * 220.0
    # Smooth radial asymmetric echo bar so 90-deg orientation parity is uniquely identifiable
    asym_band = np.exp(-0.5 * ((theta - math.radians(15.0)) / math.radians(4.5)) ** 2) * 65.0

    if with_anechoic_vitreous:
        # Ultra-low-gain anechoic chamber (gray == 0 in mid-vitreous between anterior & posterior)
        ring_only = (r <= r_min + 26.0) | (r >= r_max - 32.0)
        bscan = (anterior + sclera + asym_band * 0.5) * ring_only.astype(np.float32)
    else:
        rng = np.random.default_rng(7)
        speckle = 36.0 + rng.normal(0.0, 6.0, size=(size, size)).astype(np.float32)
        bscan = speckle + anterior + sclera + vde_dot + asym_band

    img[fan_gt] = np.clip(bscan[fan_gt], 0.0, 255.0)
    rgb = np.repeat(np.clip(np.round(img), 0, 255).astype(np.uint8)[:, :, None], 3, axis=2)

    ui_mask = np.zeros((size, size), dtype=bool)
    if with_peripheral_caliper:
        # Disconnected UI banner & peripheral yellow caliper outside left apex margin
        rgb[12:24, 10:42] = (230, 230, 230)
        ui_mask[12:24, 10:42] = True
        cx, cy = int(0.06 * size), int(0.16 * size)
        cv2.line(rgb, (cx - 6, cy), (cx + 6, cy), (255, 230, 25), 2)
        cv2.line(rgb, (cx, cy - 6), (cx, cy + 6), (255, 230, 25), 2)
        ui_mask[cy - 8 : cy + 9, cx - 8 : cx + 9] = True

    if with_overlays:
        # Horizontal dark crease + orange/green trace + blue beam vector + internal caliper
        y_base = int(0.84 * size)
        rgb[y_base - 2 : y_base + 3, int(0.22 * size) : int(0.82 * size)] = 6
        x_coords = np.arange(int(0.22 * size), int(0.82 * size))
        trace_y = (y_base - 3 - 45.0 * np.exp(-0.5 * ((x_coords - 0.55 * size) / 22.0) ** 2)).astype(int)
        for xi, ty in zip(x_coords, trace_y):
            rgb[ty:y_base, xi] = (255, 155, 15)
        cv2.line(rgb, (int(0.18 * size), int(0.50 * size)), (int(0.88 * size), int(0.50 * size)), (40, 120, 255), 2)

    if orientation == "top":
        rgb = np.rot90(rgb, k=3).copy()
        fan_gt = np.rot90(fan_gt, k=3).copy()
        ui_mask = np.rot90(ui_mask, k=3).copy()
    elif orientation == "bottom":
        rgb = np.rot90(rgb, k=1).copy()
        fan_gt = np.rot90(fan_gt, k=1).copy()
        ui_mask = np.rot90(ui_mask, k=1).copy()
    elif orientation == "right":
        rgb = np.fliplr(rgb).copy()
        fan_gt = np.fliplr(fan_gt).copy()
        ui_mask = np.fliplr(ui_mask).copy()
    elif orientation != "left":
        raise ValueError(orientation)

    return rgb, fan_gt, ui_mask


def test_derender_removes_overlays_and_crease():
    rgb_clean, fan_gt, _ = _make_synthetic_fan_scan(size=512, orientation="left", with_overlays=False)
    rgb_ovl, _, _ = _make_synthetic_fan_scan(size=512, orientation="left", with_overlays=True)

    gray_restored, diag = de_render_console_overlays(rgb_ovl)
    assert gray_restored.shape == (512, 512)
    assert gray_restored.dtype == np.uint8
    assert diag["overlay_pixels"] > 200
    assert diag["crease_step_after"] < diag["crease_step_before"] * 0.70

    # Outside the injected trace/beam/crease zone (upper half of fan), clean tissue is untouched
    upper_fan = fan_gt & (np.arange(512)[:, None] < 210)
    mse = float(np.mean((gray_restored[upper_fan].astype(np.float32) - rgb_clean[:, :, 0][upper_fan].astype(np.float32)) ** 2))
    psnr = 20.0 * math.log10(255.0 / max(math.sqrt(mse), 1e-4))
    assert psnr > 40.0


def test_detect_sector_cone_anechoic_and_caliper_rejection():
    rgb, fan_gt, ui_mask = _make_synthetic_fan_scan(
        size=512,
        orientation="left",
        with_anechoic_vitreous=True,
        with_peripheral_caliper=True,
    )
    gray_clean, _ = de_render_console_overlays(rgb)
    cone = detect_sector_cone(gray_clean)
    m_fan = cone["m_fan"]

    assert m_fan.dtype == bool
    assert cone["orientation"] == "left"
    iou = float((m_fan & fan_gt).sum()) / float((m_fan | fan_gt).sum())
    assert iou > 0.88, f"Expected convex sector hull to bridge anechoic vitreous cleanly, got IoU={iou:.3f}"
    # Peripheral disconnected UI island / yellow caliper must be completely outside M_fan
    assert int((m_fan & ui_mask).sum()) == 0


@pytest.mark.parametrize("orientation", ["left", "right", "top", "bottom"])
def test_detect_sector_cone_all_four_orientations(orientation: str):
    rgb, _, _ = _make_synthetic_fan_scan(size=512, orientation=orientation)
    gray_clean, _ = de_render_console_overlays(rgb)
    cone = detect_sector_cone(gray_clean)
    assert cone["orientation"] == orientation
    assert 0.20 <= cone["fan_area_ratio"] <= 0.85


def test_prepare_polar_acoustic_inputs_shapes_and_invariance():
    rgb_left, _, _ = _make_synthetic_fan_scan(size=512, orientation="left", with_overlays=False)
    rgb_top, _, _ = _make_synthetic_fan_scan(size=512, orientation="top", with_overlays=False)
    rgb_right, _, _ = _make_synthetic_fan_scan(size=512, orientation="right", with_overlays=False)

    out_left = prepare_polar_acoustic_inputs(rgb_left, out_size=512, n_r=256, n_theta=128)
    out_top = prepare_polar_acoustic_inputs(rgb_top, out_size=512, n_r=256, n_theta=128)
    out_right = prepare_polar_acoustic_inputs(rgb_right, out_size=512, n_r=256, n_theta=128)

    assert out_left["bscan_u8"].shape == (512, 512, 3)
    assert out_left["bscan_3ch"].shape == (3, 512, 512)
    assert out_left["m_fan_512"].shape == (1, 512, 512)
    assert out_left["s_polar"].shape == (3, 256, 128)
    assert out_left["polar_coords_512"].shape == (4, 512, 512)
    assert out_left["c2p_grid_512"].shape == (512, 512, 2)

    for arr in (out_left["bscan_3ch"], out_left["s_polar"], out_left["polar_coords_512"], out_left["c2p_grid_512"]):
        assert np.isfinite(arr).all()

    outside = out_left["m_fan_512"][0] < 0.5
    assert np.allclose(out_left["polar_coords_512"][:, outside], 0.0)
    inside = out_left["m_fan_512"][0] > 0.5
    r_vals = out_left["polar_coords_512"][0, inside]
    t_vals = out_left["polar_coords_512"][1, inside]
    assert float(r_vals.min()) >= -1e-4 and float(r_vals.max()) <= 1.0001
    assert float(t_vals.min()) >= -1.0001 and float(t_vals.max()) <= 1.0001

    # Left vs top (90 deg rotation, ERDES vertical probe) canonicalization invariance
    sp_l = out_left["s_polar"][0].reshape(-1)
    sp_t = out_top["s_polar"][0].reshape(-1)
    cos_lt = float(np.dot(sp_l, sp_t) / (np.linalg.norm(sp_l) * np.linalg.norm(sp_t) + 1e-8))
    assert cos_lt > 0.96, f"Expected top->left canonical s_polar cosine > 0.96, got {cos_lt:.4f}"

    # Left vs right horizontal mirror: _canonicalize_to_left("right") = fliplr restores identical azimuth ordering
    sp_r = out_right["s_polar"][0].reshape(-1)
    cos_lr = float(np.dot(sp_l, sp_r) / (np.linalg.norm(sp_l) * np.linalg.norm(sp_r) + 1e-8))
    assert cos_lr > 0.96, f"Expected right->left canonical s_polar cosine > 0.96, got {cos_lr:.4f}"

    # Vertically mirrored left fan reverses azimuth theta -> -theta
    out_vflip = prepare_polar_acoustic_inputs(np.flipud(rgb_left).copy(), out_size=512, n_r=256, n_theta=128)
    sp_vf = out_vflip["s_polar"][0][:, ::-1].reshape(-1)
    cos_vf = float(np.dot(sp_l, sp_vf) / (np.linalg.norm(sp_l) * np.linalg.norm(sp_vf) + 1e-8))
    assert cos_vf > 0.96, f"Expected vertical-flip azimuth-reversed cosine > 0.96, got {cos_vf:.4f}"


def test_differentiable_polar_unwrapper_gradients():
    unwrapper = DifferentiablePolarUnwrapper(n_r=64, n_theta=32)
    x = torch.randn(2, 4, 128, 128, requires_grad=True)
    p2c_grid = torch.zeros(2, 64, 32, 2).uniform_(-0.9, 0.9)
    y = unwrapper(x, p2c_grid)
    assert y.shape == (2, 4, 64, 32)
    loss = y.pow(2).mean()
    loss.backward()
    assert x.grad is not None and float(x.grad.abs().sum().item()) > 0.0


def _make_synthetic_erdes_linear_crop(size: int = 496, side_pad: int = 80, deep_shadow_px: int = 0) -> np.ndarray:
    """Create a synthetic top-down linear-array ocular POCUS crop symmetrically padded to square."""
    img = np.zeros((size, size), dtype=np.float32)
    x_lo, x_hi = side_pad, size - side_pad
    # Bright anterior eyelid at top (rows 15..55), anechoic vitreous mid, bright posterior retina at bottom (rows 390..430)
    img[15:size - 15, x_lo:x_hi] = 28.0
    img[18:55, x_lo:x_hi] = 175.0  # anterior eyelid/lens band near top (shallow depth)
    img[390:430, x_lo:x_hi] = 210.0  # posterior retina/sclera near bottom (deep depth)
    # Asymmetric lateral detachment peak on the right (temporal/nasal distinction)
    img[310:395, x_hi - 90 : x_hi - 45] = 195.0
    if deep_shadow_px > 0:
        # Simulate mild deep orbital shadowing that narrows bottom width by deep_shadow_px
        img[int(0.75 * size) :, x_lo : x_lo + deep_shadow_px] = 0.0
        img[int(0.75 * size) :, x_hi - deep_shadow_px : x_hi] = 0.0
    u8 = np.clip(np.round(img), 0, 255).astype(np.uint8)
    return np.repeat(u8[:, :, None], 3, axis=2)


def test_linear_probe_rectangular_detection_and_explicit_canonicalization():
    # Case 1: Symmetric rectangular YOLOv8 crop -> auto_sector flags tie & near-rectangularity
    rgb_rect = _make_synthetic_erdes_linear_crop(size=496, side_pad=80, deep_shadow_px=0)
    out_auto = prepare_polar_acoustic_inputs(rgb_rect, out_size=512, n_r=256, n_theta=128, probe_geometry="auto_sector")
    assert out_auto["meta"]["is_near_rectangular"] is True
    assert out_auto["meta"]["orientation_is_tie"] is True
    assert out_auto["meta"]["apex_fallback"] is True

    # Case 2: Mild deep acoustic narrowing (6 px) causes auto_sector to flip to "bottom" (180-deg depth inversion),
    # while explicit linear_top and linear_top_rect enforce anterior-left -> posterior-right alignment deterministically.
    rgb_shadow = _make_synthetic_erdes_linear_crop(size=496, side_pad=80, deep_shadow_px=6)
    out_auto_sh = prepare_polar_acoustic_inputs(rgb_shadow, out_size=512, n_r=256, n_theta=128, probe_geometry="auto_sector")
    assert out_auto_sh["meta"]["orientation"] == "bottom"

    for mode in ("linear_top", "linear_top_rect"):
        out_lin = prepare_polar_acoustic_inputs(rgb_shadow, out_size=512, n_r=256, n_theta=128, probe_geometry=mode)
        assert out_lin["meta"]["orientation"] == "top"
        assert out_lin["meta"]["probe_geometry"] == mode
        # After rot90(k=1) (90 deg CCW), top eyelid maps to LEFT and deep retina maps to RIGHT.
        # Verify bright posterior retina sits at high r_hat (> 0.65) in s_polar channel 0.
        p_env = out_lin["s_polar"][0]
        shallow_mean = float(p_env[:32, :].mean())
        mid_mean = float(p_env[96:160, :].mean())
        deep_mean = float(p_env[190:240, :].mean())
        assert shallow_mean > mid_mean * 2.0, f"{mode}: anterior band must sit at shallow r"
        assert deep_mean > mid_mean * 2.0, f"{mode}: posterior retina must sit at deep r"
        # Verify linear coordinate bounds strictly inside [0, 1] x [-1, 1] and 0 outside M_fan
        inside = out_lin["m_fan_512"][0] > 0.5
        outside = ~inside
        assert np.allclose(out_lin["polar_coords_512"][:, outside], 0.0)
        r_vals = out_lin["polar_coords_512"][0, inside]
        t_vals = out_lin["polar_coords_512"][1, inside]
        assert float(r_vals.min()) >= -1e-4 and float(r_vals.max()) <= 1.0001
        assert float(t_vals.min()) >= -1.0001 and float(t_vals.max()) <= 1.0001
