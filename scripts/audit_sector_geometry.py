#!/usr/bin/env python3
"""
Stage 1 P0 Micro-Audit: Full 1,222-Image Sector-Cone & Polar Geometry Verification
================================================================================
Strictly operates ONLY on splits/train.csv (`test.csv` is explicitly forbidden).
Reads raw 900x900 PNGs from `data/raw_hf/images`, verifies `de_render_console_overlays`,
`detect_sector_cone`, and `prepare_polar_acoustic_inputs`, quantifies posterior `AC`
and superior truncation of the legacy `CROP_PCT = (20, 6, 9, 20)` crop vs. zero-clip
`PolarAcousticNet` sector cropping, measures `90 deg` (`ERDES`-style) orientation
invariance and peripheral yellow-caliper suppression on 100 training scans, and
writes `ara/evidence/p0_geometry_audit_train1222.json`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.polar_acoustic import (  # noqa: E402
    de_render_console_overlays,
    detect_sector_cone,
    prepare_polar_acoustic_inputs,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="P0 Geometry Audit on splits/train.csv ONLY")
    parser.add_argument("--train-csv", type=str, default=str(ROOT / "splits" / "train.csv"))
    parser.add_argument("--raw-img-dir", type=str, default=str(ROOT / "data" / "raw_hf" / "images"))
    parser.add_argument("--out-json", type=str, default=str(ROOT / "ara" / "evidence" / "p0_geometry_audit_train1222.json"))
    parser.add_argument("--sample-stress", type=int, default=100)
    args = parser.parse_args()

    csv_path = Path(args.train_csv)
    assert "test" not in csv_path.name.lower(), f"FORBIDDEN split in Stage 1 P0: {csv_path}"
    assert "val" not in csv_path.name.lower(), f"P0 uses train.csv only, got: {csv_path}"

    df = pd.read_csv(csv_path)
    raw_dir = Path(args.raw_img_dir)

    t_start = time.perf_counter()
    n_total = len(df)
    valid_count = 0
    area_ratios = []
    canon_ratios = []
    orient_counts: dict[str, int] = {"left": 0, "right": 0, "top": 0, "bottom": 0}
    clip_rates = []
    pa_clip_rates = []
    clip_posterior_count = 0
    clip_superior_count = 0
    crease_reductions = []
    flagged_anomalies = []

    stress_n = min(args.sample_stress, n_total)
    rot_cos_sims = []
    caliper_rejected = 0
    caliper_total = 0

    for idx, row in df.iterrows():
        img_id = int(row["image_id"])
        img_path = raw_dir / f"{img_id}.png"
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            flagged_anomalies.append({"image_id": img_id, "reason": "missing_or_unreadable"})
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]

        out = prepare_polar_acoustic_inputs(
            rgb, out_size=512, n_r=256, n_theta=128, return_raw_mask=True
        )
        meta = out["meta"]  # type: ignore[assignment]
        orient = str(meta["orientation"])
        orient_counts[orient] = orient_counts.get(orient, 0) + 1
        area_ratio = float(meta["fan_area_ratio"])
        canon_ratio = float(meta["canonical_mask_area_ratio"])
        area_ratios.append(area_ratio)
        canon_ratios.append(canon_ratio)

        all_finite = bool(
            np.isfinite(out["bscan_3ch"]).all()  # type: ignore[arg-type]
            and np.isfinite(out["s_polar"]).all()  # type: ignore[arg-type]
            and np.isfinite(out["polar_coords_512"]).all()  # type: ignore[arg-type]
            and np.isfinite(out["c2p_grid_512"]).all()  # type: ignore[arg-type]
        )
        is_valid = (0.15 <= area_ratio <= 0.90) and (canon_ratio >= 0.20) and all_finite
        if is_valid:
            valid_count += 1
        else:
            flagged_anomalies.append({
                "image_id": img_id,
                "reason": "degenerate_cone_or_nonfinite",
                "area_ratio": round(area_ratio, 4),
                "canon_ratio": round(canon_ratio, 4),
                "orientation": orient,
            })

        # Measure legacy CROP_PCT=(20, 6, 9, 20) clipping against active M_fan (Oculo-Official-Repo/src/preprocess.py)
        # and explicitly compute PolarAcousticNet tight-bbox hull retention (not hardcoded)
        m_fan = out["m_fan_raw"]  # type: ignore[assignment]
        assert isinstance(m_fan, np.ndarray)
        fan_px = max(1, int(m_fan.sum()))
        top = int(h * 20 / 100)
        bot = h - int(h * 6 / 100)
        left = int(w * 9 / 100)
        right = w - int(w * 20 / 100)

        keep_mask = np.zeros_like(m_fan, dtype=bool)
        keep_mask[top:bot, left:right] = True
        clipped_mask = m_fan & ~keep_mask
        clipped_frac = float(clipped_mask.sum()) / float(fan_px)
        clip_rates.append(clipped_frac)
        if int((m_fan[:, right:]).sum()) > 0:
            clip_posterior_count += 1
        if int((m_fan[:top, :]).sum()) > 0:
            clip_superior_count += 1

        # Verify tight active-sector bbox covers 100% of m_fan_raw pixels directly
        bx0, by0, bx1, by1 = meta["bbox_xyxy"]  # type: ignore[misc]
        bbox_keep = np.zeros_like(m_fan, dtype=bool)
        bbox_keep[by0 : by1 + 1, bx0 : bx1 + 1] = True
        pa_clipped_frac = float((m_fan & ~bbox_keep).sum()) / float(fan_px)
        pa_clip_rates.append(pa_clipped_frac)

        ovl_diag = meta["overlay_diag"]
        cb = float(ovl_diag["crease_step_before"])
        ca = float(ovl_diag["crease_step_after"])
        if cb > 1.0:
            crease_reductions.append((cb - ca) / cb)

        if idx < stress_n:
            # 1) Orientation canonicalization test: rotate 90 deg CW -> top-mounted ERDES orientation
            rgb_top = np.rot90(rgb, k=3).copy()
            out_top = prepare_polar_acoustic_inputs(rgb_top, out_size=512, n_r=256, n_theta=128)
            sp_orig = out["s_polar"][0].reshape(-1)  # type: ignore[index]
            sp_rot = out_top["s_polar"][0].reshape(-1)  # type: ignore[index]
            cos_sim = float(np.dot(sp_orig, sp_rot) / (np.linalg.norm(sp_orig) * np.linalg.norm(sp_rot) + 1e-8))
            rot_cos_sims.append({
                "cos": cos_sim,
                "orig_orient": orient,
                "rot_orient": str(out_top["meta"]["orientation"]),  # type: ignore[index]
            })

            # 2) Peripheral yellow caliper stress test: inject two yellow crosshairs outside m_fan
            rgb_cal = rgb.copy()
            bg_ys, bg_xs = np.where((~m_fan) & (np.arange(h)[:, None] > 15) & (np.arange(h)[:, None] < h - 15))
            if len(bg_ys) > 0:
                caliper_total += 1
                pick = len(bg_ys) // 3
                cy, cx = int(bg_ys[pick]), int(bg_xs[pick])
                # Clamp crosshair inside image frame
                cx = max(8, min(w - 9, cx))
                cy = max(8, min(h - 9, cy))
                cv2.line(rgb_cal, (cx - 5, cy), (cx + 5, cy), (255, 230, 25), 2)
                cv2.line(rgb_cal, (cx, cy - 5), (cx, cy + 5), (255, 230, 25), 2)
                gray_cal, _ = de_render_console_overlays(rgb_cal)
                cone_cal = detect_sector_cone(gray_cal)
                patch_after = gray_cal[cy - 6 : cy + 7, cx - 6 : cx + 7]
                m_fan_cal = cone_cal["m_fan"]  # type: ignore[assignment]
                # Count rejected if either chrominance inpainted away or outside M_fan
                in_fan_cal = bool(m_fan_cal[cy, cx])  # type: ignore[index]
                if (not in_fan_cal) or int(patch_after.max()) < 45:
                    caliper_rejected += 1

        if (idx + 1) % 200 == 0:
            elapsed = time.perf_counter() - t_start
            print(f"[{idx + 1}/{n_total}] valid={valid_count}/{idx + 1}, elapsed={elapsed:.1f}s", flush=True)

    total_elapsed = time.perf_counter() - t_start
    rot_vals = [x["cos"] for x in rot_cos_sims]
    rot_match = sum(1 for x in rot_cos_sims if x["orig_orient"] == "left" and x["rot_orient"] == "top")

    summary = {
        "audit_scope": "splits/train.csv ONLY (splits/test.csv strictly untouched)",
        "n_train_total": n_total,
        "valid_cone_count": valid_count,
        "valid_cone_yield_pct": round(100.0 * valid_count / max(1, n_total), 3),
        "fan_area_ratio_mean": round(float(np.mean(area_ratios)), 4),
        "fan_area_ratio_min": round(float(np.min(area_ratios)), 4),
        "fan_area_ratio_max": round(float(np.max(area_ratios)), 4),
        "canonical_mask_area_ratio_mean": round(float(np.mean(canon_ratios)), 4),
        "orientation_counts": orient_counts,
        "official_crop_provenance": "Oculo-Official-Repo/src/preprocess.py CROP_PCT=(20, 6, 9, 20)",
        "clipping_metric_scope": "Measured against convex active-sector hull M_fan (not manual posterior scleral wall contours)",
        "official_crop_posterior_sector_clip_rate_pct": round(100.0 * clip_posterior_count / max(1, n_total), 2),
        "official_crop_posterior_clip_rate_pct": round(100.0 * clip_posterior_count / max(1, n_total), 2),
        "official_crop_superior_clip_rate_pct": round(100.0 * clip_superior_count / max(1, n_total), 2),
        "official_crop_clipped_fan_area_mean_pct": round(100.0 * float(np.mean(clip_rates)), 2),
        "official_crop_clipped_fan_area_max_pct": round(100.0 * float(np.max(clip_rates)), 2),
        "active_sector_crop_clipped_fan_area_pct": round(100.0 * float(np.mean(pa_clip_rates)), 4),
        "crease_step_edge_reduction_mean_pct": round(100.0 * float(np.mean(crease_reductions)), 2) if crease_reductions else None,
        "crease_samples_detected": len(crease_reductions),
        "stress_sample_n": stress_n,
        "orientation_90deg_left_to_top_accuracy_pct": round(100.0 * rot_match / max(1, stress_n), 2),
        "orientation_90deg_s_polar_cos_mean": round(float(np.mean(rot_vals)), 5),
        "orientation_90deg_s_polar_cos_min": round(float(np.min(rot_vals)), 5),
        "peripheral_caliper_rejection_pct": round(100.0 * caliper_rejected / max(1, caliper_total), 2),
        "wall_clock_total_s": round(total_elapsed, 2),
        "mean_ms_per_image_incl_io_and_stress": round(1000.0 * total_elapsed / max(1, n_total), 2),
        "flagged_anomalies_count": len(flagged_anomalies),
        "flagged_anomalies": flagged_anomalies[:20],
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
