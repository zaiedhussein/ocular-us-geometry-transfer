#!/usr/bin/env python3
"""
Unit & End-to-End Synthetic Smoke Tests for Benchmark Suite Pipeline.
Strictly operates on synthetic `tmp_path` fixtures — never opens `splits/test.csv` or `data.csv`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.analyze_internal_eval import (  # noqa: E402
    compute_confusion_2x2,
    compute_dca,
    fast_auroc_1d,
    saerens_em_prior_shift,
)
from scripts.analyze_internal_eval import main as analyze_benchmark_main  # noqa: E402
from scripts.train_oculo_core import InMemoryPAStore  # noqa: E402
from scripts.train_benchmark_suite import (  # noqa: E402
    PHASE_A_CALIBRATOR_SHA256,
    verify_prereg_before_confirmatory,
)
from scripts.train_benchmark_suite import main as run_benchmark_main  # noqa: E402
from src.calibration_and_stress import CrossFittedCalibrator  # noqa: E402
from src.polar_acoustic_net import TARGET_5_COLS  # noqa: E402


def _make_synthetic_bscan(seed: int, size: int = 128, rd_pos: bool = False) -> np.ndarray:
    """Create a synthetic ultrasound sector image inside uint8 RGB."""
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), dtype=np.uint8)
    yy, xx = np.mgrid[0:size, 0:size]
    cx, cy = size // 2, int(0.12 * size)
    r = np.hypot(xx - cx, yy - cy)
    ang = np.abs(np.arctan2(xx - cx, yy - cy))
    sector = (r >= int(0.12 * size)) & (r <= int(0.84 * size)) & (ang <= 0.62)
    speckle = np.clip(55 + 25 * rng.standard_normal((size, size)), 10, 190).astype(np.uint8)
    for c in range(3):
        img[:, :, c] = np.where(sector, speckle, 0)
    if rd_pos:
        cv2.ellipse(img, (cx, int(0.68 * size)), (int(0.16 * size), 4), 10, 0, 360, (220, 220, 220), 2)
    return img


def _write_synthetic_video(path: Path, frames: list[np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    vw = cv2.VideoWriter(str(path), fourcc, 5.0, (w, h))
    assert vw.isOpened(), f"VideoWriter failed for {path}"
    for fr in frames:
        vw.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    vw.release()


def test_prereg_firewall_and_calibrator_hash(tmp_path: Path) -> None:
    cal_p = tmp_path / "frozen_cal.json"
    cal_p.write_text('{"E1_M0_Clean": {}}', encoding="utf-8")
    prereg_p = tmp_path / "prereg.md"
    prereg_p.write_text("# Pre-reg\n\n**Frozen at commit:** <pending>\n", encoding="utf-8")

    # Fails without valid 40-hex stamp
    with pytest.raises(PermissionError):
        verify_prereg_before_confirmatory(prereg_p, cal_p, allow_synthetic_smoke=False)

    # Valid stamp still fails if calibrator digest mismatches
    prereg_p.write_text("# Pre-reg\n\n**Frozen at commit:** " + ("a" * 40) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        verify_prereg_before_confirmatory(prereg_p, cal_p, allow_synthetic_smoke=False)

    # Synthetic smoke flag bypasses lock explicitly for isolated tests
    verify_prereg_before_confirmatory(prereg_p, cal_p, allow_synthetic_smoke=True)
    assert len(PHASE_A_CALIBRATOR_SHA256) == 64


def test_pa_store_blocks_test_csv_by_default_and_allows_confirmatory_override(tmp_path: Path) -> None:
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    cv2.imwrite(str(img_dir / "101.png"), cv2.cvtColor(_make_synthetic_bscan(101), cv2.COLOR_RGB2BGR))
    df = pd.DataFrame([{**{"image_id": 101}, **{c: 0 for c in TARGET_5_COLS}}])
    test_csv = tmp_path / "test.csv"
    df.to_csv(test_csv, index=False)

    with pytest.raises(PermissionError):
        InMemoryPAStore(test_csv, img_dir, out_size=64, include_polar=False, workers=1)

    store = InMemoryPAStore(
        test_csv, img_dir, out_size=64, include_polar=False, workers=1, allow_confirmatory_test=True
    )
    assert len(store) == 1


def test_saerens_em_dca_and_confusion_invariants() -> None:
    rng = np.random.default_rng(7)
    # Generate genuinely source-calibrated probabilities at pi_source = 0.20 from Bayes log-likelihood ratio
    pi_source = 0.20
    n_pos, n_neg = 65, 35
    y_true = np.r_[np.ones(n_pos), np.zeros(n_neg)]
    log_lr = np.r_[rng.normal(2.2, 0.8, n_pos), rng.normal(-2.2, 0.8, n_neg)]
    logit_src = log_lr + np.log(pi_source / (1.0 - pi_source))
    p_src = 1.0 / (1.0 + np.exp(-logit_src))
    p_em, pi_est, n_it = saerens_em_prior_shift(p_src, pi_source=pi_source, max_iter=200, tol=1e-7)
    assert n_it >= 1
    assert abs(pi_est - 0.65) < 0.08
    assert np.all((p_em >= 0.0) & (p_em <= 1.0))

    # DCA limit checks: at pt=0, net benefit equals prevalence and treat-none == 0
    dca_0 = compute_dca(p_em, y_true, pt_grid=[0.0, 0.25, 0.50])
    assert abs(dca_0[0]["net_benefit_model"] - 0.65) < 1e-5
    assert abs(dca_0[0]["net_benefit_treat_all"] - 0.65) < 1e-5
    assert dca_0[0]["net_benefit_treat_none"] == 0.0
    assert abs(fast_auroc_1d(y_true, p_em) - 1.0) < 0.05

    c2 = compute_confusion_2x2(np.tile(p_em[:, None], (1, 5)), np.tile(y_true[:, None], (1, 5)), np.full(5, 0.5))
    assert c2["RD"]["tp"] + c2["RD"]["fn"] == 65
    assert c2["RD"]["tn"] + c2["RD"]["fp"] == 35


def test_benchmark_end_to_end_synthetic_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw_dir = tmp_path / "images"
    raw_dir.mkdir()
    rng = np.random.default_rng(42)

    def _build_split(name: str, n: int, start_id: int, copy_from_id: int | None = None) -> Path:
        rows = []
        for i in range(n):
            iid = start_id + i
            rd = (i % 3 == 0)
            if copy_from_id is not None and i == n - 1:
                src_p = raw_dir / f"{copy_from_id}.png"
                (raw_dir / f"{iid}.png").write_bytes(src_p.read_bytes())
            else:
                rgb = _make_synthetic_bscan(iid, size=128, rd_pos=rd)
                cv2.imwrite(str(raw_dir / f"{iid}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            lbl = [int(rng.random() < 0.3) for _ in range(5)]
            lbl[3] = int(rd)
            rows.append({**{"image_id": iid}, **{c: lbl[k] for k, c in enumerate(TARGET_5_COLS)}})
        p = tmp_path / name
        pd.DataFrame(rows).to_csv(p, index=False)
        return p

    train_csv = _build_split("train.csv", n=10, start_id=1)
    val_csv = _build_split("val.csv", n=6, start_id=100)
    test_csv = _build_split("test.csv", n=6, start_id=200, copy_from_id=1)

    # Build frozen calibrator JSON for E1_M0_Clean, E3_M2_AZQ, E7_Spec5x_Tuned
    cal_blob = {}
    y_dummy = np.array([[i % 2 for _ in range(5)] for i in range(10)], dtype=np.float32)
    l_dummy = np.where(y_dummy > 0.5, 0.8, -0.8).astype(np.float32)
    for arm in ("E1_M0_Clean", "E3_M2_AZQ", "E7_Spec5x_Tuned"):
        cal = CrossFittedCalibrator().fit_oof(l_dummy, y_dummy)
        cal_blob[arm] = cal.to_frozen_dict()
    cal_json = tmp_path / "frozen_cals.json"
    cal_json.write_text(json.dumps(cal_blob), encoding="utf-8")

    # Synthetic ERDES video clips (6 videos: 3 Non-RD/PVD, 3 RD)
    erdes_dir = tmp_path / "erdes"
    (erdes_dir / "splits" / "non_rd_vs_rd").mkdir(parents=True)
    (erdes_dir / "splits" / "pvd_vs_rd").mkdir(parents=True)
    nonrd_rows, pvd_rows = [], []
    for i in range(6):
        is_rd = i >= 3
        rel = f"clip_{i}.avi"
        frames = [_make_synthetic_bscan(1000 + i * 10 + f, size=128, rd_pos=is_rd) for f in range(6)]
        _write_synthetic_video(erdes_dir / rel, frames)
        nonrd_rows.append({"path": rel, "label": int(is_rd)})
        if i >= 1:
            pvd_rows.append({"path": rel, "label": int(is_rd)})
    pd.DataFrame(nonrd_rows).to_csv(erdes_dir / "splits" / "non_rd_vs_rd" / "test.csv", index=False)
    pd.DataFrame(pvd_rows).to_csv(erdes_dir / "splits" / "pvd_vs_rd" / "test.csv", index=False)

    out_dir = tmp_path / "out_benchmark"
    backup_dir = tmp_path / "backup_benchmark"
    prereg_md = tmp_path / "prereg.md"
    prereg_md.write_text("# Smoke Prereg\n", encoding="utf-8")

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_benchmark_confirmatory_colab.py",
            "--train-csv", str(train_csv),
            "--val-csv", str(val_csv),
            "--test-csv", str(test_csv),
            "--raw-img-dir", str(raw_dir),
            "--erdes-dir", str(erdes_dir),
            "--cache-dir", str(tmp_path / "cache"),
            "--calibrators-json", str(cal_json),
            "--prereg-md", str(prereg_md),
            "--out-dir", str(out_dir),
            "--backup-dir", str(backup_dir),
            "--arms", "E1_M0_Clean", "E3_M2_AZQ", "E7_Spec5x_Tuned", "FM_USFM",
            "--seeds", "0",
            "--epochs", "1",
            "--batch-size", "4",
            "--out-size", "128",
            "--n-boot-pert", "50",
            "--precache-workers", "1",
            "--no-pretrained",
            "--allow-synthetic-smoke",
        ],
    )
    run_benchmark_main()

    # Check exact dedup mask caught duplicate copy_from_id=1 on final test row
    z_e3 = np.load(out_dir / "checkpoints" / "E3_M2_AZQ_seed0_test_preds.npz")
    assert z_e3["exact_dedup_mask"].tolist() == [True, True, True, True, True, False]
    assert (backup_dir / "checkpoints" / "E3_M2_AZQ_seed0_test_preds.npz").exists()

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "analyze_benchmark_confirmatory.py",
            "--exp-dir", str(out_dir),
            "--calibrators-json", str(cal_json),
            "--train-csv", str(train_csv),
            "--n-boot", "200",
            "--boot-seed", "20261117",
        ],
    )
    analyze_benchmark_main()

    summary = json.loads((out_dir / "benchmark_confirmatory_summary.json").read_text(encoding="utf-8"))
    assert "E1_M0_Clean" in summary["arms"]
    assert "E3_M2_AZQ" in summary["arms"]
    assert "E7_Spec5x_Tuned" in summary["arms"]
    assert summary["blocked_foundation_arms"]["FM_USFM"]["status"] == "REALITY_GATE_BLOCKED"
    assert "confusion_2x2_tau_f1" in summary["arms"]["E3_M2_AZQ"]["oculo_subsets"]["official"]
    assert len(summary["arms"]["E3_M2_AZQ"]["dca"]["rd_official"]) == 16
    assert "non_rd_vs_rd" in summary["arms"]["E3_M2_AZQ"]["erdes"]
    assert summary["family_a_oculo_holm"][0]["macro_f1"]["p_holm"] <= 1.0
    assert len(summary["family_b_erdes_clip_holm"]) == 4
    assert (out_dir / "benchmark_confirmatory_comparison_table.csv").exists()


def test_chunked_erdes_disk_streaming(tmp_path: Path) -> None:
    from scripts.train_benchmark_suite import _eval_model_on_erdes, prepare_erdes_bundle
    from src.polar_acoustic_net import PolarAcousticNet

    erdes_dir = tmp_path / "erdes_chunked"
    (erdes_dir / "splits" / "non_rd_vs_rd").mkdir(parents=True)
    (erdes_dir / "splits" / "pvd_vs_rd").mkdir(parents=True)
    rows = []
    for i in range(4):
        rel = f"clip_{i}.avi"
        frames = [_make_synthetic_bscan(500 + i * 10 + f, size=64, rd_pos=(i >= 2)) for f in range(12)]
        _write_synthetic_video(erdes_dir / rel, frames)
        rows.append({"path": rel, "label": int(i >= 2)})
    pd.DataFrame(rows).to_csv(erdes_dir / "splits" / "non_rd_vs_rd" / "test.csv", index=False)
    pd.DataFrame(rows[1:]).to_csv(erdes_dir / "splits" / "pvd_vs_rd" / "test.csv", index=False)

    cache_dir = tmp_path / "erdes_cache"
    b1 = prepare_erdes_bundle(erdes_dir, cache_dir=cache_dir, out_size=64, workers=1, chunk_size=2)
    assert len(b1["chunk_files"]) == 2
    assert (cache_dir / "chunk_000.npz").exists()
    assert (cache_dir / "chunk_001.npz").exists()
    assert int(b1["n_total_frames"]) == 20

    # Reuse path returns identical clip slices & paths without rebuilding
    b2 = prepare_erdes_bundle(erdes_dir, cache_dir=cache_dir, out_size=64, workers=1, chunk_size=2)
    assert b2["ordered_paths"].tolist() == b1["ordered_paths"].tolist()
    assert np.array_equal(b2["clip_slices"], b1["clip_slices"])

    m = PolarAcousticNet("convnext_tiny", 5, "joint", pretrained=False, use_pc_arp=False, use_az_q=False, use_safe_oof=False)
    logits = _eval_model_on_erdes(m, b2, torch.device("cpu"), batch_size=3, is_legacy=False)
    assert logits.shape == (20, 5)
    assert np.isfinite(logits).all()
