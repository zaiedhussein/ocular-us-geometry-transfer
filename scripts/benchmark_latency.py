#!/usr/bin/env python3
"""
CUDA Inference Latency, Peak VRAM, and Standalone Preprocessing Benchmark
================================================================================
Profiles all 7 Primary-Ablation architectures (`E1_M0_Clean`..`E7_Spec5x_Tuned`) plus key
comparators (`EffNetB0_1x_Clean`, `CNXT_Q2L`) on CUDA `bfloat16`/`float16` (or CPU
fallback) across `batch=1` latency and `batch=16` throughput, plus standalone CPU
preprocessing latency over `splits/train.csv`. Never accesses `splits/test.csv`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
import timm
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def _count_params(model: torch.nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
from scripts.train_oculo_core import _assert_no_test_split, build_primary_ablation_7arm_specs  # noqa: E402
from src.polar_acoustic_net import PolarAcousticNet  # noqa: E402
from src.polar_acoustic import (  # noqa: E402
    _canonicalize_to_left,
    _crop_and_pad_square_canonical,
    _estimate_left_apex,
    de_render_console_overlays,
    detect_sector_cone,
    prepare_polar_acoustic_inputs,
)
from src.comparators import Query2LabelHead  # noqa: E402


class _Q2LWrapper(torch.nn.Module):
    def __init__(self, num_classes: int = 5):
        super().__init__()
        self.backbone = timm.create_model("convnext_tiny", pretrained=False, features_only=True)
        in_c = int(self.backbone.feature_info.channels()[-1])
        self.head = Query2LabelHead(in_channels=in_c, num_classes=num_classes, hidden_dim=192)

    def forward(self, bscan: torch.Tensor, **_) -> torch.Tensor:
        return self.head(self.backbone(bscan)[-1])


def _benchmark_preprocessing(train_csv: Path, raw_img_dir: Path, n_images: int = 50) -> Dict[str, object]:
    """Measure non-overlapping CPU I/O, polar-free M_fan, and full polar preprocessing latencies."""
    _assert_no_test_split(train_csv)
    df = pd.read_csv(train_csv)
    img_ids = [int(x) for x in df["image_id"].tolist()[:n_images]]

    t_imread, t_derender, t_cone, t_canon_resize, t_polar_only, t_full_excl_io, t_full_incl_io = (
        [], [], [], [], [], [], []
    )
    for iid in img_ids:
        p = raw_img_dir / f"{iid}.png"
        t0 = time.perf_counter()
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Missing image for preprocessing benchmark: {p}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t1 = time.perf_counter()
        gray_clean, _ = de_render_console_overlays(rgb)
        t2 = time.perf_counter()
        cone = detect_sector_cone(gray_clean)
        t3 = time.perf_counter()
        orient = str(cone["orientation"])
        m_fan_raw = cone["m_fan"]
        gray_c = _canonicalize_to_left(gray_clean, orient)
        m_fan_c = _canonicalize_to_left(m_fan_raw.astype(np.uint8), orient) > 0
        x_ap, y_ap = _estimate_left_apex(m_fan_c)
        _ = _crop_and_pad_square_canonical(gray_c, m_fan_c, x_ap, y_ap, out_size=512)
        t4 = time.perf_counter()
        _ = prepare_polar_acoustic_inputs(rgb, out_size=512, n_r=256, n_theta=128)
        t5 = time.perf_counter()

        ms_io = 1000.0 * (t1 - t0)
        ms_dr = 1000.0 * (t2 - t1)
        ms_cn = 1000.0 * (t3 - t2)
        ms_cr = 1000.0 * (t4 - t3)
        ms_full = 1000.0 * (t5 - t4)
        ms_polar_free = ms_dr + ms_cn + ms_cr
        t_imread.append(ms_io)
        t_derender.append(ms_dr)
        t_cone.append(ms_cn)
        t_canon_resize.append(ms_cr)
        t_polar_only.append(max(0.0, ms_full - ms_polar_free))
        t_full_excl_io.append(ms_full)
        t_full_incl_io.append(ms_io + ms_full)

    def _stats(arr: List[float]) -> Dict[str, float]:
        a = np.asarray(arr, dtype=np.float64)
        return {
            "mean_ms": round(float(a.mean()), 2),
            "sd_ms": round(float(a.std(ddof=1)) if len(a) > 1 else 0.0, 2),
            "p50_ms": round(float(np.percentile(a, 50)), 2),
            "p95_ms": round(float(np.percentile(a, 95)), 2),
        }

    return {
        "n_images": len(img_ids),
        "imread_rgb": _stats(t_imread),
        "de_render_console_overlays": _stats(t_derender),
        "detect_sector_cone": _stats(t_cone),
        "canonicalize_crop_resize_512": _stats(t_canon_resize),
        "polar_unwrap_extra_over_mfan": _stats(t_polar_only),
        "prepare_polar_acoustic_inputs_end_to_end": _stats(t_full_excl_io),
        "total_cpu_incl_imread_and_polar": _stats(t_full_incl_io),
    }


def _profile_model(
    name: str,
    builder: Callable[[], torch.nn.Module],
    mult: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    warmup: int,
    iters: int,
) -> Dict[str, object]:
    use_amp = device.type == "cuda"
    model = builder().to(device=device).eval()
    if use_amp:
        model = model.to(memory_format=torch.channels_last)
    tot_p, trn_p = _count_params(model)

    def _make_inputs(bsz: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        x = torch.randn(bsz, 3, 512, 512, device=device)
        if use_amp:
            x = x.contiguous(memory_format=torch.channels_last)
        kw = {
            "s_polar": torch.randn(bsz, 3, 256, 128, device=device),
            "polar_coords": torch.zeros(bsz, 4, 512, 512, device=device),
            "c2p_grid": torch.zeros(bsz, 512, 512, 2, device=device),
            "m_fan": torch.ones(bsz, 1, 512, 512, device=device),
        }
        return x, kw

    def _measure_bs(bsz: int, n_w: int, n_it: int) -> Dict[str, float]:
        x, kw = _make_inputs(bsz)
        if use_amp:
            torch.cuda.reset_peak_memory_stats(device)
        times_ms: List[float] = []
        with torch.no_grad():
            for _ in range(n_w):
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                    _ = model(x, **kw)
            if use_amp:
                torch.cuda.synchronize(device)
            for _ in range(n_it):
                t0 = time.perf_counter()
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                    _ = model(x, **kw)
                if use_amp:
                    torch.cuda.synchronize(device)
                times_ms.append(1000.0 * (time.perf_counter() - t0))
        peak_mb = round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2), 2) if use_amp else 0.0
        arr = np.asarray(times_ms, dtype=np.float64)
        mean_ms = float(arr.mean())
        eff_mean = mean_ms * float(mult)
        return {
            "single_forward_mean_ms": round(mean_ms, 3),
            "single_forward_sd_ms": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 3),
            "single_forward_p50_ms": round(float(np.percentile(arr, 50)), 3),
            "single_forward_p95_ms": round(float(np.percentile(arr, 95)), 3),
            "effective_mean_ms": round(eff_mean, 3),
            "ms_per_image": round(eff_mean / float(bsz), 3),
            "imgs_per_sec": round((float(bsz) * 1000.0) / max(eff_mean, 1e-6), 2),
            "peak_vram_mb": peak_mb,
        }

    bs1 = _measure_bs(1, warmup, iters)
    bs16 = _measure_bs(16, max(5, warmup // 2), max(15, iters // 2))
    del model
    if use_amp:
        torch.cuda.empty_cache()

    return {
        "trunk_multiplier": int(mult),
        "single_model_params": tot_p,
        "effective_inference_params": tot_p * int(mult),
        "trainable_params_per_model": trn_p,
        "batch_1": bs1,
        "batch_16": bs16,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark CUDA inference & CPU preprocessing latency (m3)")
    parser.add_argument("--train-csv", type=str, default=str(ROOT / "splits" / "train.csv"))
    parser.add_argument("--raw-img-dir", type=str, default=str(ROOT / "data" / "raw_hf" / "images"))
    parser.add_argument("--out-json", type=str, default=str(ROOT / "outputs/primary_ablation" / "cuda_complexity_benchmark.json"))
    parser.add_argument("--n-preproc", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=60)
    args = parser.parse_args()

    _assert_no_test_split(args.train_csv, args.out_json)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = (
        torch.bfloat16
        if (device.type == "cuda" and torch.cuda.is_bf16_supported())
        else torch.float16
    )

    specs: List[Tuple[str, Callable[[], torch.nn.Module], int]] = []
    for sp in build_primary_ablation_7arm_specs():
        tag = str(sp["arm_tag"])
        mult = 5 if sp["mode"] == "specialist" else 1
        builder = sp["builder"]  # type: ignore[assignment]
        specs.append((tag, (lambda b=builder: b(pretrained=False)), mult))
    specs.extend([
        (
            "EffNetB0_1x_Clean",
            lambda: PolarAcousticNet("efficientnet_b0", 5, "joint", pretrained=False, use_pc_arp=False, use_az_q=False, use_safe_oof=False),
            1,
        ),
        ("CNXT_Q2L_512", lambda: _Q2LWrapper(num_classes=5), 1),
    ])

    models_report = {}
    for tag, fn, mult in specs:
        models_report[tag] = _profile_model(
            tag, fn, mult, device=device, amp_dtype=amp_dtype,
            warmup=args.warmup if device.type == "cuda" else 2,
            iters=args.iters if device.type == "cuda" else 5,
        )
        b1 = models_report[tag]["batch_1"]
        b16 = models_report[tag]["batch_16"]
        print(
            f"[BENCH {tag}] params={models_report[tag]['effective_inference_params']:,} | "
            f"bs1={b1['effective_mean_ms']}ms | bs16={b16['ms_per_image']}ms/img "
            f"({b16['imgs_per_sec']} img/s, peak={b16['peak_vram_mb']}MB)",
            flush=True,
        )

    preproc_report = _benchmark_preprocessing(Path(args.train_csv), Path(args.raw_img_dir), n_images=args.n_preproc)
    payload = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "device_type": device.type,
        "amp_dtype": str(amp_dtype) if device.type == "cuda" else "float32",
        "cpu_preprocessing_ms": preproc_report,
        "models": models_report,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote CUDA & preprocessing complexity benchmark -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
