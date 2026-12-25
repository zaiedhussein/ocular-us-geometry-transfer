# Active-Sector Restoration and Cross-Scanner Generalization in Ocular Ultrasonography

Official PyTorch implementation, deterministic B-scan preprocessing operators, multi-seed neural architectures, out-of-fold Platt calibration routines, unit tests, and cross-scanner biostatistics code accompanying:

> **Anatomical Inductive Biases Under Domain Shift: Active-Sector Restoration and Cross-Scanner Generalization in Ocular Ultrasonography**  
> Khalid W. Tearo, Zaied Alhaj, Nabil Alrajeh, and Ahmad Abanomy  
> King Saud University, Riyadh, Saudi Arabia

## Overview

This repository implements:

1. **Deterministic input hygiene and active-sector framing (`src/polar_acoustic.py`):** Closed-form chromatic overlay unmixing, Fast Marching Telea inpainting, anisotropic vertical-weighted Jacobi crease relaxation, convex active-sector isolation (`M_fan`), fan-sector apex estimation, and rectangular linear-array coordinate mapping (`linear_top_rect`).
2. **Controlled architectural ablation ladder (`src/polar_acoustic_net.py`, `src/comparators.py`):** Spatial masked pooling (`E1`), polar-coordinate acoustic ray pyramid fusion (`E2`), multi-scale radial anatomical zone queries (`E3`), out-of-fold cross-label routing (`E4`, `E6`), warmup-guarded asynchronous EMA head consolidation (`E5`, `E6`), five-specialist reference (`E7`), contextual comparators (ConvNeXt-ASL, ConvNeXt-Q2L, Legacy EffNet-1x/5x), and exploratory cross-scanner controls (`C-HFlip`, `C-EffMfan`).
3. **Out-of-fold calibration and biostatistics (`src/calibration_and_stress.py`, `scripts/compute_biostatistics.py`):** Duplicate-clustered 3-fold OOF Platt calibration, two-stage hierarchical seed-by-clip bootstrap inference (`B = 5,000`), no-skill Brier skill scores, weak logistic calibration diagnostics, four-subtype macular stratification, fixed-specificity recalibration, and internal plus external Decision Curve Analysis.

## Repository Structure

```text
ocular-us-geometry-transfer/
├── src/
│   ├── polar_acoustic.py            # Overlay restoration, M_fan, sector/linear orientation, polar & linear maps
│   ├── polar_acoustic_net.py        # PolarAcousticNet (E1-E7), PC-ARP, AZ-Q, OOF routing, Async EMA
│   ├── oof_safe_trainer.py          # Duplicate-clustered 3-fold OOF donor & routing loss routines
│   ├── comparators.py               # ConvNeXt-ASL and ConvNeXt-Query2Label comparators
│   ├── calibration_and_stress.py    # Regularized OOF Platt calibration & two-tier stress tests
│   ├── losses.py                    # Asymmetric Loss (ASL) utilities
│   └── foundation_models.py         # Optional USFM/VisionFM/OpenUS encoder loaders
├── scripts/
│   ├── audit_sector_geometry.py     # Active-sector vs. static fixed-crop truncation audit
│   ├── run_erdes_multigeometry.py   # Multi-seed Oculo training + 5,381-clip ERDES multi-geometry runner
│   ├── compute_biostatistics.py     # Canonical evaluation ledger (hierarchical bootstrap, BSS, DCA, macular)
│   ├── benchmark_latency.py         # Non-overlapping CPU preprocessing & CUDA latency benchmark
│   ├── build_figures_and_tables.py  # Figure and LaTeX table builder from locked JSON ledgers
│   ├── train_oculo_core.py          # Core Oculo training, dataset caching, and OOF utilities
│   ├── train_benchmark_suite.py     # 11-arm prespecified benchmark runner
│   ├── train_exploratory_controls.py# 3-seed exploratory cross-scanner control runner
│   └── analyze_internal_eval.py     # Internal Oculo paired bootstrap & Holm evaluation
├── tests/
│   ├── test_geometry.py             # Overlay restoration, active-sector, and linear-probe geometry tests
│   ├── test_models.py               # Zero-init parity, shapes, gradients, and bfloat16 tests
│   ├── test_calibration_oof.py      # OOF non-leakage & calibration tests
│   └── test_pipeline.py             # End-to-end training/inference contract tests
├── splits/                          # Official Oculo train / val / test manifests (1,222 / 163 / 245)
├── configs/                         # Locked 3-fold OOF Platt calibrators, thresholds, and protocol spec
└── results/                         # Locked JSON evaluation ledgers and hardware benchmarks
```

## Public Datasets

Clinical scans and videos are not redistributed here and must be downloaded from their official sources:

1. **Oculo** (`N = 1,630` ophthalmic B-scan exports, Appasamy Marvel II 12 MHz): https://sri-kanchi-kamakoti-medical-trust.github.io/Oculo/ (Kumari et al., *MICCAI 2026*, LNCS 16895, pp. 205-215).
2. **ERDES** (`N = 5,381` emergency linear-array POCUS video clips, 5-12 MHz): https://osupcvlab.github.io/ERDES/ and Zenodo record `18644370` (https://doi.org/10.5281/zenodo.18644370; Ozkut et al., *Scientific Data* 2026).

## Installation and Verification

```bash
pip install -r requirements.txt
pytest tests/ -v
```

### Fast CPU End-to-End Smoke Test (< 2 min)

```bash
python scripts/run_erdes_multigeometry.py --smoke --cleanup-mode-cache
```

### Full Multi-Geometry Reproduction (NVIDIA L4 / A100 GPU)

```bash
# 1. Train Oculo ensembles and export locked OOF-calibrated internal predictions
python scripts/run_erdes_multigeometry.py \
  --raw-img-dir /path/to/oculo/images \
  --erdes-dir /path/to/erdes \
  --arms all --phase train_only

# 2. Evaluate all 5,381 ERDES clips across auto_sector, linear_top, and linear_top_rect
python scripts/run_erdes_multigeometry.py \
  --raw-img-dir /path/to/oculo/images \
  --erdes-dir /path/to/erdes \
  --arms all --phase eval_erdes --full-5381 --run-15frame-sensitivity --cleanup-mode-cache

# 3. Compute canonical biostatistics ledger (hierarchical seed x clip bootstrap, BSS, DCA, macular status)
python scripts/compute_biostatistics.py \
  --mode multigeometry --eval-dir outputs/erdes_multigeometry --n-boot 5000
```

### Pretrained Checkpoints

Because the 39 half-precision (`fp16`) PyTorch checkpoints across the nine core ensembles total ~2.0 GB, weight archives are distributed separately via release assets / Zenodo rather than stored inside Git history. Place downloaded `*_fp16.pt` files in `checkpoints/` and run `scripts/run_erdes_multigeometry.py --ckpt-search-dirs checkpoints` for direct inference without retraining.

## License

Released under the MIT License (see [LICENSE](LICENSE)).
