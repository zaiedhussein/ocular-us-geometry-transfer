# Evaluation Protocol Specification

**Frozen at commit:** 0000000000000000000000000000000000000000

All 11 prespecified models (E1--E7, ConvNeXt-ASL, ConvNeXt-Q2L, Legacy EffNet-1x, Legacy EffNet-5x) and 2 exploratory cross-scanner controls (C-HFlip, C-EffMfan) are trained, duplicate-clustered 3-fold out-of-fold Platt calibrated, and threshold-locked exclusively on `splits/train.csv` (N = 1,222), with checkpoint selection on `splits/val.csv` (N = 163), sealed internal testing on `splits/test.csv` (N = 245), and zero-shot external validation on all 5,381 ERDES linear-array video clips.
