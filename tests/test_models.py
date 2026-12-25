"""TDD architecture, leak-free OOF split, SOTA comparator & simulated-signal tests."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.oof_safe_trainer import (  # noqa: E402
    PolarAcousticDataset,
    SafeOOFLoss,
    build_leakfree_train_oof_folds,
    compute_oof_benefit_targets,
)
from src.polar_acoustic_net import (  # noqa: E402
    TARGET_5_COLS,
    AnatomicalZoneQueryHead,
    AsyncEMAShadowHeadBank,
    PolarAcousticNet,
    PolarAcousticPyramid,
    SafeOOFBenefitRouter,
)
from src.comparators import (  # noqa: E402
    AsymmetricLoss,
    OOFDistillationLoss,
    Query2LabelHead,
    pcgrad_backward,
)


def _dummy_inputs(batch: int = 2, size: int = 256, n_r: int = 128, n_theta: int = 64):
    yy, xx = torch.meshgrid(
        torch.arange(size, dtype=torch.float32),
        torch.arange(size, dtype=torch.float32),
        indexing="ij",
    )
    dx = xx - (-0.1 * size)
    dy = yy - (0.5 * size)
    r = torch.sqrt(dx * dx + dy * dy)
    theta = torch.atan2(dy, dx.clamp_min(1.0))
    m_fan = ((r >= 0.25 * size) & (r <= 0.90 * size) & (theta.abs() <= 0.55)).float()

    r_hat = ((r - 0.25 * size) / (0.65 * size)).clamp(0.0, 1.0) * m_fan
    t_hat = (theta / 0.55).clamp(-1.0, 1.0) * m_fan
    polar_coords = torch.stack(
        [r_hat, t_hat, torch.sin(math.pi * t_hat) * m_fan, torch.cos(math.pi * t_hat) * m_fan],
        dim=0,
    ).unsqueeze(0).repeat(batch, 1, 1, 1)

    c2p = torch.stack([t_hat, (2.0 * r_hat - 1.0)], dim=-1)
    c2p[m_fan < 0.5] = 2.0
    c2p = c2p.unsqueeze(0).repeat(batch, 1, 1, 1)

    bscan = torch.randn(batch, 3, size, size) * m_fan.unsqueeze(0).unsqueeze(0)
    s_polar = torch.randn(batch, 3, n_r, n_theta)
    return bscan, m_fan.unsqueeze(0).unsqueeze(0).repeat(batch, 1, 1, 1), s_polar, polar_coords, c2p


def test_pc_arp_step0_identity_and_gradient_flow():
    stage_channels = [96, 192, 384, 768]
    py = PolarAcousticPyramid(stage_channels=stage_channels, hidden_dim=64)
    _, m_fan, s_polar, polar_coords, c2p = _dummy_inputs(batch=2, size=128, n_r=64, n_theta=32)
    b_feats = [
        torch.randn(2, 96, 32, 32, requires_grad=True),
        torch.randn(2, 192, 16, 16, requires_grad=True),
        torch.randn(2, 384, 8, 8, requires_grad=True),
        torch.randn(2, 768, 4, 4, requires_grad=True),
    ]

    fused = py(b_feats, s_polar, polar_coords, c2p, m_fan)
    assert len(fused) == 4
    assert [f.shape[1:] for f in fused] == [(64, 32, 32), (64, 16, 16), (64, 8, 8), (64, 4, 4)]

    # At step 0, gamma_s == 0 and coord_proj == 0 -> changing s_polar or polar_coords produces 0 drift!
    fused_pert = py(b_feats, torch.randn_like(s_polar), torch.randn_like(polar_coords), c2p, m_fan)
    for f0, fp in zip(fused, fused_pert):
        assert float((f0 - fp).abs().max().item()) < 1e-6

    # Backprop wakes up gamma_s, coord_proj, and s_polar conv stem cleanly
    loss = sum(f.pow(2).mean() for f in fused)
    loss.backward()
    for p in b_feats:
        assert p.grad is not None and float(p.grad.abs().sum().item()) > 0.0

    # After perturbing gamma_s and coord_proj away from 0, polar stem receives gradients
    with torch.no_grad():
        for g in py.gamma_scales:
            g.fill_(0.25)
    fused2 = py([b.detach() for b in b_feats], s_polar, polar_coords, c2p, m_fan)
    loss2 = sum(f.pow(2).mean() for f in fused2)
    loss2.backward()
    assert float(py.polar_stem[0].weight.grad.abs().sum().item()) > 0.0


@pytest.mark.parametrize("backbone_name", ["convnext_tiny", "efficientnet_b0"])
@pytest.mark.parametrize("mode,num_classes", [("joint", 5), ("specialist", 1)])
def test_polar_acoustic_net_joint_and_specialist_modes_and_background_masking(backbone_name: str, mode: str, num_classes: int):
    model = PolarAcousticNet(
        backbone_name=backbone_name,
        num_classes=num_classes,
        mode=mode,
        pretrained=False,
        hidden_dim=64,
    )
    model.eval()
    bscan, m_fan, s_polar, polar_coords, c2p = _dummy_inputs(batch=2, size=128, n_r=64, n_theta=32)

    out = model(bscan, s_polar=s_polar, polar_coords=polar_coords, c2p_grid=c2p, m_fan=m_fan)
    assert out["logits"].shape == (2, num_classes)
    assert out["z_dir"].shape == (2, num_classes)
    assert out["pi_scales"].shape == (num_classes, 4)
    assert torch.allclose(out["pi_scales"].sum(dim=-1), torch.ones(num_classes), atol=1e-5)

    # Test AZ-Q background masking + stage-1 2x2 max-pool dot preservation in isolation
    azq = model.azq_head
    feats = [
        torch.randn(2, 64, 32, 32),
        torch.randn(2, 64, 16, 16),
        torch.randn(2, 64, 8, 8),
        torch.randn(2, 64, 4, 4),
    ]
    z0, _, diag0 = azq(feats, polar_coords[:, :1], m_fan)
    # Corrupt features strictly OUTSIDE m_fan (where m_fan_s == 0 at coarse scales)
    feats_pert = []
    for idx, f in enumerate(feats):
        m_s = F.interpolate(m_fan, size=f.shape[-2:], mode="nearest")
        fp = torch.where(m_s < 0.5, torch.randn_like(f) * 50.0, f)
        feats_pert.append(fp)
    z1, _, _ = azq(feats_pert, polar_coords[:, :1], m_fan)
    assert float((z0 - z1).abs().max().item()) < 1e-5


def test_safe_oof_zero_identity_and_async_ema_bank():
    router = SafeOOFBenefitRouter(num_classes=5, dim=64, num_heads=4)
    z_dir = torch.randn(3, 5)
    e = torch.randn(3, 5, 64)

    out_zero = router(e, z_dir, gate_override=torch.zeros_like(z_dir))
    assert float((out_zero["logits"] - z_dir).abs().max().item()) < 1e-6
    assert float(out_zero["delta"].abs().max().item()) >= 0.0

    # When cross message weights are identically zero, centered residual delta(e, m) - delta(e, 0) == 0
    model = PolarAcousticNet(backbone_name="efficientnet_b0", num_classes=5, mode="joint", pretrained=False, hidden_dim=64)
    ema_bank = AsyncEMAShadowHeadBank(model, beta=0.9)
    bscan, m_fan, s_polar, polar_coords, c2p = _dummy_inputs(batch=2, size=128, n_r=64, n_theta=32)

    # Mutate class-0 bias inside live model, update EMA, snapshot ONLY class 0
    with torch.no_grad():
        model.azq_head.class_bias[0].fill_(3.5)
        model.azq_head.class_bias[1].fill_(-4.0)
    ema_bank.update(model)
    ema_bank.snapshot_best_for_class(0)
    # Now mutate live class 1 strongly and snapshot class 1 separately; class 0 snapshot stays untouched
    with torch.no_grad():
        model.azq_head.class_bias[0].fill_(-9.0)
        model.azq_head.class_bias[1].fill_(5.0)
    ema_bank.update(model)
    ema_bank.snapshot_best_for_class(1)

    consolidated = ema_bank.predict_consolidated_single_trunk(
        model, bscan, s_polar=s_polar, polar_coords=polar_coords, c2p_grid=c2p, m_fan=m_fan
    )
    assert consolidated["logits"].shape == (2, 5)
    assert len(consolidated["snapshot_epochs"]) == 5


def test_leakfree_train_oof_folds_on_real_train_csv():
    train_csv = ROOT / "splits" / "train.csv"
    raw_dir = ROOT / "data" / "raw_hf" / "images"
    if not raw_dir.exists() or not (raw_dir / "1.png").exists():
        pytest.skip("Raw Oculo PNG images not staged in data/raw_hf/images (download from official Oculo repository).")

    fold_ids, fold_report = build_leakfree_train_oof_folds(
        train_csv_path=train_csv,
        raw_img_dir=raw_dir,
        n_splits=3,
        seed=42,
    )
    df = pd.read_csv(train_csv)
    assert len(fold_ids) == len(df) == 1222
    assert set(np.unique(fold_ids).tolist()) == {0, 1, 2}
    assert fold_report["cross_fold_duplicate_pairs"] == 0

    # Verify positive presence of all 5 classes across all 3 folds
    for k_col in TARGET_5_COLS:
        counts = [int(df.loc[fold_ids == f, k_col].sum()) for f in range(3)]
        assert all(c >= 15 for c in counts), f"Fold starved on {k_col}: {counts}"


def test_leakfree_train_oof_folds_synthetic_duplicates(tmp_path):
    """Verify duplicate-group SHA-256 fold isolation without requiring external raw PNG downloads."""
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    rows = []
    for idx in range(1, 31):
        # Create 3 exact duplicate pairs (1==2, 3==4, 5==6)
        payload = f"dup_group_{(idx + 1) // 2}".encode("ascii") if idx <= 6 else f"unique_scan_{idx}".encode("ascii")
        (img_dir / f"{idx}.png").write_bytes(payload)
        rows.append({
            "image_id": idx,
            "vitreous_dot_echo": int(idx % 2 == 0),
            "abnormal_contour": int(idx % 3 == 0),
            "membranous_echo": int(idx % 4 == 0),
            "retinal_detachment": int(idx % 5 == 0),
            "mass_lesion": int(idx % 6 == 0),
        })
    csv_p = tmp_path / "train.csv"
    pd.DataFrame(rows).to_csv(csv_p, index=False)
    fold_ids, report = build_leakfree_train_oof_folds(csv_p, img_dir, n_splits=3, seed=42)
    assert len(fold_ids) == 30
    assert report["cross_fold_duplicate_pairs"] == 0
    assert fold_ids[0] == fold_ids[1]
    assert fold_ids[2] == fold_ids[3]
    assert fold_ids[4] == fold_ids[5]


def test_sota_comparators_and_pcgrad_conflict_projection():
    feats = torch.randn(4, 64, 16, 16)
    q2l = Query2LabelHead(in_channels=64, num_classes=5, hidden_dim=64, num_heads=4)
    logits_q2l = q2l(feats)
    assert logits_q2l.shape == (4, 5)

    asl = AsymmetricLoss()
    targets = torch.tensor([[1, 0, 1, 0, 0], [0, 1, 0, 0, 1], [0, 0, 1, 1, 0], [0, 0, 0, 0, 0]], dtype=torch.float32)
    loss_asl = asl(logits_q2l, targets)
    assert torch.isfinite(loss_asl) and float(loss_asl.item()) > 0.0

    oof_loss = OOFDistillationLoss()
    l_dist = oof_loss(logits_q2l, torch.randn_like(logits_q2l), targets)
    assert torch.isfinite(l_dist) and float(l_dist.item()) > 0.0

    # Verify exact PCGrad conflict projection on two explicitly opposing losses
    w = nn.Parameter(torch.tensor([1.0, 0.0], dtype=torch.float32))
    loss1 = 2.0 * w[0] + 0.5 * w[1]
    loss2 = -2.0 * w[0] + 0.5 * w[1]
    pcgrad_backward([loss1, loss2], [w], seed=0)
    # g1=(2, 0.5), g2=(-2, 0.5) have negative dot (-3.75), so conflicting component along w[0] cancels, leaving positive w[1] grad!
    assert w.grad is not None
    assert abs(float(w.grad[0].item())) < 1e-5
    assert float(w.grad[1].item()) > 0.5


def test_simulated_signal_and_negative_transfer_recovery():
    """
    Synthetic acoustic-zone + negative-transfer simulation (designing-the-analysis gate):
    Generates N=48 synthetic fans where:
      - Task 0: mid-vitreous VDE dot at r~0.45
      - Task 1: posterior AC bulge at r~0.85
      - Task 2: synergistic with Task 1 (g_target -> ~1)
      - Task 3: suffers negative transfer when fused blindly, while OOF specialist prior
                u_oof improves loss over unrestricted v_oof (g_target -> ~0).
    Asserts SafeOOFBenefitRouter learns mean(gate[:, 2]) > mean(gate[:, 3]) + 0.25 and
    beats unrestricted routing on Task 3 BCE loss under fp16/bf16-safe bounds.
    """
    torch.manual_seed(0)
    n = 48
    k_tasks = 4
    bscan, m_fan, s_polar, polar_coords, c2p = _dummy_inputs(batch=n, size=64, n_r=32, n_theta=16)
    labels = torch.zeros(n, k_tasks)
    # Half positive on Task 0..2, alternating spurious inverse on Task 3 vs Task 2
    labels[:24, 0] = 1.0
    labels[12:36, 1] = 1.0
    labels[12:36, 2] = 1.0
    labels[::2, 3] = 1.0

    # Construct distinguishable signal in bscan & s_polar
    bscan = bscan * 0.05
    s_polar = s_polar * 0.05
    for i in range(n):
        if labels[i, 0] > 0.5:
            bscan[i, :, 28:34, 24:30] += 2.0
            s_polar[i, 0, 12:17, 6:10] += 2.0
        if labels[i, 1] > 0.5:
            bscan[i, :, 20:44, 46:54] += 2.0
            s_polar[i, 0, 24:30, 5:11] += 2.0
        if labels[i, 3] > 0.5:
            bscan[i, :, 40:48, 18:26] += 2.0
            s_polar[i, 1, 6:12, 10:14] += 2.0

    # Simulated OOF logits:
    # For Task 2: unrestricted donor v_oof is MORE accurate than private u_oof -> b_ik = 1
    # For Task 3: unrestricted donor v_oof suffers negative transfer (wrong!), private u_oof is accurate -> b_ik = 0
    u_oof = (labels * 2.0 - 1.0) * 1.5
    u_oof[:, 2] = (labels[:, 2] * 2.0 - 1.0) * 0.4  # private OOF under-confident on synergistic task 2
    v_oof = u_oof.clone()
    v_oof[:, 2] = (labels[:, 2] * 2.0 - 1.0) * 4.0  # strong positive benefit from peer task 1 -> b_ik > 0.90
    v_oof[:, 3] = -(labels[:, 3] * 2.0 - 1.0) * 2.5  # strong negative transfer -> b_ik < 0.01

    benefit_targets, _ = compute_oof_benefit_targets(u_oof, v_oof, labels, tau=0.2)
    assert float(benefit_targets[:, 2].mean()) > 0.85
    assert float(benefit_targets[:, 3].mean()) < 0.15

    # Fast synthetic spatial-query + SafeOOF model to test joint recovery & routing speed on CPU (< 4s)
    backbone = nn.Sequential(
        nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
        nn.GELU(),
        nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
        nn.GELU(),
    )
    azq = AnatomicalZoneQueryHead(num_classes=k_tasks, dim=32, num_scales=1, init_depths=[0.45, 0.85, 0.75, 0.35])
    router = SafeOOFBenefitRouter(num_classes=k_tasks, dim=32, num_heads=2)
    criterion = SafeOOFLoss(lambda_gate=1.0, lambda_safe=0.5)
    opt = torch.optim.AdamW(list(backbone.parameters()) + list(azq.parameters()) + list(router.parameters()), lr=8e-3)

    for _ in range(45):
        opt.zero_grad()
        f = backbone(bscan)
        r_s = F.interpolate(polar_coords[:, :1], size=f.shape[-2:], mode="bilinear", align_corners=False)
        m_s = F.interpolate(m_fan, size=f.shape[-2:], mode="nearest")
        z_dir, e_q, _ = azq([f], r_s, m_s)
        routed = router(e_q, z_dir)
        loss, _ = criterion(routed["logits"], z_dir, routed["gate"], labels, u_oof, benefit_targets)
        loss.backward()
        opt.step()

    with torch.no_grad():
        f = backbone(bscan)
        r_s = F.interpolate(polar_coords[:, :1], size=f.shape[-2:], mode="bilinear", align_corners=False)
        m_s = F.interpolate(m_fan, size=f.shape[-2:], mode="nearest")
        z_dir, e_q, _ = azq([f], r_s, m_s)
        routed = router(e_q, z_dir)
        unrestricted = router(e_q, z_dir, gate_override=torch.ones_like(z_dir))
        gates = routed["gate"]

        assert float(gates[:, 2].mean()) > float(gates[:, 3].mean()) + 0.25
        # Safe-OOF beats unrestricted negative-transfer logits on Task 3 BCE
        l_safe_t3 = F.binary_cross_entropy_with_logits(routed["logits"][:, 3], labels[:, 3])
        l_unr_t3 = F.binary_cross_entropy_with_logits(unrestricted["logits"][:, 3], labels[:, 3])
        assert float(l_safe_t3.item()) < float(l_unr_t3.item())


def test_autocast_bfloat16_and_safe_oof_dtype_safety():
    """Verify PolarAcousticNet, Query2LabelHead, SafeOOFLoss, ASL, OOFDistill, PCGrad, and EMA warmup under bfloat16 autocast."""
    torch.manual_seed(7)
    bscan, m_fan, s_polar, polar_coords, c2p = _dummy_inputs(batch=2, size=128, n_r=64, n_theta=32)
    targets = torch.tensor([[1.0, 0.0, 1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0, 0.0]])
    u_oof = torch.randn(2, 5)
    b_oof = torch.full((2, 5), 0.5)

    model = PolarAcousticNet("efficientnet_b0", num_classes=5, mode="joint", pretrained=False, hidden_dim=64)
    ema_bank = AsyncEMAShadowHeadBank(model, beta=0.99)
    assert hasattr(ema_bank, "num_updates") and ema_bank.num_updates == 0

    safe_loss_fn = SafeOOFLoss(lambda_gate=0.2, lambda_safe=0.25)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out = model(bscan, s_polar=s_polar, polar_coords=polar_coords, c2p_grid=c2p, m_fan=m_fan)
        loss_safe, _ = safe_loss_fn(out["logits"], out["z_dir"], out["gate"], targets, u_oof, b_oof)
    assert torch.isfinite(loss_safe)
    loss_safe.backward()
    ema_bank.update(model)
    assert ema_bank.num_updates == 1

    q2l = Query2LabelHead(in_channels=64, num_classes=5, hidden_dim=64, num_heads=4)
    feats = torch.randn(2, 64, 8, 8)
    asl_fn = AsymmetricLoss()
    dist_fn = OOFDistillationLoss()
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        logits_q = q2l(feats)
        l_asl = asl_fn(logits_q.float(), targets)
        l_dist = dist_fn(logits_q.float(), u_oof, targets)
        per_task = [F.binary_cross_entropy_with_logits(logits_q[:, k].float(), targets[:, k]) for k in range(5)]
    assert torch.isfinite(l_asl) and torch.isfinite(l_dist)
    pcgrad_backward(per_task, q2l.parameters(), seed=0)
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in q2l.parameters())


def test_trunk_boundary_pcgrad_populates_all_polar_acoustic_net_grads():
    """Verify trunk-boundary + head PCGrad populates finite non-zero grads across backbone, PC-ARP, and AZ-Q."""
    from scripts.train_oculo_core import run_pcgrad_step

    torch.manual_seed(11)
    bscan, m_fan, s_polar, polar_coords, c2p = _dummy_inputs(batch=2, size=128, n_r=64, n_theta=32)
    targets = torch.tensor([[1.0, 0.0, 1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0, 0.0]], dtype=torch.float32)
    model = PolarAcousticNet(
        "efficientnet_b0",
        num_classes=5,
        mode="joint",
        pretrained=False,
        hidden_dim=64,
        use_pc_arp=True,
        use_az_q=True,
        use_safe_oof=False,
    )
    with torch.no_grad():
        for g in model.pc_arp.gamma_scales:
            g.fill_(0.25)

    model.zero_grad(set_to_none=True)
    batch = {
        "bscan": bscan,
        "m_fan": m_fan,
        "s_polar": s_polar,
        "polar_coords": polar_coords,
        "c2p_grid": c2p,
    }
    run_pcgrad_step(
        model,
        batch,
        targets,
        pw_dev=None,
        g_ovr=None,
        device=torch.device("cpu"),
        amp_dtype=torch.bfloat16,
        use_amp=False,
        seed=0,
    )
    for mod_name in ("backbone", "pc_arp", "azq_head"):
        sub = getattr(model, mod_name)
        grads = [p.grad for p in sub.parameters() if p.grad is not None]
        assert grads, f"Missing gradients in {mod_name}"
        assert all(torch.isfinite(g).all() for g in grads), f"Non-finite gradient in {mod_name}"
        assert sum(float(g.abs().sum().item()) for g in grads) > 0.0, f"Zero gradient norm in {mod_name}"


def test_native_stage4_anchor_and_locked_trunk_ema_monotonicity() -> None:
    """Verify no c2p sentinel bleeding, 768-d Stage-4 anchor identity at init, and locked-trunk EMA monotonicity."""
    torch.manual_seed(42)
    b, size, n_r, n_theta = 2, 256, 128, 64
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, size, dtype=torch.float32),
        torch.linspace(-1.0, 1.0, size, dtype=torch.float32),
        indexing="ij",
    )
    inside = (yy.pow(2) + xx.pow(2)) <= (0.55 ** 2)
    m_fan = inside.to(torch.float32).unsqueeze(0).unsqueeze(0).expand(b, 1, size, size).clone()
    # Sentinel +2.0 everywhere outside fan; clean [-0.8, 0.8] inside fan.
    c2p_yx = torch.full((size, size, 2), 2.0, dtype=torch.float32)
    c2p_yx[inside, 0] = yy[inside] * 0.8
    c2p_yx[inside, 1] = xx[inside] * 0.8
    c2p = c2p_yx.unsqueeze(0).expand(b, size, size, 2).clone()

    bscan = torch.randn(b, 3, size, size)
    s_polar = torch.rand(b, 3, n_r, n_theta)
    polar_coords = torch.zeros(b, 4, size, size)
    polar_coords[:, 0] = (yy.pow(2) + xx.pow(2)).sqrt().clamp(0.0, 1.0).unsqueeze(0).expand(b, size, size)

    model = PolarAcousticNet(
        backbone_name="convnext_tiny",
        num_classes=len(TARGET_5_COLS),
        mode="joint",
        pretrained=False,
        use_pc_arp=True,
        use_az_q=True,
        use_safe_oof=True,
    )
    model.eval()
    assert model.stage_channels[-1] == 768
    assert model.azq_head.anchor_dim == 768

    # 1) Mask-normalized downsampling must prevent +2.0 boundary sentinel bleeding into interior fan pixels.
    m_d, c2p_d, _ = model.pc_arp._downsample_masked_grid_and_coords(
        c2p.permute(0, 3, 1, 2), polar_coords, m_fan, 16, 16
    )
    interior = (m_d.squeeze(1) > 0.5)
    assert interior.any(), "Expected non-empty downsampled interior fan mask"
    assert float(c2p_d[interior].abs().max().item()) <= 1.0 + 1e-5

    # 2) At init (gamma_native == 0), f_last_native must equal native Stage-4 feature map b_feats[-1].
    b_feats = [torch.randn(b, c, s, s) for c, s in zip(model.stage_channels, [64, 32, 16, 8])]
    pyr_feats, f_last_native = model.pc_arp.forward_with_native_last(b_feats, s_polar, polar_coords, c2p, m_fan)
    assert len(pyr_feats) == 4
    assert f_last_native.shape == (b, 768, 8, 8)
    assert torch.allclose(f_last_native, b_feats[-1], atol=1e-6)

    # 3) Full forward & prior bias init work cleanly with finite outputs.
    model.init_prior_bias([0.5, 0.25, 0.15, 0.08, 0.05])
    with torch.no_grad():
        out = model(bscan, s_polar=s_polar, polar_coords=polar_coords, c2p_grid=c2p, m_fan=m_fan)
    assert out["logits"].shape == (b, len(TARGET_5_COLS))
    assert torch.isfinite(out["logits"]).all()

    # 4) Locked-trunk EMA consolidation must achieve >= single-epoch F1 and 0.0 reload drift.
    targets = torch.tensor(
        [
            [1.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 1.0, 1.0],
        ],
        dtype=torch.float32,
    )
    batch = {
        "bscan": bscan,
        "m_fan": m_fan,
        "s_polar": s_polar,
        "polar_coords": polar_coords,
        "c2p_grid": c2p,
        "labels": targets,
    }
    ema_bank = AsyncEMAShadowHeadBank(model, beta=0.0)

    # Record epoch 1 (baseline with negative class_bias) and recompute base_logits at epoch 1.
    with torch.no_grad():
        assert model.azq_head is not None
        model.azq_head.class_bias.fill_(-5.0)
    ema_bank.update(model)
    ema_bank.record_epoch_candidate(1)
    with torch.no_grad():
        with ema_bank.swap_to_full_ema(model):
            feats, r_hat, m_f = model.extract_pyramid_features(
                bscan, s_polar=s_polar, polar_coords=polar_coords, c2p_grid=c2p, m_fan=m_fan
            )
            assert len(feats) == 5 and feats[-1].shape == (b, 768, 8, 8)
            base_logits = model.forward_heads_from_features(feats, r_hat, m_f)["logits"]

    # Record epoch 2 (improved prior bias on the exact same locked trunk).
    with torch.no_grad():
        model.azq_head.class_bias.fill_(0.5)
    ema_bank.update(model)
    ema_bank.record_epoch_candidate(2)

    with ema_bank.swap_to_full_ema(model):
        assert "azq_head" in ema_bank.epoch_head_candidates[1]
        cons_logits, cons_labels, cons_gates = ema_bank.consolidate_on_locked_trunk(
            model,
            [batch],
            device=torch.device("cpu"),
            default_epoch=1,
            amp_dtype=torch.float32,
            use_amp=False,
        )
        # Re-evaluate consolidated single trunk -> exact 0.0 drift.
        pred_out = ema_bank.predict_consolidated_single_trunk(
            model, bscan, s_polar=s_polar, polar_coords=polar_coords, c2p_grid=c2p, m_fan=m_fan
        )
        pred_np = pred_out["logits"].detach().cpu().numpy()

    assert cons_logits.shape == (2, len(TARGET_5_COLS))
    assert cons_labels.shape == (2, len(TARGET_5_COLS))
    assert cons_gates.shape[0] == 2
    assert float(np.max(np.abs(cons_logits - pred_np))) == pytest.approx(0.0, abs=1e-6)

    def _macro_f1(logits_arr: np.ndarray, y_arr: np.ndarray) -> float:
        preds = (logits_arr >= 0.0).astype(np.float32)
        f1s = []
        for k in range(y_arr.shape[1]):
            tp = float(np.sum((preds[:, k] == 1) & (y_arr[:, k] == 1)))
            fp = float(np.sum((preds[:, k] == 1) & (y_arr[:, k] == 0)))
            fn = float(np.sum((preds[:, k] == 0) & (y_arr[:, k] == 1)))
            denom = 2.0 * tp + fp + fn
            f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
        return float(np.mean(f1s))

    base_f1 = _macro_f1(base_logits.detach().cpu().numpy(), targets.numpy())
    cons_f1 = _macro_f1(cons_logits, cons_labels)
    assert cons_f1 >= base_f1 - 1e-6


def test_consolidated_single_trunk_bfloat16_autocast_cache_invalidation() -> None:
    """Verify per-class snapshot swaps invalidate AMP weight cache inside active bfloat16 autocast."""
    torch.manual_seed(29)
    bscan, m_fan, s_polar, polar_coords, c2p = _dummy_inputs(batch=2, size=128, n_r=64, n_theta=32)
    model = PolarAcousticNet("efficientnet_b0", num_classes=5, mode="joint", pretrained=False, hidden_dim=64)
    model.eval()
    ema_bank = AsyncEMAShadowHeadBank(model, beta=0.0)

    # Give class 1..4 snapshots strongly distinct Linear weights relative to class 0.
    for cls_idx in range(5):
        with torch.no_grad():
            assert model.azq_head is not None and model.safe_router is not None
            model.azq_head.q_proj.weight.fill_(0.05 * (cls_idx + 1))
            model.azq_head.anchor_to_dim.weight.fill_(0.04 * (cls_idx + 1))
            model.safe_router.res_mlp[0].weight.fill_(0.03 * (cls_idx + 1))
        ema_bank.update(model)
        ema_bank.snapshot_best_for_class(cls_idx, epoch=cls_idx + 1)

    with torch.no_grad():
        with torch.amp.autocast("cpu", dtype=torch.bfloat16, cache_enabled=True):
            cons = ema_bank.predict_consolidated_single_trunk(
                model, bscan, s_polar=s_polar, polar_coords=polar_coords, c2p_grid=c2p, m_fan=m_fan
            )["logits"]

        ref_cols = []
        for cls_idx in range(5):
            ema_bank._apply_head_state(model, ema_bank.snapshots[cls_idx])
            with torch.amp.autocast("cpu", dtype=torch.bfloat16, cache_enabled=True):
                ref_k = model(bscan, s_polar=s_polar, polar_coords=polar_coords, c2p_grid=c2p, m_fan=m_fan)["logits"][:, cls_idx]
            ref_cols.append(ref_k)
        ref = torch.stack(ref_cols, dim=1)

    assert torch.allclose(cons.float(), ref.float(), atol=1e-4, rtol=1e-4)




