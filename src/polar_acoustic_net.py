"""
PolarAcousticNet: Polar-Acoustic Pyramid and Benefit-Routed Safe Multi-Task Network
=============================================================================
Implements the complete multi-stage architecture for ophthalmic B-scan ultrasound
multi-label & specialist diagnosis:

1. `PolarAcousticPyramid` (`PC-ARP`): Axial-azimuthal separable conv stem on
   the registered 3-channel pseudo-A-scanogram `S_polar`, bidirectionally splatted
   into all 4 spatial backbone stages (`strides [4, 8, 16, 32]`) with zero-init
   scale gates `gamma_s` and zero-init canonical polar coordinate projections.
2. `AnatomicalZoneQueryHead` (`AZ-Q`): Stage-1 `2x2` max-pooling (preserving
   pinpoint `VDE` echoes while cutting shallow background tokens 4x), `M_fan`
   background masking (`-1e4` fp16-safe), learnable per-diagnosis radial-depth
   Gaussian bias `-kappa_k * (r_hat - mu_k)^2`, and learnable per-class scale
   mixture weights `pi_{k,s}` across all 4 pyramid stages.
3. `SafeOOFBenefitRouter`: Off-diagonal cross-diagnosis attention with exact
   zero-centered residual `delta_k = r([e_k, m_k]) - r([e_k, 0])` modulated by a
   per-instance benefit gate `g_{ik} in (0, 1)`.
4. `AsyncEMAShadowHeadBank`: Decoupled per-diagnosis exponential moving average
   (`beta = 0.99`) shadow heads snapshotted independently at each pathology's
   validation peak, evaluated in a single `1x` trunk forward pass.
"""

from __future__ import annotations

import contextlib
import copy
import math
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import timm
import torch
from torch import nn
from torch.nn import functional as F

TARGET_5_COLS = [
    "vitreous_dot_echo",
    "abnormal_contour",
    "membranous_echo",
    "retinal_detachment",
    "mass_lesion",
]

# Default initial normalized radial depths for (VDE, AC, ME, RD, ML)
DEFAULT_OPHTHALMIC_DEPTHS = (0.45, 0.85, 0.55, 0.78, 0.75)


def _select_pyramid_indices(
    backbone_name: str,
    pretrained: bool,
    drop_path_rate: float = 0.0,
) -> Tuple[nn.Module, List[int], List[int]]:
    """
    Probe backbone feature reductions cleanly and select the 4 hierarchical stages
    closest to strides [4, 8, 16, 32] (handling e.g. EfficientNet/ResNet stride-2 stage 0).
    """
    probe = timm.create_model(backbone_name, pretrained=False, features_only=True)
    reds = list(probe.feature_info.reduction())
    chans = list(probe.feature_info.channels())
    del probe

    target_reds = [4, 8, 16, 32]
    chosen_idx: List[int] = []
    for tr in target_reds:
        candidates = [(abs(r - tr), idx) for idx, r in enumerate(reds) if idx not in chosen_idx]
        if candidates:
            chosen_idx.append(min(candidates)[1])
    chosen_idx = sorted(chosen_idx)
    if len(chosen_idx) < 4:
        chosen_idx = list(range(max(0, len(reds) - 4), len(reds)))

    create_kwargs: Dict[str, object] = {
        "pretrained": pretrained,
        "features_only": True,
        "out_indices": tuple(chosen_idx),
    }
    if float(drop_path_rate) > 0.0:
        create_kwargs["drop_path_rate"] = float(drop_path_rate)

    backbone = timm.create_model(backbone_name, **create_kwargs)
    out_channels = [int(chans[i]) for i in chosen_idx]
    return backbone, chosen_idx, out_channels


class _AxialAzimuthalBlock(nn.Module):
    """Separable 1D-axial (r) + 1D-azimuthal (theta) residual block for polar rays."""

    def __init__(self, channels: int, k_r: int = 5, k_theta: int = 3):
        super().__init__()
        groups = min(8, channels)
        while channels % groups != 0:
            groups -= 1
        self.conv_r = nn.Conv2d(channels, channels, kernel_size=(k_r, 1), padding=(k_r // 2, 0), bias=False)
        self.gn1 = nn.GroupNorm(groups, channels)
        self.conv_t = nn.Conv2d(channels, channels, kernel_size=(1, k_theta), padding=(0, k_theta // 2), bias=False)
        self.gn2 = nn.GroupNorm(groups, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.gn1(self.conv_r(x)))
        h = self.gn2(self.conv_t(h))
        return F.gelu(x + h)


class PolarAcousticPyramid(nn.Module):
    """
    Module 1 (`PC-ARP`): Encodes `S_polar` along acoustic rays and bidirectionally
    splats multi-scale features onto the 4 Cartesian backbone feature stages with
    zero-initialized gates and zero-initialized polar coordinate embeddings.
    """

    def __init__(self, stage_channels: Sequence[int], hidden_dim: int = 192):
        super().__init__()
        self.stage_channels = list(stage_channels)
        self.hidden_dim = hidden_dim

        c1 = max(32, hidden_dim // 4)
        c2 = max(48, hidden_dim // 2)
        c3 = max(64, (3 * hidden_dim) // 4)
        c4 = hidden_dim

        self.polar_stem = nn.Sequential(
            nn.Conv2d(3, c1, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(min(8, c1), c1),
            nn.GELU(),
            _AxialAzimuthalBlock(c1),
        )
        self.polar_stage2 = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(min(8, c2), c2),
            nn.GELU(),
            _AxialAzimuthalBlock(c2),
        )
        self.polar_benchmark = nn.Sequential(
            nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(min(8, c3), c3),
            nn.GELU(),
            _AxialAzimuthalBlock(c3),
        )
        self.polar_stage4 = nn.Sequential(
            nn.Conv2d(c3, c4, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(min(8, c4), c4),
            nn.GELU(),
            _AxialAzimuthalBlock(c4),
        )

        self.polar_projs = nn.ModuleList(
            [nn.Conv2d(c, hidden_dim, kernel_size=1) for c in (c1, c2, c3, c4)]
        )
        self.backbone_projs = nn.ModuleList(
            [nn.Conv2d(c_in, hidden_dim, kernel_size=1) for c_in in self.stage_channels]
        )
        self.gamma_scales = nn.ParameterList(
            [nn.Parameter(torch.zeros(1, hidden_dim, 1, 1)) for _ in self.stage_channels]
        )
        self.scale_emb = nn.ParameterList(
            [nn.Parameter(torch.zeros(1, hidden_dim, 1, 1)) for _ in self.stage_channels]
        )
        self.coord_proj = nn.Linear(4, hidden_dim)
        nn.init.zeros_(self.coord_proj.weight)
        nn.init.zeros_(self.coord_proj.bias)

        self.fuse_norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in self.stage_channels])

        # Native full-width deepest-stage polar residual (preserves full 768-d ConvNeXt capacity)
        c_last = self.stage_channels[-1]
        self.native_polar_proj = nn.Conv2d(c4, c_last, kernel_size=1)
        self.gamma_native = nn.Parameter(torch.zeros(1, c_last, 1, 1))
        self.native_coord_proj = nn.Linear(4, c_last)
        nn.init.zeros_(self.native_coord_proj.weight)
        nn.init.zeros_(self.native_coord_proj.bias)

    def _encode_polar_pyramid(self, s_polar: torch.Tensor) -> List[torch.Tensor]:
        p1 = self.polar_stem(s_polar)
        p2 = self.polar_stage2(p1)
        p3 = self.polar_benchmark(p2)
        p4 = self.polar_stage4(p3)
        return [proj(p) for proj, p in zip(self.polar_projs, (p1, p2, p3, p4))]

    @staticmethod
    def _downsample_masked_grid_and_coords(
        c2p_chw: torch.Tensor,
        polar_coords: torch.Tensor,
        m_fan: torch.Tensor,
        h_s: int,
        w_s: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Mask-normalized downsampling preventing out-of-cone c2p sentinel (+2.0) bleeding."""
        m_s = F.interpolate(m_fan, size=(h_s, w_s), mode="nearest")
        m_mask = (m_fan > 0.5).float()
        m_den = F.interpolate(m_mask, size=(h_s, w_s), mode="bilinear", align_corners=False)

        c2p_num = F.interpolate(c2p_chw.float() * m_mask, size=(h_s, w_s), mode="bilinear", align_corners=False)
        c2p_clean = torch.where(
            m_s > 0.5,
            (c2p_num / m_den.clamp_min(1e-4)).clamp(-1.0, 1.0),
            torch.full_like(c2p_num, 2.0),
        )
        grid_s = c2p_clean.permute(0, 2, 3, 1)

        pc_num = F.interpolate(polar_coords.float() * m_mask, size=(h_s, w_s), mode="bilinear", align_corners=False)
        coords_s = torch.where(
            m_s > 0.5,
            pc_num / m_den.clamp_min(1e-4),
            torch.zeros_like(pc_num),
        ).to(dtype=polar_coords.dtype)
        return m_s, grid_s, coords_s

    def _forward_internal(
        self,
        backbone_feats: Sequence[torch.Tensor],
        s_polar: torch.Tensor,
        polar_coords: torch.Tensor,
        c2p_grid: torch.Tensor,
        m_fan: torch.Tensor,
        include_native_last: bool,
    ) -> Tuple[List[torch.Tensor], Optional[torch.Tensor]]:
        """Encode polar ray pyramid once and fuse onto Cartesian backbone stages."""
        p_feats = self._encode_polar_pyramid(s_polar)
        c2p_chw = c2p_grid.permute(0, 3, 1, 2)  # (B, 2, H, W)
        fused: List[torch.Tensor] = []
        last_geom: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None

        n_stages = len(backbone_feats)
        for s_idx, (b_s, p_s) in enumerate(zip(backbone_feats, p_feats)):
            _, _, h_s, w_s = b_s.shape
            m_s, grid_s, coords_s = self._downsample_masked_grid_and_coords(
                c2p_chw, polar_coords, m_fan, h_s, w_s
            )
            if s_idx == n_stages - 1:
                last_geom = (m_s, grid_s, coords_s)

            splat_s = F.grid_sample(
                p_s.float(), grid_s.float(), mode="bilinear", padding_mode="zeros", align_corners=True
            ).to(dtype=b_s.dtype)

            w_coord = self.coord_proj.weight.unsqueeze(-1).unsqueeze(-1).to(dtype=coords_s.dtype)
            b_coord = self.coord_proj.bias.to(dtype=coords_s.dtype)
            coord_emb_s = F.conv2d(coords_s, w_coord, b_coord)

            b_proj = self.backbone_projs[s_idx](b_s) + self.scale_emb[s_idx]
            polar_res = (self.gamma_scales[s_idx] * splat_s + coord_emb_s) * m_s
            x_s = b_proj + polar_res
            x_nhwc = x_s.permute(0, 2, 3, 1).contiguous()
            x_s = self.fuse_norms[s_idx](x_nhwc).permute(0, 3, 1, 2)
            fused.append(x_s)

        f_last_native: Optional[torch.Tensor] = None
        if include_native_last:
            assert last_geom is not None
            b_last = backbone_feats[-1]
            m_last, grid_last, coords_last = last_geom
            p_native = self.native_polar_proj(p_feats[-1])
            splat_native = F.grid_sample(
                p_native.float(), grid_last.float(), mode="bilinear", padding_mode="zeros", align_corners=True
            ).to(dtype=b_last.dtype)
            w_nc = self.native_coord_proj.weight.unsqueeze(-1).unsqueeze(-1).to(dtype=coords_last.dtype)
            b_nc = self.native_coord_proj.bias.to(dtype=coords_last.dtype)
            coord_native = F.conv2d(coords_last, w_nc, b_nc)
            f_last_native = b_last + (self.gamma_native * splat_native + coord_native) * m_last

        return fused, f_last_native

    def forward_with_native_last(
        self,
        backbone_feats: Sequence[torch.Tensor],
        s_polar: torch.Tensor,
        polar_coords: torch.Tensor,
        c2p_grid: torch.Tensor,
        m_fan: torch.Tensor,
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        """Return both `hidden_dim` fused pyramid stages and full-width deepest native stage."""
        fused, f_last_native = self._forward_internal(
            backbone_feats, s_polar, polar_coords, c2p_grid, m_fan, include_native_last=True
        )
        assert f_last_native is not None
        return fused, f_last_native

    def forward(
        self,
        backbone_feats: Sequence[torch.Tensor],
        s_polar: torch.Tensor,
        polar_coords: torch.Tensor,
        c2p_grid: torch.Tensor,
        m_fan: torch.Tensor,
    ) -> List[torch.Tensor]:
        """Fuse Cartesian backbone pyramid stages with polar-ray features."""
        fused, _ = self._forward_internal(
            backbone_feats, s_polar, polar_coords, c2p_grid, m_fan, include_native_last=False
        )
        return fused


class AnatomicalZoneQueryHead(nn.Module):
    """
    Module 2 (`AZ-Q`): Multi-scale diagnosis queries anchored on native deepest-stage
    masked-GAP semantics, Stage-1 2x2 max-pooling, fan-cone background masking,
    radial-depth Gaussian priors, and learnable per-class scale-mixture aggregation.
    """

    def __init__(
        self,
        num_classes: int,
        dim: int = 192,
        num_scales: int = 4,
        init_depths: Optional[Sequence[float]] = None,
        anchor_dim: Optional[int] = None,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.dim = dim
        self.num_scales = num_scales
        self.anchor_dim = int(anchor_dim) if anchor_dim is not None else int(dim)

        self.queries = nn.Parameter(torch.empty(num_classes, dim))
        nn.init.orthogonal_(self.queries, gain=0.5)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.q_norm = nn.LayerNorm(dim)
        self.k_norm = nn.LayerNorm(dim)
        self.norm = nn.LayerNorm(dim)
        self.out_norm = nn.LayerNorm(dim)
        self.attn_log_scale = nn.Parameter(
            torch.full((num_classes, 1), math.log(2.5 / (dim ** 0.5)))
        )

        if init_depths is not None:
            depths = list(init_depths)[:num_classes]
            while len(depths) < num_classes:
                depths.append(0.65)
        elif num_classes == 5:
            depths = list(DEFAULT_OPHTHALMIC_DEPTHS)
        else:
            depths = [0.65] * num_classes
        d_tensor = torch.tensor(depths, dtype=torch.float32).clamp(0.05, 0.95)
        # Inverse sigmoid initialization for learnable radial depth prior mu_k in (0, 1)
        self.mu_raw = nn.Parameter(torch.log(d_tensor / (1.0 - d_tensor)))
        self.kappa_raw = nn.Parameter(torch.zeros(num_classes))

        # Per-diagnosis scale-mixture logits over pyramid scales (deeper semantic prior)
        if num_scales == 4 and num_classes == 5:
            init_mix = torch.tensor(
                [
                    [-0.2, 0.2, 0.6, 1.2],   # VDE: keeps mid/fine echo resolution active
                    [-1.0, -0.4, 0.4, 1.5],  # AC
                    [-1.0, -0.4, 0.4, 1.5],  # ME
                    [-1.0, -0.4, 0.4, 1.5],  # RD
                    [-1.0, -0.4, 0.4, 1.5],  # ML
                ],
                dtype=torch.float32,
            )
        elif num_scales == 4:
            init_mix = torch.tensor([-0.6, -0.1, 0.5, 1.3], dtype=torch.float32).unsqueeze(0).repeat(num_classes, 1)
        else:
            init_mix = torch.zeros(num_classes, num_scales, dtype=torch.float32)
        self.scale_mix_logits = nn.Parameter(init_mix)

        # Native deepest-stage semantic anchor + residual zone readout
        self.anchor_norm = nn.LayerNorm(self.anchor_dim)
        self.anchor_classifier_weight = nn.Parameter(torch.randn(num_classes, self.anchor_dim) * 0.02)
        self.anchor_to_dim = nn.Linear(self.anchor_dim, dim)

        # Independent class readout vectors so Async-EMA or class slicing stays isolated
        self.class_weight = nn.Parameter(torch.randn(num_classes, dim) * 0.01)
        self.class_bias = nn.Parameter(torch.zeros(num_classes))
        self.zone_logit_gate = nn.Parameter(torch.full((num_classes,), 0.5))

    def forward(
        self,
        feats: Sequence[torch.Tensor],
        r_hat_map: torch.Tensor,
        m_fan: torch.Tensor,
        f_anchor: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Args:
            feats: list of S tensors `(B, D, H_s, W_s)`
            r_hat_map: `(B, 1, H, W)` normalized radial depth in `[0, 1]`
            m_fan: `(B, 1, H, W)` binary fan mask `{0.0, 1.0}`
            f_anchor: optional native deepest-stage tensor `(B, anchor_dim, H_last, W_last)`
        Returns:
            z_dir: `(B, K)` direct per-diagnosis logits
            e_diag: `(B, K, D)` diagnosis representations
            diagnostics: dict exposing `pi_scales`, `mu_depths`, `kappa_sharpness`
        """
        bsz = feats[0].shape[0]
        mu = torch.sigmoid(self.mu_raw)  # (K,)
        kappa = F.softplus(self.kappa_raw)  # (K,)
        pi_scales = F.softmax(self.scale_mix_logits, dim=-1)  # (K, S)

        q = self.q_norm(self.q_proj(self.queries)).unsqueeze(0).expand(bsz, -1, -1)  # (B, K, D)
        scale_k = self.attn_log_scale.exp().clamp(0.05, 20.0).unsqueeze(0)  # (1, K, 1)
        e_per_scale: List[torch.Tensor] = []

        for s_idx, feat_s in enumerate(feats):
            # Mask background BEFORE Stage-1 pooling so zeroed outside-fan noise cannot leak across edges
            m_s = F.interpolate(m_fan, size=feat_s.shape[-2:], mode="nearest")
            feat_masked = feat_s * m_s
            r_s = F.interpolate(r_hat_map, size=feat_s.shape[-2:], mode="bilinear", align_corners=False)

            if s_idx == 0 and self.num_scales > 1 and feat_masked.shape[-1] >= 16:
                # Preserve peak echo scatterers (VDE) while reducing Stage-1 token memory 4x
                # Use -1e4 outside mask during max_pool2d so negative valid features are never suppressed by 0
                pooled_in = torch.where(m_s > 0.5, feat_masked, torch.full_like(feat_masked, -1e4))
                feat_masked = F.max_pool2d(pooled_in, kernel_size=2, stride=2)
                m_s = F.max_pool2d(m_s, kernel_size=2, stride=2)
                feat_masked = torch.where(m_s > 0.5, feat_masked, torch.zeros_like(feat_masked))
                r_s = F.avg_pool2d(r_s, kernel_size=2, stride=2)

            tok = feat_masked.flatten(2).transpose(1, 2)  # (B, N_s, D)
            m_tok = m_s.flatten(2).squeeze(1) > 0.5  # (B, N_s)
            # Safety guard if an empty mask is passed in synthetic testing
            empty_rows = ~m_tok.any(dim=-1, keepdim=True)
            m_tok_safe = m_tok | empty_rows
            r_tok = r_s.flatten(2).squeeze(1)  # (B, N_s)

            k_s = self.k_norm(self.k_proj(tok))  # (B, N_s, D)
            v_s = self.v_proj(tok)  # (B, N_s, D)

            # Attention logits: (B, K, N_s)
            attn_logits = torch.bmm(q, k_s.transpose(1, 2)) * scale_k.to(dtype=q.dtype)
            depth_bias = -kappa.view(1, -1, 1) * (r_tok.unsqueeze(1) - mu.view(1, -1, 1)).pow(2)
            attn_logits = attn_logits + depth_bias.to(dtype=attn_logits.dtype)
            attn_logits = attn_logits.masked_fill(~m_tok_safe.unsqueeze(1), -1e4)

            attn_probs = F.softmax(attn_logits, dim=-1)  # (B, K, N_s)
            ctx_s = torch.bmm(attn_probs.to(dtype=v_s.dtype), v_s)  # (B, K, D)
            e_s = self.norm(self.queries.unsqueeze(0) + ctx_s)  # (B, K, D)
            e_per_scale.append(e_s)

        e_stack = torch.stack(e_per_scale, dim=2)  # (B, K, S, D)
        e_zone = (e_stack * pi_scales.unsqueeze(0).unsqueeze(-1).to(dtype=e_stack.dtype)).sum(dim=2)  # (B, K, D)
        z_zone = (e_zone * self.class_weight.unsqueeze(0).to(dtype=e_zone.dtype)).sum(dim=-1)  # (B, K)

        anch = f_anchor if f_anchor is not None else feats[-1]
        m_anch = F.interpolate(m_fan, size=anch.shape[-2:], mode="nearest")
        denom_anch = m_anch.sum(dim=(2, 3)).clamp_min(1.0)
        pooled = ((anch * m_anch).sum(dim=(2, 3)) / denom_anch).to(dtype=anch.dtype)

        if anch.shape[1] == self.anchor_dim:
            g_anch = self.anchor_norm(pooled)
            z_anchor = F.linear(
                g_anch,
                self.anchor_classifier_weight.to(dtype=g_anch.dtype),
                self.class_bias.to(dtype=g_anch.dtype),
            )
            anchor_ctx = self.anchor_to_dim(g_anch).unsqueeze(1)
        else:
            # Fallback for standalone dim-wide calls without explicit f_anchor
            g_fb = self.norm(pooled)
            z_anchor = F.linear(
                g_fb,
                self.class_weight.to(dtype=g_fb.dtype),
                self.class_bias.to(dtype=g_fb.dtype),
            )
            anchor_ctx = g_fb.unsqueeze(1)

        z_dir = z_anchor + self.zone_logit_gate.unsqueeze(0).to(dtype=z_zone.dtype) * z_zone
        e_diag = self.out_norm(e_zone + anchor_ctx.to(dtype=e_zone.dtype))
        return z_dir, e_diag, {
            "pi_scales": pi_scales,
            "mu_depths": mu,
            "kappa_sharpness": kappa,
        }


class SafeOOFBenefitRouter(nn.Module):
    """
    Module 3 (`Safe-OOF`): Zero-identity cross-diagnosis router gated by a
    learned per-instance, per-label sharing benefit score `g_{ik} in (0, 1)`.

    Mathematical Identity:
      `delta_k = r([e_k, m_k]) - r([e_k, 0])`
      When `m_k == 0`, `K == 1`, or `gate == 0`, `logits == z_dir` strictly.
    """

    def __init__(self, num_classes: int, dim: int = 192, num_heads: int = 4):
        super().__init__()
        self.num_classes = num_classes
        self.dim = dim

        self.cross_attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)
        self.res_mlp = nn.Sequential(
            nn.Linear(2 * dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.res_proj = nn.Linear(dim, 1)
        nn.init.normal_(self.res_proj.weight, std=0.01)
        nn.init.zeros_(self.res_proj.bias)

        self.gate_mlp = nn.Sequential(
            nn.Linear(2 * dim + 1, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, 1),
        )
        nn.init.zeros_(self.gate_mlp[-1].bias)

    def forward(
        self,
        e_diag: torch.Tensor,
        z_dir: torch.Tensor,
        gate_override: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        bsz, k_cls, _ = e_diag.shape
        if k_cls <= 1:
            zeros = torch.zeros_like(z_dir)
            return {"logits": z_dir, "delta": zeros, "gate": zeros}

        # Strictly off-diagonal cross-diagnosis attention (-1e4 mask keeps fp16 safe)
        off_mask = torch.zeros((k_cls, k_cls), device=e_diag.device, dtype=e_diag.dtype)
        off_mask.fill_diagonal_(-1e4)
        m_cross, _ = self.cross_attn(e_diag, e_diag, e_diag, attn_mask=off_mask, need_weights=False)

        em = torch.cat([e_diag, m_cross], dim=-1)
        e0 = torch.cat([e_diag, torch.zeros_like(m_cross)], dim=-1)
        # Centered zero-identity cross-diagnosis delta
        delta = (self.res_proj(self.res_mlp(em)) - self.res_proj(self.res_mlp(e0))).squeeze(-1)

        if gate_override is not None:
            gate = gate_override
        else:
            gate = torch.sigmoid(self.gate_mlp(torch.cat([em, z_dir.unsqueeze(-1)], dim=-1))).squeeze(-1)

        logits = z_dir + gate * delta
        return {"logits": logits, "delta": delta, "gate": gate}


class PolarAcousticNet(nn.Module):
    """
    Unified `PolarAcousticNet` model supporting `1x` Joint and `5x` Specialist modes,
    plus clean ablation flags (`use_pc_arp`, `use_az_q`, `use_safe_oof`).
    """

    def __init__(
        self,
        backbone_name: str = "convnext_tiny",
        num_classes: int = 5,
        mode: str = "joint",
        pretrained: bool = True,
        hidden_dim: int = 192,
        num_heads: int = 4,
        use_pc_arp: bool = True,
        use_az_q: bool = True,
        use_safe_oof: bool = True,
        drop_path_rate: float = 0.0,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.num_classes = num_classes
        self.mode = mode
        self.hidden_dim = hidden_dim
        self.use_pc_arp = use_pc_arp
        self.use_az_q = use_az_q
        self.use_safe_oof = bool(use_safe_oof and mode == "joint" and num_classes > 1 and use_az_q)
        self.drop_path_rate = float(drop_path_rate)

        self.backbone, self.out_indices, self.stage_channels = _select_pyramid_indices(
            backbone_name, pretrained=pretrained, drop_path_rate=self.drop_path_rate
        )
        self.num_scales = len(self.stage_channels)

        if self.use_pc_arp:
            self.pc_arp: Optional[PolarAcousticPyramid] = PolarAcousticPyramid(
                stage_channels=self.stage_channels, hidden_dim=hidden_dim
            )
            feat_dim = hidden_dim
        else:
            self.pc_arp = None
            if self.use_az_q:
                self.plain_projs = nn.ModuleList(
                    [nn.Conv2d(c, hidden_dim, kernel_size=1) for c in self.stage_channels]
                )
                feat_dim = hidden_dim
            else:
                feat_dim = self.stage_channels[-1]

        if self.use_az_q:
            self.azq_head: Optional[AnatomicalZoneQueryHead] = AnatomicalZoneQueryHead(
                num_classes=num_classes,
                dim=feat_dim,
                num_scales=self.num_scales,
                anchor_dim=self.stage_channels[-1],
            )
            self.gap_norm: Optional[nn.LayerNorm] = None
            self.gap_classifier: Optional[nn.Linear] = None
        else:
            self.azq_head = None
            last_c = self.stage_channels[-1]
            self.gap_norm = nn.LayerNorm(last_c)
            self.gap_classifier = nn.Linear(last_c, num_classes)

        if self.use_safe_oof:
            self.safe_router: Optional[SafeOOFBenefitRouter] = SafeOOFBenefitRouter(
                num_classes=num_classes, dim=feat_dim, num_heads=num_heads
            )
        else:
            self.safe_router = None

    @torch.no_grad()
    def init_prior_bias(self, pos_rates: Sequence[float]) -> None:
        """Initialize per-class classification bias to empirical training log-odds."""
        rates = torch.as_tensor(list(pos_rates), dtype=torch.float32).clamp(0.02, 0.98)
        log_odds = torch.log(rates / (1.0 - rates))
        if self.use_az_q and self.azq_head is not None:
            self.azq_head.class_bias.copy_(
                log_odds.to(device=self.azq_head.class_bias.device, dtype=self.azq_head.class_bias.dtype)
            )
        elif self.gap_classifier is not None:
            self.gap_classifier.bias.copy_(
                log_odds.to(device=self.gap_classifier.bias.device, dtype=self.gap_classifier.bias.dtype)
            )

    def extract_pyramid_features(
        self,
        bscan: torch.Tensor,
        s_polar: Optional[torch.Tensor] = None,
        polar_coords: Optional[torch.Tensor] = None,
        c2p_grid: Optional[torch.Tensor] = None,
        m_fan: Optional[torch.Tensor] = None,
    ) -> Tuple[List[torch.Tensor], torch.Tensor, torch.Tensor]:
        """Run shared 2D trunk + optional PC-ARP pyramid once."""
        bsz, _, h, w = bscan.shape
        if m_fan is None:
            m_fan = torch.ones((bsz, 1, h, w), device=bscan.device, dtype=bscan.dtype)
        if polar_coords is None:
            r_grid = torch.linspace(0.0, 1.0, w, device=bscan.device, dtype=bscan.dtype).view(1, 1, 1, w).expand(bsz, 1, h, w)
            polar_coords = torch.cat([r_grid, torch.zeros((bsz, 3, h, w), device=bscan.device, dtype=bscan.dtype)], dim=1)

        b_feats = list(self.backbone(bscan))
        if self.use_pc_arp and self.pc_arp is not None:
            if s_polar is None or c2p_grid is None:
                raise ValueError("s_polar and c2p_grid are required when use_pc_arp=True")
            pyr_feats, f_last_native = self.pc_arp.forward_with_native_last(
                b_feats, s_polar, polar_coords, c2p_grid, m_fan
            )
            feats = (pyr_feats + [f_last_native]) if self.use_az_q else (pyr_feats[:-1] + [f_last_native])
        elif self.use_az_q:
            feats = [proj(b) for proj, b in zip(self.plain_projs, b_feats)] + [b_feats[-1]]
        else:
            feats = b_feats

        return feats, polar_coords[:, :1], m_fan

    def forward_heads_from_features(
        self,
        feats: Sequence[torch.Tensor],
        r_hat_map: torch.Tensor,
        m_fan: torch.Tensor,
        gate_override: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Evaluate classification/query/routing heads from cached backbone pyramid features."""
        if self.use_az_q and self.azq_head is not None:
            if len(feats) == self.num_scales + 1:
                pyr_feats, f_anchor = feats[: self.num_scales], feats[self.num_scales]
            else:
                pyr_feats, f_anchor = feats, None
            z_dir, e_diag, diag = self.azq_head(pyr_feats, r_hat_map, m_fan, f_anchor=f_anchor)
            if self.use_safe_oof and self.safe_router is not None:
                routed = self.safe_router(e_diag, z_dir, gate_override=gate_override)
                return {
                    "logits": routed["logits"],
                    "z_dir": z_dir,
                    "delta": routed["delta"],
                    "gate": routed["gate"],
                    "e_diag": e_diag,
                    "pi_scales": diag["pi_scales"],
                    "mu_depths": diag["mu_depths"],
                    "kappa_sharpness": diag["kappa_sharpness"],
                }
            return {
                "logits": z_dir,
                "z_dir": z_dir,
                "delta": torch.zeros_like(z_dir),
                "gate": torch.zeros_like(z_dir),
                "e_diag": e_diag,
                "pi_scales": diag["pi_scales"],
                "mu_depths": diag["mu_depths"],
                "kappa_sharpness": diag["kappa_sharpness"],
            }

        last_f = feats[-1]
        m_last = F.interpolate(m_fan, size=last_f.shape[-2:], mode="nearest")
        denom = m_last.sum(dim=(2, 3)).clamp_min(1.0)
        pooled = ((last_f * m_last).sum(dim=(2, 3)) / denom).to(dtype=last_f.dtype)
        if self.gap_norm is not None:
            pooled = self.gap_norm(pooled)
        assert self.gap_classifier is not None
        z = self.gap_classifier(pooled)
        return {
            "logits": z,
            "z_dir": z,
            "delta": torch.zeros_like(z),
            "gate": torch.zeros_like(z),
        }

    def forward(
        self,
        bscan: torch.Tensor,
        s_polar: Optional[torch.Tensor] = None,
        polar_coords: Optional[torch.Tensor] = None,
        c2p_grid: Optional[torch.Tensor] = None,
        m_fan: Optional[torch.Tensor] = None,
        gate_override: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        feats, r_hat_map, m_fan_resolved = self.extract_pyramid_features(
            bscan, s_polar=s_polar, polar_coords=polar_coords, c2p_grid=c2p_grid, m_fan=m_fan
        )
        return self.forward_heads_from_features(feats, r_hat_map, m_fan_resolved, gate_override=gate_override)


def _binary_f1_and_ap(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> Tuple[float, float]:
    """Compute exact binary F1@threshold and tie-safe average precision matching sklearn."""
    yt = np.asarray(y_true, dtype=np.float64) > 0.5
    pr = np.asarray(probs, dtype=np.float64)
    yp = pr >= threshold
    tp = int((yt & yp).sum())
    fp = int((~yt & yp).sum())
    fn = int((yt & ~yp).sum())
    denom = 2 * tp + fp + fn
    f1 = (2.0 * tp / denom) if denom > 0 else 0.0

    n_pos = int(yt.sum())
    if n_pos == 0:
        return float(f1), 0.0
    order = np.argsort(-pr, kind="mergesort")
    pr_sorted = pr[order]
    y_sorted = yt[order].astype(np.float64)
    # Match sklearn average_precision_score exactly when bfloat16 logits yield tied probabilities
    distinct = np.r_[np.nonzero(np.diff(pr_sorted))[0], pr_sorted.size - 1]
    tps = np.cumsum(y_sorted)[distinct]
    fps = (distinct + 1).astype(np.float64) - tps
    prec = tps / (tps + fps)
    rec = tps / float(n_pos)
    rec_prev = np.r_[0.0, rec[:-1]]
    ap = float(np.sum((rec - rec_prev) * prec))
    return float(f1), ap


def _binary_bce_from_logits(y_true: np.ndarray, logits: np.ndarray) -> float:
    """Compute unweighted binary cross-entropy from logits safely in float64."""
    yt = np.asarray(y_true, dtype=np.float64) > 0.5
    z = np.clip(np.asarray(logits, dtype=np.float64), -30.0, 30.0)
    loss = np.logaddexp(0.0, z) - yt.astype(np.float64) * z
    return float(loss.mean()) if loss.size > 0 else 0.0


class AsyncEMAShadowHeadBank:
    """
    Maintains an exponential moving average (`beta = 0.992`) across the full
    `PolarAcousticNet` trunk + readout heads, records per-epoch EMA head candidates,
    and performs locked-trunk per-diagnosis peak consolidation for `1x` inference.
    """

    HEAD_ATTRS = ("azq_head", "safe_router", "gap_classifier", "gap_norm")

    def __init__(self, model: PolarAcousticNet, beta: float = 0.992):
        self.beta = float(beta)
        self.num_updates: int = 0
        self.num_classes = model.num_classes
        self.ema_model_state: Dict[str, torch.Tensor] = self._clone_full_model(model)
        self.ema_state: Dict[str, Dict[str, torch.Tensor]] = self._clone_heads(model)
        self.epoch_head_candidates: Dict[int, Dict[str, Dict[str, torch.Tensor]]] = {}
        self.snapshots: Dict[int, Dict[str, Dict[str, torch.Tensor]]] = {
            k: copy.deepcopy(self.ema_state) for k in range(self.num_classes)
        }
        self.snapshot_epochs: Dict[int, int] = {k: 0 for k in range(self.num_classes)}

    @staticmethod
    def _clone_full_model(model: PolarAcousticNet) -> Dict[str, torch.Tensor]:
        return {name: val.detach().clone() for name, val in model.state_dict().items()}

    def _clone_heads(self, model: PolarAcousticNet) -> Dict[str, Dict[str, torch.Tensor]]:
        out: Dict[str, Dict[str, torch.Tensor]] = {}
        for attr in self.HEAD_ATTRS:
            sub = getattr(model, attr, None)
            if sub is not None:
                out[attr] = {name: val.detach().clone() for name, val in sub.state_dict().items()}
        return out

    @torch.no_grad()
    def update(self, model: PolarAcousticNet) -> None:
        beta_t = min(self.beta, (1.0 + float(self.num_updates)) / (10.0 + float(self.num_updates)))
        self.num_updates += 1
        one_minus_beta = 1.0 - beta_t

        def _lerp_state(ema_dict: Dict[str, torch.Tensor], cur_dict: Dict[str, torch.Tensor]) -> None:
            groups: Dict[Tuple[torch.device, torch.dtype], Tuple[List[torch.Tensor], List[torch.Tensor]]] = {}
            for name, val in cur_dict.items():
                ema_v = ema_dict[name]
                v_det = val.detach()
                if v_det.dtype.is_floating_point:
                    if ema_v.device == v_det.device and ema_v.dtype == v_det.dtype:
                        key = (ema_v.device, ema_v.dtype)
                        pair = groups.get(key)
                        if pair is None:
                            pair = ([], [])
                            groups[key] = pair
                        pair[0].append(ema_v)
                        pair[1].append(v_det)
                    else:
                        ema_v.mul_(beta_t).add_(v_det.to(device=ema_v.device, dtype=ema_v.dtype), alpha=one_minus_beta)
                else:
                    ema_v.copy_(v_det)
            for ema_list, cur_list in groups.values():
                if ema_list:
                    torch._foreach_lerp_(ema_list, cur_list, one_minus_beta)

        _lerp_state(self.ema_model_state, model.state_dict())

        for attr in self.HEAD_ATTRS:
            sub = getattr(model, attr, None)
            if sub is None:
                continue
            _lerp_state(self.ema_state[attr], sub.state_dict())

    def record_epoch_candidate(self, epoch: int) -> None:
        """Record a CPU fp32 clone of current EMA readout head weights for epoch consolidation."""
        self.epoch_head_candidates[int(epoch)] = {
            attr: {name: val.detach().float().cpu().clone() for name, val in sd.items()}
            for attr, sd in self.ema_state.items()
        }

    def snapshot_best_for_class(self, cls_idx: int, epoch: int = -1) -> None:
        if not (0 <= cls_idx < self.num_classes):
            raise IndexError(f"cls_idx {cls_idx} out of bounds for {self.num_classes} classes")
        self.snapshots[cls_idx] = copy.deepcopy(self.ema_state)
        self.snapshot_epochs[cls_idx] = int(epoch)

    def _apply_head_state(self, model: PolarAcousticNet, state: Dict[str, Dict[str, torch.Tensor]]) -> None:
        for attr, sd in state.items():
            sub = getattr(model, attr, None)
            if sub is not None:
                sub.load_state_dict(sd, strict=True)
        # Clear AMP cast cache so in-place Parameter updates are visible inside active autocast.
        if hasattr(torch, "clear_autocast_cache"):
            torch.clear_autocast_cache()

    @contextlib.contextmanager
    def swap_to_full_ema(self, model: PolarAcousticNet) -> Iterator[None]:
        """Temporarily load full-model EMA state into `model` and restore live weights afterward."""
        live_backup = self._clone_full_model(model)
        try:
            model.load_state_dict(self.ema_model_state, strict=True)
            if hasattr(torch, "clear_autocast_cache"):
                torch.clear_autocast_cache()
            yield
        finally:
            model.load_state_dict(live_backup, strict=True)
            if hasattr(torch, "clear_autocast_cache"):
                torch.clear_autocast_cache()

    @torch.no_grad()
    def evaluate_current_ema(
        self,
        model: PolarAcousticNet,
        feats: Sequence[torch.Tensor],
        r_hat_map: torch.Tensor,
        m_fan: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        live_backup = self._clone_heads(model)
        try:
            self._apply_head_state(model, self.ema_state)
            return model.forward_heads_from_features(feats, r_hat_map, m_fan)
        finally:
            self._apply_head_state(model, live_backup)

    @torch.no_grad()
    def consolidate_on_locked_trunk(
        self,
        model: PolarAcousticNet,
        val_batches,
        device: torch.device,
        default_epoch: int,
        amp_dtype: torch.dtype,
        use_amp: bool,
        gate_override: Optional[float] = None,
        min_candidate_epoch: int = 1,
        selection_metric: str = "ap_bce",
        max_bce_degradation: float = 0.05,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Assume `model` holds the locked EMA trunk (`best_ema_full_state`).
        Extract `val` pyramid features once, evaluate recorded EMA head candidates
        (`ep >= min_candidate_epoch`), and select each class's snapshot using smooth
        ranking + calibration (`selection_metric="ap_bce"`, guarding against BCE drift)
        or legacy `"f1_05"`.
        """
        was_training = model.training
        model.eval()
        default_ep = int(default_epoch)
        head_backup = self._clone_heads(model)

        cached_batches: List[Tuple[List[torch.Tensor], torch.Tensor, torch.Tensor]] = []
        label_chunks: List[torch.Tensor] = []

        try:
            for raw_b in val_batches:
                bscan = raw_b["bscan"]
                if not isinstance(bscan, torch.Tensor):
                    bscan = torch.as_tensor(bscan)
                if bscan.device != device:
                    bscan = bscan.to(device, non_blocking=True)
                if device.type == "cuda" and not bscan.is_contiguous(memory_format=torch.channels_last):
                    bscan = bscan.contiguous(memory_format=torch.channels_last)

                def _mv(k: str) -> Optional[torch.Tensor]:
                    v = raw_b.get(k)
                    if v is None:
                        return None
                    if not isinstance(v, torch.Tensor):
                        v = torch.as_tensor(v)
                    return v if v.device == device else v.to(device, non_blocking=True)

                y_t = raw_b["labels"]
                if not isinstance(y_t, torch.Tensor):
                    y_t = torch.as_tensor(y_t)
                label_chunks.append(y_t.float().cpu())

                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                    feats, r_hat, m_f = model.extract_pyramid_features(
                        bscan,
                        s_polar=_mv("s_polar"),
                        polar_coords=_mv("polar_coords"),
                        c2p_grid=_mv("c2p_grid"),
                        m_fan=_mv("m_fan"),
                    )
                cached_batches.append((feats, r_hat, m_f))

            labels_np = torch.cat(label_chunks, dim=0).numpy()
            cand_epochs = [ep for ep in sorted(self.epoch_head_candidates.keys()) if ep >= int(min_candidate_epoch)]
            if (default_ep >= int(min_candidate_epoch)) or (not cand_epochs):
                if default_ep not in self.epoch_head_candidates:
                    self.epoch_head_candidates[default_ep] = {
                        attr: {name: val.detach().float().cpu().clone() for name, val in sd.items()}
                        for attr, sd in head_backup.items()
                    }
                if default_ep not in cand_epochs:
                    cand_epochs = sorted(set(cand_epochs) | {default_ep})

            cand_logits: Dict[int, np.ndarray] = {}
            cand_gates: Dict[int, np.ndarray] = {}

            for ep in cand_epochs:
                self._apply_head_state(model, self.epoch_head_candidates[ep])
                ep_l, ep_g = [], []
                for feats, r_hat, m_f in cached_batches:
                    g_ovr = (
                        torch.full((feats[0].shape[0], self.num_classes), float(gate_override), device=device, dtype=feats[0].dtype)
                        if gate_override is not None
                        else None
                    )
                    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                        out = model.forward_heads_from_features(feats, r_hat, m_f, gate_override=g_ovr)
                    ep_l.append(out["logits"].float().cpu())
                    ep_g.append(out["gate"].float().cpu())
                cand_logits[ep] = torch.cat(ep_l, dim=0).numpy()
                cand_gates[ep] = torch.cat(ep_g, dim=0).numpy()

            cons_logits = np.zeros_like(cand_logits[cand_epochs[0]])
            cons_gates = np.zeros_like(cand_gates[cand_epochs[0]])
            fallback_ep = default_ep if default_ep in cand_logits else cand_epochs[0]

            for k in range(self.num_classes):
                yt_k = labels_np[:, k]
                if selection_metric == "f1_05":
                    best_key: Optional[Tuple[float, float, int, int]] = None
                    best_ep = fallback_ep
                    for ep in cand_epochs:
                        probs_k = 1.0 / (1.0 + np.exp(-np.clip(cand_logits[ep][:, k], -30.0, 30.0)))
                        f1_k, ap_k = _binary_f1_and_ap(yt_k, probs_k, threshold=0.5)
                        score_key = (round(f1_k, 6), round(ap_k, 6), 1 if ep == default_ep else 0, ep)
                        if best_key is None or score_key > best_key:
                            best_key = score_key
                            best_ep = ep
                else:
                    probs_def = 1.0 / (1.0 + np.exp(-np.clip(cand_logits[fallback_ep][:, k], -30.0, 30.0)))
                    _, ap_def = _binary_f1_and_ap(yt_k, probs_def, threshold=0.5)
                    bce_def = _binary_bce_from_logits(yt_k, cand_logits[fallback_ep][:, k])
                    best_ep = fallback_ep
                    best_ap_key: Optional[Tuple[float, float, int, int]] = (
                        round(ap_def, 6),
                        round(-bce_def, 6),
                        1 if fallback_ep == default_ep else 0,
                        fallback_ep,
                    )
                    for ep in cand_epochs:
                        if ep == fallback_ep:
                            continue
                        logits_k = cand_logits[ep][:, k]
                        probs_k = 1.0 / (1.0 + np.exp(-np.clip(logits_k, -30.0, 30.0)))
                        _, ap_k = _binary_f1_and_ap(yt_k, probs_k, threshold=0.5)
                        bce_k = _binary_bce_from_logits(yt_k, logits_k)
                        if bce_k > bce_def + float(max_bce_degradation):
                            continue
                        if not ((ap_k > ap_def + 1e-4) or (abs(ap_k - ap_def) <= 1e-4 and bce_k < bce_def - 1e-4)):
                            continue
                        score_key_ap = (round(ap_k, 6), round(-bce_k, 6), 0, ep)
                        if score_key_ap > best_ap_key:
                            best_ap_key = score_key_ap
                            best_ep = ep

                self.snapshots[k] = copy.deepcopy(self.epoch_head_candidates[best_ep])
                self.snapshot_epochs[k] = int(best_ep)
                cons_logits[:, k] = cand_logits[best_ep][:, k]
                cons_gates[:, k] = cand_gates[best_ep][:, k]

            return cons_logits, labels_np, cons_gates
        finally:
            self._apply_head_state(model, head_backup)
            del cached_batches
            if was_training:
                model.train()

    @torch.no_grad()
    def predict_consolidated_single_trunk(
        self,
        model: PolarAcousticNet,
        bscan: torch.Tensor,
        s_polar: Optional[torch.Tensor] = None,
        polar_coords: Optional[torch.Tensor] = None,
        c2p_grid: Optional[torch.Tensor] = None,
        m_fan: Optional[torch.Tensor] = None,
    ) -> Dict[str, object]:
        """Run shared 2D trunk + PC-ARP once, then score each class k using its peak EMA head snapshot."""
        was_training = model.training
        model.eval()
        live_backup = self._clone_heads(model)
        try:
            feats, r_hat_map, m_fan_resolved = model.extract_pyramid_features(
                bscan, s_polar=s_polar, polar_coords=polar_coords, c2p_grid=c2p_grid, m_fan=m_fan
            )
            bsz = bscan.shape[0]
            logits_out = torch.zeros((bsz, self.num_classes), device=bscan.device, dtype=bscan.dtype)
            z_dir_out = torch.zeros_like(logits_out)
            gate_out = torch.zeros_like(logits_out)

            for k in range(self.num_classes):
                self._apply_head_state(model, self.snapshots[k])
                out_k = model.forward_heads_from_features(feats, r_hat_map, m_fan_resolved)
                logits_out[:, k] = out_k["logits"][:, k].to(dtype=logits_out.dtype)
                z_dir_out[:, k] = out_k["z_dir"][:, k].to(dtype=z_dir_out.dtype)
                gate_out[:, k] = out_k["gate"][:, k].to(dtype=gate_out.dtype)

            return {
                "logits": logits_out,
                "z_dir": z_dir_out,
                "gate": gate_out,
                "snapshot_epochs": dict(self.snapshot_epochs),
            }
        finally:
            self._apply_head_state(model, live_backup)
            if was_training:
                model.train()
