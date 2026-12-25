"""
Modern Multi-Label & Safe Multi-Task SOTA Comparators (`src/sota_comparators.py`)
===================================================================================
Provides matched comparator heads, losses, and optimization baselines run under
the exact same preprocessing, resolution, augmentation, and seed protocols as `PolarAcousticNet`:
1. `Query2LabelHead`: Transformer-decoder spatial label queries (Liu et al., 2021).
2. `AsymmetricLoss`: Re-exported directly from `src/losses.py` (Ben-Baruch et al., ICCV 2021).
3. `pcgrad_backward`: Gradient surgery across task losses (Yu et al., NeurIPS 2020).
4. `OOFDistillationLoss`: Out-of-fold specialist logit distillation into a joint trunk.
"""

from __future__ import annotations

import os
import random
import sys
from typing import Iterable, List

import torch
from torch import nn
from torch.nn import functional as F

_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from losses import AsymmetricLoss  # noqa: E402,F401


class Query2LabelHead(nn.Module):
    """
    Matched Cartesian Query2Label baseline (Liu et al., 2021):
    Projects a single final spatial feature map `(B, C, H, W)` to `hidden_dim`,
    applies sinusoidal 2D positional encoding, runs transformer decoder cross-attention
    with `K` learnable label queries, and predicts `K` class logits.
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int = 5,
        hidden_dim: int = 192,
        num_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, hidden_dim, kernel_size=1)
        self.query_embed = nn.Parameter(torch.randn(num_classes, hidden_dim) * 0.02)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.class_weight = nn.Parameter(torch.randn(num_classes, hidden_dim) * 0.02)
        self.class_bias = nn.Parameter(torch.zeros(num_classes))

    @staticmethod
    def _build_2d_sincos(h: int, w: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        half = dim // 2
        q_dim = max(1, half // 2)
        omega = torch.exp(-torch.arange(q_dim, device=device, dtype=dtype) * (torch.log(torch.tensor(10000.0)) / max(1, q_dim)))
        ys = torch.linspace(-1.0, 1.0, h, device=device, dtype=dtype)[:, None]
        xs = torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype)[None, :]
        y_emb = ys.unsqueeze(-1) * omega.view(1, 1, -1)
        x_emb = xs.unsqueeze(-1) * omega.view(1, 1, -1)
        pos = torch.cat(
            [
                torch.sin(y_emb).expand(h, w, q_dim),
                torch.cos(y_emb).expand(h, w, q_dim),
                torch.sin(x_emb).expand(h, w, q_dim),
                torch.cos(x_emb).expand(h, w, q_dim),
            ],
            dim=-1,
        )
        if pos.shape[-1] < dim:
            pad = torch.zeros((h, w, dim - pos.shape[-1]), device=device, dtype=dtype)
            pos = torch.cat([pos, pad], dim=-1)
        return pos[..., :dim].reshape(1, h * w, dim)

    def forward(self, spatial_feat: torch.Tensor) -> torch.Tensor:
        bsz, _, h, w = spatial_feat.shape
        x = self.proj(spatial_feat)  # (B, D, H, W)
        mem = x.flatten(2).transpose(1, 2)  # (B, HW, D)
        pos = self._build_2d_sincos(h, w, mem.shape[-1], mem.device, mem.dtype)
        q = self.query_embed.to(dtype=mem.dtype).unsqueeze(0).expand(bsz, -1, -1)
        attn_out, _ = self.cross_attn(q, mem + pos, mem, need_weights=False)
        h1 = self.norm1(q + attn_out)
        h2 = self.norm2(h1 + self.ffn(h1))
        logits = (h2 * self.class_weight.unsqueeze(0)).sum(dim=-1) + self.class_bias.unsqueeze(0)
        return logits


def pcgrad_backward(
    task_losses: List[torch.Tensor],
    shared_params: Iterable[nn.Parameter],
    seed: int = 0,
) -> None:
    """
    Exact PCGrad gradient surgery (Yu et al., NeurIPS 2020) over `K` per-task losses.
    Computes flat per-task gradients over `shared_params`, projects conflicting task
    gradients (`g_i · g_j < 0`) onto the normal plane of `g_j` in a deterministic
    shuffled task order, and writes the averaged projected gradient into `param.grad`.
    """
    params = [p for p in shared_params if p.requires_grad]
    if not params or not task_losses:
        return

    task_vecs: List[torch.Tensor] = []
    n_tasks = len(task_losses)
    for t_idx, loss_t in enumerate(task_losses):
        grads = torch.autograd.grad(
            loss_t,
            params,
            retain_graph=(t_idx < n_tasks - 1),
            allow_unused=True,
        )
        flat = torch.cat(
            [(g if g is not None else torch.zeros_like(p)).reshape(-1) for g, p in zip(grads, params)]
        )
        task_vecs.append(flat)

    rng = random.Random(seed)
    proj_vecs: List[torch.Tensor] = []
    for i in range(n_tasks):
        g_i = task_vecs[i].clone()
        order = [j for j in range(n_tasks) if j != i]
        rng.shuffle(order)
        for j in order:
            g_j = task_vecs[j]
            dot = torch.dot(g_i, g_j)
            denom = torch.dot(g_j, g_j).clamp_min(1e-12)
            g_i = torch.where(dot < 0.0, g_i - (dot / denom) * g_j, g_i)
        proj_vecs.append(g_i)

    mean_grad = torch.stack(proj_vecs, dim=0).mean(dim=0)
    offset = 0
    for p in params:
        numel = p.numel()
        g_slice = mean_grad[offset : offset + numel].view_as(p)
        if p.grad is None:
            p.grad = g_slice.clone()
        else:
            p.grad.copy_(g_slice)
        offset += numel


class OOFDistillationLoss(nn.Module):
    """
    Out-of-fold specialist teacher distillation comparator (`C_OOF_Distill`),
    combining hard-label BCE/ASL supervision with temperature-scaled teacher soft
    probabilities from the `5x` single-task OOF donors.
    """

    def __init__(self, alpha_distill: float = 0.5, temperature: float = 1.5, pos_weight: torch.Tensor | None = None):
        super().__init__()
        self.alpha_distill = float(alpha_distill)
        self.temperature = float(temperature)
        self.register_buffer("pos_weight", pos_weight)

    def forward(
        self,
        student_logits: torch.Tensor,
        oof_teacher_logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        pw = self.pos_weight.to(student_logits.device) if self.pos_weight is not None else None
        hard = F.binary_cross_entropy_with_logits(student_logits, targets, pos_weight=pw)
        t = self.temperature
        soft_targets = torch.sigmoid(oof_teacher_logits.detach() / t)
        distill = F.binary_cross_entropy_with_logits(student_logits / t, soft_targets) * (t * t)
        return (1.0 - self.alpha_distill) * hard + self.alpha_distill * distill
