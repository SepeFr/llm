"""Multi-Token Prediction (Hard-MTP and Soft-MTP) auxiliary head and gradient router.

References:
- Multi-Token Prediction Done Right (arXiv:2610.38331v1)
- Official Soft-MTP implementation (https://github.com/JaydenTeoh/Soft-MTP)

Design invariants:
1. Causal safety: the t+2 auxiliary head operates strictly on backbone state h_t
   (never peeks at x_{t+1} or x_{t+2}), and never alters next-token logits or
   validation scoring.
2. Parameter parity: Hard-MTP and Soft-MTP share the exact same MTPProjectionHead
   and tied output embedding (0 extra parameters for Soft-MTP vs Hard-MTP).
3. Exact Soft-MTP gradient identity: using straight-through routing on the aligned
   hidden gradients (h_ntp[:, 1:] -> h_mtp[:, :]), the gradient w.r.t. h_mtp equals
   grad_{h_mtp} [ (1 - alpha) * CE(W h_mtp, y_{t+1}) + alpha * KL(sg(p_T) || p_S) ]
   to machine precision without materializing [B, T, V] logits.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MTPProjectionHead(nn.Module):
    """Lightweight residual ReLU^2 projection head for t+2 prediction (tied lm_head)."""

    def __init__(self, d_model: int, hidden_dim: int = 1280, rms_eps: float = 1e-6):
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError("mtp_hidden_dim must be positive")
        self.norm1 = nn.RMSNorm(d_model, eps=rms_eps)
        self.fc1 = nn.Linear(d_model, hidden_dim, bias=False)
        self.fc2 = nn.Linear(hidden_dim, d_model, bias=False)
        self.out_norm = nn.RMSNorm(d_model, eps=rms_eps)

    def zero_init_residual(self) -> None:
        nn.init.zeros_(self.fc2.weight)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        delta = self.fc2(F.relu(self.fc1(self.norm1(h))).square()).to(h.dtype)
        return self.out_norm(h + delta).to(h.dtype)


class _SoftMTPRoute(torch.autograd.Function):
    """Straight-through gradient router for Soft-MTP self-distillation.

    Forward is the exact identity (h_ntp, h_mtp).
    Backward leaves grad_h_ntp completely untouched and routes
      grad_h_mtp <- grad_h_mtp - (mtp_weight * soft_alpha * T / (T - 1)) * sg(grad_h_ntp[:, 1:])
    which is algebraically exact for:
      L_soft = (1 - alpha) * CE(W h_mtp, y_{t+1}) + alpha * KL(sg(p_T) || p_S)
    when both CE calls share the same linear projection W and candidate support.
    """

    @staticmethod
    def forward(
        ctx,
        h_ntp: torch.Tensor,
        h_mtp: torch.Tensor,
        mtp_weight: float,
        soft_alpha: float,
    ):
        ctx.mtp_weight = float(mtp_weight)
        ctx.soft_alpha = float(soft_alpha)
        ctx.seq_len = int(h_ntp.size(1))
        return h_ntp, h_mtp

    @staticmethod
    def backward(ctx, grad_h_ntp: torch.Tensor, grad_h_mtp: torch.Tensor):
        if ctx.soft_alpha != 0.0 and ctx.mtp_weight != 0.0 and ctx.seq_len > 1:
            scale = ctx.mtp_weight * ctx.soft_alpha * (ctx.seq_len / float(ctx.seq_len - 1))
            routed = grad_h_ntp[:, 1:, :].detach().to(grad_h_mtp.dtype)
            grad_h_mtp = grad_h_mtp - scale * routed
        return grad_h_ntp, grad_h_mtp, None, None


def soft_mtp_route(
    h_ntp: torch.Tensor,
    h_mtp: torch.Tensor,
    *,
    mtp_weight: float,
    soft_alpha: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply straight-through Soft-MTP gradient routing between aligned NTP and MTP states."""
    return _SoftMTPRoute.apply(h_ntp, h_mtp, mtp_weight, soft_alpha)
