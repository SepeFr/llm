"""Fused Triton kernels for Manifold-Constrained Hyper-Connections (mHC).

Wrapped in standard torch.autograd.Function + @torch.compiler.disable to avoid
PyTorch 2.8's custom_op + checkpoint(use_reentrant=False) AOTAutograd buffer bug,
while keeping 100% fused Triton execution on CUDA (exact PyTorch fallback on CPU).
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:
    _TRITON_AVAILABLE = False


def _sinkhorn_pytorch(logits: torch.Tensor, iters: int) -> torch.Tensor:
    m = torch.exp(logits - logits.amax(dim=-1, keepdim=True))
    for _ in range(iters):
        m = m / (m.sum(dim=-1, keepdim=True) + 1e-12)
        m = m / (m.sum(dim=-2, keepdim=True) + 1e-12)
    return m


if _TRITON_AVAILABLE:

    @triton.jit
    def _sinkhorn_fwd_kernel(
        logits_ptr, out_ptr, r_ptr, c_ptr, argmax_ptr, bt,
        iters: tl.constexpr, N: tl.constexpr, BLOCK_BT: tl.constexpr,
    ):
        pid = tl.program_id(0)
        bt_off = pid * BLOCK_BT + tl.arange(0, BLOCK_BT)
        mask_bt = bt_off < bt
        ij = tl.arange(0, N)

        offs_3d = bt_off[:, None, None] * (N * N) + ij[None, :, None] * N + ij[None, None, :]
        l = tl.load(logits_ptr + offs_3d, mask=mask_bt[:, None, None], other=0.0).to(tl.float32)

        row_max = tl.max(l, axis=2)
        is_max = l == row_max[:, :, None]
        idx_grid = tl.broadcast_to(ij[None, None, :], (BLOCK_BT, N, N))
        argmax = tl.min(tl.where(is_max, idx_grid, N), axis=2)
        offs_2d = bt_off[:, None] * N + ij[None, :]
        tl.store(argmax_ptr + offs_2d, argmax.to(tl.int32), mask=mask_bt[:, None])

        m = tl.exp(l - row_max[:, :, None])
        for k in tl.static_range(iters):
            r = tl.sum(m, axis=2) + 1e-12
            m = m / r[:, :, None]
            c = tl.sum(m, axis=1) + 1e-12
            m = m / c[:, None, :]
            rc_off = bt_off[:, None] * (iters * N) + k * N + ij[None, :]
            tl.store(r_ptr + rc_off, r, mask=mask_bt[:, None])
            tl.store(c_ptr + rc_off, c, mask=mask_bt[:, None])

        tl.store(out_ptr + offs_3d, m, mask=mask_bt[:, None, None])

    @triton.jit
    def _sinkhorn_bwd_kernel(
        dout_ptr, out_ptr, r_ptr, c_ptr, argmax_ptr, dlogits_ptr, bt,
        iters: tl.constexpr, N: tl.constexpr, BLOCK_BT: tl.constexpr,
    ):
        pid = tl.program_id(0)
        bt_off = pid * BLOCK_BT + tl.arange(0, BLOCK_BT)
        mask_bt = bt_off < bt
        ij = tl.arange(0, N)

        offs_3d = bt_off[:, None, None] * (N * N) + ij[None, :, None] * N + ij[None, None, :]
        g = tl.load(dout_ptr + offs_3d, mask=mask_bt[:, None, None], other=0.0).to(tl.float32)
        m = tl.load(out_ptr + offs_3d, mask=mask_bt[:, None, None], other=0.0).to(tl.float32)

        for rev_k in tl.static_range(iters):
            k = iters - 1 - rev_k
            rc_off = bt_off[:, None] * (iters * N) + k * N + ij[None, :]
            c = tl.load(c_ptr + rc_off, mask=mask_bt[:, None], other=1.0)
            r = tl.load(r_ptr + rc_off, mask=mask_bt[:, None], other=1.0)

            dot_c = tl.sum(g * m, axis=1)
            g = (g - dot_c[:, None, :]) / c[:, None, :]
            m = m * c[:, None, :]

            dot_r = tl.sum(g * m, axis=2)
            g = (g - dot_r[:, :, None]) / r[:, :, None]
            m = m * r[:, :, None]

        dl = g * m
        offs_2d = bt_off[:, None] * N + ij[None, :]
        argmax = tl.load(argmax_ptr + offs_2d, mask=mask_bt[:, None], other=0)
        row_sum_dl = tl.sum(dl, axis=2)
        is_argmax = ij[None, None, :] == argmax[:, :, None]
        dl = dl - tl.where(is_argmax, row_sum_dl[:, :, None], 0.0)
        tl.store(dlogits_ptr + offs_3d, dl, mask=mask_bt[:, None, None])

    @triton.jit
    def _mhc_mix_in_fwd_kernel(
        x_ptr, h_pre_ptr, out_ptr, bt, D, N: tl.constexpr, BLOCK_D: tl.constexpr
    ):
        t = tl.program_id(0)
        if t >= bt:
            return
        for d0 in range(0, D, BLOCK_D):
            d_off = d0 + tl.arange(0, BLOCK_D)
            mask = d_off < D
            acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
            for i in tl.static_range(N):
                w = tl.load(h_pre_ptr + t * N + i).to(tl.float32)
                xi = tl.load(x_ptr + (t * N + i) * D + d_off, mask=mask, other=0.0).to(tl.float32)
                acc += w * xi
            tl.store(out_ptr + t * D + d_off, acc, mask=mask)

    @triton.jit
    def _mhc_mix_in_bwd_kernel(
        dout_ptr, x_ptr, h_pre_ptr, dx_ptr, dh_pre_ptr, bt, D, N: tl.constexpr, BLOCK_D: tl.constexpr
    ):
        t = tl.program_id(0)
        if t >= bt:
            return
        for i in tl.static_range(N):
            w = tl.load(h_pre_ptr + t * N + i).to(tl.float32)
            dw = 0.0
            for d0 in range(0, D, BLOCK_D):
                d_off = d0 + tl.arange(0, BLOCK_D)
                mask = d_off < D
                do = tl.load(dout_ptr + t * D + d_off, mask=mask, other=0.0).to(tl.float32)
                xi = tl.load(x_ptr + (t * N + i) * D + d_off, mask=mask, other=0.0).to(tl.float32)
                tl.store(dx_ptr + (t * N + i) * D + d_off, w * do, mask=mask)
                dw += tl.sum(do * xi, axis=0)
            tl.store(dh_pre_ptr + t * N + i, dw)

    @triton.jit
    def _mhc_mix_out_fwd_kernel(
        x_ptr, y_ptr, h_res_ptr, h_post_ptr, out_ptr, bt, D, N: tl.constexpr, BLOCK_D: tl.constexpr
    ):
        t = tl.program_id(0)
        if t >= bt:
            return
        for d0 in range(0, D, BLOCK_D):
            d_off = d0 + tl.arange(0, BLOCK_D)
            mask = d_off < D
            yv = tl.load(y_ptr + t * D + d_off, mask=mask, other=0.0).to(tl.float32)
            for i in tl.static_range(N):
                hp = tl.load(h_post_ptr + t * N + i).to(tl.float32)
                acc = hp * yv
                for j in tl.static_range(N):
                    hr = tl.load(h_res_ptr + (t * N + i) * N + j).to(tl.float32)
                    xj = tl.load(x_ptr + (t * N + j) * D + d_off, mask=mask, other=0.0).to(tl.float32)
                    acc += hr * xj
                tl.store(out_ptr + (t * N + i) * D + d_off, acc, mask=mask)

    @triton.jit
    def _mhc_mix_out_bwd_kernel(
        dout_ptr, x_ptr, y_ptr, h_res_ptr, h_post_ptr,
        dx_ptr, dy_ptr, dh_res_ptr, dh_post_ptr, bt, D, N: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        t = tl.program_id(0)
        if t >= bt:
            return
        for d0 in range(0, D, BLOCK_D):
            d_off = d0 + tl.arange(0, BLOCK_D)
            mask = d_off < D
            dy_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
            for i in tl.static_range(N):
                hp = tl.load(h_post_ptr + t * N + i).to(tl.float32)
                doi = tl.load(dout_ptr + (t * N + i) * D + d_off, mask=mask, other=0.0).to(tl.float32)
                dy_acc += hp * doi
            tl.store(dy_ptr + t * D + d_off, dy_acc, mask=mask)

            for j in tl.static_range(N):
                dx_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
                for i in tl.static_range(N):
                    hr = tl.load(h_res_ptr + (t * N + i) * N + j).to(tl.float32)
                    doi = tl.load(dout_ptr + (t * N + i) * D + d_off, mask=mask, other=0.0).to(tl.float32)
                    dx_acc += hr * doi
                tl.store(dx_ptr + (t * N + j) * D + d_off, dx_acc, mask=mask)

        for i in tl.static_range(N):
            dhp = 0.0
            for d0 in range(0, D, BLOCK_D):
                d_off = d0 + tl.arange(0, BLOCK_D)
                mask = d_off < D
                doi = tl.load(dout_ptr + (t * N + i) * D + d_off, mask=mask, other=0.0).to(tl.float32)
                yv = tl.load(y_ptr + t * D + d_off, mask=mask, other=0.0).to(tl.float32)
                dhp += tl.sum(doi * yv, axis=0)
            tl.store(dh_post_ptr + t * N + i, dhp)
            for j in tl.static_range(N):
                dhr = 0.0
                for d0 in range(0, D, BLOCK_D):
                    d_off = d0 + tl.arange(0, BLOCK_D)
                    mask = d_off < D
                    doi = tl.load(dout_ptr + (t * N + i) * D + d_off, mask=mask, other=0.0).to(tl.float32)
                    xj = tl.load(x_ptr + (t * N + j) * D + d_off, mask=mask, other=0.0).to(tl.float32)
                    dhr += tl.sum(doi * xj, axis=0)
                tl.store(dh_res_ptr + (t * N + i) * N + j, dhr)


class _TritonSinkhornFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits: torch.Tensor, iters: int) -> torch.Tensor:
        bt, n, _ = logits.shape
        logits_c = logits.contiguous().float()
        out = torch.empty((bt, n, n), device=logits.device, dtype=torch.float32)
        r = torch.empty((bt, iters, n), device=logits.device, dtype=torch.float32)
        c = torch.empty((bt, iters, n), device=logits.device, dtype=torch.float32)
        argmax = torch.empty((bt, n), device=logits.device, dtype=torch.int32)
        block_bt = 64 if n <= 4 else 16
        _sinkhorn_fwd_kernel[(triton.cdiv(bt, block_bt),)](
            logits_c, out, r, c, argmax, bt, iters=iters, N=n, BLOCK_BT=block_bt
        )
        ctx.iters = iters
        ctx.save_for_backward(out, r, c, argmax)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        out, r, c, argmax = ctx.saved_tensors
        bt, n, _ = out.shape
        dlogits = torch.empty((bt, n, n), device=out.device, dtype=torch.float32)
        block_bt = 64 if n <= 4 else 16
        _sinkhorn_bwd_kernel[(triton.cdiv(bt, block_bt),)](
            grad_out.contiguous().float(), out, r, c, argmax, dlogits, bt,
            iters=ctx.iters, N=n, BLOCK_BT=block_bt,
        )
        return dlogits, None


class _TritonMixInFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, h_pre: torch.Tensor) -> torch.Tensor:
        bt, n, d = x.shape
        x_c, hp_c = x.contiguous(), h_pre.contiguous()
        out = torch.empty((bt, d), device=x.device, dtype=x.dtype)
        _mhc_mix_in_fwd_kernel[(bt,)](x_c, hp_c, out, bt, d, N=n, BLOCK_D=256)
        ctx.save_for_backward(x_c, hp_c)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_c, hp_c = ctx.saved_tensors
        bt, n, d = x_c.shape
        dx = torch.empty((bt, n, d), device=x_c.device, dtype=x_c.dtype)
        dh_pre = torch.empty((bt, n), device=hp_c.device, dtype=hp_c.dtype)
        _mhc_mix_in_bwd_kernel[(bt,)](
            grad_out.contiguous(), x_c, hp_c, dx, dh_pre, bt, d, N=n, BLOCK_D=256
        )
        return dx, dh_pre


class _TritonMixOutFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, x: torch.Tensor, y: torch.Tensor, h_res: torch.Tensor, h_post: torch.Tensor
    ) -> torch.Tensor:
        bt, n, d = x.shape
        x_c, y_c = x.contiguous(), y.contiguous()
        hr_c, hpo_c = h_res.contiguous(), h_post.contiguous()
        out = torch.empty((bt, n, d), device=x.device, dtype=x.dtype)
        _mhc_mix_out_fwd_kernel[(bt,)](x_c, y_c, hr_c, hpo_c, out, bt, d, N=n, BLOCK_D=256)
        ctx.save_for_backward(x_c, y_c, hr_c, hpo_c)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_c, y_c, hr_c, hpo_c = ctx.saved_tensors
        bt, n, d = x_c.shape
        dx = torch.empty((bt, n, d), device=x_c.device, dtype=x_c.dtype)
        dy = torch.empty((bt, d), device=y_c.device, dtype=y_c.dtype)
        dh_res = torch.empty((bt, n, n), device=hr_c.device, dtype=hr_c.dtype)
        dh_post = torch.empty((bt, n), device=hpo_c.device, dtype=hpo_c.dtype)
        _mhc_mix_out_bwd_kernel[(bt,)](
            grad_out.contiguous(), x_c, y_c, hr_c, hpo_c,
            dx, dy, dh_res, dh_post, bt, d, N=n, BLOCK_D=256,
        )
        return dx, dy, dh_res, dh_post


@torch.compiler.disable
def sinkhorn_knopp(logits: torch.Tensor, iters: int) -> torch.Tensor:
    """Doubly-stochastic Sinkhorn-Knopp projection with fused Triton CUDA path."""
    n = logits.shape[-1]
    if _TRITON_AVAILABLE and logits.is_cuda and n in (2, 4, 8):
        return _TritonSinkhornFn.apply(logits, iters)
    return _sinkhorn_pytorch(logits, iters)


@torch.compiler.disable
def mhc_mix_in(x: torch.Tensor, h_pre: torch.Tensor) -> torch.Tensor:
    """Fused Triton H_pre @ X for CUDA n in {2, 4}; exact bmm fallback otherwise."""
    b, t, n, d = x.shape
    x3 = x.reshape(b * t, n, d)
    if _TRITON_AVAILABLE and x.is_cuda and n in (2, 4):
        return _TritonMixInFn.apply(x3, h_pre).reshape(b, t, d)
    return torch.bmm(h_pre.to(x.dtype).unsqueeze(1), x3).reshape(b, t, d)


@torch.compiler.disable
def mhc_mix_out(
    x: torch.Tensor, y: torch.Tensor, h_res: torch.Tensor, h_post: torch.Tensor
) -> torch.Tensor:
    """Fused Triton H_res @ X + H_post * y for CUDA n in {2, 4}; exact bmm fallback otherwise."""
    b, t, n, d = x.shape
    x3 = x.reshape(b * t, n, d)
    y2 = y.reshape(b * t, d)
    if _TRITON_AVAILABLE and x.is_cuda and n in (2, 4):
        return _TritonMixOutFn.apply(x3, y2, h_res, h_post).reshape(b, t, n, d)
    out = torch.bmm(h_res.to(x.dtype), x3) + h_post.to(x.dtype).unsqueeze(-1) * y2.unsqueeze(1)
    return out.reshape(b, t, n, d)
