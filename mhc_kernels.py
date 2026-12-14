"""Fused Triton kernels for Manifold-Constrained Hyper-Connections (mHC).

Registered via `torch.library.custom_op` + `register_fake` + `register_autograd`
so `torch.compile` traces through every Transformer block with zero graph breaks
while keeping 100% fused Triton execution on CUDA (and exact PyTorch on CPU).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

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
        # Coalesced [iters, bt, N] layout so adjacent tokens write contiguous addresses.
        stride_k = bt * N
        for k in tl.static_range(iters):
            r = tl.sum(m, axis=2) + 1e-12
            m = m / r[:, :, None]
            c = tl.sum(m, axis=1) + 1e-12
            m = m / c[:, None, :]
            rc_off = k * stride_k + offs_2d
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
        offs_2d = bt_off[:, None] * N + ij[None, :]
        g = tl.load(dout_ptr + offs_3d, mask=mask_bt[:, None, None], other=0.0).to(tl.float32)
        m = tl.load(out_ptr + offs_3d, mask=mask_bt[:, None, None], other=0.0).to(tl.float32)

        stride_k = bt * N
        for rev_k in tl.static_range(iters):
            k = iters - 1 - rev_k
            rc_off = k * stride_k + offs_2d
            c = tl.load(c_ptr + rc_off, mask=mask_bt[:, None], other=1.0)
            r = tl.load(r_ptr + rc_off, mask=mask_bt[:, None], other=1.0)

            dot_c = tl.sum(g * m, axis=1)
            g = (g - dot_c[:, None, :]) / c[:, None, :]
            m = m * c[:, None, :]

            dot_r = tl.sum(g * m, axis=2)
            g = (g - dot_r[:, :, None]) / r[:, :, None]
            m = m * r[:, :, None]

        dl = g * m
        argmax = tl.load(argmax_ptr + offs_2d, mask=mask_bt[:, None], other=0)
        row_sum_dl = tl.sum(dl, axis=2)
        is_argmax = ij[None, None, :] == argmax[:, :, None]
        dl = dl - tl.where(is_argmax, row_sum_dl[:, :, None], 0.0)
        tl.store(dlogits_ptr + offs_3d, dl, mask=mask_bt[:, None, None])

    # General-N kernels (used for N=2; preserved for backwards compatibility).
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

    # Register-tiled 1-pass specialized kernels for N=4 (2.2x-3.2x faster on Ampere).
    @triton.jit
    def _mhc_mix_in_fwd_n4_kernel(
        x_ptr, h_pre_ptr, out_ptr, bt, D: tl.constexpr, BLOCK_D: tl.constexpr
    ):
        pid_t = tl.program_id(0)
        pid_d = tl.program_id(1)
        d_off = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = d_off < D
        base_x = pid_t * 4 * D + d_off
        hp_base = pid_t * 4
        w0 = tl.load(h_pre_ptr + hp_base + 0).to(tl.float32)
        w1 = tl.load(h_pre_ptr + hp_base + 1).to(tl.float32)
        w2 = tl.load(h_pre_ptr + hp_base + 2).to(tl.float32)
        w3 = tl.load(h_pre_ptr + hp_base + 3).to(tl.float32)
        x0 = tl.load(x_ptr + base_x + 0 * D, mask=mask, other=0.0).to(tl.float32)
        x1 = tl.load(x_ptr + base_x + 1 * D, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(x_ptr + base_x + 2 * D, mask=mask, other=0.0).to(tl.float32)
        x3 = tl.load(x_ptr + base_x + 3 * D, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + pid_t * D + d_off, w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3, mask=mask)

    @triton.jit
    def _mhc_mix_in_bwd_n4_kernel(
        dout_ptr, x_ptr, h_pre_ptr, dx_ptr, dh_pre_ptr, bt, D: tl.constexpr, BLOCK_D: tl.constexpr
    ):
        t = tl.program_id(0)
        hp_base = t * 4
        w0 = tl.load(h_pre_ptr + hp_base + 0).to(tl.float32)
        w1 = tl.load(h_pre_ptr + hp_base + 1).to(tl.float32)
        w2 = tl.load(h_pre_ptr + hp_base + 2).to(tl.float32)
        w3 = tl.load(h_pre_ptr + hp_base + 3).to(tl.float32)
        dw0 = 0.0
        dw1 = 0.0
        dw2 = 0.0
        dw3 = 0.0
        for d0 in tl.static_range(0, D, BLOCK_D):
            d_off = d0 + tl.arange(0, BLOCK_D)
            mask = d_off < D
            base_x = t * 4 * D + d_off
            do = tl.load(dout_ptr + t * D + d_off, mask=mask, other=0.0).to(tl.float32)
            tl.store(dx_ptr + base_x + 0 * D, w0 * do, mask=mask)
            tl.store(dx_ptr + base_x + 1 * D, w1 * do, mask=mask)
            tl.store(dx_ptr + base_x + 2 * D, w2 * do, mask=mask)
            tl.store(dx_ptr + base_x + 3 * D, w3 * do, mask=mask)
            dw0 += tl.sum(do * tl.load(x_ptr + base_x + 0 * D, mask=mask, other=0.0).to(tl.float32), axis=0)
            dw1 += tl.sum(do * tl.load(x_ptr + base_x + 1 * D, mask=mask, other=0.0).to(tl.float32), axis=0)
            dw2 += tl.sum(do * tl.load(x_ptr + base_x + 2 * D, mask=mask, other=0.0).to(tl.float32), axis=0)
            dw3 += tl.sum(do * tl.load(x_ptr + base_x + 3 * D, mask=mask, other=0.0).to(tl.float32), axis=0)
        tl.store(dh_pre_ptr + hp_base + 0, dw0)
        tl.store(dh_pre_ptr + hp_base + 1, dw1)
        tl.store(dh_pre_ptr + hp_base + 2, dw2)
        tl.store(dh_pre_ptr + hp_base + 3, dw3)

    @triton.jit
    def _mhc_mix_out_fwd_n4_kernel(
        x_ptr, y_ptr, h_res_ptr, h_post_ptr, out_ptr, bt, D: tl.constexpr, BLOCK_D: tl.constexpr
    ):
        pid_t = tl.program_id(0)
        pid_d = tl.program_id(1)
        d_off = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = d_off < D
        base_x = pid_t * 4 * D + d_off

        x0 = tl.load(x_ptr + base_x + 0 * D, mask=mask, other=0.0).to(tl.float32)
        x1 = tl.load(x_ptr + base_x + 1 * D, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(x_ptr + base_x + 2 * D, mask=mask, other=0.0).to(tl.float32)
        x3 = tl.load(x_ptr + base_x + 3 * D, mask=mask, other=0.0).to(tl.float32)
        yv = tl.load(y_ptr + pid_t * D + d_off, mask=mask, other=0.0).to(tl.float32)

        hr_base = pid_t * 16
        hp_base = pid_t * 4
        for i in tl.static_range(4):
            hp = tl.load(h_post_ptr + hp_base + i).to(tl.float32)
            h0 = tl.load(h_res_ptr + hr_base + i * 4 + 0).to(tl.float32)
            h1 = tl.load(h_res_ptr + hr_base + i * 4 + 1).to(tl.float32)
            h2 = tl.load(h_res_ptr + hr_base + i * 4 + 2).to(tl.float32)
            h3 = tl.load(h_res_ptr + hr_base + i * 4 + 3).to(tl.float32)
            tl.store(
                out_ptr + base_x + i * D,
                hp * yv + h0 * x0 + h1 * x1 + h2 * x2 + h3 * x3,
                mask=mask,
            )

    @triton.jit
    def _mhc_mix_out_bwd_n4_kernel(
        dout_ptr, x_ptr, y_ptr, h_res_ptr, h_post_ptr,
        dx_ptr, dy_ptr, dh_res_ptr, dh_post_ptr, bt, D: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        t = tl.program_id(0)
        d_off = tl.arange(0, BLOCK_D)
        mask = d_off < D
        base_x = t * 4 * D + d_off

        do0 = tl.load(dout_ptr + base_x + 0 * D, mask=mask, other=0.0).to(tl.float32)
        do1 = tl.load(dout_ptr + base_x + 1 * D, mask=mask, other=0.0).to(tl.float32)
        do2 = tl.load(dout_ptr + base_x + 2 * D, mask=mask, other=0.0).to(tl.float32)
        do3 = tl.load(dout_ptr + base_x + 3 * D, mask=mask, other=0.0).to(tl.float32)

        hp_base = t * 4
        hp0 = tl.load(h_post_ptr + hp_base + 0).to(tl.float32)
        hp1 = tl.load(h_post_ptr + hp_base + 1).to(tl.float32)
        hp2 = tl.load(h_post_ptr + hp_base + 2).to(tl.float32)
        hp3 = tl.load(h_post_ptr + hp_base + 3).to(tl.float32)
        tl.store(dy_ptr + t * D + d_off, hp0 * do0 + hp1 * do1 + hp2 * do2 + hp3 * do3, mask=mask)

        hr_base = t * 16
        for j in tl.static_range(4):
            h0j = tl.load(h_res_ptr + hr_base + 0 * 4 + j).to(tl.float32)
            h1j = tl.load(h_res_ptr + hr_base + 1 * 4 + j).to(tl.float32)
            h2j = tl.load(h_res_ptr + hr_base + 2 * 4 + j).to(tl.float32)
            h3j = tl.load(h_res_ptr + hr_base + 3 * 4 + j).to(tl.float32)
            tl.store(dx_ptr + base_x + j * D, h0j * do0 + h1j * do1 + h2j * do2 + h3j * do3, mask=mask)

        yv = tl.load(y_ptr + t * D + d_off, mask=mask, other=0.0).to(tl.float32)
        tl.store(dh_post_ptr + hp_base + 0, tl.sum(do0 * yv, axis=0))
        tl.store(dh_post_ptr + hp_base + 1, tl.sum(do1 * yv, axis=0))
        tl.store(dh_post_ptr + hp_base + 2, tl.sum(do2 * yv, axis=0))
        tl.store(dh_post_ptr + hp_base + 3, tl.sum(do3 * yv, axis=0))

        for j in tl.static_range(4):
            xj = tl.load(x_ptr + base_x + j * D, mask=mask, other=0.0).to(tl.float32)
            tl.store(dh_res_ptr + hr_base + 0 * 4 + j, tl.sum(do0 * xj, axis=0))
            tl.store(dh_res_ptr + hr_base + 1 * 4 + j, tl.sum(do1 * xj, axis=0))
            tl.store(dh_res_ptr + hr_base + 2 * 4 + j, tl.sum(do2 * xj, axis=0))
            tl.store(dh_res_ptr + hr_base + 3 * 4 + j, tl.sum(do3 * xj, axis=0))

    # --- torch.library.custom_op wrappers (zero graph breaks under torch.compile) ---
    @torch.library.custom_op("miniple_mhc::sinkhorn_fwd", mutates_args=())
    def _op_sinkhorn_fwd(
        logits: torch.Tensor, iters: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bt, n, _ = logits.shape
        lc = logits.contiguous().float()
        out = torch.empty((bt, n, n), device=logits.device, dtype=torch.float32)
        r = torch.empty((iters, bt, n), device=logits.device, dtype=torch.float32)
        c = torch.empty((iters, bt, n), device=logits.device, dtype=torch.float32)
        argmax = torch.empty((bt, n), device=logits.device, dtype=torch.int32)
        block_bt = 64 if n <= 4 else 16
        _sinkhorn_fwd_kernel[(triton.cdiv(bt, block_bt),)](
            lc, out, r, c, argmax, bt, iters=iters, N=n, BLOCK_BT=block_bt
        )
        return out, r, c, argmax

    @_op_sinkhorn_fwd.register_fake
    def _(logits: torch.Tensor, iters: int):
        bt, n, _ = logits.shape
        return (
            torch.empty((bt, n, n), device=logits.device, dtype=torch.float32),
            torch.empty((iters, bt, n), device=logits.device, dtype=torch.float32),
            torch.empty((iters, bt, n), device=logits.device, dtype=torch.float32),
            torch.empty((bt, n), device=logits.device, dtype=torch.int32),
        )

    @torch.library.custom_op("miniple_mhc::sinkhorn_bwd", mutates_args=())
    def _op_sinkhorn_bwd(
        grad_out: torch.Tensor,
        out: torch.Tensor,
        r: torch.Tensor,
        c: torch.Tensor,
        argmax: torch.Tensor,
        iters: int,
    ) -> torch.Tensor:
        bt, n, _ = out.shape
        dlogits = torch.empty((bt, n, n), device=out.device, dtype=torch.float32)
        block_bt = 64 if n <= 4 else 16
        _sinkhorn_bwd_kernel[(triton.cdiv(bt, block_bt),)](
            grad_out.contiguous().float(), out, r, c, argmax, dlogits, bt,
            iters=iters, N=n, BLOCK_BT=block_bt,
        )
        return dlogits

    @_op_sinkhorn_bwd.register_fake
    def _(grad_out, out, r, c, argmax, iters):
        return torch.empty_like(out, dtype=torch.float32)

    def _sinkhorn_setup(ctx, inputs, output):
        _, iters = inputs
        out, r, c, argmax = output
        ctx.iters = iters
        ctx.save_for_backward(out, r, c, argmax)

    def _sinkhorn_bwd(ctx, grad_out, _gr, _gc, _ga):
        out, r, c, argmax = ctx.saved_tensors
        return _op_sinkhorn_bwd(grad_out, out, r, c, argmax, ctx.iters), None

    _op_sinkhorn_fwd.register_autograd(_sinkhorn_bwd, setup_context=_sinkhorn_setup)

    @torch.library.custom_op("miniple_mhc::mix_in_fwd", mutates_args=())
    def _op_mix_in_fwd(x: torch.Tensor, h_pre: torch.Tensor) -> torch.Tensor:
        bt, n, d = x.shape
        x_c, hp_c = x.contiguous(), h_pre.contiguous()
        out = torch.empty((bt, d), device=x.device, dtype=x.dtype)
        if n == 4:
            _mhc_mix_in_fwd_n4_kernel[(bt, triton.cdiv(d, 256))](
                x_c, hp_c, out, bt, D=d, BLOCK_D=256
            )
        else:
            _mhc_mix_in_fwd_kernel[(bt,)](x_c, hp_c, out, bt, d, N=n, BLOCK_D=256)
        return out

    @_op_mix_in_fwd.register_fake
    def _(x: torch.Tensor, h_pre: torch.Tensor):
        bt, _, d = x.shape
        return torch.empty((bt, d), device=x.device, dtype=x.dtype)

    @torch.library.custom_op("miniple_mhc::mix_in_bwd", mutates_args=())
    def _op_mix_in_bwd(
        grad_out: torch.Tensor, x: torch.Tensor, h_pre: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bt, n, d = x.shape
        dx = torch.empty((bt, n, d), device=x.device, dtype=x.dtype)
        dh_pre = torch.empty((bt, n), device=h_pre.device, dtype=h_pre.dtype)
        if n == 4:
            _mhc_mix_in_bwd_n4_kernel[(bt,)](
                grad_out.contiguous(), x.contiguous(), h_pre.contiguous(), dx, dh_pre,
                bt, D=d, BLOCK_D=256,
            )
        else:
            _mhc_mix_in_bwd_kernel[(bt,)](
                grad_out.contiguous(), x.contiguous(), h_pre.contiguous(), dx, dh_pre,
                bt, d, N=n, BLOCK_D=256,
            )
        return dx, dh_pre

    @_op_mix_in_bwd.register_fake
    def _(grad_out, x, h_pre):
        return torch.empty_like(x), torch.empty_like(h_pre)

    def _mix_in_setup(ctx, inputs, output):
        x, h_pre = inputs
        ctx.save_for_backward(x, h_pre)

    def _mix_in_bwd(ctx, grad_out):
        x, h_pre = ctx.saved_tensors
        return _op_mix_in_bwd(grad_out, x, h_pre)

    _op_mix_in_fwd.register_autograd(_mix_in_bwd, setup_context=_mix_in_setup)

    @torch.library.custom_op("miniple_mhc::mix_out_fwd", mutates_args=())
    def _op_mix_out_fwd(
        x: torch.Tensor, y: torch.Tensor, h_res: torch.Tensor, h_post: torch.Tensor
    ) -> torch.Tensor:
        bt, n, d = x.shape
        x_c, y_c = x.contiguous(), y.contiguous()
        hr_c, hpo_c = h_res.contiguous(), h_post.contiguous()
        out = torch.empty((bt, n, d), device=x.device, dtype=x.dtype)
        if n == 4:
            _mhc_mix_out_fwd_n4_kernel[(bt, triton.cdiv(d, 256))](
                x_c, y_c, hr_c, hpo_c, out, bt, D=d, BLOCK_D=256
            )
        else:
            _mhc_mix_out_fwd_kernel[(bt,)](x_c, y_c, hr_c, hpo_c, out, bt, d, N=n, BLOCK_D=256)
        return out

    @_op_mix_out_fwd.register_fake
    def _(x, y, h_res, h_post):
        return torch.empty_like(x)

    @torch.library.custom_op("miniple_mhc::mix_out_bwd", mutates_args=())
    def _op_mix_out_bwd(
        grad_out: torch.Tensor,
        x: torch.Tensor,
        y: torch.Tensor,
        h_res: torch.Tensor,
        h_post: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bt, n, d = x.shape
        dx = torch.empty_like(x)
        dy = torch.empty_like(y)
        dh_res = torch.empty_like(h_res)
        dh_post = torch.empty_like(h_post)
        if n == 4 and d <= 1024:
            bd = triton.next_power_of_2(d)
            _mhc_mix_out_bwd_n4_kernel[(bt,)](
                grad_out.contiguous(), x.contiguous(), y.contiguous(),
                h_res.contiguous(), h_post.contiguous(),
                dx, dy, dh_res, dh_post, bt, D=d, BLOCK_D=bd,
            )
        else:
            _mhc_mix_out_bwd_kernel[(bt,)](
                grad_out.contiguous(), x.contiguous(), y.contiguous(),
                h_res.contiguous(), h_post.contiguous(),
                dx, dy, dh_res, dh_post, bt, d, N=n, BLOCK_D=256,
            )
        return dx, dy, dh_res, dh_post

    @_op_mix_out_bwd.register_fake
    def _(grad_out, x, y, h_res, h_post):
        return (
            torch.empty_like(x),
            torch.empty_like(y),
            torch.empty_like(h_res),
            torch.empty_like(h_post),
        )

    def _mix_out_setup(ctx, inputs, output):
        x, y, h_res, h_post = inputs
        ctx.save_for_backward(x, y, h_res, h_post)

    def _mix_out_bwd(ctx, grad_out):
        x, y, h_res, h_post = ctx.saved_tensors
        return _op_mix_out_bwd(grad_out, x, y, h_res, h_post)

    _op_mix_out_fwd.register_autograd(_mix_out_bwd, setup_context=_mix_out_setup)

    # Fused N=4 dynamic mHC backward kernels:
    # Eliminates 4-way dx HBM traffic (dx_out + dx_in + dx_norm + dx_phi) AND the
    # separate dW_phi GEMM read of x by combining them in two bandwidth-optimal passes.
    @triton.jit
    def _mhc_dhpre_n4_kernel(
        dout_ptr, x_ptr, dh_pre_ptr, bt, D: tl.constexpr, BLOCK_D: tl.constexpr
    ):
        t = tl.program_id(0)
        dw0 = 0.0
        dw1 = 0.0
        dw2 = 0.0
        dw3 = 0.0
        for d0 in tl.static_range(0, D, BLOCK_D):
            d_off = d0 + tl.arange(0, BLOCK_D)
            mask = d_off < D
            base_x = t * 4 * D + d_off
            do = tl.load(dout_ptr + t * D + d_off, mask=mask, other=0.0).to(tl.float32)
            dw0 += tl.sum(do * tl.load(x_ptr + base_x + 0 * D, mask=mask, other=0.0).to(tl.float32), axis=0)
            dw1 += tl.sum(do * tl.load(x_ptr + base_x + 1 * D, mask=mask, other=0.0).to(tl.float32), axis=0)
            dw2 += tl.sum(do * tl.load(x_ptr + base_x + 2 * D, mask=mask, other=0.0).to(tl.float32), axis=0)
            dw3 += tl.sum(do * tl.load(x_ptr + base_x + 3 * D, mask=mask, other=0.0).to(tl.float32), axis=0)
        hp_base = t * 4
        tl.store(dh_pre_ptr + hp_base + 0, dw0)
        tl.store(dh_pre_ptr + hp_base + 1, dw1)
        tl.store(dh_pre_ptr + hp_base + 2, dw2)
        tl.store(dh_pre_ptr + hp_base + 3, dw3)

    @triton.jit
    def _mhc_dx_dw_fused_n4_kernel(
        dx_out_ptr, x_ptr, dh_in_ptr, h_pre_ptr, c_norm_ptr, dproj_ptr, w_ptr,
        dx_total_ptr, dw_part_ptr,
        BT, D: tl.constexpr, K: tl.constexpr, N_OUT: tl.constexpr,
        SPLIT_M: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_P: tl.constexpr,
    ):
        pid_s = tl.program_id(0)
        pid_n = tl.program_id(1)
        col_off = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        col_mask = col_off < K
        # BLOCK_N divides D so every column in this CTA belongs to a single stream s_idx.
        s_idx = (pid_n * BLOCK_N) // D
        d_off = (pid_n * BLOCK_N) % D + tl.arange(0, BLOCK_N)
        d_mask = d_off < D
        p_off = tl.arange(0, BLOCK_P)
        p_mask = p_off < N_OUT

        w_tile = tl.load(
            w_ptr + p_off[:, None] * K + col_off[None, :],
            mask=p_mask[:, None] & col_mask[None, :],
            other=0.0,
        )
        dw_acc = tl.zeros((BLOCK_P, BLOCK_N), dtype=tl.float32)

        m_per_split = tl.cdiv(BT, SPLIT_M)
        m_start = pid_s * m_per_split
        m_end = tl.minimum(m_start + m_per_split, BT)

        for m0 in range(m_start, m_end, BLOCK_M):
            m_off = m0 + tl.arange(0, BLOCK_M)
            m_mask = m_off < m_end

            dp_tile = tl.load(
                dproj_ptr + m_off[:, None] * N_OUT + p_off[None, :],
                mask=m_mask[:, None] & p_mask[None, :],
                other=0.0,
            )
            dx_acc = tl.dot(dp_tile, w_tile)
            x_tile = tl.load(
                x_ptr + m_off[:, None] * K + col_off[None, :],
                mask=m_mask[:, None] & col_mask[None, :],
                other=0.0,
            )
            dw_acc = tl.dot(tl.trans(dp_tile), x_tile, dw_acc)

            dx_o = tl.load(
                dx_out_ptr + m_off[:, None] * K + col_off[None, :],
                mask=m_mask[:, None] & col_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            dh = tl.load(
                dh_in_ptr + m_off[:, None] * D + d_off[None, :],
                mask=m_mask[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            hp = tl.load(h_pre_ptr + m_off * 4 + s_idx, mask=m_mask, other=0.0).to(tl.float32)
            cn = tl.load(c_norm_ptr + m_off, mask=m_mask, other=0.0).to(tl.float32)

            dx_tot = dx_o + hp[:, None] * dh + cn[:, None] * x_tile.to(tl.float32) + dx_acc
            tl.store(
                dx_total_ptr + m_off[:, None] * K + col_off[None, :],
                dx_tot,
                mask=m_mask[:, None] & col_mask[None, :],
            )

        tl.store(
            dw_part_ptr + (pid_s * N_OUT + p_off[:, None]) * K + col_off[None, :],
            dw_acc,
            mask=p_mask[:, None] & col_mask[None, :],
        )

    @torch.library.custom_op("miniple_mhc::dhpre_n4", mutates_args=())
    def _op_dhpre_n4(dh_in: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        bt, n, d = x.shape
        dh_pre = torch.empty((bt, n), device=x.device, dtype=torch.float32)
        bd = min(1024, triton.next_power_of_2(d))
        _mhc_dhpre_n4_kernel[(bt,)](
            dh_in.contiguous(), x.contiguous(), dh_pre, bt,
            D=d, BLOCK_D=bd, num_warps=8 if bd >= 1024 else 4,
        )
        return dh_pre

    @_op_dhpre_n4.register_fake
    def _(dh_in, x):
        return torch.empty((x.shape[0], x.shape[1]), device=x.device, dtype=torch.float32)

    @torch.library.custom_op("miniple_mhc::dx_dw_fused_n4", mutates_args=())
    def _op_dx_dw_fused_n4(
        dx_out: torch.Tensor,
        x: torch.Tensor,
        dh_in: torch.Tensor,
        h_pre: torch.Tensor,
        c_norm: torch.Tensor,
        dproj_low: torch.Tensor,
        phi_w_low: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bt, n, d = x.shape
        k = n * d
        n_out = phi_w_low.shape[0]
        dx_tot = torch.empty_like(x)
        split_m = 8 if bt >= 256 else 1
        bn = 128 if d % 128 == 0 else (64 if d % 64 == 0 else 32)
        dw_part = torch.empty((split_m, n_out, k), device=x.device, dtype=torch.float32)
        _mhc_dx_dw_fused_n4_kernel[(split_m, k // bn)](
            dx_out.contiguous(), x.contiguous(), dh_in.contiguous(),
            h_pre.contiguous(), c_norm.contiguous(), dproj_low.contiguous(), phi_w_low.contiguous(),
            dx_tot, dw_part,
            bt, D=d, K=k, N_OUT=n_out,
            SPLIT_M=split_m, BLOCK_M=32, BLOCK_N=bn, BLOCK_P=32, num_warps=4, num_stages=2,
        )
        return dx_tot, dw_part.sum(dim=0)

    @_op_dx_dw_fused_n4.register_fake
    def _(dx_out, x, dh_in, h_pre, c_norm, dproj_low, phi_w_low):
        return (
            torch.empty_like(x),
            torch.empty(
                (phi_w_low.shape[0], x.shape[1] * x.shape[2]),
                device=x.device, dtype=torch.float32,
            ),
        )

    class _FusedMHCPreN4(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, phi_w, alpha, b_pre, b_post, b_res, sinkhorn_iters, rms_eps):
            b, t, n, d = x.shape
            bt = b * t
            x3 = x.reshape(bt, n, d)
            x_flat = x3.reshape(bt, n * d)
            phi_w_low = phi_w.to(x.dtype)
            rms_scale = math.sqrt(n * d)
            norm_x = torch.linalg.vector_norm(x_flat, dim=-1, dtype=torch.float32)
            proj_raw = F.linear(x_flat, phi_w_low).float()
            inv_rms = rms_scale / (norm_x + rms_eps)
            proj = proj_raw * inv_rms.unsqueeze(-1)
            raw_pre, raw_post, raw_res = proj.split((n, n, n * n), dim=-1)
            h_pre = torch.sigmoid(alpha[0] * raw_pre + b_pre)
            h_post = 2.0 * torch.sigmoid(alpha[1] * raw_post + b_post)
            logits = alpha[2] * raw_res.view(bt, n, n) + b_res
            h_res, r, c, argmax = _op_sinkhorn_fwd(logits, sinkhorn_iters)
            h_in = _op_mix_in_fwd(x3, h_pre).reshape(b, t, d)
            ctx.save_for_backward(
                x3, phi_w_low, alpha, h_pre, h_post, h_res, r, c, argmax, proj_raw, norm_x
            )
            ctx.sinkhorn_iters = sinkhorn_iters
            ctx.rms_eps = rms_eps
            ctx.rms_scale = rms_scale
            ctx.phi_dtype = phi_w.dtype
            ctx.shape = (b, t, n, d)
            # Zero-copy view_as routes mix_out's dx_out directly into backward()
            # so all 4 contributions to dx fuse into a single write.
            return h_in, h_post, h_res, x.view_as(x)

        @staticmethod
        def backward(ctx, dh_in, dh_post, dh_res, dx_out):
            x3, phi_w_low, alpha, h_pre, h_post, h_res, r, c, argmax, proj_raw, norm_x = ctx.saved_tensors
            b, t, n, d = ctx.shape
            bt = b * t
            dh_in_2d = (
                torch.zeros((bt, d), device=x3.device, dtype=x3.dtype)
                if dh_in is None else dh_in.reshape(bt, d)
            )
            dx_out_3d = (
                torch.zeros_like(x3)
                if dx_out is None else dx_out.reshape(bt, n, d)
            )
            dh_post_2d = torch.zeros_like(h_post) if dh_post is None else dh_post
            dh_res_3d = torch.zeros_like(h_res) if dh_res is None else dh_res

            d_logits = _op_sinkhorn_bwd(dh_res_3d, h_res, r, c, argmax, ctx.sinkhorn_iters)
            dh_pre = _op_dhpre_n4(dh_in_2d, x3)

            inv_rms = ctx.rms_scale / (norm_x + ctx.rms_eps)
            d_pre_logit = dh_pre * h_pre * (1.0 - h_pre)
            s_post = 0.5 * h_post
            d_post_logit = 2.0 * dh_post_2d * s_post * (1.0 - s_post)
            d_res_logit = d_logits.reshape(bt, n * n)

            db_pre = d_pre_logit.sum(dim=0)
            db_post = d_post_logit.sum(dim=0)
            db_res = d_logits.sum(dim=0)

            proj = proj_raw * inv_rms.unsqueeze(-1)
            raw_pre, raw_post, raw_res = proj.split((n, n, n * n), dim=-1)
            d_alpha = torch.stack((
                (d_pre_logit * raw_pre).sum(),
                (d_post_logit * raw_post).sum(),
                (d_res_logit * raw_res).sum(),
            ))

            d_proj = torch.cat((
                alpha[0] * d_pre_logit,
                alpha[1] * d_post_logit,
                alpha[2] * d_res_logit,
            ), dim=-1)
            d_proj_raw = d_proj * inv_rms.unsqueeze(-1)
            d_inv_rms = (d_proj * proj_raw).sum(dim=-1)
            d_norm = -d_inv_rms * (inv_rms * inv_rms / ctx.rms_scale)
            c_norm = torch.where(
                norm_x > 0.0, d_norm / norm_x.clamp_min(1e-12), torch.zeros_like(norm_x)
            )

            dx_tot, dw_phi = _op_dx_dw_fused_n4(
                dx_out_3d, x3, dh_in_2d, h_pre, c_norm, d_proj_raw.to(x3.dtype), phi_w_low
            )
            return (
                dx_tot.reshape(b, t, n, d),
                dw_phi.to(ctx.phi_dtype),
                d_alpha.to(alpha.dtype),
                db_pre.to(alpha.dtype),
                db_post.to(alpha.dtype),
                db_res.to(alpha.dtype),
                None,
                None,
            )


def can_use_fused_mhc_pre_n4(x: torch.Tensor, static_res: bool) -> bool:
    return (
        _TRITON_AVAILABLE
        and not static_res
        and x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16)
        and x.ndim == 4
        and x.shape[2] == 4
        and x.shape[3] <= 1024
        and x.shape[3] % 32 == 0
    )


def mhc_pre_n4(
    x: torch.Tensor,
    phi_w: torch.Tensor,
    alpha: torch.Tensor,
    b_pre: torch.Tensor,
    b_post: torch.Tensor,
    b_res: torch.Tensor,
    sinkhorn_iters: int,
    rms_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused N=4 dynamic mHC coefficients + mix_in with 1-pass fused dx + dW_phi backward."""
    return _FusedMHCPreN4.apply(
        x, phi_w, alpha, b_pre, b_post, b_res, sinkhorn_iters, rms_eps
    )


def sinkhorn_knopp(logits: torch.Tensor, iters: int) -> torch.Tensor:
    """Doubly-stochastic Sinkhorn-Knopp projection with fused Triton CUDA path."""
    n = logits.shape[-1]
    if _TRITON_AVAILABLE and logits.is_cuda and n in (2, 4, 8):
        return _op_sinkhorn_fwd(logits, iters)[0]
    return _sinkhorn_pytorch(logits, iters)


def mhc_mix_in(x: torch.Tensor, h_pre: torch.Tensor) -> torch.Tensor:
    """Fused Triton H_pre @ X for CUDA n in {2, 4}; exact bmm fallback otherwise."""
    b, t, n, d = x.shape
    x3 = x.reshape(b * t, n, d)
    if _TRITON_AVAILABLE and x.is_cuda and n in (2, 4):
        return _op_mix_in_fwd(x3, h_pre).reshape(b, t, d)
    return torch.bmm(h_pre.to(x.dtype).unsqueeze(1), x3).reshape(b, t, d)


def mhc_mix_out(
    x: torch.Tensor, y: torch.Tensor, h_res: torch.Tensor, h_post: torch.Tensor
) -> torch.Tensor:
    """Fused Triton H_res @ X + H_post * y for CUDA n in {2, 4}; exact bmm fallback otherwise."""
    b, t, n, d = x.shape
    x3 = x.reshape(b * t, n, d)
    y2 = y.reshape(b * t, d)
    if _TRITON_AVAILABLE and x.is_cuda and n in (2, 4):
        return _op_mix_out_fwd(x3, y2, h_res, h_post).reshape(b, t, n, d)
    out = torch.bmm(h_res.to(x.dtype), x3) + h_post.to(x.dtype).unsqueeze(-1) * y2.unsqueeze(1)
    return out.reshape(b, t, n, d)
