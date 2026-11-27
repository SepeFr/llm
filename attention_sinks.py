"""Zero-value attention sinks for FlashAttention-2 and portable PyTorch SDPA.

For each head, exp(sink_logit) contributes only to the softmax denominator.
The FlashAttention adapter augments both the forward and backward normalizer;
rescaling its public output with a detached log-sum-exp would miss Q/K gradients.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from typing import Optional

try:
    # Internal operators from the pinned FlashAttention 2.8.3.post1 installation.
    from flash_attn.flash_attn_interface import (
        _wrapped_flash_attn_forward,
        _wrapped_flash_attn_backward,
        flash_attn_with_kvcache,
    )
except ImportError:
    _wrapped_flash_attn_forward = _wrapped_flash_attn_backward = None
    flash_attn_with_kvcache = None

FLASH_ATTN_AVAILABLE = _wrapped_flash_attn_forward is not None


class _FlashAttentionWithSink(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, sink_logits, dropout_p, window_left):
        head_dim = q.shape[-1]
        padding = (-head_dim) % 8
        if padding:
            q, k, v = (F.pad(x, (0, padding)) for x in (q, k, v))
        scale = head_dim ** -0.5
        out, lse, _, rng_state = _wrapped_flash_attn_forward(
            q, k, v, dropout_p, scale, True, window_left, 0, 0.0, None, False,
        )
        # LSE is [batch, query_heads, time]; the sink is independent of query.
        total_lse = torch.logaddexp(lse, sink_logits.float()[None, :, None])
        mass = torch.exp(lse - total_lse).transpose(1, 2).unsqueeze(-1)
        out = (out.float() * mass).to(q.dtype)
        ctx.save_for_backward(q, k, v, out, total_lse, sink_logits, rng_state)
        ctx.dropout_p, ctx.scale, ctx.window_left = dropout_p, scale, window_left
        return out[..., :head_dim]

    @staticmethod
    def backward(ctx, grad_out):
        q, k, v, out, total_lse, sink_logits, rng_state = ctx.saved_tensors
        head_dim = grad_out.shape[-1]
        padding = q.shape[-1] - head_dim
        if padding:
            grad_out = F.pad(grad_out, (0, padding))
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        # Using the sink-normalized output AND LSE yields the full softmax
        # Jacobian for real tokens, including its Q/K normalization derivative.
        _wrapped_flash_attn_backward(
            grad_out, q, k, v, out, total_lse, dq, dk, dv,
            ctx.dropout_p, ctx.scale, True, ctx.window_left, 0, 0.0, None, False,
            rng_state=rng_state,
        )
        sink_prob = torch.exp(sink_logits.float()[None, :, None] - total_lse)
        output_grad = (grad_out.float() * out.float()).sum(-1).transpose(1, 2)
        dsink = -(sink_prob * output_grad).sum((0, 2)).to(sink_logits.dtype)
        return dq[..., :head_dim], dk[..., :head_dim], dv[..., :head_dim], dsink, None, None


class _FlashAttentionNoSink(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, dropout_p, window_left):
        head_dim = q.shape[-1]
        padding = (-head_dim) % 8
        if padding:
            q, k, v = (F.pad(x, (0, padding)) for x in (q, k, v))
        scale = head_dim ** -0.5
        out, lse, _, rng_state = _wrapped_flash_attn_forward(
            q, k, v, dropout_p, scale, True, window_left, 0, 0.0, None, False,
        )
        ctx.save_for_backward(q, k, v, out, lse, rng_state)
        ctx.dropout_p, ctx.scale, ctx.window_left = dropout_p, scale, window_left
        return out[..., :head_dim]

    @staticmethod
    def backward(ctx, grad_out):
        q, k, v, out, lse, rng_state = ctx.saved_tensors
        head_dim = grad_out.shape[-1]
        padding = q.shape[-1] - head_dim
        if padding:
            grad_out = F.pad(grad_out, (0, padding))
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        _wrapped_flash_attn_backward(
            grad_out, q, k, v, out, lse, dq, dk, dv,
            ctx.dropout_p, ctx.scale, True, ctx.window_left, 0, 0.0, None, False,
            rng_state=rng_state,
        )
        return dq[..., :head_dim], dk[..., :head_dim], dv[..., :head_dim], None, None


def flash_attention_with_sink(q, k, v, sink_logits: Optional[torch.Tensor], dropout_p=0.0, window_left=-1):
    """Causal GQA with [B, T, H, D] inputs and no quadratic attention allocation."""
    if _wrapped_flash_attn_forward is None:
        raise RuntimeError("Attention sinks require the pinned FlashAttention installation; run scripts/install.sh")
    if sink_logits is None:
        return _FlashAttentionNoSink.apply(q, k, v, dropout_p, window_left)
    return _FlashAttentionWithSink.apply(q, k, v, sink_logits, dropout_p, window_left)


@torch.library.custom_op("miniple::flash_attention_cached", mutates_args=("key_cache", "value_cache"))
def _flash_attention_cached(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    key_cache: torch.Tensor, value_cache: torch.Tensor, lengths: torch.Tensor,
    rotary_cos: Optional[torch.Tensor], rotary_sin: Optional[torch.Tensor],
    window_left: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if flash_attn_with_kvcache is None:
        raise RuntimeError("Cached decoding requires FlashAttention; run scripts/install.sh")
    return flash_attn_with_kvcache(
        q, key_cache, value_cache, k, v,
        rotary_cos=rotary_cos, rotary_sin=rotary_sin, cache_seqlens=lengths,
        causal=True, window_size=(window_left, 0), rotary_interleaved=True,
        return_softmax_lse=True,
    )


@_flash_attention_cached.register_fake
def _flash_attention_cached_fake(q, k, v, key_cache, value_cache, lengths,
                                 rotary_cos, rotary_sin, window_left):
    lse = torch.empty((q.shape[0], q.shape[2], q.shape[1]),
                      device=q.device, dtype=torch.float32)
    return torch.empty_like(q), lse


def cached_attention_with_sink(q, k, v, key_cache, value_cache, lengths,
                               sink_logits: Optional[torch.Tensor],
                               window_left=-1, rotary_cos=None, rotary_sin=None):
    """Inference-only cache update, fused RoPE/attention, and optional sink normalization."""
    out, lse = _flash_attention_cached(
        q, k, v, key_cache, value_cache, lengths, rotary_cos, rotary_sin, window_left,
    )
    if sink_logits is None:
        return out
    total_lse = torch.logaddexp(lse, sink_logits.float()[None, :, None])
    mass = torch.exp(lse - total_lse).transpose(1, 2).unsqueeze(-1)
    return (out.float() * mass).to(q.dtype)


class _EfficientAttentionWithSink(torch.autograd.Function):
    """Memory-efficient CUTLASS SDPA with exact zero-value sink via log-sum-exp.

    Mirrors _FlashAttentionWithSink mathematically: applies the sink normalizer
    via LSE after SDPA and passes (out_sink, total_lse) to the efficient-attention
    backward kernel with grad_mask[3]=False (avoiding huge dbias allocations/writes).
    """

    @staticmethod
    def forward(ctx, q, k, v, sink_logits, bias, is_causal, dropout_p):
        out, lse, philox_seed, philox_offset = torch.ops.aten._scaled_dot_product_efficient_attention(
            q, k, v, bias, True, dropout_p, is_causal, scale=None,
        )
        # CUTLASS pads lse's last dimension to a multiple of 32; slice to q_len for masking
        # while keeping total_lse at CUTLASS's padded width for the backward kernel.
        q_len = q.shape[-2]
        sink_col = sink_logits.float()[None, :, None]
        total_lse = torch.logaddexp(lse, sink_col)
        mass = torch.exp(lse[..., :q_len] - total_lse[..., :q_len]).unsqueeze(-1)
        out_sink = (out.float() * mass).to(q.dtype)
        ctx.save_for_backward(
            q, k, v, bias, out_sink, total_lse, sink_logits, philox_seed, philox_offset,
        )
        ctx.is_causal = is_causal
        ctx.dropout_p = dropout_p
        return out_sink

    @staticmethod
    def backward(ctx, grad_out):
        (
            q, k, v, bias, out_sink, total_lse, sink_logits, philox_seed, philox_offset,
        ) = ctx.saved_tensors
        dq, dk, dv, _ = torch.ops.aten._scaled_dot_product_efficient_attention_backward(
            grad_out.contiguous(), q, k, v, bias, out_sink, total_lse,
            philox_seed, philox_offset, ctx.dropout_p,
            [True, True, True, False], ctx.is_causal, scale=None,
        )
        q_len = q.shape[-2]
        sink_prob = torch.exp(sink_logits.float()[None, :, None] - total_lse[..., :q_len])
        output_grad = (grad_out.float() * out_sink.float()).sum(-1)
        dsink = -(sink_prob * output_grad).sum((0, 2)).to(sink_logits.dtype)
        return dq, dk, dv, dsink, None, None, None


def _can_use_efficient_sink_cuda(q: torch.Tensor) -> bool:
    return (
        q.is_cuda
        and q.dtype in {torch.float16, torch.bfloat16}
        and q.shape[-1] % 8 == 0
    )


def _expand_kv(x: torch.Tensor, h_q: int) -> torch.Tensor:
    b, h_kv, t, d = x.shape
    if h_kv == h_q:
        return x
    rep = h_q // h_kv
    return x.unsqueeze(2).expand(b, h_kv, rep, t, d).reshape(b, h_q, t, d)


def sdpa_attention_with_sink(q, k, v, sink_logits: Optional[torch.Tensor], mask=None, dropout_p=0.0):
    """Portable [B, H, T, D] attention with an optional zero-valued virtual sink entry.

    Accepts either H_kv == H_q or GQA H_kv dividing H_q. When sink_logits is None,
    dispatches directly to native F.scaled_dot_product_attention with zero LSE/sink
    overhead. On CUDA FP16/BF16 with sink_logits, dispatches to _EfficientAttentionWithSink
    (native is_causal=True with zero bias/dbias allocation when mask is None).
    """
    b, h_q, queries, d = q.shape
    h_kv, keys = k.shape[1], k.shape[-2]

    if sink_logits is None:
        k_exp = _expand_kv(k, h_q)
        v_exp = _expand_kv(v, h_q)
        if mask is None:
            return F.scaled_dot_product_attention(
                q, k_exp, v_exp, attn_mask=None, dropout_p=dropout_p, is_causal=True,
            )
        bias = torch.zeros((1, 1, queries, keys), device=q.device, dtype=q.dtype)
        bias = bias.masked_fill(~mask[None, None, :, :], float("-inf"))
        if _can_use_efficient_sink_cuda(q) and keys % 8 == 0 and queries == keys:
            bias = bias.expand(b, h_q, queries, keys)
        return F.scaled_dot_product_attention(
            q, k_exp, v_exp, attn_mask=bias, dropout_p=dropout_p, is_causal=False,
        )

    if _can_use_efficient_sink_cuda(q) and (mask is None or (keys % 8 == 0 and queries == keys)):
        if h_kv != h_q:
            rep = h_q // h_kv
            k_eff = k.unsqueeze(2).expand(b, h_kv, rep, keys, d).reshape(b, h_q, keys, d)
            v_eff = v.unsqueeze(2).expand(b, h_kv, rep, keys, d).reshape(b, h_q, keys, d)
        else:
            k_eff, v_eff = k.contiguous(), v.contiguous()
        q_eff = q.contiguous()
        if mask is None:
            return _EfficientAttentionWithSink.apply(
                q_eff, k_eff, v_eff, sink_logits, None, True, dropout_p,
            )
        bias = torch.zeros((1, 1, queries, keys), device=q.device, dtype=q.dtype)
        bias = bias.masked_fill(~mask[None, None, :, :], float("-inf")).expand(b, h_q, queries, keys)
        return _EfficientAttentionWithSink.apply(
            q_eff, k_eff, v_eff, sink_logits, bias, False, dropout_p,
        )

    if mask is None:
        mask = torch.ones((queries, keys), device=q.device, dtype=torch.bool).tril()
    bias = torch.zeros(mask.shape, device=q.device, dtype=sink_logits.dtype)
    bias = bias.masked_fill(~mask, float("-inf"))
    # A zero key has score zero; its additive bias is the unscaled sink logit.
    # This column is always visible, including outside the local token window.
    bias = torch.cat((
        bias.expand(h_q, queries, keys),
        sink_logits[:, None, None].expand(-1, queries, 1),
    ), dim=-1)
    k_pad = F.pad(k, (0, 0, 0, 1))
    v_pad = F.pad(v, (0, 0, 0, 1))
    if h_kv != h_q:
        rep = h_q // h_kv
        k_pad = k_pad.unsqueeze(2).expand(b, h_kv, rep, keys + 1, d).reshape(b, h_q, keys + 1, d)
        v_pad = v_pad.unsqueeze(2).expand(b, h_kv, rep, keys + 1, d).reshape(b, h_q, keys + 1, d)
    return F.scaled_dot_product_attention(
        q, k_pad, v_pad,
        attn_mask=bias, dropout_p=dropout_p,
    )


def _get_local_chunk_base_bias(n: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    q_idx = torch.arange(w, device=device)[:, None] + w
    k_idx = torch.arange(2 * w, device=device)[None, :]
    win_diff = q_idx - k_idx
    chunk_mask = (win_diff >= 0) & (win_diff < w)
    block_masks = chunk_mask.unsqueeze(0).expand(n, -1, -1).clone()
    block_masks[0, :, :w] = False
    base = torch.zeros((n, 1, w, 2 * w), device=device, dtype=dtype)
    return base.masked_fill(~block_masks[:, None, :, :], float("-inf"))


def sdpa_local_attention_with_sink(
    q, k, v, sink_logits: Optional[torch.Tensor], window: int, dropout_p: float = 0.0
):
    """Batched chunked sliding-window SDPA with optional sink for T > 2*window and T % window == 0.

    Splits T into N = T // window blocks of length W, each attending only to its
    2W local K/V positions (plus the virtual sink entry when sink_logits is not None).
    When sink_logits is None, runs native F.scaled_dot_product_attention directly on
    block 0 (is_causal=True) and unfolded blocks 1..N-1 (L2-cached non-differentiable
    bias, zero dbias allocation).
    """
    b, h_q, t, d = q.shape
    h_kv = k.shape[1]
    w = int(window)
    n = t // w

    if sink_logits is None:
        # Block 0: pure causal [B, Hq, W, W] with zero mask and zero padding.
        q0 = q[:, :, :w, :].contiguous()
        k0 = _expand_kv(k[:, :, :w, :], h_q).contiguous()
        v0 = _expand_kv(v[:, :, :w, :], h_q).contiguous()
        out0 = F.scaled_dot_product_attention(
            q0, k0, v0, attn_mask=None, dropout_p=dropout_p, is_causal=True,
        )

        # Blocks 1..N-1: N-1 overlapping 2W windows directly from K/V (no left/sink pad).
        m = n - 1
        q_rest = q[:, :, w:, :].view(b, h_q, m, w, d).transpose(1, 2).reshape(b * m, h_q, w, d)
        k_rest = k.unfold(2, 2 * w, w).permute(0, 2, 1, 4, 3)  # [B, M, Hkv, 2W, D]
        v_rest = v.unfold(2, 2 * w, w).permute(0, 2, 1, 4, 3)
        if h_kv != h_q:
            rep = h_q // h_kv
            k_rest = k_rest.unsqueeze(3).expand(b, m, h_kv, rep, 2 * w, d).reshape(b * m, h_q, 2 * w, d)
            v_rest = v_rest.unsqueeze(3).expand(b, m, h_kv, rep, 2 * w, d).reshape(b * m, h_q, 2 * w, d)
        else:
            k_rest = k_rest.reshape(b * m, h_q, 2 * w, d)
            v_rest = v_rest.reshape(b * m, h_q, 2 * w, d)

        q_idx = torch.arange(w, device=q.device)[:, None] + w
        k_idx = torch.arange(2 * w, device=q.device)[None, :]
        win_diff = q_idx - k_idx
        win_mask = (win_diff >= 0) & (win_diff < w)
        local_bias = torch.zeros((1, 1, w, 2 * w), device=q.device, dtype=q.dtype)
        local_bias = local_bias.masked_fill(~win_mask[None, None, :, :], float("-inf"))
        b_cast = local_bias.expand(b * m, h_q, w, 2 * w)

        out_rest = F.scaled_dot_product_attention(
            q_rest, k_rest, v_rest, attn_mask=b_cast, dropout_p=dropout_p, is_causal=False,
        )
        out_rest = out_rest.view(b, m, h_q, w, d).transpose(1, 2).reshape(b, h_q, t - w, d)
        return torch.cat((out0, out_rest), dim=2)

    if _can_use_efficient_sink_cuda(q) and (w % 8 == 0):
        # Block 0: pure causal [B, Hq, W, W] with zero mask and zero padding.
        q0 = q[:, :, :w, :].contiguous()
        k0 = k[:, :, :w, :]
        v0 = v[:, :, :w, :]
        if h_kv != h_q:
            rep = h_q // h_kv
            k0 = k0.unsqueeze(2).expand(b, h_kv, rep, w, d).reshape(b, h_q, w, d)
            v0 = v0.unsqueeze(2).expand(b, h_kv, rep, w, d).reshape(b, h_q, w, d)
        else:
            k0, v0 = k0.contiguous(), v0.contiguous()
        out0 = _EfficientAttentionWithSink.apply(q0, k0, v0, sink_logits, None, True, dropout_p)

        # Blocks 1..N-1: N-1 overlapping 2W windows directly from K/V (no left or sink pad!).
        m = n - 1
        q_rest = q[:, :, w:, :].view(b, h_q, m, w, d).transpose(1, 2).reshape(b * m, h_q, w, d)
        k_rest = k.unfold(2, 2 * w, w).permute(0, 2, 1, 4, 3)  # [B, M, Hkv, 2W, D]
        v_rest = v.unfold(2, 2 * w, w).permute(0, 2, 1, 4, 3)
        if h_kv != h_q:
            rep = h_q // h_kv
            k_rest = k_rest.unsqueeze(3).expand(b, m, h_kv, rep, 2 * w, d).reshape(b * m, h_q, 2 * w, d)
            v_rest = v_rest.unsqueeze(3).expand(b, m, h_kv, rep, 2 * w, d).reshape(b * m, h_q, 2 * w, d)
        else:
            k_rest = k_rest.reshape(b * m, h_q, 2 * w, d)
            v_rest = v_rest.reshape(b * m, h_q, 2 * w, d)

        q_idx = torch.arange(w, device=q.device)[:, None] + w
        k_idx = torch.arange(2 * w, device=q.device)[None, :]
        win_diff = q_idx - k_idx
        win_mask = (win_diff >= 0) & (win_diff < w)
        local_bias = torch.zeros((1, 1, w, 2 * w), device=q.device, dtype=q.dtype)
        local_bias = local_bias.masked_fill(~win_mask[None, None, :, :], float("-inf"))
        b_cast = local_bias.expand(b * m, h_q, w, 2 * w)

        out_rest = _EfficientAttentionWithSink.apply(q_rest, k_rest, v_rest, sink_logits, b_cast, False, dropout_p)
        out_rest = out_rest.view(b, m, h_q, w, d).transpose(1, 2).reshape(b, h_q, t - w, d)
        return torch.cat((out0, out_rest), dim=2)

    q_blk = q.view(b, h_q, n, w, d).transpose(1, 2).reshape(b * n, h_q, w, d)
    # Pad & unfold on H_kv heads first (4x smaller when H_q=8, H_kv=2)
    k_pad = F.pad(k, (0, 0, w, 0))
    v_pad = F.pad(v, (0, 0, w, 0))
    k_blk = F.pad(k_pad.unfold(2, 2 * w, w).permute(0, 2, 1, 4, 3), (0, 0, 0, 1))
    v_blk = F.pad(v_pad.unfold(2, 2 * w, w).permute(0, 2, 1, 4, 3), (0, 0, 0, 1))
    if h_kv != h_q:
        rep = h_q // h_kv
        k_blk = k_blk.unsqueeze(3).expand(b, n, h_kv, rep, 2 * w + 1, d).reshape(b * n, h_q, 2 * w + 1, d)
        v_blk = v_blk.unsqueeze(3).expand(b, n, h_kv, rep, 2 * w + 1, d).reshape(b * n, h_q, 2 * w + 1, d)
    else:
        k_blk = k_blk.reshape(b * n, h_q, 2 * w + 1, d)
        v_blk = v_blk.reshape(b * n, h_q, 2 * w + 1, d)

    base_bias = _get_local_chunk_base_bias(n, w, q.device, sink_logits.dtype).expand(n, h_q, w, 2 * w)
    sink_col = sink_logits[None, :, None, None].expand(n, h_q, w, 1)
    bias = torch.cat((base_bias, sink_col), dim=-1)
    bias = bias.unsqueeze(0).expand(b, n, h_q, w, 2 * w + 1).reshape(b * n, h_q, w, 2 * w + 1)

    out_blk = F.scaled_dot_product_attention(q_blk, k_blk, v_blk, attn_mask=bias, dropout_p=dropout_p)
    return out_blk.view(b, n, h_q, w, d).transpose(1, 2).reshape(b, h_q, t, d)
