from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from attention_sinks import (
    FLASH_ATTN_AVAILABLE as _FLASH_ATTN_AVAILABLE,
    cached_attention_with_sink,
    flash_attention_with_sink,
    sdpa_attention_with_sink,
    sdpa_local_attention_with_sink,
)
from mhc_kernels import (
    can_use_fused_mhc_pre_n4 as _can_use_fused_mhc_pre_n4,
    mhc_mix_in as _mhc_mix_in,
    mhc_mix_out as _mhc_mix_out,
    mhc_pre_n4 as _mhc_pre_n4,
    sinkhorn_knopp as _sinkhorn_knopp,
)
from mtp import MTPProjectionHead, soft_mtp_route
from ngram_embeddings import CausalNgramPLE, DEFAULT_BOS_TOKEN_ID

TRACK_A_MAX_PARAMS = 161_145_617

try:
    from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
    _LIGER_AVAILABLE = True
except Exception:
    LigerFusedLinearCrossEntropyLoss = None
    _LIGER_AVAILABLE = False

try:
    import triton as _triton
    from liger_kernel.ops.cross_entropy import liger_cross_entropy_kernel as _liger_ce_kernel
    _LIGER_CE_PARAMS = set(getattr(_liger_ce_kernel, "arg_names", ()))
    _HYBRID_LIGER_CE_AVAILABLE = _LIGER_AVAILABLE and ("HAS_GRADIENTS" in _LIGER_CE_PARAMS)
except Exception:
    _triton = None
    _liger_ce_kernel = None
    _LIGER_CE_PARAMS = set()
    _HYBRID_LIGER_CE_AVAILABLE = False


class _HybridChunkedLigerCE(torch.autograd.Function):
    """Opt 10: Large-chunk TensorCore GEMM + Liger single-pass in-place Triton CE kernel.

    Reduces FP32 grad_weight HBM traffic by 8-13x vs LigerFusedLinearCrossEntropyLoss's
    tiny micro-chunks on Turing/Ampere GPUs while preserving exact FP32 CE & grad_weight.
    """

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        chunk_size: int,
    ) -> torch.Tensor:
        h = hidden.contiguous()
        y = targets.contiguous()
        w_low = weight.to(h.dtype)
        bt_n = h.size(0)
        vocab = weight.size(0)
        total_loss = h.new_zeros((), dtype=torch.float32)
        dh = torch.empty_like(h)
        need_dw = bool(weight.requires_grad)
        dw = torch.zeros_like(weight, dtype=torch.float32) if need_dw else None

        # Compute inv_denom on-device without a host .item() sync (which would
        # drain the CUDA queue at the end of every microbatch forward pass).
        if bt_n > 0:
            non_ignore_t = (y != -100).sum().to(torch.float32)
            inv_denom_t = torch.where(
                non_ignore_t > 0,
                1.0 / non_ignore_t.clamp_min(1.0),
                torch.zeros_like(non_ignore_t),
            )
        else:
            inv_denom_t = h.new_zeros((), dtype=torch.float32)

        max_fused = 32_768
        block_size = min(max_fused, _triton.next_power_of_2(vocab))
        num_warps = 8 if block_size >= 4096 else 4
        has_v08_args = "RETURN_TOKEN_ACCURACY" in _LIGER_CE_PARAMS

        for i in range(0, bt_n, chunk_size):
            hi = h[i : i + chunk_size]
            yi = y[i : i + chunk_size]
            c_rows = hi.size(0)
            logits = F.linear(hi, w_low)
            loss_1d = torch.zeros(c_rows, device=h.device, dtype=torch.float32)
            kwargs = dict(
                X_ptr=logits,
                X_stride=logits.stride(0),
                Y_ptr=yi,
                Y_stride=yi.stride(0),
                weight_ptr=None,
                loss_ptr=loss_1d,
                z_loss_ptr=None,
                loss_stride=loss_1d.stride(0),
                n_cols=vocab,
                n_non_ignore=c_rows,
                sum_non_ignore_weight=1.0,
                weight_sum=0.0,
                ignore_index=-100,
                lse_square_scale=0.0,
                label_smoothing=0.0,
                reduction="sum",
                softcap=None,
                RETURN_Z_LOSS=False,
                BLOCK_SIZE=block_size,
                HAS_WEIGHT=False,
                HAS_SOFTCAPPING=False,
                HAS_GRADIENTS=True,
                num_warps=num_warps,
            )
            if has_v08_args:
                kwargs.update(
                    token_accuracy_ptr=None,
                    token_accuracy_stride=0,
                    predicted_tokens_ptr=None,
                    predicted_tokens_stride=0,
                    RETURN_TOKEN_ACCURACY=False,
                    RETURN_PREDICTED_TOKENS=False,
                )
            _liger_ce_kernel[(c_rows,)](**kwargs)
            total_loss = total_loss + loss_1d.sum()
            torch.matmul(logits, w_low, out=dh[i : i + chunk_size])
            if dw is not None:
                dw.add_(torch.matmul(logits.t(), hi).float())
            del logits

        ctx.save_for_backward(dh, dw if dw is not None else h.new_empty(0), inv_denom_t)
        ctx.need_dw = need_dw
        ctx.weight_dtype = weight.dtype
        return total_loss * inv_denom_t

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        dh, dw, inv_denom_t = ctx.saved_tensors
        scale = grad_out.float() * inv_denom_t
        grad_h = (dh.float() * scale).to(dh.dtype)
        grad_w = (dw * scale).to(ctx.weight_dtype) if ctx.need_dw else None
        return grad_h, grad_w, None, None


@dataclass
class MiniPLEConfig:
    """Configuration for the 146.5M MiniPLE model with learned attention sinks."""

    architecture_version: int = 2
    vocab_size: int = 32_768
    max_seq_len: int = 2_048

    n_layers: int = 18
    d_model: int = 640
    d_ff: int = 3_072

    n_heads: int = 8
    n_kv_heads: int = 2
    head_dim: int = 64
    local_window: int = 256
    attention_pattern: str = "GGLLLGLLLGLLLGLLLG"
    global_nope: bool = True  # Local layers keep RoPE; global layers omit it.

    # Gemma-4-inspired per-layer token memory.
    ple_dim: int = 64

    # MLP block variant: "relu2" (2-matrix ReLU^2, stock) or "swiglu" (3-matrix SiLU-gated).
    mlp_type: str = "relu2"

    # Attention sink & post-SDPA output gate (arXiv:2505.06708 G1).
    use_attention_sink: bool = True
    attn_gate: str = "none"  # "none" | "headwise" | "elementwise"
    attn_gate_bias: bool = False

    # Cross-layer value residual (ResFormer, arXiv:2410.17897) and x0 skip (modded-nanoGPT).
    use_value_residual: bool = False
    use_x0_residual: bool = False

    # Manifold-Constrained Hyper-Connections (DeepSeek mHC, arXiv:2512.24880). 1 = disabled.
    mhc_streams: int = 1
    mhc_sinkhorn_iters: int = 20
    # Learned static H_res per connection (Sinkhorn of b_res once per forward); pre/post stay dynamic.
    mhc_static_res: bool = False

    # Shared low-rank Token Value Embeddings injected into Attention V (0 = disabled).
    v_embed_dim: int = 0

    # Causal N-Gram embeddings (replace or 50/50 hybrid with unigram PLE).
    ngram_mode: str = "none"  # "none" | "replace" | "hybrid"
    ngram_buckets: int = 32_768
    bos_token_id: int = DEFAULT_BOS_TOKEN_ID

    # Multi-Token Prediction (Hard-MTP / Soft-MTP, arXiv:2610.38331v1).
    mtp_mode: str = "none"  # "none" | "hard" | "soft"
    mtp_weight: float = 0.2
    mtp_soft_alpha: float = 0.5
    mtp_hidden_dim: int = 1280

    dropout: float = 0.0
    rope_base: float = 10_000.0
    rms_eps: float = 1e-6

    # auto: FlashAttention-2 on compatible CUDA, else PyTorch SDPA
    # flash: require FlashAttention-2
    # sdpa: force PyTorch SDPA
    attn_backend: str = "auto"

    # auto: Liger on CUDA when installed; otherwise PyTorch's memory-efficient
    # linear CE (when LinearCrossEntropyOptions is available); otherwise chunked PyTorch.
    # torch: require the memory-efficient PyTorch linear CE API.
    # liger: require Liger Kernel
    # chunked: portable chunked logits + CE
    loss_backend: str = "auto"
    ce_chunk_size: int = 2048

    gradient_checkpointing: bool = False
    # Number of layers to checkpoint when gradient_checkpointing is True (-1 = all layers).
    grad_ckpt_layers: int = -1
    # "block": checkpoint full MiniPLEBlock; "mlp": checkpoint only MLP+PLE (never recompute Attention).
    grad_ckpt_mode: str = "block"

    @classmethod
    def from_checkpoint(cls, config: dict) -> "MiniPLEConfig":
        if config.get("architecture_version") != 2:
            raise ValueError(
                "Checkpoint architecture is incompatible with MiniPLE v2. "
                "Use the source snapshot recorded for that checkpoint."
            )
        cfg = cls(**config)
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if self.architecture_version != 2:
            raise ValueError("architecture_version must be 2")
        for name in ("vocab_size", "max_seq_len", "n_layers", "d_model", "d_ff",
                     "n_heads", "n_kv_heads", "head_dim", "local_window",
                     "ple_dim", "ce_chunk_size"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.n_heads * self.head_dim > self.d_model:
            raise ValueError("attention inner width must not exceed d_model in this repo")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        if self.head_dim % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")
        if len(self.attention_pattern) != self.n_layers or set(self.attention_pattern) - {"L", "G"}:
            raise ValueError("attention_pattern must contain one L or G per layer")
        if not isinstance(self.global_nope, bool):
            raise ValueError("global_nope must be a boolean")
        if not isinstance(self.use_attention_sink, bool):
            raise ValueError("use_attention_sink must be a boolean")
        if self.attn_gate not in {"none", "headwise", "elementwise"}:
            raise ValueError("attn_gate must be one of: none, headwise, elementwise")
        if not isinstance(self.attn_gate_bias, bool):
            raise ValueError("attn_gate_bias must be a boolean")
        if self.attn_gate_bias and self.attn_gate == "none":
            raise ValueError("attn_gate_bias=True requires attn_gate != 'none'")
        if not isinstance(self.use_value_residual, bool):
            raise ValueError("use_value_residual must be a boolean")
        if not isinstance(self.use_x0_residual, bool):
            raise ValueError("use_x0_residual must be a boolean")
        if self.mhc_streams < 1:
            raise ValueError("mhc_streams must be >= 1")
        if self.mhc_sinkhorn_iters < 1:
            raise ValueError("mhc_sinkhorn_iters must be >= 1")
        if not isinstance(self.mhc_static_res, bool):
            raise ValueError("mhc_static_res must be a boolean")
        if self.mhc_static_res and self.mhc_streams < 2:
            raise ValueError("mhc_static_res=True requires mhc_streams >= 2")
        if self.v_embed_dim < 0:
            raise ValueError("v_embed_dim must be >= 0")
        if self.ngram_mode not in {"none", "replace", "hybrid"}:
            raise ValueError("ngram_mode must be one of: none, replace, hybrid")
        if self.ngram_buckets <= 0:
            raise ValueError("ngram_buckets must be positive")
        if self.ngram_mode == "hybrid" and self.ple_dim < 2:
            raise ValueError("ngram_mode='hybrid' requires ple_dim >= 2")
        if self.bos_token_id < 0 or (self.ngram_mode != "none" and self.bos_token_id >= self.vocab_size):
            raise ValueError("bos_token_id must be non-negative (and < vocab_size when ngram_mode != 'none')")
        if self.mtp_mode not in {"none", "hard", "soft"}:
            raise ValueError("mtp_mode must be one of: none, hard, soft")
        if self.mtp_weight < 0.0:
            raise ValueError("mtp_weight must be non-negative")
        if not (0.0 <= self.mtp_soft_alpha <= 1.0):
            raise ValueError("mtp_soft_alpha must be in [0, 1]")
        if self.mtp_hidden_dim <= 0:
            raise ValueError("mtp_hidden_dim must be positive")
        if self.attn_backend not in {"auto", "flash", "sdpa"}:
            raise ValueError("attn_backend must be one of: auto, flash, sdpa")
        if self.loss_backend not in {"auto", "torch", "liger", "chunked"}:
            raise ValueError("loss_backend must be one of: auto, torch, liger, chunked")
        if self.grad_ckpt_layers != -1 and not (0 <= self.grad_ckpt_layers <= self.n_layers):
            raise ValueError("grad_ckpt_layers must be -1 or in [0, n_layers]")
        if self.grad_ckpt_mode not in {"block", "mlp"}:
            raise ValueError("grad_ckpt_mode must be one of: block, mlp")
        if self.mlp_type not in {"relu2", "swiglu"}:
            raise ValueError("mlp_type must be one of: relu2, swiglu")


def default_attention_pattern(n_layers: int) -> str:
    """Return stock GGLLLG... pattern for 18 layers, or a balanced local/global pattern for other depths."""
    if n_layers <= 0:
        raise ValueError("n_layers must be positive")
    if n_layers == 18:
        return "GGLLLGLLLGLLLGLLLG"
    if n_layers == 1:
        return "G"
    chars = ["G", "G"]
    for idx in range(2, n_layers):
        chars.append("G" if (idx - 1) % 4 == 0 else "L")
    chars[-1] = "G"
    return "".join(chars)


class RotaryEmbedding(nn.Module):
    """Precomputed RoPE cache. Input layout is [B, T, H, D]."""

    def __init__(self, head_dim: int, max_seq_len: int, base: float = 10_000.0):
        super().__init__()
        inv_freq = 1.0 / (
            base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.size(1)
        cos = self.cos[:t].to(device=x.device, dtype=x.dtype)[None, :, None, :]
        sin = self.sin[:t].to(device=x.device, dtype=x.dtype)[None, :, None, :]
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        y_even = x_even * cos - x_odd * sin
        y_odd = x_even * sin + x_odd * cos
        return torch.stack((y_even, y_odd), dim=-1).flatten(-2)


class GQAAttention(nn.Module):
    def __init__(self, cfg: MiniPLEConfig, is_local: bool, layer_idx: int = 0):
        super().__init__()
        self.cfg = cfg
        self.is_local = is_local
        self.layer_idx = layer_idx
        self.kv_repeat = cfg.n_heads // cfg.n_kv_heads

        self.norm = nn.RMSNorm(cfg.d_model, eps=cfg.rms_eps)
        self.q_width = cfg.n_heads * cfg.head_dim
        self.kv_width = cfg.n_kv_heads * cfg.head_dim
        # Fused query, key, and value projection.
        self.qkv_proj = nn.Linear(
            cfg.d_model,
            self.q_width + 2 * self.kv_width,
            bias=False,
        )

        # QK-Norm applies to every layer; RoPE is optional on global layers.
        self.q_norm = nn.RMSNorm(cfg.head_dim, eps=cfg.rms_eps)
        self.k_norm = nn.RMSNorm(cfg.head_dim, eps=cfg.rms_eps)
        self.rope = (
            RotaryEmbedding(cfg.head_dim, cfg.max_seq_len, cfg.rope_base)
            if is_local or not cfg.global_nope else None
        )
        self.sink_logits = (
            nn.Parameter(torch.zeros(cfg.n_heads)) if cfg.use_attention_sink else None
        )
        if cfg.attn_gate == "elementwise":
            self.gate_proj = nn.Linear(cfg.d_model, self.q_width, bias=cfg.attn_gate_bias)
        elif cfg.attn_gate == "headwise":
            self.gate_proj = nn.Linear(cfg.d_model, cfg.n_heads, bias=cfg.attn_gate_bias)
        else:
            self.gate_proj = None
        self.v_res_logit = (
            nn.Parameter(torch.zeros(cfg.n_kv_heads))
            if (cfg.use_value_residual and layer_idx > 0) else None
        )
        self.v_embed_scale = (
            nn.Parameter(torch.full((1,), 0.1)) if cfg.v_embed_dim > 0 else None
        )

        self.out_proj = nn.Linear(self.q_width, cfg.d_model, bias=False)

    def _apply_attn_gate(self, out: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        if self.gate_proj is None:
            return out
        gate = torch.sigmoid(self.gate_proj(h)).to(out.dtype)
        if self.cfg.attn_gate == "elementwise":
            return out * gate
        b, t, _ = out.shape
        return (
            out.view(b, t, self.cfg.n_heads, self.cfg.head_dim) * gate.unsqueeze(-1)
        ).reshape(b, t, self.q_width)

    def _use_flash(self, x: torch.Tensor) -> bool:
        if self.cfg.attn_backend == "sdpa":
            return False
        if self.cfg.attn_backend == "flash":
            if not _FLASH_ATTN_AVAILABLE:
                raise RuntimeError(
                    "attn_backend='flash' requested but flash-attn is not installed"
                )
            if not x.is_cuda:
                raise RuntimeError("FlashAttention-2 requires CUDA in this repo")
            if x.dtype not in {torch.float16, torch.bfloat16}:
                raise RuntimeError("FlashAttention-2 requires BF16/FP16 autocast")
            return True
        return (_FLASH_ATTN_AVAILABLE and x.is_cuda
                and x.dtype in {torch.float16, torch.bfloat16})

    def forward(
        self,
        x: torch.Tensor,
        local_mask: Optional[torch.Tensor],
        kv_cache=None,
        cache_lengths=None,
        v0: Optional[torch.Tensor] = None,
        return_v: bool = False,
        v_tok: Optional[torch.Tensor] = None,
    ):
        b, t, _ = x.shape
        h = self.norm(x)

        # FlashAttention native layout: [B, T, H, D].
        qkv = self.qkv_proj(h)
        q, k, v = qkv.split(
            (self.q_width, self.kv_width, self.kv_width), dim=-1
        )
        q = q.view(b, t, self.cfg.n_heads, self.cfg.head_dim)
        k = k.view(b, t, self.cfg.n_kv_heads, self.cfg.head_dim)
        v = v.view(b, t, self.cfg.n_kv_heads, self.cfg.head_dim)
        v_raw = v
        if self.v_res_logit is not None and v0 is not None:
            lam = torch.sigmoid(self.v_res_logit).to(v.dtype)[None, None, :, None]
            v = (1.0 - lam) * v + lam * v0.to(v.dtype)
        if self.v_embed_scale is not None and v_tok is not None:
            v = v + self.v_embed_scale.to(v.dtype) * v_tok.to(v.dtype)

        # Older RMSNorm implementations can promote activations with FP32 weights.
        q = self.q_norm(q).to(v.dtype)
        k = self.k_norm(k).to(v.dtype)
        if kv_cache is not None:
            out = cached_attention_with_sink(
                q, k, v, kv_cache[0], kv_cache[1], cache_lengths, self.sink_logits,
                window_left=self.cfg.local_window - 1 if self.is_local else -1,
                rotary_cos=self.rope.cos if self.rope is not None else None,
                rotary_sin=self.rope.sin if self.rope is not None else None,
            )
            out = self._apply_attn_gate(out.reshape(b, t, self.q_width), h)
            res = self.out_proj(out)
            return (res, v_raw) if return_v else res

        if self.rope is not None:
            q = self.rope(q)
            k = self.rope(k)

        if self._use_flash(q):
            # FlashAttention supports GQA without physically duplicating K/V heads.
            window = (self.cfg.local_window - 1, 0) if self.is_local else (-1, -1)
            dropout_p = self.cfg.dropout if self.training else 0.0
            out = flash_attention_with_sink(q, k, v, self.sink_logits, dropout_p, window[0])
            out = out.reshape(b, t, self.q_width)
        else:
            # Portable SDPA fallback. Pass unexpanded [B, Hkv, T, D] K/V so padding and
            # local unfolding happen on Hkv heads before GQA expansion.
            q_sdpa = q.transpose(1, 2)  # [B, Hq, T, D]
            k_sdpa = k.transpose(1, 2)  # [B, Hkv, T, D]
            v_sdpa = v.transpose(1, 2)  # [B, Hkv, T, D]

            if self.is_local and local_mask is None:
                raise RuntimeError("local attention requires local_mask on SDPA fallback")
            dropout_p = self.cfg.dropout if self.training else 0.0
            if (
                self.is_local
                and t > 2 * self.cfg.local_window
                and t % self.cfg.local_window == 0
            ):
                out = sdpa_local_attention_with_sink(
                    q_sdpa, k_sdpa, v_sdpa, self.sink_logits,
                    window=self.cfg.local_window,
                    dropout_p=dropout_p,
                )
            else:
                out = sdpa_attention_with_sink(
                    q_sdpa, k_sdpa, v_sdpa, self.sink_logits,
                    mask=local_mask if self.is_local else None,
                    dropout_p=dropout_p,
                )
            out = out.transpose(1, 2).contiguous().view(b, t, self.q_width)

        out = self._apply_attn_gate(out, h)
        res = self.out_proj(out)
        return (res, v_raw) if return_v else res


class ReLU2MLP(nn.Module):
    def __init__(self, cfg: MiniPLEConfig):
        super().__init__()
        self.norm = nn.RMSNorm(cfg.d_model, eps=cfg.rms_eps)
        self.fc1 = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.fc2 = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(self.norm(x))
        h = F.relu(h).square()
        return self.fc2(h)


class SwiGLUMLP(nn.Module):
    def __init__(self, cfg: MiniPLEConfig):
        super().__init__()
        self.norm = nn.RMSNorm(cfg.d_model, eps=cfg.rms_eps)
        self.fc1 = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.fc_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.fc2 = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        # Opt 9: Fuse gate + up into a single GEMM while keeping fc1/fc_up separate for Muon.
        w13 = torch.cat((self.fc1.weight, self.fc_up.weight), dim=0)
        gate, up = F.linear(h, w13).chunk(2, dim=-1)
        return self.fc2(F.silu(gate) * up)


class PLEInjection(nn.Module):
    """Gemma-4-inspired gated injection of a layer-specific token embedding."""

    def __init__(self, cfg: MiniPLEConfig):
        super().__init__()
        self.ple_norm = nn.RMSNorm(cfg.ple_dim, eps=cfg.rms_eps)
        self.gate = nn.Linear(cfg.d_model, cfg.ple_dim, bias=False)
        self.out_proj = nn.Linear(cfg.ple_dim, cfg.d_model, bias=False)
        self.out_norm = nn.RMSNorm(cfg.d_model, eps=cfg.rms_eps)

    def forward(self, x: torch.Tensor, ple: torch.Tensor) -> torch.Tensor:
        ple = self.ple_norm(ple)
        gate = F.gelu(self.gate(x), approximate="tanh")
        update = self.out_proj(gate * ple)
        return self.out_norm(update)


class MHCConn(nn.Module):
    """Manifold-Constrained Hyper-Connection (DeepSeek mHC, arXiv:2512.24880)."""

    _muon_exclude = True

    def __init__(
        self, d_model: int, n_streams: int, sinkhorn_iters: int = 20, rms_eps: float = 1e-6,
        static_res: bool = False,
    ):
        super().__init__()
        self.n = n_streams
        self.sinkhorn_iters = sinkhorn_iters
        self.rms_eps = rms_eps
        self.static_res = static_res
        self._rms_scale = math.sqrt(n_streams * d_model)
        # Static mode drops the n*n dynamic residual rows of phi and their alpha gain.
        n_out = 2 * n_streams if static_res else n_streams * n_streams + 2 * n_streams
        self.phi = nn.Linear(n_streams * d_model, n_out, bias=False)
        self.alpha = nn.Parameter(torch.full((2 if static_res else 3,), 0.01))
        self.b_pre = nn.Parameter(torch.empty(n_streams))
        self.b_post = nn.Parameter(torch.empty(n_streams))
        self.b_res = nn.Parameter(torch.empty(n_streams, n_streams))
        self.reset_mhc_parameters()

    def reset_mhc_parameters(self) -> None:
        # Identity-preserving init at step 0: H_pre = 1/n, H_post = 1, H_res ≈ I_n.
        nn.init.normal_(self.phi.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.alpha.fill_(0.01)
            self.b_pre.fill_(-math.log(self.n - 1))
            self.b_post.zero_()
            self.b_res.zero_()
            self.b_res.fill_diagonal_(4.0)

    def coefficients(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t, n, d = x.shape
        x_flat = x.reshape(b * t, n * d)
        # Linearity of bias-free phi: phi(x / rms(x)) == phi(x) * inv_rms avoids
        # allocating and saving a (B*T, n*D) normalized activation per sublayer.
        inv_rms = self._rms_scale / (
            torch.linalg.vector_norm(x_flat, dim=-1, keepdim=True, dtype=torch.float32) + self.rms_eps
        )
        proj = self.phi(x_flat).float() * inv_rms
        if self.static_res:
            raw_pre, raw_post = proj.split((n, n), dim=-1)
        else:
            raw_pre, raw_post, raw_res = proj.split((n, n, n * n), dim=-1)
        h_pre = torch.sigmoid(self.alpha[0] * raw_pre + self.b_pre)
        h_post = 2.0 * torch.sigmoid(self.alpha[1] * raw_post + self.b_post)
        if self.static_res:
            # One learned doubly-stochastic matrix per connection, balanced once per forward
            # and shared by every token (expanded contiguously for the fused mix_out kernel).
            m = _sinkhorn_knopp(self.b_res.float().unsqueeze(0), self.sinkhorn_iters)
            m = m.expand(b * t, n, n).contiguous()
        else:
            logits = self.alpha[2] * raw_res.view(b * t, n, n) + self.b_res
            m = _sinkhorn_knopp(logits, self.sinkhorn_iters)
        # Keep tiny routing weights in FP32 so GradScaler-scaled dot-product grads
        # (sum over D=768) never overflow FP16's 65,504 max.
        return h_pre, h_post, m

    def mix_in(self, x: torch.Tensor, h_pre: torch.Tensor) -> torch.Tensor:
        return _mhc_mix_in(x, h_pre)

    def pre_and_mix_in(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute routing weights and mix_in; returns (h_in, h_post, h_res, x_out).

        On CUDA BF16/FP16 with dynamic N=4 streams during training, uses a fused
        autograd path that routes mix_out's dx directly into a 1-pass dx + dW_phi
        Triton backward kernel, eliminating 4-way dx addition traffic.
        """
        if torch.is_grad_enabled() and _can_use_fused_mhc_pre_n4(x, self.static_res):
            return _mhc_pre_n4(
                x, self.phi.weight, self.alpha, self.b_pre, self.b_post, self.b_res,
                self.sinkhorn_iters, self.rms_eps,
            )
        h_pre, h_post, h_res = self.coefficients(x)
        return self.mix_in(x, h_pre), h_post, h_res, x

    def mix_out(
        self, x: torch.Tensor, y: torch.Tensor, h_res: torch.Tensor, h_post: torch.Tensor
    ) -> torch.Tensor:
        return _mhc_mix_out(x, y, h_res, h_post)


class MiniPLEBlock(nn.Module):
    def __init__(self, cfg: MiniPLEConfig, is_local: bool, layer_idx: int = 0):
        super().__init__()
        self.layer_idx = layer_idx
        self.attn = GQAAttention(cfg, is_local=is_local, layer_idx=layer_idx)
        self.mlp = SwiGLUMLP(cfg) if cfg.mlp_type == "swiglu" else ReLU2MLP(cfg)
        self.ple = PLEInjection(cfg)
        if cfg.mhc_streams > 1:
            self.mhc_attn: Optional[MHCConn] = MHCConn(
                cfg.d_model, cfg.mhc_streams, cfg.mhc_sinkhorn_iters, cfg.rms_eps,
                static_res=cfg.mhc_static_res,
            )
            self.mhc_mlp: Optional[MHCConn] = MHCConn(
                cfg.d_model, cfg.mhc_streams, cfg.mhc_sinkhorn_iters, cfg.rms_eps,
                static_res=cfg.mhc_static_res,
            )
        else:
            self.mhc_attn = None
            self.mhc_mlp = None
        if cfg.use_x0_residual:
            self.x_resid_scale = nn.Parameter(torch.ones(1))
            self.x0_resid_scale = nn.Parameter(torch.zeros(1))
        else:
            self.x_resid_scale = None
            self.x0_resid_scale = None

    def _mlp_and_ple(self, x: torch.Tensor, ple: torch.Tensor) -> torch.Tensor:
        if self.mhc_mlp is not None:
            h, h_post, h_res, x_out = self.mhc_mlp.pre_and_mix_in(x)
            y = self.mlp(h).to(x.dtype)
            y = y + self.ple(h + y, ple).to(x.dtype)
            return self.mhc_mlp.mix_out(x_out, y, h_res, h_post)
        x = x + self.mlp(x).to(x.dtype)
        x = x + self.ple(x, ple).to(x.dtype)
        return x

    def forward(
        self,
        x: torch.Tensor,
        ple: torch.Tensor,
        local_mask: Optional[torch.Tensor],
        kv_cache=None,
        cache_lengths=None,
        checkpoint_mlp: bool = False,
        v0: Optional[torch.Tensor] = None,
        x0: Optional[torch.Tensor] = None,
        return_v: bool = False,
        v_tok: Optional[torch.Tensor] = None,
    ):
        if self.x_resid_scale is not None and x0 is not None:
            x = self.x_resid_scale.to(x.dtype) * x + self.x0_resid_scale.to(x.dtype) * x0
        if self.mhc_attn is not None:
            attn_in, h_post, h_res, x_out = self.mhc_attn.pre_and_mix_in(x)
        else:
            attn_in = x
            x_out = x
        attn_res = self.attn(
            attn_in, local_mask, kv_cache, cache_lengths, v0=v0, return_v=return_v, v_tok=v_tok
        )
        if return_v:
            attn_out, v_out = attn_res
        else:
            attn_out, v_out = attn_res, None
        if self.mhc_attn is not None:
            x = self.mhc_attn.mix_out(x_out, attn_out.to(x.dtype), h_res, h_post)
        else:
            x = x + attn_out.to(x.dtype)
        if checkpoint_mlp and self.training:
            x = checkpoint(self._mlp_and_ple, x, ple, use_reentrant=False)
        else:
            x = self._mlp_and_ple(x, ple)
        return (x, v_out) if return_v else x


class MiniPLE(nn.Module):
    """
    146,496,016-parameter causal LM for single-RTX-3090 training.

    Global layers: 1, 2, 6, 10, 14, 18; all other layers are local.
    Local layers use RoPE; global layers default to NoPE.
    Every attention head has a learned zero-value softmax sink.
    The output head is tied to the token embedding.
    """

    def __init__(self, cfg: Optional[MiniPLEConfig] = None):
        super().__init__()
        cfg = MiniPLEConfig() if cfg is None else cfg
        cfg.validate()
        self.cfg = cfg

        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)

        # One packed lookup gives every token a distinct PLE vector per layer,
        # or causal hashed bigram memory (replace / 50-50 hybrid with PLE).
        if cfg.ngram_mode == "none":
            self.ple_embedding: Optional[nn.Embedding] = nn.Embedding(
                cfg.vocab_size, cfg.n_layers * cfg.ple_dim
            )
            self.ngram_ple: Optional[CausalNgramPLE] = None
        else:
            self.ple_embedding = None
            self.ngram_ple = CausalNgramPLE(
                mode=cfg.ngram_mode,
                vocab_size=cfg.vocab_size,
                n_layers=cfg.n_layers,
                ple_dim=cfg.ple_dim,
                ngram_buckets=cfg.ngram_buckets,
                bos_token_id=cfg.bos_token_id,
            )
        self.ple_context_norm = nn.RMSNorm(cfg.d_model, eps=cfg.rms_eps)
        self.ple_context_proj = nn.Linear(
            cfg.d_model, cfg.n_layers * cfg.ple_dim, bias=False
        )
        if cfg.v_embed_dim > 0:
            self.v_embed: Optional[nn.Embedding] = nn.Embedding(cfg.vocab_size, cfg.v_embed_dim)
            self.v_embed_proj: Optional[nn.Linear] = nn.Linear(
                cfg.v_embed_dim, cfg.n_kv_heads * cfg.head_dim, bias=False
            )
        else:
            self.v_embed = None
            self.v_embed_proj = None

        self.blocks = nn.ModuleList(
            [
                MiniPLEBlock(cfg, is_local=(kind == "L"), layer_idx=idx)
                for idx, kind in enumerate(cfg.attention_pattern)
            ]
        )
        self.final_norm = nn.RMSNorm(cfg.d_model, eps=cfg.rms_eps)
        self.mtp_head: Optional[MTPProjectionHead] = (
            MTPProjectionHead(cfg.d_model, cfg.mtp_hidden_dim, cfg.rms_eps)
            if cfg.mtp_mode != "none" else None
        )

        # Shared local-causal mask for the portable SDPA fallback only.
        idx = torch.arange(cfg.max_seq_len)
        i = idx[:, None]
        j = idx[None, :]
        local_mask = (j <= i) & ((i - j) < cfg.local_window)
        self.register_buffer("local_mask", local_mask, persistent=False)

        # Use reduction="sum" + FP32 weight-grad accumulation and divide by BT in
        # PyTorch autograd. With reduction="mean" under FP16, Liger divides
        # grad_logits by BT inside forward() BEFORE GradScaler runs, causing
        # negative-class gradients (p_v / BT ~ 1e-8) to underflow below FP16's
        # 5.96e-8 subnormal floor (95% negative-class gradient error & divergence).
        self._liger_ce = (
            LigerFusedLinearCrossEntropyLoss(reduction="sum", accum_dtype=torch.float32)
            if _LIGER_AVAILABLE else None
        )

        self.apply(self._init_weights)
        self._zero_init_residual_projections()

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _zero_init_residual_projections(self) -> None:
        # Residual branches start as identity paths, as in the speedrun-inspired recipe.
        for block in self.blocks:
            nn.init.zeros_(block.attn.out_proj.weight)
            nn.init.zeros_(block.mlp.fc2.weight)
            if block.mhc_attn is not None:
                block.mhc_attn.reset_mhc_parameters()
            if block.mhc_mlp is not None:
                block.mhc_mlp.reset_mhc_parameters()
        if self.mtp_head is not None:
            self.mtp_head.zero_init_residual()

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def parameter_breakdown(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = self.num_parameters()
        auxiliary = (
            sum(p.numel() for p in self.mtp_head.parameters())
            if self.mtp_head is not None else 0
        )
        return {
            "total": total,
            "trainable": trainable,
            "auxiliary": auxiliary,
            "deployed": total - auxiliary,
        }

    @staticmethod
    def _cast_embedding_activation(x: torch.Tensor) -> torch.Tensor:
        # nn.Embedding is not autocast to BF16/FP16. Without this explicit cast,
        # the residual stream stays FP32 after every residual add, wasting VRAM and
        # throughput on consumer GPUs while the linear layers run in low precision.
        device_type = x.device.type
        if torch.is_autocast_enabled(device_type):
            target_dtype = torch.get_autocast_dtype(device_type)
            if target_dtype in {torch.float16, torch.bfloat16}:
                return x.to(dtype=target_dtype)
        return x

    def _build_ple(
        self,
        input_ids: torch.Tensor,
        token_emb: torch.Tensor,
        prev_token_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, t = input_ids.shape
        if self.ngram_ple is not None:
            static = self.ngram_ple(input_ids, dtype=token_emb.dtype, prev_token_ids=prev_token_ids)
        else:
            static = self.ple_embedding(input_ids).to(dtype=token_emb.dtype).view(
                b, t, self.cfg.n_layers, self.cfg.ple_dim
            )
        contextual = self.ple_context_proj(self.ple_context_norm(token_emb)).view(
            b, t, self.cfg.n_layers, self.cfg.ple_dim
        )
        return (static + contextual) * (1.0 / math.sqrt(2.0))

    def _decoder(
        self,
        input_ids: torch.Tensor,
        kv_cache=None,
        cache_lengths=None,
        prev_token_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        _, t = input_ids.shape
        if t > self.cfg.max_seq_len:
            raise ValueError(
                f"sequence length {t} exceeds max_seq_len={self.cfg.max_seq_len}"
            )

        token_emb = self._cast_embedding_activation(self.token_embedding(input_ids))
        x = token_emb * math.sqrt(self.cfg.d_model)
        # Split once so backward assembles layer gradients together.
        layer_ples = self._build_ple(input_ids, token_emb, prev_token_ids=prev_token_ids).unbind(dim=2)
        mask = self.local_mask[:t, :t]

        ckpt_layers = self.cfg.n_layers if self.cfg.grad_ckpt_layers < 0 else self.cfg.grad_ckpt_layers
        # Order layers cheapest-to-recompute first (local before global) for block mode.
        if self.cfg.gradient_checkpointing and self.training and ckpt_layers < self.cfg.n_layers:
            local_idx = [i for i, ch in enumerate(self.cfg.attention_pattern) if ch == "L"]
            global_idx = [i for i, ch in enumerate(self.cfg.attention_pattern) if ch == "G"]
            ckpt_set = set((local_idx + global_idx)[:ckpt_layers])
        else:
            ckpt_set = None

        v_tok = (
            self.v_embed_proj(self._cast_embedding_activation(self.v_embed(input_ids))).view(
                input_ids.shape[0], t, self.cfg.n_kv_heads, self.cfg.head_dim
            )
            if self.v_embed is not None else None
        )
        x0 = (x.unsqueeze(2) if self.cfg.mhc_streams > 1 else x) if self.cfg.use_x0_residual else None
        if self.cfg.mhc_streams > 1:
            x = x.unsqueeze(2).expand(-1, -1, self.cfg.mhc_streams, -1).contiguous()
        v0: Optional[torch.Tensor] = None
        for index, (block, layer_ple) in enumerate(zip(self.blocks, layer_ples)):
            should_ckpt = (
                self.cfg.gradient_checkpointing
                and self.training
                and (ckpt_set is None or index in ckpt_set)
            )
            need_v0 = self.cfg.use_value_residual and index == 0
            v0_in = v0 if (self.cfg.use_value_residual and index > 0) else None
            if should_ckpt and self.cfg.grad_ckpt_mode == "block":
                if need_v0:
                    x, v0 = checkpoint(
                        block, x, layer_ple, mask, None, None, False, None, x0, True, v_tok,
                        use_reentrant=False,
                    )
                elif v0_in is not None or x0 is not None or v_tok is not None:
                    x = checkpoint(
                        block, x, layer_ple, mask, None, None, False, v0_in, x0, False, v_tok,
                        use_reentrant=False,
                    )
                else:
                    x = checkpoint(block, x, layer_ple, mask, use_reentrant=False)
            else:
                res = block(
                    x, layer_ple, mask,
                    kv_cache[index] if kv_cache is not None else None,
                    cache_lengths,
                    checkpoint_mlp=(should_ckpt and self.cfg.grad_ckpt_mode == "mlp"),
                    v0=v0_in,
                    x0=x0,
                    return_v=need_v0,
                    v_tok=v_tok,
                )
                if need_v0:
                    x, v0 = res
                else:
                    x = res

        if self.cfg.mhc_streams > 1:
            x = x.mean(dim=2)
        hidden = self.final_norm(x).to(x.dtype)
        if cache_lengths is not None:
            cache_lengths.add_(t)
        return hidden

    def forward_cached(
        self,
        input_ids: torch.Tensor,
        kv_cache,
        cache_lengths,
        prev_token_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Append tokens to the inference cache and project only the final position.

        Use inference.KVGenerator to allocate caches and enforce context bounds.
        """
        hidden = self._decoder(
            input_ids, kv_cache, cache_lengths, prev_token_ids=prev_token_ids
        )
        return F.linear(hidden[:, -1], self.token_embedding.weight)

    @staticmethod
    def _chunked_linear_cross_entropy(
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        chunk_size: int,
    ) -> torch.Tensor:
        """Bound logits memory in both forward and backward.

        Ordinary chunking retains every chunk's log-softmax output for backward.
        Checkpoint only this small loss region to release those outputs; fused
        linear CE backends avoid this recomputation and are preferred on CUDA.
        """
        # Cast once outside checkpoint regions. Autocast's weight cache can hold
        # a cast made under no_grad by a fused loss, changing the saved tensors
        # between forward and checkpoint recomputation on older CUDA runtimes.
        if torch.is_autocast_enabled(hidden.device.type):
            dtype = torch.get_autocast_dtype(hidden.device.type)
            hidden = hidden.to(dtype)
            weight = weight.to(dtype)

        def chunk_loss(h, w, y):
            return F.cross_entropy(F.linear(h, w).float(), y, reduction="sum")

        total = hidden.new_zeros((), dtype=torch.float32)
        n = hidden.size(0)
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            if torch.is_grad_enabled() and (hidden.requires_grad or weight.requires_grad):
                part = checkpoint(
                    chunk_loss, hidden[start:end], weight, targets[start:end],
                    use_reentrant=False, preserve_rng_state=False,
                )
            else:
                part = chunk_loss(hidden[start:end], weight, targets[start:end])
            total = total + part
        return total / n

    @staticmethod
    def _torch_memory_efficient_ce_available() -> bool:
        # Feature-detect linear_cross_entropy. Its default options=None
        # is the reference path and can materialize full logits; passing an explicit
        # LinearCrossEntropyOptions object selects the chunked/memory-efficient path.
        return hasattr(F, "linear_cross_entropy") and hasattr(
            nn, "LinearCrossEntropyOptions"
        )

    def _linear_ce(
        self,
        hidden: torch.Tensor,
        targets: torch.Tensor,
        weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        backend = self.cfg.loss_backend
        weight = self.token_embedding.weight if weight is None else weight

        # On CUDA, prefer Liger in auto mode because it is designed as a fused
        # linear+CE kernel and composes cleanly with the rest of this training path.
        if backend in {"auto", "liger"} and self._liger_ce is not None and hidden.is_cuda:
            return self._liger_linear_ce(weight, hidden, targets)
        if backend == "liger":
            raise RuntimeError(
                "loss_backend='liger' requested but Liger Kernel/CUDA is unavailable"
            )

        if backend in {"auto", "torch"} and self._torch_memory_efficient_ce_available():
            options = nn.LinearCrossEntropyOptions()
            return F.linear_cross_entropy(
                hidden,
                weight,
                targets,
                options=options,
            )
        if backend == "torch":
            raise RuntimeError(
                "loss_backend='torch' requires PyTorch's memory-efficient "
                "linear_cross_entropy API (F.linear_cross_entropy + "
                "nn.LinearCrossEntropyOptions). Use --loss-backend chunked or "
                "install a sufficiently recent PyTorch."
            )

        return self._chunked_linear_cross_entropy(
            hidden,
            weight,
            targets,
            self.cfg.ce_chunk_size,
        )

    @torch.compiler.disable
    def _liger_linear_ce(self, weight, hidden, targets):
        # Liger already runs fused CUDA kernels. Keep its Python dispatch outside
        # Dynamo: some supported torch/Liger versions fail tracing that dispatch.
        if (
            _HYBRID_LIGER_CE_AVAILABLE
            and torch.is_grad_enabled()
            and hidden.is_cuda
            and hidden.dtype in {torch.float16, torch.bfloat16}
            and hidden.size(0) > 0
        ):
            return _HybridChunkedLigerCE.apply(hidden, weight, targets, self.cfg.ce_chunk_size)
        return self._liger_ce(weight, hidden, targets) / hidden.size(0)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        return_logits: bool = False,
        sampled_candidates: Optional[torch.Tensor] = None,
        sampled_targets: Optional[torch.Tensor] = None,
        compute_mtp: bool = True,
        return_loss_components: bool = False,
    ):
        hidden = self._decoder(input_ids)

        loss = None
        ntp_loss = None
        mtp_loss = None
        if targets is not None:
            b, t, d = hidden.shape
            use_mtp = (
                self.mtp_head is not None
                and self.training
                and compute_mtp
                and self.cfg.mtp_weight > 0.0
                and t > 1
            )
            h_ntp = hidden
            h_mtp = self.mtp_head(hidden[:, :-1, :]) if use_mtp else None
            if use_mtp and self.cfg.mtp_mode == "soft":
                h_ntp, h_mtp = soft_mtp_route(
                    h_ntp,
                    h_mtp,
                    mtp_weight=self.cfg.mtp_weight,
                    soft_alpha=self.cfg.mtp_soft_alpha,
                )

            flat_h = h_ntp.reshape(-1, d)
            if sampled_candidates is not None:
                if sampled_targets is None:
                    raise ValueError("sampled_targets is required with sampled_candidates")
                if sampled_candidates.ndim != 1:
                    raise ValueError("sampled_candidates must be a 1-D tensor")
                flat_y = sampled_targets.reshape(-1)
                if flat_y.numel() != flat_h.size(0):
                    raise ValueError("sampled_targets must have one label per hidden row")
                # Gather candidate rows from the tied input/output embedding.
                # Keep the temporary small while gradients scatter to FP32 weights.
                # Under FP16 with Liger (reduction="sum"), keep sampled_weight in FP32
                # so Liger preserves FP32 grad_weight without FP16 overflow/precision loss.
                sampled_weight = self.token_embedding.weight.index_select(
                    0, sampled_candidates
                )
                use_liger_fp16 = (
                    hidden.is_cuda
                    and hidden.dtype == torch.float16
                    and self.cfg.loss_backend in {"auto", "liger"}
                    and self._liger_ce is not None
                    and torch.is_autocast_enabled(hidden.device.type)
                )
                if hidden.dtype in {torch.float16, torch.bfloat16} and not use_liger_fp16:
                    sampled_weight = sampled_weight.to(dtype=hidden.dtype)
                ntp_loss = self._linear_ce(flat_h, flat_y, weight=sampled_weight)
                if use_mtp:
                    flat_y_mtp = sampled_targets.view(b, t)[:, 1:].reshape(-1)
                    mtp_loss = self._linear_ce(
                        h_mtp.reshape(-1, d), flat_y_mtp, weight=sampled_weight
                    )
                    loss = ntp_loss + self.cfg.mtp_weight * mtp_loss
                else:
                    loss = ntp_loss
            else:
                flat_y = targets.reshape(-1)
                ntp_loss = self._linear_ce(flat_h, flat_y)
                if use_mtp:
                    flat_y_mtp = targets[:, 1:].reshape(-1)
                    mtp_loss = self._linear_ce(h_mtp.reshape(-1, d), flat_y_mtp)
                    loss = ntp_loss + self.cfg.mtp_weight * mtp_loss
                else:
                    loss = ntp_loss

            if return_loss_components and not return_logits:
                return {
                    "loss": loss,
                    "ntp_loss": ntp_loss.detach(),
                    "mtp_loss": mtp_loss.detach() if mtp_loss is not None else None,
                }
            if not return_logits:
                return loss

        logits = F.linear(hidden, self.token_embedding.weight)
        out = {"loss": loss, "logits": logits}
        if return_loss_components:
            out["ntp_loss"] = ntp_loss.detach() if ntp_loss is not None else None
            out["mtp_loss"] = mtp_loss.detach() if mtp_loss is not None else None
        return out


def max_d_ff_under_cap(
    cfg: MiniPLEConfig,
    max_params: int = TRACK_A_MAX_PARAMS,
    align: int = 16,
) -> int:
    """Compute the largest multiple-of-align d_ff whose MiniPLE parameter count <= max_params."""
    if align <= 0:
        raise ValueError("align must be positive")
    from dataclasses import replace

    probe_cfg = replace(cfg, d_ff=align)
    with torch.device("meta"):
        probe_model = MiniPLE(probe_cfg)
        probe_params = probe_model.num_parameters()
    matrices_per_layer = 3 if cfg.mlp_type == "swiglu" else 2
    mlp_params_per_unit = matrices_per_layer * cfg.n_layers * cfg.d_model
    non_mlp_params = probe_params - align * mlp_params_per_unit
    budget = max_params - non_mlp_params
    if budget < align * mlp_params_per_unit:
        raise ValueError(
            f"Non-MLP parameters ({non_mlp_params:,}) leave no room for d_ff >= {align} under cap {max_params:,}"
        )
    return (budget // (align * mlp_params_per_unit)) * align


if __name__ == "__main__":
    model = MiniPLE()
    print(f"trainable parameters: {model.num_parameters():,}")
    print(f"model size: {model.num_parameters() / 1e6:.3f}M")
