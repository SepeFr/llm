"""Causal N-Gram embeddings for MiniPLE (replacement or hybrid with unigram PLE).

All hash operations use strictly non-overflowing signed int64 arithmetic so that
bucket indices are bit-identical across CPU, CUDA, eager, and torch.compile.
Causality invariant: position t depends ONLY on (x_{t-1}, x_t) (or BOS at t=0),
never on any token at position > t.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


# Default nanochat <|bos|> token ID from the frozen course tokenizer.
DEFAULT_BOS_TOKEN_ID = 32_759


def compute_causal_bigram_ids(
    input_ids: torch.Tensor,
    num_buckets: int,
    bos_token_id: int = DEFAULT_BOS_TOKEN_ID,
    prev_token_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Hash causal bigrams (x_{t-1}, x_t) into [0, num_buckets) without future leakage.

    Args:
        input_ids: [B, T] integer token IDs.
        num_buckets: Number of hash buckets (> 0).
        bos_token_id: Prefix token ID used for t = 0 when prev_token_ids is None.
        prev_token_ids: Optional [B] or [B, 1] token ID immediately preceding
            input_ids[:, 0] (used during cached incremental decoding).

    Returns:
        [B, T] torch.long tensor of bucket indices in [0, num_buckets).
    """
    if input_ids.ndim != 2:
        raise ValueError(f"input_ids must be 2-D [B, T], got shape {tuple(input_ids.shape)}")
    if num_buckets <= 0:
        raise ValueError(f"num_buckets must be positive, got {num_buckets}")

    b, t = input_ids.shape
    if prev_token_ids is None:
        first = torch.full(
            (b, 1), int(bos_token_id), dtype=torch.int64, device=input_ids.device
        )
    else:
        first = prev_token_ids.reshape(b, 1).to(device=input_ids.device, dtype=torch.int64)

    cur = input_ids.to(torch.int64)
    if t == 1:
        prev = first
    else:
        prev = torch.cat((first, cur[:, :-1]), dim=1)

    # Overflow-free positive int64 mixing (for token IDs < 2^20, max intermediate < 2^52).
    # Identical on CPU, CUDA, and TorchInductor.
    h = prev * 1_000_003 + cur * 2_654_435_761 + 1_013_904_223
    h = h ^ (h >> 17)
    h = ((h & 0xFFFFFFFF) * 2_246_822_519) & 0x7FFFFFFFFFFFFFFF
    h = h ^ (h >> 15)
    return torch.remainder(h, int(num_buckets))


class CausalNgramPLE(nn.Module):
    """Per-layer static memory using causal hashed bigrams (replace or 50/50 hybrid with PLE)."""

    def __init__(
        self,
        *,
        mode: str,
        vocab_size: int,
        n_layers: int,
        ple_dim: int,
        ngram_buckets: int = 32_768,
        bos_token_id: int = DEFAULT_BOS_TOKEN_ID,
    ):
        super().__init__()
        if mode not in {"replace", "hybrid"}:
            raise ValueError(f"CausalNgramPLE mode must be 'replace' or 'hybrid', got {mode!r}")
        if ngram_buckets <= 0:
            raise ValueError("ngram_buckets must be positive")
        if mode == "hybrid" and ple_dim < 2:
            raise ValueError("hybrid mode requires ple_dim >= 2")

        self.mode = mode
        self.vocab_size = vocab_size
        self.n_layers = n_layers
        self.ple_dim = ple_dim
        self.ngram_buckets = ngram_buckets
        self.bos_token_id = bos_token_id

        if mode == "replace":
            self.unigram_dim = 0
            self.ngram_dim = ple_dim
            self.unigram_embedding: Optional[nn.Embedding] = None
            self.ngram_embedding = nn.Embedding(ngram_buckets, n_layers * self.ngram_dim)
        else:
            # 50/50 channel split (e.g. 32 unigram + 32 causal bigram for ple_dim=64).
            self.unigram_dim = ple_dim // 2
            self.ngram_dim = ple_dim - self.unigram_dim
            self.unigram_embedding = nn.Embedding(vocab_size, n_layers * self.unigram_dim)
            self.ngram_embedding = nn.Embedding(ngram_buckets, n_layers * self.ngram_dim)

    def forward(
        self,
        input_ids: torch.Tensor,
        dtype: torch.dtype,
        prev_token_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, t = input_ids.shape
        bigram_ids = compute_causal_bigram_ids(
            input_ids,
            num_buckets=self.ngram_buckets,
            bos_token_id=self.bos_token_id,
            prev_token_ids=prev_token_ids,
        )
        ng = self.ngram_embedding(bigram_ids).to(dtype=dtype).view(
            b, t, self.n_layers, self.ngram_dim
        )
        if self.unigram_embedding is None:
            return ng
        uni = self.unigram_embedding(input_ids).to(dtype=dtype).view(
            b, t, self.n_layers, self.unigram_dim
        )
        return torch.cat((uni, ng), dim=-1)
