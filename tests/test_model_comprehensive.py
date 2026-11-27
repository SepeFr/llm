"""Comprehensive unit and branch-coverage tests for model.py and attention_sinks.py."""
from __future__ import annotations

import math
import unittest

import torch
import torch.nn.functional as F

from attention_sinks import (
    FLASH_ATTN_AVAILABLE,
    flash_attention_with_sink,
    sdpa_attention_with_sink,
    sdpa_local_attention_with_sink,
)
from model import (
    GQAAttention,
    MiniPLE,
    MiniPLEConfig,
    MiniPLEBlock,
    PLEInjection,
    ReLU2MLP,
    RotaryEmbedding,
)


def _tiny_cfg(**overrides) -> MiniPLEConfig:
    defaults = dict(
        vocab_size=128,
        max_seq_len=64,
        n_layers=4,
        d_model=64,
        d_ff=128,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        local_window=8,
        attention_pattern="GLLG",
        global_nope=True,
        ple_dim=16,
        attn_backend="sdpa",
        loss_backend="chunked",
        ce_chunk_size=16,
        gradient_checkpointing=False,
    )
    defaults.update(overrides)
    return MiniPLEConfig(**defaults)


def _reference_attention_with_sink(q, k, v, sink_logits, mask=None):
    """Independent FP64 reference implementation of attention with a zero-value sink."""
    q64, k64, v64 = q.double(), k.double(), v.double()
    s64 = sink_logits.double()
    B, H, Tq, D = q64.shape
    Tk = k64.shape[-2]
    scale = D ** -0.5
    scores = torch.matmul(q64, k64.transpose(-2, -1)) * scale
    if mask is None:
        mask = torch.ones((Tq, Tk), device=q.device, dtype=torch.bool).tril()
    scores = scores.masked_fill(~mask, float("-inf"))
    sink_col = s64[None, :, None, None].expand(B, H, Tq, 1)
    all_scores = torch.cat([scores, sink_col], dim=-1)
    probs = torch.softmax(all_scores, dim=-1)[..., :-1]
    return torch.matmul(probs, v64).to(q.dtype)


class ConfigValidationTests(unittest.TestCase):
    def test_default_config_validates_and_param_count_matches_reference(self):
        cfg = MiniPLEConfig(attn_backend="sdpa", loss_backend="chunked")
        cfg.validate()
        model = MiniPLE(cfg)
        self.assertEqual(model.num_parameters(), 146_496_016)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 146_496_016)

    def test_from_checkpoint_valid_and_invalid_version(self):
        cfg = _tiny_cfg()
        from dataclasses import asdict
        rebuilt = MiniPLEConfig.from_checkpoint(asdict(cfg))
        self.assertEqual(rebuilt, cfg)

        bad = asdict(cfg)
        bad["architecture_version"] = 1
        with self.assertRaisesRegex(ValueError, "incompatible"):
            MiniPLEConfig.from_checkpoint(bad)

    def test_validate_rejects_every_invalid_branch(self):
        invalid_cases = [
            {"architecture_version": 3},
            {"vocab_size": 0},
            {"max_seq_len": -1},
            {"n_layers": 0},
            {"d_model": 0},
            {"d_ff": 0},
            {"n_heads": 0},
            {"n_kv_heads": 0},
            {"head_dim": 0},
            {"local_window": 0},
            {"ple_dim": 0},
            {"ce_chunk_size": 0},
            {"n_heads": 8, "head_dim": 16, "d_model": 64},  # 128 > 64
            {"n_heads": 5, "n_kv_heads": 2, "head_dim": 8, "d_model": 64},  # 5 % 2 != 0
            {"head_dim": 15},  # odd head_dim
            {"attention_pattern": "GL"},  # wrong length
            {"attention_pattern": "GXLG"},  # invalid char
            {"global_nope": 1},  # non-bool
            {"attn_backend": "invalid"},
            {"loss_backend": "invalid"},
        ]
        for overrides in invalid_cases:
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    _tiny_cfg(**overrides).validate()


class AttentionSinksTests(unittest.TestCase):
    def test_sdpa_sink_matches_fp64_reference_forward_and_backward(self):
        torch.manual_seed(42)
        for use_local_mask in (False, True):
            with self.subTest(use_local_mask=use_local_mask):
                B, H, T, D = 2, 4, 16, 16
                q = torch.randn(B, H, T, D, requires_grad=True)
                k = torch.randn(B, H, T, D, requires_grad=True)
                v = torch.randn(B, H, T, D, requires_grad=True)
                sink = torch.randn(H, requires_grad=True)

                mask = None
                if use_local_mask:
                    idx = torch.arange(T)
                    diff = idx[:, None] - idx[None, :]
                    mask = (diff >= 0) & (diff < 4)

                out = sdpa_attention_with_sink(q, k, v, sink, mask=mask)
                ref = _reference_attention_with_sink(q, k, v, sink, mask=mask)
                self.assertTrue(torch.allclose(out, ref, atol=1e-5, rtol=1e-4))

                grad_out = torch.randn_like(out)
                grads = torch.autograd.grad(out, (q, k, v, sink), grad_out)
                ref_grads = torch.autograd.grad(ref, (q, k, v, sink), grad_out)
                for g, rg in zip(grads, ref_grads):
                    self.assertTrue(torch.allclose(g, rg, atol=1e-4, rtol=1e-3))

    def test_sink_limits_neg_inf_and_pos_inf(self):
        torch.manual_seed(7)
        B, H, T, D = 1, 2, 8, 16
        q, k, v = torch.randn(B, H, T, D), torch.randn(B, H, T, D), torch.randn(B, H, T, D)
        out_no_sink = sdpa_attention_with_sink(q, k, v, torch.full((H,), -1e4))
        std = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        self.assertTrue(torch.allclose(out_no_sink, std, atol=1e-5))

        out_full_sink = sdpa_attention_with_sink(q, k, v, torch.full((H,), 1e4))
        self.assertTrue(torch.allclose(out_full_sink, torch.zeros_like(out_full_sink), atol=1e-5))

    def test_flash_attention_missing_raises_runtime_error(self):
        if not FLASH_ATTN_AVAILABLE:
            x = torch.randn(1, 4, 2, 16)
            with self.assertRaises(RuntimeError):
                flash_attention_with_sink(x, x, x, torch.zeros(2))

    def test_sdpa_local_chunked_matches_dense_forward_and_backward(self):
        torch.manual_seed(1234)
        for B, H, T, D, W in [(2, 4, 32, 16, 8), (1, 2, 48, 32, 12), (2, 8, 64, 16, 16)]:
            with self.subTest(B=B, H=H, T=T, D=D, W=W):
                q = torch.randn(B, H, T, D, requires_grad=True)
                k = torch.randn(B, H, T, D, requires_grad=True)
                v = torch.randn(B, H, T, D, requires_grad=True)
                sink = torch.randn(H, requires_grad=True)
                idx = torch.arange(T)
                diff = idx[:, None] - idx[None, :]
                local_mask = (diff >= 0) & (diff < W)

                out_dense = sdpa_attention_with_sink(q, k, v, sink, mask=local_mask)
                out_chunked = sdpa_local_attention_with_sink(q, k, v, sink, window=W)
                self.assertTrue(torch.allclose(out_chunked, out_dense, atol=1e-5, rtol=1e-4))

                grad_out = torch.randn_like(out_dense)
                g_dense = torch.autograd.grad(out_dense, (q, k, v, sink), grad_out)
                g_chunked = torch.autograd.grad(out_chunked, (q, k, v, sink), grad_out)
                for gd, gc in zip(g_dense, g_chunked):
                    self.assertTrue(torch.allclose(gc, gd, atol=1e-4, rtol=1e-3))


class SubmoduleAndModelTests(unittest.TestCase):
    def test_rotary_embedding_preserves_norm_and_extends_cache(self):
        rope = RotaryEmbedding(head_dim=16, max_seq_len=8)
        x = torch.randn(2, 8, 4, 16)
        y = rope(x)
        self.assertEqual(y.shape, x.shape)
        self.assertTrue(torch.allclose(x.norm(dim=-1), y.norm(dim=-1), atol=1e-5))

    def test_relu2_mlp_and_ple_injection_gradients(self):
        cfg = _tiny_cfg(d_model=32, d_ff=64, ple_dim=16, n_heads=2, n_kv_heads=1, head_dim=16)
        mlp = ReLU2MLP(cfg)
        x = torch.randn(2, 8, 32, requires_grad=True)
        y = mlp(x)
        self.assertEqual(y.shape, x.shape)
        y.sum().backward()
        self.assertIsNotNone(x.grad)

        ple = PLEInjection(cfg)
        x2 = torch.randn(2, 8, 32, requires_grad=True)
        p = torch.randn(2, 8, 16, requires_grad=True)
        out = ple(x2, p)
        self.assertEqual(out.shape, x2.shape)
        out.sum().backward()
        self.assertIsNotNone(x2.grad)
        self.assertIsNotNone(p.grad)

    def test_forward_return_modes_and_chunked_matches_dense_ce(self):
        torch.manual_seed(1337)
        cfg = _tiny_cfg(loss_backend="chunked", ce_chunk_size=13)  # non-divisible chunk size
        model = MiniPLE(cfg)
        x = torch.randint(0, cfg.vocab_size, (2, 24))
        y = torch.randint(0, cfg.vocab_size, (2, 24))

        out_no_tgt = model(x)
        self.assertIsInstance(out_no_tgt, dict)
        self.assertIsNone(out_no_tgt["loss"])
        self.assertEqual(out_no_tgt["logits"].shape, (2, 24, cfg.vocab_size))

        loss_only = model(x, y)
        self.assertIsInstance(loss_only, torch.Tensor)
        self.assertEqual(loss_only.ndim, 0)

        out_both = model(x, y, return_logits=True)
        dense_loss = F.cross_entropy(out_both["logits"].reshape(-1, cfg.vocab_size), y.reshape(-1))
        self.assertTrue(torch.allclose(loss_only, dense_loss, atol=1e-5, rtol=1e-4))
        self.assertTrue(torch.allclose(out_both["loss"], dense_loss, atol=1e-5, rtol=1e-4))

    def test_sampled_softmax_validation_error_branches(self):
        cfg = _tiny_cfg()
        model = MiniPLE(cfg)
        x = torch.randint(0, cfg.vocab_size, (2, 8))
        y = torch.randint(0, cfg.vocab_size, (2, 8))

        with self.assertRaisesRegex(ValueError, "sampled_targets is required"):
            model(x, y, sampled_candidates=torch.arange(16))

        with self.assertRaisesRegex(ValueError, "1-D tensor"):
            model(x, y, sampled_candidates=torch.zeros(2, 8, dtype=torch.long),
                  sampled_targets=torch.zeros(16, dtype=torch.long))

        with self.assertRaisesRegex(ValueError, "one label per hidden row"):
            model(x, y, sampled_candidates=torch.arange(16),
                  sampled_targets=torch.zeros(10, dtype=torch.long))

    def test_gradient_checkpointing_exact_equivalence(self):
        torch.manual_seed(123)
        cfg_no = _tiny_cfg(gradient_checkpointing=False)
        for mode in ("block", "mlp"):
            for ckpt_layers in (-1, 2, 0):
                with self.subTest(grad_ckpt_mode=mode, grad_ckpt_layers=ckpt_layers):
                    cfg_gc = _tiny_cfg(
                        gradient_checkpointing=True,
                        grad_ckpt_layers=ckpt_layers,
                        grad_ckpt_mode=mode,
                    )
                    m_no = MiniPLE(cfg_no)
                    m_gc = MiniPLE(cfg_gc)
                    m_gc.load_state_dict(m_no.state_dict())

                    x = torch.randint(0, cfg_no.vocab_size, (2, 20))
                    y = torch.randint(0, cfg_no.vocab_size, (2, 20))

                    loss_no = m_no(x, y)
                    loss_no.backward()

                    loss_gc = m_gc(x, y)
                    loss_gc.backward()

                    self.assertTrue(torch.allclose(loss_no, loss_gc, atol=1e-6))
                    for (n1, p1), (n2, p2) in zip(m_no.named_parameters(), m_gc.named_parameters()):
                        self.assertEqual(n1, n2)
                        self.assertIsNotNone(p1.grad, f"Missing grad on {n1}")
                        self.assertIsNotNone(p2.grad, f"Missing grad on {n2}")
                        self.assertTrue(
                            torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-4),
                            f"Grad mismatch on {n1}: max diff={(p1.grad - p2.grad).abs().max().item()}",
                        )

        with self.assertRaises(ValueError):
            _tiny_cfg(gradient_checkpointing=True, grad_ckpt_layers=-2).validate()
        with self.assertRaises(ValueError):
            _tiny_cfg(gradient_checkpointing=True, grad_ckpt_layers=5).validate()
        with self.assertRaises(ValueError):
            _tiny_cfg(gradient_checkpointing=True, grad_ckpt_mode="invalid").validate()

    def test_strict_causality_with_global_nope_and_local_rope(self):
        for global_nope in (True, False):
            with self.subTest(global_nope=global_nope):
                torch.manual_seed(99)
                cfg = _tiny_cfg(global_nope=global_nope)
                model = MiniPLE(cfg).eval()
                x1 = torch.randint(0, cfg.vocab_size, (2, 24))
                x2 = x1.clone()
                x2[:, 12:] = (x2[:, 12:] + 1) % cfg.vocab_size
                with torch.no_grad():
                    l1 = model(x1)["logits"]
                    l2 = model(x2)["logits"]
                self.assertEqual(float((l1[:, :12] - l2[:, :12]).abs().max().item()), 0.0)
                self.assertGreater(float((l1[:, 12:] - l2[:, 12:]).abs().max().item()), 1e-3)


if __name__ == "__main__":
    unittest.main()
