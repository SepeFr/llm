"""Randomized fuzzing and GPU/CUDA numerical equivalence invariant tests.

Designed as a regression safety net before applying systems/code speed optimizations
(selective gradient checkpointing, flex_attention sliding window, Turing FP16 Muon, etc.).
"""
from __future__ import annotations

import math
import random
import unittest

import numpy as np
import torch
import torch.nn.functional as F

from attention_sinks import sdpa_attention_with_sink, sdpa_local_attention_with_sink
from model import MiniPLE, MiniPLEConfig
from muon import MuonAdamW, orthogonalize
from sampled_softmax import CandidateBuilder


def _ref_sink_attn_fp64(q, k, v, sink_logits, mask):
    q64, k64, v64, s64 = q.double(), k.double(), v.double(), sink_logits.double()
    B, H, Tq, D = q64.shape
    scores = torch.matmul(q64, k64.transpose(-2, -1)) * (D ** -0.5)
    scores = scores.masked_fill(~mask, float("-inf"))
    all_scores = torch.cat([scores, s64[None, :, None, None].expand(B, H, Tq, 1)], dim=-1)
    probs = torch.softmax(all_scores, dim=-1)[..., :-1]
    return torch.matmul(probs, v64).to(q.dtype)


class FuzzInvariantTests(unittest.TestCase):
    def test_fuzz_sdpa_attention_with_sink_40_random_cases(self):
        rng = random.Random(2026)
        torch.manual_seed(2026)
        for case in range(40):
            B = rng.choice([1, 2, 3])
            H = rng.choice([1, 2, 4, 8])
            T = rng.choice([1, 3, 7, 16, 33])
            D = rng.choice([8, 16, 32, 64])
            window = rng.choice([None, 1, 4, 8, T])

            q = torch.randn(B, H, T, D, requires_grad=True)
            k = torch.randn(B, H, T, D, requires_grad=True)
            v = torch.randn(B, H, T, D, requires_grad=True)
            sink = torch.empty(H).uniform_(-8.0, 8.0).requires_grad_(True)

            idx = torch.arange(T)
            diff = idx[:, None] - idx[None, :]
            mask = (diff >= 0) if window is None else ((diff >= 0) & (diff < window))

            out = sdpa_attention_with_sink(q, k, v, sink, mask=mask)
            ref = _ref_sink_attn_fp64(q, k, v, sink, mask=mask)
            self.assertTrue(
                torch.allclose(out, ref, atol=1e-4, rtol=1e-3),
                f"Fuzz case {case} (B={B},H={H},T={T},D={D},w={window}) forward mismatch",
            )
            grad_out = torch.randn_like(out)
            g_actual = torch.autograd.grad(out, (q, k, v, sink), grad_out)
            g_ref = torch.autograd.grad(ref, (q, k, v, sink), grad_out)
            for ga, gr in zip(g_actual, g_ref):
                self.assertTrue(torch.isfinite(ga).all())
                self.assertTrue(torch.allclose(ga, gr, atol=5e-4, rtol=2e-3))

    def test_fuzz_candidate_builder_100_random_distributions(self):
        rng = np.random.default_rng(2026)
        for case in range(100):
            vocab = int(rng.choice([64, 128, 257, 512, 1024]))
            # Pick a stride coprime to vocab
            stride = int(rng.integers(3, vocab))
            while math.gcd(stride, vocab) != 1:
                stride = (stride + 1) % vocab or 1
            p_req = int(rng.choice([8, 16, 32, 64, vocab - 1, vocab]))
            n_tok = int(rng.integers(1, 128))
            mode = case % 4
            if mode == 0:
                targets = rng.integers(0, vocab, size=n_tok, dtype=np.int64)
            elif mode == 1:
                targets = np.full(n_tok, int(rng.integers(0, vocab)), dtype=np.int64)
            elif mode == 2:
                targets = np.array([0, vocab - 1] * (n_tok // 2 + 1), dtype=np.int64)[:n_tok]
            else:
                # Skewed Zipf-like small support
                targets = rng.integers(0, min(5, vocab), size=n_tok, dtype=np.int64)

            builder = CandidateBuilder(vocab_size=vocab, candidate_counts=(p_req,), negative_stride=stride)
            cand, tgt_pos, actual_p = builder.build(p_req, targets)
            if cand is None:
                self.assertIsNone(tgt_pos)
                self.assertEqual(actual_p, vocab)
            else:
                self.assertEqual(len(cand), actual_p)
                self.assertGreaterEqual(actual_p, len(np.unique(targets)))
                self.assertTrue(np.all(cand[:-1] < cand[1:]), f"Not strictly sorted on case {case}")
                self.assertTrue(np.array_equal(cand[tgt_pos], targets), f"Remap mismatch on case {case}")

    def test_fuzz_orthogonalize_50_random_shapes_and_scales(self):
        rng = random.Random(2026)
        torch.manual_seed(2026)
        for case in range(50):
            m = rng.choice([4, 8, 16, 32, 64])
            n = rng.choice([4, 8, 16, 32, 64])
            scale = 10.0 ** rng.uniform(-4.0, 3.0)
            steps = rng.choice([3, 5, 7])
            mat = torch.randn(m, n) * scale
            out = orthogonalize(mat, steps=steps)
            self.assertEqual(out.shape, (m, n))
            self.assertTrue(torch.isfinite(out).all(), f"Non-finite orthogonalize on case {case}")
            # Spectral norm of polar factor should stay bounded near 1
            sv = torch.linalg.svdvals(out.float())
            self.assertLess(sv.max().item(), 2.0, f"Exploding singular value on case {case}")

    def test_fuzz_miniple_architectures_causality_and_grad_ckpt_20_cases(self):
        rng = random.Random(2026)
        torch.manual_seed(2026)
        for case in range(20):
            n_kv = rng.choice([1, 2])
            n_heads = n_kv * rng.choice([1, 2, 4])
            head_dim = rng.choice([8, 16])
            d_model = max(n_heads * head_dim, rng.choice([32, 64]))
            n_layers = rng.choice([2, 3, 4])
            pattern = "".join(rng.choice(["L", "G"]) for _ in range(n_layers))
            seq_len = rng.choice([8, 13, 24, 32])
            vocab = rng.choice([64, 128])
            local_window = rng.choice([2, 4, 8, seq_len])
            global_nope = rng.choice([True, False])
            ce_chunk = rng.choice([7, 16, 64])

            cfg_no = MiniPLEConfig(
                vocab_size=vocab, max_seq_len=max(32, seq_len), n_layers=n_layers,
                d_model=d_model, d_ff=d_model * 2, n_heads=n_heads, n_kv_heads=n_kv,
                head_dim=head_dim, local_window=local_window, attention_pattern=pattern,
                global_nope=global_nope, ple_dim=rng.choice([8, 16]),
                attn_backend="sdpa", loss_backend="chunked", ce_chunk_size=ce_chunk,
                gradient_checkpointing=False,
            )
            cfg_gc = MiniPLEConfig(**{**cfg_no.__dict__, "gradient_checkpointing": True})
            m_no = MiniPLE(cfg_no)
            m_gc = MiniPLE(cfg_gc)
            m_gc.load_state_dict(m_no.state_dict())

            B = rng.choice([1, 2])
            x = torch.randint(0, vocab, (B, seq_len))
            y = torch.randint(0, vocab, (B, seq_len))

            # 1. Causality check
            cut = max(1, seq_len // 2)
            x_pert = x.clone()
            x_pert[:, cut:] = (x_pert[:, cut:] + 1) % vocab
            with torch.no_grad():
                l1 = m_no(x)["logits"]
                l2 = m_no(x_pert)["logits"]
            self.assertLess((l1[:, :cut] - l2[:, :cut]).abs().max().item(), 1e-5,
                            f"Causality violated on fuzz case {case}")

            # 2. Gradient checkpointing equivalence
            loss_no = m_no(x, y)
            loss_no.backward()
            loss_gc = m_gc(x, y)
            loss_gc.backward()
            self.assertTrue(torch.isfinite(loss_no))
            self.assertTrue(torch.allclose(loss_no, loss_gc, atol=1e-5))
            for (n1, p1), (_, p2) in zip(m_no.named_parameters(), m_gc.named_parameters()):
                self.assertTrue(
                    torch.allclose(p1.grad, p2.grad, atol=1e-4, rtol=1e-3),
                    f"Grad ckpt mismatch on case {case}, param {n1}",
                )


@unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required")
class GpuEquivalenceTests(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cuda:0")
        cap = torch.cuda.get_device_capability(0)
        self.dtype = torch.bfloat16 if (torch.cuda.is_bf16_supported() and cap[0] >= 8) else torch.float16

    def _small_gpu_cfg(self, **overrides) -> MiniPLEConfig:
        base = dict(
            vocab_size=512, max_seq_len=128, n_layers=4, d_model=128, d_ff=256,
            n_heads=4, n_kv_heads=2, head_dim=32, local_window=32,
            attention_pattern="GLLG", global_nope=True, ple_dim=16,
            attn_backend="sdpa", loss_backend="chunked", ce_chunk_size=64,
            gradient_checkpointing=False,
        )
        base.update(overrides)
        return MiniPLEConfig(**base)

    def test_cuda_chunked_vs_liger_vs_dense_ce_equivalence(self):
        torch.manual_seed(1337)
        cfg_c = self._small_gpu_cfg(loss_backend="chunked")
        cfg_l = self._small_gpu_cfg(loss_backend="liger")
        m_c = MiniPLE(cfg_c).to(self.device)
        m_l = MiniPLE(cfg_l).to(self.device)
        m_l.load_state_dict(m_c.state_dict())

        x = torch.randint(0, cfg_c.vocab_size, (4, 128), device=self.device)
        y = torch.randint(0, cfg_c.vocab_size, (4, 128), device=self.device)

        with torch.autocast("cuda", dtype=self.dtype):
            out_c = m_c(x, y, return_logits=True)
            loss_l = m_l(x, y)
            dense = F.cross_entropy(out_c["logits"].float().reshape(-1, cfg_c.vocab_size), y.reshape(-1))

        self.assertTrue(torch.allclose(out_c["loss"].float(), dense, atol=2e-2, rtol=1e-2))
        self.assertTrue(torch.allclose(loss_l.float(), dense, atol=2e-2, rtol=1e-2))

    def test_cuda_grad_ckpt_and_compile_equivalence(self):
        torch.manual_seed(1337)
        cfg_no = self._small_gpu_cfg(gradient_checkpointing=False)
        cfg_gc = self._small_gpu_cfg(gradient_checkpointing=True)
        m_no = MiniPLE(cfg_no).to(self.device)
        m_gc = MiniPLE(cfg_gc).to(self.device)
        m_gc.load_state_dict(m_no.state_dict())

        x = torch.randint(0, cfg_no.vocab_size, (4, 128), device=self.device)
        y = torch.randint(0, cfg_no.vocab_size, (4, 128), device=self.device)

        with torch.autocast("cuda", dtype=self.dtype):
            loss_no = m_no(x, y)
        loss_no.backward()

        with torch.autocast("cuda", dtype=self.dtype):
            loss_gc = m_gc(x, y)
        loss_gc.backward()

        self.assertTrue(torch.allclose(loss_no.float(), loss_gc.float(), atol=1e-2, rtol=1e-2))
        for (n, p1), (_, p2) in zip(m_no.named_parameters(), m_gc.named_parameters()):
            self.assertTrue(torch.isfinite(p2.grad).all(), f"Non-finite grad on {n}")
            self.assertTrue(
                torch.allclose(p1.grad, p2.grad, atol=2e-2, rtol=2e-2),
                f"CUDA grad ckpt mismatch on {n}: max={(p1.grad - p2.grad).abs().max().item()}",
            )

        # torch.compile(mode="default") equivalence
        m_cmp = MiniPLE(cfg_gc).to(self.device)
        m_cmp.load_state_dict(m_no.state_dict())
        compiled = torch.compile(m_cmp, mode="default", dynamic=False)
        with torch.autocast("cuda", dtype=self.dtype):
            loss_cmp = compiled(x, y)
        loss_cmp.backward()
        self.assertTrue(torch.allclose(loss_no.float(), loss_cmp.float(), atol=2e-2, rtol=2e-2))

    def test_cuda_muon_gradscaler_multistep_finiteness_and_descent(self):
        torch.manual_seed(1337)
        cfg = self._small_gpu_cfg(gradient_checkpointing=True)
        model = MiniPLE(cfg).to(self.device)
        opt = MuonAdamW(model, lr=1e-3, muon_lr=1e-3, weight_decay=0.01, betas=(0.9, 0.95))
        scaler = torch.amp.GradScaler("cuda", enabled=(self.dtype == torch.float16))

        # Repeated small batch should steadily decrease loss
        x = torch.randint(0, cfg.vocab_size, (4, 64), device=self.device)
        y = torch.randint(0, cfg.vocab_size, (4, 64), device=self.device)
        losses = []
        for _ in range(10):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=self.dtype):
                loss = model(x, y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            losses.append(float(loss.item()))
        self.assertTrue(all(math.isfinite(v) for v in losses))
        self.assertLess(losses[-1], losses[0] - 0.5, f"Loss failed to descend: {losses}")

    def test_cuda_efficient_lse_sink_global_and_local_match_fp64_reference(self):
        rng = random.Random(2026)
        torch.manual_seed(2026)
        for mode in ("global", "local"):
            for case in range(10):
                B = rng.choice([1, 2])
                Hkv = rng.choice([1, 2])
                Hq = Hkv * rng.choice([1, 2, 4])
                D = rng.choice([16, 32, 64])
                W = rng.choice([16, 32])
                T = W * rng.choice([3, 4])

                q = torch.randn(B, Hq, T, D, device=self.device, dtype=self.dtype, requires_grad=True)
                k = torch.randn(B, Hkv, T, D, device=self.device, dtype=self.dtype, requires_grad=True)
                v = torch.randn(B, Hkv, T, D, device=self.device, dtype=self.dtype, requires_grad=True)
                sink = torch.empty(Hq, device=self.device, dtype=self.dtype).uniform_(-5.0, 5.0).requires_grad_(True)

                idx = torch.arange(T, device=self.device)
                diff = idx[:, None] - idx[None, :]
                mask = (diff >= 0) if mode == "global" else ((diff >= 0) & (diff < W))

                if mode == "global":
                    out = sdpa_attention_with_sink(q, k, v, sink, mask=None)
                else:
                    out = sdpa_local_attention_with_sink(q, k, v, sink, window=W)

                k_rep = k.repeat_interleave(Hq // Hkv, dim=1)
                v_rep = v.repeat_interleave(Hq // Hkv, dim=1)
                ref = _ref_sink_attn_fp64(q, k_rep, v_rep, sink, mask=mask)
                fwd_tol = 2e-2 if self.dtype == torch.bfloat16 else 5e-3
                bwd_tol = 5e-2 if self.dtype == torch.bfloat16 else 3e-2
                self.assertTrue(
                    torch.allclose(out.float(), ref.float(), atol=fwd_tol, rtol=fwd_tol),
                    f"CUDA LSE sink {mode} case {case} forward mismatch: {(out - ref).abs().max().item()}",
                )

                g_out = torch.randn_like(out)
                grads = torch.autograd.grad(out, (q, k, v, sink), g_out)
                ref_grads = torch.autograd.grad(ref, (q, k, v, sink), g_out)
                for ga, gr in zip(grads, ref_grads):
                    self.assertTrue(torch.isfinite(ga).all())
                    self.assertTrue(
                        torch.allclose(ga.float(), gr.float(), atol=bwd_tol, rtol=bwd_tol),
                        f"CUDA LSE sink {mode} case {case} grad mismatch: {(ga - gr).abs().max().item()}",
                    )


if __name__ == "__main__":
    unittest.main()
