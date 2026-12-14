"""Regression & parity tests for fused N=4 mHC pre/backward and async HybridLigerCE."""
from __future__ import annotations

import unittest

import torch
import torch.nn.functional as F

from model import MHCConn, MiniPLE, MiniPLEConfig, _HYBRID_LIGER_CE_AVAILABLE, _HybridChunkedLigerCE


class TestFusedMHCPreN4(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for fused Triton mHC kernels")
    def test_bf16_and_fp16_gradient_parity(self):
        device = torch.device("cuda")
        for dtype in (torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                torch.manual_seed(123)
                mhc = MHCConn(256, n_streams=4, sinkhorn_iters=20, rms_eps=1e-6, static_res=False).to(device)
                x0 = torch.randn(2, 64, 4, 256, device=device, dtype=dtype)
                y0 = torch.randn(2, 64, 256, device=device, dtype=dtype)
                g_out = torch.randn(2, 64, 4, 256, device=device, dtype=dtype)

                # Reference path: separate coefficients + mix_in + mix_out
                x_ref = x0.clone().requires_grad_(True)
                y_ref = y0.clone().requires_grad_(True)
                with torch.autocast("cuda", dtype=dtype):
                    hp, hpo, hr = mhc.coefficients(x_ref)
                    hin = mhc.mix_in(x_ref, hp)
                    out_ref = mhc.mix_out(x_ref, y_ref + 0.1 * hin, hr, hpo)
                (out_ref * g_out).sum().backward()
                ref_grads = {
                    "x": x_ref.grad.detach().float().clone(),
                    "y": y_ref.grad.detach().float().clone(),
                    "phi": mhc.phi.weight.grad.detach().float().clone(),
                    "alpha": mhc.alpha.grad.detach().float().clone(),
                    "b_pre": mhc.b_pre.grad.detach().float().clone(),
                    "b_post": mhc.b_post.grad.detach().float().clone(),
                    "b_res": mhc.b_res.grad.detach().float().clone(),
                }

                # Fused path: pre_and_mix_in + mix_out
                mhc.zero_grad(set_to_none=True)
                x_f = x0.clone().requires_grad_(True)
                y_f = y0.clone().requires_grad_(True)
                with torch.autocast("cuda", dtype=dtype):
                    hin_f, hpo_f, hr_f, x_out_f = mhc.pre_and_mix_in(x_f)
                    out_f = mhc.mix_out(x_out_f, y_f + 0.1 * hin_f, hr_f, hpo_f)
                (out_f * g_out).sum().backward()
                fused_grads = {
                    "x": x_f.grad.detach().float(),
                    "y": y_f.grad.detach().float(),
                    "phi": mhc.phi.weight.grad.detach().float(),
                    "alpha": mhc.alpha.grad.detach().float(),
                    "b_pre": mhc.b_pre.grad.detach().float(),
                    "b_post": mhc.b_post.grad.detach().float(),
                    "b_res": mhc.b_res.grad.detach().float(),
                }

                self.assertEqual((out_f - out_ref).abs().max().item(), 0.0)
                tol = 5e-3 if dtype == torch.bfloat16 else 2e-3
                for name in ref_grads:
                    r, f = ref_grads[name], fused_grads[name]
                    self.assertTrue(torch.isfinite(f).all(), f"Non-finite grad for {name}")
                    rel = (r - f).norm() / (r.norm() + 1e-8)
                    self.assertLess(rel.item(), tol, f"Grad mismatch for {name} ({dtype}): rel={rel.item():.3e}")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for torch.compile + checkpointing test")
    def test_compile_zero_breaks_and_checkpoint_equivalence(self):
        device = torch.device("cuda")
        dtype = torch.bfloat16
        for ckpt_mode in ("none", "block", "mlp"):
            with self.subTest(ckpt_mode=ckpt_mode):
                torch._dynamo.reset()
                torch.manual_seed(7)
                cfg = MiniPLEConfig(
                    vocab_size=256, max_seq_len=64, n_layers=2, d_model=128, d_ff=256,
                    n_heads=4, n_kv_heads=2, head_dim=32, local_window=32,
                    attention_pattern="GL", ple_dim=16, mhc_streams=4, mhc_sinkhorn_iters=10,
                    gradient_checkpointing=(ckpt_mode != "none"),
                    grad_ckpt_layers=-1,
                    grad_ckpt_mode="block" if ckpt_mode == "none" else ckpt_mode,
                    attn_backend="sdpa", loss_backend="chunked", ce_chunk_size=64,
                )
                raw = MiniPLE(cfg).to(device)
                x = torch.randint(0, cfg.vocab_size, (2, 64), device=device)
                y = torch.randint(0, cfg.vocab_size, (2, 64), device=device)

                # Eager reference
                raw.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=dtype):
                    loss_eager = raw(x, y)
                loss_eager.backward()
                g_eager = {k: p.grad.detach().float().clone() for k, p in raw.named_parameters() if p.grad is not None}

                # Verify zero graph breaks on the decoder+mHC path when not checkpointing
                if ckpt_mode == "none":
                    with torch.autocast("cuda", dtype=dtype):
                        exp = torch._dynamo.explain(raw)(x, y)
                    self.assertEqual(exp.graph_break_count, 0, f"Unexpected graph breaks: {exp.break_reasons}")
                    torch._dynamo.reset()

                # Compiled
                compiled = torch.compile(raw, mode="default", dynamic=False)
                raw.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=dtype):
                    loss_comp = compiled(x, y)
                loss_comp.backward()
                self.assertAlmostEqual(float(loss_comp.detach()), float(loss_eager.detach()), places=3)
                for k, p in raw.named_parameters():
                    self.assertIsNotNone(p.grad, f"Missing grad for {k}")
                    self.assertTrue(torch.isfinite(p.grad).all(), f"Non-finite grad for {k}")
                    g_c = p.grad.detach().float()
                    g_e = g_eager[k]
                    diff = (g_c - g_e).norm().item()
                    # Stock BF16 compiled vs eager has ~1.1e-2 rel_l2 on token_embedding.weight;
                    # step-0 symmetric mHC streams have ~1e-7 near-zero b_res/alpha gradients.
                    self.assertLessEqual(
                        diff, 1e-4 + 2e-2 * g_e.norm().item(),
                        f"Compiled vs eager mismatch on {k}: diff={diff:.3e}, norm={g_e.norm().item():.3e}",
                    )


class TestAsyncHybridLigerCE(unittest.TestCase):
    @unittest.skipUnless(
        torch.cuda.is_available() and _HYBRID_LIGER_CE_AVAILABLE,
        "CUDA + Liger Kernel required",
    )
    def test_exact_parity_and_ignore_index(self):
        device = torch.device("cuda")
        torch.manual_seed(99)
        h0 = torch.randn(128, 64, device=device, dtype=torch.bfloat16)
        w0 = torch.randn(512, 64, device=device, dtype=torch.float32)
        y = torch.randint(0, 512, (128,), device=device, dtype=torch.long)
        y[:16] = -100  # test ignore_index handling

        h_ref = h0.clone().requires_grad_(True)
        w_ref = w0.clone().requires_grad_(True)
        loss_ref = F.cross_entropy(F.linear(h_ref, w_ref.to(h_ref.dtype)).float(), y, ignore_index=-100)
        loss_ref.backward()

        h_lig = h0.clone().requires_grad_(True)
        w_lig = w0.clone().requires_grad_(True)
        loss_lig = _HybridChunkedLigerCE.apply(h_lig, w_lig, y, 64)
        loss_lig.backward()

        self.assertAlmostEqual(float(loss_lig.detach()), float(loss_ref.detach()), places=4)
        self.assertLess(((h_lig.grad - h_ref.grad).float().norm() / (h_ref.grad.float().norm() + 1e-8)).item(), 1e-2)
        self.assertLess(((w_lig.grad - w_ref.grad).float().norm() / (w_ref.grad.float().norm() + 1e-8)).item(), 1e-2)

        # All-ignored edge case must return finite 0.0 loss and 0.0 grads without NaN
        y_all_ign = torch.full((64,), -100, device=device, dtype=torch.long)
        h_z = h0[:64].clone().requires_grad_(True)
        w_z = w0.clone().requires_grad_(True)
        loss_z = _HybridChunkedLigerCE.apply(h_z, w_z, y_all_ign, 32)
        loss_z.backward()
        self.assertEqual(float(loss_z.detach()), 0.0)
        self.assertEqual(float(h_z.grad.abs().max()), 0.0)
        self.assertEqual(float(w_z.grad.abs().max()), 0.0)


if __name__ == "__main__":
    unittest.main()
