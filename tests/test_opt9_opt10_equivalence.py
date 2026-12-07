"""Extensive exact mathematical equivalence & randomized fuzz stress tests for:
  - Opt 9: SwiGLUMLP fused gate+up single-GEMM (preserving separate fc1/fc_up for Muon)
  - Opt 10: _HybridChunkedLigerCE (large-chunk TensorCore GEMM + Liger single-pass Triton CE)
"""

from __future__ import annotations

import random
import unittest

import torch
import torch.nn.functional as F

from model import (
    MiniPLE,
    MiniPLEConfig,
    SwiGLUMLP,
    _HYBRID_LIGER_CE_AVAILABLE,
    _HybridChunkedLigerCE,
)
from muon import MuonAdamW


class TestOpt9SwiGLUEquivalenceAndFuzz(unittest.TestCase):
    def test_opt9_swiglu_fuzz_30_cases_cpu_exact_equivalence(self) -> None:
        rng = random.Random(2026)
        torch.manual_seed(2026)
        for trial in range(30):
            b = rng.choice([1, 2, 3])
            t = rng.choice([4, 7, 16, 25])
            d_model = rng.choice([32, 48, 64, 96])
            d_ff = rng.choice([32, 64, 96, 128])
            cfg = MiniPLEConfig(
                vocab_size=128,
                max_seq_len=32,
                n_layers=2,
                d_model=d_model,
                d_ff=d_ff,
                n_heads=2,
                n_kv_heads=1,
                head_dim=16,
                local_window=8,
                attention_pattern="GG",
                ple_dim=8,
                mlp_type="swiglu",
            )
            mlp = SwiGLUMLP(cfg)
            x1 = torch.randn(b, t, d_model, requires_grad=True)
            x2 = x1.detach().clone().requires_grad_(True)

            # Reference: explicit 2 separate linear layers
            h_ref = mlp.norm(x2)
            out_ref = F.linear(F.silu(F.linear(h_ref, mlp.fc1.weight)) * F.linear(h_ref, mlp.fc_up.weight), mlp.fc2.weight)
            g_out = torch.randn_like(out_ref)
            (out_ref * g_out).sum().backward()
            ref_grads = {
                "x": x2.grad.detach().clone(),
                "fc1": mlp.fc1.weight.grad.detach().clone(),
                "fc_up": mlp.fc_up.weight.grad.detach().clone(),
                "fc2": mlp.fc2.weight.grad.detach().clone(),
                "norm": mlp.norm.weight.grad.detach().clone(),
            }
            mlp.zero_grad()

            # Opt 9: fused cat 1-GEMM
            out_opt = mlp(x1)
            (out_opt * g_out).sum().backward()

            self.assertTrue(torch.allclose(out_opt, out_ref, atol=1e-5, rtol=1e-4), f"fwd mismatch trial {trial}")
            self.assertTrue(torch.allclose(x1.grad, ref_grads["x"], atol=1e-5, rtol=1e-4), f"dx mismatch trial {trial}")
            self.assertTrue(torch.allclose(mlp.fc1.weight.grad, ref_grads["fc1"], atol=1e-5, rtol=1e-4), f"dfc1 trial {trial}")
            self.assertTrue(torch.allclose(mlp.fc_up.weight.grad, ref_grads["fc_up"], atol=1e-5, rtol=1e-4), f"dfcup trial {trial}")
            self.assertTrue(torch.allclose(mlp.fc2.weight.grad, ref_grads["fc2"], atol=1e-5, rtol=1e-4), f"dfc2 trial {trial}")
            self.assertTrue(torch.allclose(mlp.norm.weight.grad, ref_grads["norm"], atol=1e-5, rtol=1e-4), f"dnorm trial {trial}")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_opt9_swiglu_cuda_fp16_compiled_equivalence(self) -> None:
        device = torch.device("cuda")
        torch.manual_seed(7)
        cfg = MiniPLEConfig(d_model=640, d_ff=2464, mlp_type="swiglu")
        mlp = SwiGLUMLP(cfg).to(device)
        x = torch.randn(2, 64, 640, device=device, dtype=torch.float16, requires_grad=True)

        with torch.amp.autocast("cuda", dtype=torch.float16):
            h_ref = mlp.norm(x)
            out_ref = mlp.fc2(F.silu(mlp.fc1(h_ref)) * mlp.fc_up(h_ref))
        g_out = torch.randn_like(out_ref)
        (out_ref * g_out).mean().backward()
        ref_fc1 = mlp.fc1.weight.grad.detach().clone()
        ref_fcup = mlp.fc_up.weight.grad.detach().clone()
        ref_x = x.grad.detach().clone()

        mlp.zero_grad()
        x.grad = None
        c_mlp = torch.compile(mlp, mode="default", dynamic=False)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out_opt = c_mlp(x)
        (out_opt * g_out).mean().backward()

        self.assertTrue(torch.allclose(out_opt, out_ref, atol=1e-3, rtol=1e-3))
        self.assertTrue(torch.allclose(x.grad, ref_x, atol=2e-3, rtol=2e-3))
        self.assertTrue(torch.allclose(mlp.fc1.weight.grad, ref_fc1, atol=2e-3, rtol=2e-3))
        self.assertTrue(torch.allclose(mlp.fc_up.weight.grad, ref_fcup, atol=2e-3, rtol=2e-3))


@unittest.skipUnless(torch.cuda.is_available() and _HYBRID_LIGER_CE_AVAILABLE, "CUDA + Liger Triton kernel required")
class TestOpt10HybridLigerCEEquivalenceAndFuzz(unittest.TestCase):
    def _fp64_reference(self, h: torch.Tensor, w: torch.Tensor, y: torch.Tensor):
        h64 = h.detach().double().requires_grad_(True)
        w64 = w.detach().double().requires_grad_(w.requires_grad)
        logits = F.linear(h64, w64)
        loss = F.cross_entropy(logits, y, ignore_index=-100, reduction="mean")
        loss.backward()
        return loss.detach(), h64.grad.detach(), (w64.grad.detach() if w.requires_grad else None)

    def test_opt10_fuzz_30_random_shapes_scales_and_ignore_index(self) -> None:
        device = torch.device("cuda")
        rng = random.Random(1337)
        torch.manual_seed(1337)

        for trial in range(30):
            # Include tricky non-power-of-two remainder sizes & real vocab sizes
            bt = rng.choice([17, 63, 128, 255, 513, 1024, 1025, 2049])
            d = rng.choice([64, 128, 320, 640])
            v = rng.choice([257, 1000, 2048, 4096, 10240])
            chunk_size = rng.choice([128, 256, 512, 1024, 2048])
            grad_scale = rng.choice([1.0, 256.0, 65536.0])
            use_ignore = rng.choice([False, True])
            w_req_grad = rng.choice([True, True, False])

            h_base = torch.randn(bt, d, device=device, dtype=torch.float16) * 0.4
            w_base = torch.randn(v, d, device=device, dtype=torch.float32) * 0.03
            y = torch.randint(0, v, (bt,), device=device, dtype=torch.long)
            if use_ignore and bt > 4:
                mask_idx = rng.sample(range(bt), k=max(1, bt // 7))
                y[mask_idx] = -100

            loss_ref, dh_ref, dw_ref = self._fp64_reference(
                h_base, w_base.detach().clone().requires_grad_(w_req_grad), y
            )

            h = h_base.detach().clone().requires_grad_(True)
            w = w_base.detach().clone().requires_grad_(w_req_grad)
            loss_opt = _HybridChunkedLigerCE.apply(h, w, y, chunk_size)
            (loss_opt * grad_scale).backward()

            l_err = (loss_opt.detach().double() - loss_ref).abs().item()
            dh_err = (h.grad.double() / grad_scale - dh_ref).abs().max().item()
            self.assertLess(l_err, 5e-4, f"trial {trial} (BT={bt},V={v},c={chunk_size}) loss err={l_err}")
            self.assertLess(dh_err, 5e-4, f"trial {trial} (BT={bt},V={v},c={chunk_size}) dh err={dh_err}")
            if w_req_grad:
                dw_err = (w.grad.double() / grad_scale - dw_ref).abs().max().item()
                self.assertLess(dw_err, 5e-4, f"trial {trial} (BT={bt},V={v},c={chunk_size}) dw err={dw_err}")
            else:
                self.assertIsNone(w.grad)

    def test_opt10_full_vocab_32768_gradscaler_equivalence(self) -> None:
        device = torch.device("cuda")
        torch.manual_seed(42)
        bt, d, v = 2048, 640, 32768
        h_base = torch.randn(bt, d, device=device, dtype=torch.float16) * 0.5
        w_base = torch.randn(v, d, device=device, dtype=torch.float32) * 0.02
        y = torch.randint(0, v, (bt,), device=device)

        # FP32 exact reference
        h_ref = h_base.float().detach().requires_grad_(True)
        w_ref = w_base.float().detach().requires_grad_(True)
        loss_ref = F.cross_entropy(F.linear(h_ref, w_ref), y, reduction="mean")
        loss_ref.backward()

        h = h_base.detach().clone().requires_grad_(True)
        w = w_base.detach().clone().requires_grad_(True)
        loss_opt = _HybridChunkedLigerCE.apply(h, w, y, 1024)
        (loss_opt * 65536.0).backward()

        self.assertLess((loss_opt.detach() - loss_ref.detach()).abs().item(), 1e-4)
        self.assertLess((h.grad.float() / 65536.0 - h_ref.grad).abs().max().item(), 1e-4)
        self.assertLess((w.grad.float() / 65536.0 - w_ref.grad).abs().max().item(), 1e-4)

    def test_opt10_end_to_end_miniple_liger_vs_chunked_training_step(self) -> None:
        device = torch.device("cuda")
        torch.manual_seed(123)
        cfg_liger = MiniPLEConfig(
            vocab_size=1024,
            max_seq_len=64,
            n_layers=2,
            d_model=128,
            d_ff=256,
            n_heads=4,
            n_kv_heads=2,
            head_dim=32,
            local_window=16,
            attention_pattern="GG",
            ple_dim=16,
            mlp_type="swiglu",
            use_x0_residual=True,
            attn_backend="sdpa",
            loss_backend="liger",
            ce_chunk_size=32,
        )
        cfg_chunked = MiniPLEConfig(**{**cfg_liger.__dict__, "loss_backend": "chunked"})

        m_liger = MiniPLE(cfg_liger).to(device)
        m_chunked = MiniPLE(cfg_chunked).to(device)
        m_chunked.load_state_dict(m_liger.state_dict())

        opt_l = MuonAdamW(m_liger, lr=1e-3, muon_lr=1e-3, weight_decay=0.1, betas=(0.9, 0.95))
        opt_c = MuonAdamW(m_chunked, lr=1e-3, muon_lr=1e-3, weight_decay=0.1, betas=(0.9, 0.95))
        scaler_l = torch.amp.GradScaler("cuda", init_scale=1024.0)
        scaler_c = torch.amp.GradScaler("cuda", init_scale=1024.0)

        x = torch.randint(0, 1024, (2, 64), device=device)
        y = torch.randint(0, 1024, (2, 64), device=device)

        with torch.amp.autocast("cuda", dtype=torch.float16):
            loss_l = m_liger(x, targets=y)
            loss_c = m_chunked(x, targets=y)
        self.assertLess((loss_l.detach() - loss_c.detach()).abs().item(), 5e-4)

        scaler_l.scale(loss_l).backward()
        scaler_c.scale(loss_c).backward()
        scaler_l.step(opt_l)
        scaler_c.step(opt_c)
        scaler_l.update()
        scaler_c.update()

        for (n1, p1), (n2, p2) in zip(m_liger.named_parameters(), m_chunked.named_parameters()):
            self.assertEqual(n1, n2)
            diff = (p1.detach() - p2.detach()).abs().max().item()
            self.assertLess(diff, 2e-3, f"Post-step weight drift on {n1}: {diff}")


if __name__ == "__main__":
    unittest.main()
