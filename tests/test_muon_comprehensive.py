"""Comprehensive unit and branch-coverage tests for muon.py."""
from __future__ import annotations

import copy
import unittest

import torch
import torch.nn as nn

from model import MiniPLE, MiniPLEConfig
from muon import MuonAdamW, orthogonalize, update_bucket


def _tiny_model() -> MiniPLE:
    cfg = MiniPLEConfig(
        vocab_size=64, max_seq_len=32, n_layers=2, d_model=32, d_ff=64,
        n_heads=4, n_kv_heads=2, head_dim=8, local_window=8,
        attention_pattern="GL", ple_dim=8, attn_backend="sdpa", loss_backend="chunked",
    )
    return MiniPLE(cfg)


class MuonUnitTests(unittest.TestCase):
    def test_compiled_momentum_warmup_reuses_graph(self):
        from torch._dynamo.testing import CompileCounter

        model = nn.Linear(8, 4)
        reference = copy.deepcopy(model)
        kwargs = dict(lr=1e-3, muon_lr=2e-3, weight_decay=0.1,
                      betas=(0.9, 0.95), normuon=True, polar_express=True)
        eager = MuonAdamW(reference, **kwargs)
        counter = CompileCounter()
        with torch._dynamo.config.patch(cache_size_limit=16):
            opt = MuonAdamW(model, compile_ns=True, **kwargs)
            opt._update_bucket = torch.compile(update_bucket, backend=counter,
                                               fullgraph=True, dynamic=False)
            for step in range(152):
                model.weight.grad = reference.weight.grad = torch.randn_like(model.weight)
                for optimizer in (opt, eager):
                    optimizer.param_groups[0]["momentum"] = 0.85 + min(step / 150, 1) * 0.1
                    optimizer.step()
                torch.testing.assert_close(model.weight, reference.weight)
                for key, value in eager.state[reference.weight].items():
                    torch.testing.assert_close(opt.state[model.weight][key], value)
                self.assertEqual(counter.frame_count, 1)

    def test_orthogonalize_tall_wide_square_and_zero(self):
        torch.manual_seed(0)
        for shape in [(32, 16), (16, 32), (24, 24)]:
            with self.subTest(shape=shape):
                m = torch.randn(*shape)
                q = orthogonalize(m, steps=5).float()
                self.assertEqual(q.shape, shape)
                self.assertTrue(torch.isfinite(q).all())
                gram = (q.T @ q) if shape[0] >= shape[1] else (q @ q.T)
                eye = torch.eye(min(shape))
                # Polar factor via 5 NS steps is well-conditioned and close to orthogonal
                self.assertLess((gram - eye).abs().mean().item(), 0.25)

        zero_out = orthogonalize(torch.zeros(16, 16), steps=5)
        self.assertTrue(torch.isfinite(zero_out).all())
        self.assertEqual(zero_out.abs().max().item(), 0.0)

    def test_update_bucket_mutates_weights_and_buffers(self):
        torch.manual_seed(1)
        w = [torch.randn(16, 32), torch.randn(16, 32)]
        w_before = [t.clone() for t in w]
        g = [torch.randn(16, 32), torch.randn(16, 32)]
        buf = [torch.zeros(16, 32), torch.zeros(16, 32)]
        update_bucket(w, g, buf, lr=1e-2, beta=0.95, weight_decay=0.1, ns_steps=5)
        for wb, wa, b in zip(w_before, w, buf):
            self.assertTrue(torch.isfinite(wa).all())
            self.assertGreater((wa - wb).abs().max().item(), 0.0)
            self.assertGreater(b.abs().max().item(), 0.0)

    def test_muon_adamw_validation_branches(self):
        m = _tiny_model()
        bad_kwargs = [
            dict(lr=0.0, muon_lr=1e-3, weight_decay=0.1, betas=(0.9, 0.95)),
            dict(lr=1e-3, muon_lr=-1e-3, weight_decay=0.1, betas=(0.9, 0.95)),
            dict(lr=1e-3, muon_lr=1e-3, weight_decay=-0.1, betas=(0.9, 0.95)),
            dict(lr=1e-3, muon_lr=1e-3, weight_decay=0.1, betas=(0.9, 0.95), momentum=-0.1),
            dict(lr=1e-3, muon_lr=1e-3, weight_decay=0.1, betas=(0.9, 0.95), momentum=1.0),
            dict(lr=1e-3, muon_lr=1e-3, weight_decay=0.1, betas=(0.9, 0.95), ns_steps=0),
        ]
        for kw in bad_kwargs:
            with self.subTest(kw=kw):
                with self.assertRaises(ValueError):
                    MuonAdamW(m, **kw)

        # Reject non-FP32 master parameters
        m_fp16 = _tiny_model().half()
        with self.assertRaisesRegex(ValueError, "FP32 master parameters"):
            MuonAdamW(m_fp16, lr=1e-3, muon_lr=1e-3, weight_decay=0.1, betas=(0.9, 0.95))

    def test_parameter_partitioning_and_diagnostics(self):
        m = _tiny_model()
        opt = MuonAdamW(m, lr=6e-4, muon_lr=8e-4, weight_decay=0.1, betas=(0.9, 0.95))
        # Group 0 = Muon hidden matrices, Group 1 = Auxiliary AdamW (embeddings, RMSNorm, sinks)
        self.assertEqual(len(opt.param_groups), 2)
        total_grouped = sum(p.numel() for g in opt.param_groups for p in g["params"])
        self.assertEqual(total_grouped, sum(p.numel() for p in m.parameters() if p.requires_grad))

        x = torch.randint(0, 64, (2, 16))
        y = torch.randint(0, 64, (2, 16))

        opt.record_diagnostics = False
        m(x, y).backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

        opt.record_diagnostics = True
        m(x, y).backward()
        opt.step()
        diag = opt.diagnostics()
        self.assertIsInstance(diag, dict)
        self.assertGreater(len(diag), 0)
        for v in diag.values():
            self.assertTrue(torch.isfinite(torch.tensor(float(v))))

    def test_state_dict_resume_equivalence(self):
        torch.manual_seed(1337)
        m_full = _tiny_model()
        m_res = _tiny_model()
        m_res.load_state_dict(m_full.state_dict())

        opt_full = MuonAdamW(m_full, lr=6e-4, muon_lr=8e-4, weight_decay=0.1, betas=(0.9, 0.95))
        opt_res = MuonAdamW(m_res, lr=6e-4, muon_lr=8e-4, weight_decay=0.1, betas=(0.9, 0.95))

        batches = [(torch.randint(0, 64, (2, 16)), torch.randint(0, 64, (2, 16))) for _ in range(4)]

        for x, y in batches:
            opt_full.zero_grad(set_to_none=True)
            m_full(x, y).backward()
            opt_full.step()

        # Run 2 steps, snapshot state, rebuild model & optimizer, run remaining 2 steps
        for x, y in batches[:2]:
            opt_res.zero_grad(set_to_none=True)
            m_res(x, y).backward()
            opt_res.step()

        m_state = copy.deepcopy(m_res.state_dict())
        o_state = copy.deepcopy(opt_res.state_dict())

        m_res2 = _tiny_model()
        m_res2.load_state_dict(m_state)
        opt_res2 = MuonAdamW(m_res2, lr=6e-4, muon_lr=8e-4, weight_decay=0.1, betas=(0.9, 0.95))
        opt_res2.load_state_dict(o_state)

        for x, y in batches[2:]:
            opt_res2.zero_grad(set_to_none=True)
            m_res2(x, y).backward()
            opt_res2.step()

        for (n1, p1), (n2, p2) in zip(m_full.named_parameters(), m_res2.named_parameters()):
            self.assertTrue(
                torch.allclose(p1, p2, atol=1e-6),
                f"Resume weight mismatch on {n1}: max diff={(p1 - p2).abs().max().item()}",
            )


if __name__ == "__main__":
    unittest.main()
