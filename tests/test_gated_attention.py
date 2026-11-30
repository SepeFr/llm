"""Exhaustive tests for Experiment 1: Gated Attention (G1) vs Attention Sink & FP16 overnight safety."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

import attention_sinks
import loss_plots
from model import GQAAttention, MiniPLE, MiniPLEConfig
from muon import MuonAdamW
import train


def _mini_cfg(
    *,
    vocab_size: int = 128,
    max_seq_len: int = 256,
    n_layers: int = 2,
    d_model: int = 64,
    d_ff: int = 128,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    head_dim: int = 16,
    local_window: int = 32,
    attention_pattern: str | None = None,
    ple_dim: int = 16,
    use_attention_sink: bool = False,
    attn_gate: str = "elementwise",
    attn_gate_bias: bool = False,
    attn_backend: str = "sdpa",
    loss_backend: str = "chunked",
) -> MiniPLEConfig:
    if attention_pattern is None:
        attention_pattern = "".join("G" if i % 2 == 0 else "L" for i in range(n_layers))
    return MiniPLEConfig(
        vocab_size=vocab_size,
        max_seq_len=max_seq_len,
        n_layers=n_layers,
        d_model=d_model,
        d_ff=d_ff,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        local_window=local_window,
        attention_pattern=attention_pattern,
        ple_dim=ple_dim,
        use_attention_sink=use_attention_sink,
        attn_gate=attn_gate,
        attn_gate_bias=attn_gate_bias,
        attn_backend=attn_backend,
        loss_backend=loss_backend,
    )


def _fp64_reference_gqa_no_sink(
    attn: GQAAttention,
    x: torch.Tensor,
    local_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Explicit FP64 reference for GQAAttention without attention sink."""
    cfg = attn.cfg
    b, t, d_model = x.shape
    x64 = x.double()
    rms_w = attn.norm.weight.double()
    rms = torch.rsqrt(x64.pow(2).mean(dim=-1, keepdim=True) + cfg.rms_eps)
    h = x64 * rms * rms_w

    qkv = F.linear(h, attn.qkv_proj.weight.double())
    q, k, v = qkv.split((attn.q_width, attn.kv_width, attn.kv_width), dim=-1)
    q = q.view(b, t, cfg.n_heads, cfg.head_dim)
    k = k.view(b, t, cfg.n_kv_heads, cfg.head_dim)
    v = v.view(b, t, cfg.n_kv_heads, cfg.head_dim)

    q = q * torch.rsqrt(q.pow(2).mean(dim=-1, keepdim=True) + cfg.rms_eps) * attn.q_norm.weight.double()
    k = k * torch.rsqrt(k.pow(2).mean(dim=-1, keepdim=True) + cfg.rms_eps) * attn.k_norm.weight.double()

    if attn.rope is not None:
        cos = attn.rope.cos[:t].double()[None, :, None, :]
        sin = attn.rope.sin[:t].double()[None, :, None, :]
        def _rot(u):
            even, odd = u[..., 0::2], u[..., 1::2]
            return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)
        q = _rot(q)
        k = _rot(k)

    # [B, H, T, D]
    q = q.transpose(1, 2)
    k = k.transpose(1, 2).repeat_interleave(attn.kv_repeat, dim=1)
    v = v.transpose(1, 2).repeat_interleave(attn.kv_repeat, dim=1)

    scores = torch.matmul(q, k.transpose(-2, -1)) * (cfg.head_dim ** -0.5)
    if attn.is_local:
        assert local_mask is not None
        mask = local_mask[:t, :t]
    else:
        mask = torch.ones((t, t), device=x.device, dtype=torch.bool).tril()
    scores = scores.masked_fill(~mask[None, None, :, :], float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, v).transpose(1, 2).contiguous().view(b, t, attn.q_width)

    if attn.gate_proj is not None:
        bias = attn.gate_proj.bias.double() if attn.gate_proj.bias is not None else None
        gate = torch.sigmoid(F.linear(h, attn.gate_proj.weight.double(), bias))
        if cfg.attn_gate == "elementwise":
            out = out * gate
        elif cfg.attn_gate == "headwise":
            out = (out.view(b, t, cfg.n_heads, cfg.head_dim) * gate.unsqueeze(-1)).reshape(b, t, attn.q_width)

    return F.linear(out, attn.out_proj.weight.double())


class TestGatedAttention(unittest.TestCase):
    def test_exact_parameter_counts_and_track_a_band(self):
        band_lo, band_hi = 131_846_415, 161_145_617
        cases = [
            ("stock_control", dict(d_ff=3072, use_attention_sink=True, attn_gate="none", attn_gate_bias=False), 146_496_016),
            ("2B_isoparam", dict(d_ff=2816, use_attention_sink=False, attn_gate="elementwise", attn_gate_bias=False), 146_495_872),
            ("2A_fullmlp", dict(d_ff=3072, use_attention_sink=False, attn_gate="elementwise", attn_gate_bias=False), 152_394_112),
            ("headwise", dict(d_ff=3072, use_attention_sink=False, attn_gate="headwise", attn_gate_bias=False), 146_588_032),
            ("nosink_nogate", dict(d_ff=3072, use_attention_sink=False, attn_gate="none", attn_gate_bias=False), 146_495_872),
            ("2B_with_bias", dict(d_ff=2816, use_attention_sink=False, attn_gate="elementwise", attn_gate_bias=True), 146_505_088),
        ]
        for label, kwargs, expected in cases:
            with self.subTest(label=label):
                with torch.device("meta"):
                    model = MiniPLE(MiniPLEConfig(**kwargs))
                actual = model.num_parameters()
                self.assertEqual(actual, expected)
                self.assertGreaterEqual(actual, band_lo)
                self.assertLessEqual(actual, band_hi)

    def test_config_validation_and_v2_checkpoint_backward_compatibility(self):
        with self.assertRaises(ValueError):
            MiniPLEConfig(attn_gate="invalid").validate()
        with self.assertRaises(ValueError):
            MiniPLEConfig(attn_gate="none", attn_gate_bias=True).validate()
        with self.assertRaises(ValueError):
            MiniPLEConfig(use_attention_sink=1).validate()  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            MiniPLEConfig(attn_gate_bias=1).validate()  # type: ignore[arg-type]

        # Simulate a legacy v2 checkpoint dict missing the 3 new fields.
        legacy = asdict(MiniPLEConfig())
        for key in ("use_attention_sink", "attn_gate", "attn_gate_bias"):
            legacy.pop(key)
        loaded = MiniPLEConfig.from_checkpoint(legacy)
        self.assertTrue(loaded.use_attention_sink)
        self.assertEqual(loaded.attn_gate, "none")
        self.assertFalse(loaded.attn_gate_bias)

    def _check_causality(self, device: torch.device, dtype: torch.dtype):
        for attn_gate in ("none", "headwise", "elementwise"):
            for use_sink in (False, True):
                for seq_len, window in ((16, 8), (192, 32)):
                    with self.subTest(device=str(device), gate=attn_gate, sink=use_sink, T=seq_len):
                        torch.manual_seed(123)
                        cfg = _mini_cfg(
                            max_seq_len=seq_len,
                            local_window=window,
                            use_attention_sink=use_sink,
                            attn_gate=attn_gate,
                            attn_gate_bias=(attn_gate != "none"),
                        )
                        model = MiniPLE(cfg).to(device).eval()
                        # Non-zero out_proj so attention contributes immediately.
                        with torch.no_grad():
                            for blk in model.blocks:
                                blk.attn.out_proj.weight.normal_(0.0, 0.02)
                                if blk.attn.gate_proj is not None and blk.attn.gate_proj.bias is not None:
                                    blk.attn.gate_proj.bias.normal_(0.0, 0.1)
                        x1 = torch.randint(0, cfg.vocab_size, (2, seq_len), device=device)
                        x2 = x1.clone()
                        t_cut = seq_len // 2 + 3
                        x2[:, t_cut:] = (x2[:, t_cut:] + 7) % cfg.vocab_size
                        with torch.no_grad(), train.autocast_context(device, dtype):
                            y1 = model(x1, return_logits=True)["logits"]
                            y2 = model(x2, return_logits=True)["logits"]
                        if device.type == "cpu":
                            self.assertTrue(torch.equal(y1[:, :t_cut], y2[:, :t_cut]))
                        else:
                            max_diff = (y1[:, :t_cut] - y2[:, :t_cut]).abs().max().item()
                            self.assertLessEqual(max_diff, 1e-6)

    def test_strict_causality_cpu(self):
        self._check_causality(torch.device("cpu"), torch.float32)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_strict_causality_cuda_fp16(self):
        self._check_causality(torch.device("cuda"), torch.float16)

    def _check_fp64_equivalence(self, device: torch.device, dtype: torch.dtype, atol: float, rtol: float):
        for attn_gate in ("elementwise", "headwise"):
            for is_local in (False, True):
                for seq_len, window in ((32, 16), (128, 32)):  # covers T <= 2W and T > 2W chunked local
                    with self.subTest(
                        device=str(device), gate=attn_gate, is_local=is_local, T=seq_len
                    ):
                        torch.manual_seed(77)
                        cfg = _mini_cfg(
                            max_seq_len=seq_len,
                            n_layers=1,
                            d_model=64,
                            n_heads=4,
                            n_kv_heads=2,
                            head_dim=16,
                            local_window=window,
                            attention_pattern="L" if is_local else "G",
                            use_attention_sink=False,
                            attn_gate=attn_gate,
                            attn_gate_bias=True,
                        )
                        attn = GQAAttention(cfg, is_local=is_local).to(device)
                        with torch.no_grad():
                            attn.qkv_proj.weight.normal_(0.0, 0.05)
                            attn.gate_proj.weight.normal_(0.0, 0.05)
                            attn.gate_proj.bias.normal_(0.0, 0.1)
                            attn.out_proj.weight.normal_(0.0, 0.05)

                        idx = torch.arange(seq_len, device=device)
                        local_mask = (idx[None, :] <= idx[:, None]) & ((idx[:, None] - idx[None, :]) < window)

                        x_base = torch.randn(2, seq_len, cfg.d_model, device=device, dtype=torch.float32)
                        grad_out = torch.randn_like(x_base)

                        # Reference FP64
                        x_ref = x_base.detach().clone().requires_grad_(True)
                        attn_ref = GQAAttention(cfg, is_local=is_local).to(device)
                        attn_ref.load_state_dict(attn.state_dict())
                        out_ref = _fp64_reference_gqa_no_sink(attn_ref, x_ref, local_mask)
                        (out_ref * grad_out.double()).sum().backward()

                        # Actual path
                        x_act = x_base.detach().clone().requires_grad_(True)
                        with train.autocast_context(device, dtype):
                            out_act = attn(x_act, local_mask)
                        (out_act.float() * grad_out).sum().backward()

                        torch.testing.assert_close(out_act.float(), out_ref.float(), atol=atol, rtol=rtol)
                        torch.testing.assert_close(x_act.grad.float(), x_ref.grad.float(), atol=atol, rtol=rtol)
                        torch.testing.assert_close(
                            attn.qkv_proj.weight.grad.float(),
                            attn_ref.qkv_proj.weight.grad.float(),
                            atol=atol, rtol=rtol,
                        )
                        torch.testing.assert_close(
                            attn.gate_proj.weight.grad.float(),
                            attn_ref.gate_proj.weight.grad.float(),
                            atol=atol, rtol=rtol,
                        )
                        torch.testing.assert_close(
                            attn.gate_proj.bias.grad.float(),
                            attn_ref.gate_proj.bias.grad.float(),
                            atol=atol, rtol=rtol,
                        )
                        torch.testing.assert_close(
                            attn.out_proj.weight.grad.float(),
                            attn_ref.out_proj.weight.grad.float(),
                            atol=atol, rtol=rtol,
                        )

    def test_fp64_reference_equivalence_cpu(self):
        self._check_fp64_equivalence(torch.device("cpu"), torch.float32, atol=1e-5, rtol=1e-4)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_fp64_reference_equivalence_cuda_fp16(self):
        self._check_fp64_equivalence(torch.device("cuda"), torch.float16, atol=1e-2, rtol=3e-2)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_compile_equivalence_gated_model(self):
        torch.manual_seed(321)
        device = torch.device("cuda")
        cfg = _mini_cfg(
            max_seq_len=128,
            n_layers=2,
            local_window=32,
            use_attention_sink=False,
            attn_gate="elementwise",
            loss_backend="chunked",
        )
        eager = MiniPLE(cfg).to(device)
        with torch.no_grad():
            for blk in eager.blocks:
                blk.attn.out_proj.weight.normal_(0.0, 0.02)
        compiled_raw = MiniPLE(cfg).to(device)
        compiled_raw.load_state_dict(eager.state_dict())
        compiled = torch.compile(compiled_raw, mode="default", dynamic=False)

        x = torch.randint(0, cfg.vocab_size, (2, 128), device=device)
        y = torch.randint(0, cfg.vocab_size, (2, 128), device=device)

        with train.autocast_context(device, torch.float16):
            loss_e = eager(x, y)
            loss_c = compiled(x, y)
        loss_e.backward()
        loss_c.backward()

        torch.testing.assert_close(loss_c.float(), loss_e.float(), atol=5e-3, rtol=1e-2)
        for (ne, pe), (nc, pc) in zip(eager.named_parameters(), compiled_raw.named_parameters()):
            self.assertEqual(ne, nc)
            torch.testing.assert_close(pc.grad.float(), pe.grad.float(), atol=1e-2, rtol=3e-2, msg=ne)

    def test_muon_grouping_bucketing_and_steps(self):
        # 1. Full 18-layer 2B bucket verification on meta device (zero memory cost).
        with torch.device("meta"):
            full_2b = MiniPLE(MiniPLEConfig(d_ff=2816, use_attention_sink=False, attn_gate="elementwise"))
        opt_2b = MuonAdamW(full_2b, lr=6e-4, muon_lr=8e-4, weight_decay=0.1, betas=(0.9, 0.95), compile_ns=False)
        muon_group, adamw_group = opt_2b.param_groups
        self.assertFalse(any("sink_logits" in n for n, _ in full_2b.named_parameters()))
        gate_names = [n for n in muon_group["param_names"] if n.endswith(".attn.gate_proj.weight")]
        self.assertEqual(len(gate_names), 18)
        for name, split in zip(muon_group["param_names"], muon_group["splits"]):
            if name.endswith(".attn.gate_proj.weight"):
                self.assertEqual(split, [512])
        # Verify (512, 640) bucket merges all 18 Q slices + all 18 gate_proj matrices => 36 items!
        bucket_512_640 = [
            b for b in opt_2b._buckets
            if b[0][2] == 512 and b[0][0].shape[1] == 640
        ]
        self.assertEqual(len(bucket_512_640), 1)
        self.assertEqual(len(bucket_512_640[0]), 36)

        # 2. Bias variant: gate_proj.bias in AdamW with wd=0.0 and init 0.0.
        cfg_bias = _mini_cfg(use_attention_sink=False, attn_gate="elementwise", attn_gate_bias=True)
        model_bias = MiniPLE(cfg_bias)
        opt_bias = MuonAdamW(model_bias, lr=6e-4, muon_lr=8e-4, weight_decay=0.1, betas=(0.9, 0.95), compile_ns=False)
        self.assertEqual(opt_bias.param_groups[1]["weight_decay"], 0.0)
        bias_names = [n for n in opt_bias.param_groups[1]["param_names"] if n.endswith(".attn.gate_proj.bias")]
        self.assertEqual(len(bias_names), cfg_bias.n_layers)
        for blk in model_bias.blocks:
            self.assertTrue(torch.all(blk.attn.gate_proj.bias == 0.0))

        # 3. Headwise variant: gate_proj.weight in Muon with split=[n_heads].
        cfg_hw = _mini_cfg(use_attention_sink=False, attn_gate="headwise")
        model_hw = MiniPLE(cfg_hw)
        opt_hw = MuonAdamW(model_hw, lr=6e-4, muon_lr=8e-4, weight_decay=0.1, betas=(0.9, 0.95), compile_ns=False)
        for name, split in zip(opt_hw.param_groups[0]["param_names"], opt_hw.param_groups[0]["splits"]):
            if name.endswith(".attn.gate_proj.weight"):
                self.assertEqual(split, [cfg_hw.n_heads])

        # 4. Overfit 5 steps on CPU FP32 and (if available) CUDA FP16 + GradScaler + compile_ns=True.
        devices = [(torch.device("cpu"), torch.float32, False)]
        if torch.cuda.is_available():
            devices.append((torch.device("cuda"), torch.float16, True))
        for dev, dt, compile_ns in devices:
            with self.subTest(device=str(dev)):
                if compile_ns:
                    torch._dynamo.reset()
                torch.manual_seed(11)
                cfg = _mini_cfg(max_seq_len=64, use_attention_sink=False, attn_gate="elementwise")
                model = MiniPLE(cfg).to(dev)
                opt = MuonAdamW(model, lr=2e-3, muon_lr=3e-3, weight_decay=0.0, betas=(0.9, 0.95), compile_ns=compile_ns)
                scaler = torch.amp.GradScaler(dev.type, enabled=(dev.type == "cuda" and dt == torch.float16))
                x = torch.randint(0, cfg.vocab_size, (4, 64), device=dev)
                y = torch.roll(x, shifts=-1, dims=1)
                losses = []
                consec = 0
                for _ in range(5):
                    opt.zero_grad(set_to_none=True)
                    with train.autocast_context(dev, dt):
                        loss = model(x, y)
                    scaler.scale(loss).backward()
                    _, _, consec, _, _ = train.step_optimizer_with_scaler(
                        model, opt, scaler, loss.detach().float(), 1.0, dev, consec,
                    )
                    losses.append(float(loss.item()))
                self.assertTrue(all(np.isfinite(losses)))
                self.assertLess(losses[-1], losses[0])

    def test_zero_init_residual_and_gate_gradient_flow(self):
        torch.manual_seed(5)
        cfg = _mini_cfg(max_seq_len=32, use_attention_sink=False, attn_gate="elementwise")
        model = MiniPLE(cfg)
        opt = MuonAdamW(model, lr=1e-3, muon_lr=1e-3, weight_decay=0.0, betas=(0.9, 0.95), compile_ns=False)

        x_in = torch.randn(2, 16, cfg.d_model)
        mask = model.local_mask[:16, :16]
        for blk in model.blocks:
            self.assertTrue(torch.all(blk.attn(x_in, mask) == 0.0))
            self.assertGreater(blk.attn.gate_proj.weight.abs().max().item(), 0.0)

        x = torch.randint(0, cfg.vocab_size, (2, 32))
        y = torch.randint(0, cfg.vocab_size, (2, 32))

        # Step 1 moves out_proj away from zero.
        opt.zero_grad(set_to_none=True)
        model(x, y).backward()
        opt.step()

        # Step 2: gate_proj.weight MUST receive non-zero finite gradients.
        opt.zero_grad(set_to_none=True)
        model(x, y).backward()
        for blk in model.blocks:
            g = blk.attn.gate_proj.weight.grad
            self.assertIsNotNone(g)
            self.assertTrue(torch.isfinite(g).all())
            self.assertGreater(g.abs().max().item(), 0.0)

    def test_cached_path_and_evaluate_loss_compatibility(self):
        # 1. Verify _apply_attn_gate is position-wise identical for T=1 vs full T.
        for attn_gate in ("elementwise", "headwise"):
            with self.subTest(gate=attn_gate):
                torch.manual_seed(17)
                cfg = _mini_cfg(max_seq_len=32, n_layers=1, use_attention_sink=False, attn_gate=attn_gate, attn_gate_bias=True)
                attn = GQAAttention(cfg, is_local=False)
                h = torch.randn(2, 12, cfg.d_model)
                out = torch.randn(2, 12, attn.q_width)
                full = attn._apply_attn_gate(out, h)
                for pos in range(12):
                    single = attn._apply_attn_gate(out[:, pos:pos + 1], h[:, pos:pos + 1])
                    torch.testing.assert_close(single, full[:, pos:pos + 1], atol=1e-6, rtol=1e-6)

        # 2. Verify cached_attention_with_sink(sink_logits=None) bypasses sink rescaling
        #    and GQAAttention.forward(..., kv_cache=...) applies _apply_attn_gate.
        cfg = _mini_cfg(max_seq_len=32, n_layers=1, use_attention_sink=False, attn_gate="elementwise")
        attn = GQAAttention(cfg, is_local=False)
        with torch.no_grad():
            attn.out_proj.weight.normal_(0.0, 0.05)
        x = torch.randn(2, 4, cfg.d_model)
        dummy_out = torch.randn(2, 4, cfg.n_heads, cfg.head_dim)
        dummy_lse = torch.zeros(2, cfg.n_heads, 4)

        def fake_cached(q, k, v, kc, vc, lengths, rcos, rsin, wl):
            return dummy_out, dummy_lse

        with patch.object(attention_sinks, "_flash_attention_cached", side_effect=fake_cached):
            raw_cached = attention_sinks.cached_attention_with_sink(
                dummy_out, dummy_out, dummy_out, None, None, None, None
            )
            self.assertTrue(torch.equal(raw_cached, dummy_out))

            out_cached = attn(x, local_mask=None, kv_cache=(None, None), cache_lengths=None)
            h = attn.norm(x)
            expected = attn.out_proj(attn._apply_attn_gate(dummy_out.reshape(2, 4, attn.q_width), h))
            torch.testing.assert_close(out_cached, expected, atol=1e-6, rtol=1e-6)

        # 3. Verify evaluate_loss loading path (from_checkpoint + strict load + evaluate).
        cfg_full = _mini_cfg(max_seq_len=32, use_attention_sink=False, attn_gate="elementwise")
        model = MiniPLE(cfg_full)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt_path = root / "gated.pt"
            torch.save({"model_config": asdict(cfg_full), "model": model.state_dict()}, ckpt_path)
            val_path = root / "val_l2.bin"
            np.random.default_rng(1).integers(0, cfg_full.vocab_size, size=8 * 32 + 1, dtype=np.uint16).tofile(val_path)

            state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            loaded_cfg = MiniPLEConfig.from_checkpoint(state["model_config"])
            loaded_model = MiniPLE(loaded_cfg)
            loaded_model.load_state_dict(state["model"], strict=True)
            loader = train.MemmapTokenLoader(val_path, 4, 32, torch.device("cpu"), seed=1387)
            ce = train.evaluate(loaded_model, loader, 6, torch.device("cpu"), torch.float32)
            self.assertTrue(np.isfinite(ce))

    def test_checkpoint_resume_equivalence_and_mismatch_guards(self):
        torch.manual_seed(42)
        cfg = _mini_cfg(max_seq_len=32, use_attention_sink=False, attn_gate="elementwise")
        model_a = MiniPLE(cfg)
        opt_a = MuonAdamW(model_a, lr=1e-3, muon_lr=1e-3, weight_decay=0.1, betas=(0.9, 0.95), compile_ns=False)
        x_seq = [torch.randint(0, cfg.vocab_size, (2, 32)) for _ in range(4)]
        y_seq = [torch.randint(0, cfg.vocab_size, (2, 32)) for _ in range(4)]

        # Run step 0 on model_a and save checkpoint.
        opt_a.zero_grad(set_to_none=True)
        model_a(x_seq[0], y_seq[0]).backward()
        opt_a.step()

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "ckpt.pt"
            scaler = torch.amp.GradScaler("cpu", enabled=False)
            dummy_args = argparse.Namespace(
                d_ff=cfg.d_ff,
                attention_sink=cfg.use_attention_sink,
                attn_gate=cfg.attn_gate,
                attn_gate_bias=cfg.attn_gate_bias,
            )
            train.save_checkpoint(ckpt_path, model_a, opt_a, 0, {}, dummy_args, {}, scaler)

            # Verify mismatch guards reject every single architectural mismatch.
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            loaded_cfg = MiniPLEConfig.from_checkpoint(ckpt["model_config"])
            train.validate_resume_model_config(loaded_cfg, dummy_args)

            for bad_kwargs in (
                dict(d_ff=cfg.d_ff + 16),
                dict(attention_sink=True),
                dict(attn_gate="none"),
                dict(attn_gate="headwise"),
                dict(attn_gate_bias=True),
            ):
                bad_args = argparse.Namespace(**{**vars(dummy_args), **bad_kwargs})
                with self.assertRaises(ValueError):
                    train.validate_resume_model_config(loaded_cfg, bad_args)

            # Reload into model_b + opt_b and continue 3 steps; must match model_a bit-for-bit.
            model_b = MiniPLE(loaded_cfg)
            model_b.load_state_dict(ckpt["model"])
            opt_b = MuonAdamW(model_b, lr=1e-3, muon_lr=1e-3, weight_decay=0.1, betas=(0.9, 0.95), compile_ns=False)
            opt_b.load_state_dict(ckpt["optimizer"])

            for i in range(1, 4):
                opt_a.zero_grad(set_to_none=True)
                loss_a = model_a(x_seq[i], y_seq[i])
                loss_a.backward()
                opt_a.step()

                opt_b.zero_grad(set_to_none=True)
                loss_b = model_b(x_seq[i], y_seq[i])
                loss_b.backward()
                opt_b.step()
                self.assertEqual(loss_a.item(), loss_b.item())

            for (na, pa), (nb, pb) in zip(model_a.named_parameters(), model_b.named_parameters()):
                self.assertEqual(na, nb)
                self.assertTrue(torch.equal(pa, pb), msg=f"Parameter drift on resume: {na}")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_fp16_gradscaler_overflow_resilience_and_strict_json_logging(self):
        torch.manual_seed(99)
        device = torch.device("cuda")
        cfg = _mini_cfg(max_seq_len=32, use_attention_sink=False, attn_gate="elementwise")
        model = MiniPLE(cfg).to(device)
        opt = MuonAdamW(model, lr=1e-3, muon_lr=1e-3, weight_decay=0.1, betas=(0.9, 0.95), compile_ns=False)
        scaler = torch.amp.GradScaler("cuda", init_scale=1024.0, enabled=True)

        x = torch.randint(0, cfg.vocab_size, (2, 32), device=device)
        y = torch.randint(0, cfg.vocab_size, (2, 32), device=device)

        # 1. Inject a single FP16 inf gradient overflow.
        weights_before = {n: p.detach().clone() for n, p in model.named_parameters()}
        opt.zero_grad(set_to_none=True)
        with train.autocast_context(device, torch.float16):
            loss = model(x, y)
        scaler.scale(loss).backward()
        next(model.parameters()).grad.fill_(float("inf"))

        grad_norm, skipped, consec, scale_before, scale_after = train.step_optimizer_with_scaler(
            model, opt, scaler, loss.detach().float(), 1.0, device, consecutive_skipped=0,
        )
        opt.zero_grad(set_to_none=True)
        self.assertTrue(skipped)
        self.assertIsNone(grad_norm)
        self.assertEqual(consec, 1)
        self.assertEqual(scale_before, 1024.0)
        self.assertLess(scale_after, scale_before)
        for n, p in model.named_parameters():
            self.assertTrue(torch.equal(p, weights_before[n]), msg=f"Weight mutated on skipped step: {n}")

        # 2. Next normal step must succeed and reset consecutive_skipped to 0.
        with train.autocast_context(device, torch.float16):
            loss2 = model(x, y)
        scaler.scale(loss2).backward()
        grad_norm2, skipped2, consec2, _, _ = train.step_optimizer_with_scaler(
            model, opt, scaler, loss2.detach().float(), 1.0, device, consecutive_skipped=consec,
        )
        opt.zero_grad(set_to_none=True)
        self.assertFalse(skipped2)
        self.assertIsNotNone(grad_norm2)
        self.assertTrue(np.isfinite(grad_norm2))
        self.assertEqual(consec2, 0)
        self.assertTrue(any(not torch.equal(p, weights_before[n]) for n, p in model.named_parameters()))

        # 3. 10 consecutive overflows must raise RuntimeError.
        consec_run = 0
        with self.assertRaises(RuntimeError):
            for _ in range(10):
                opt.zero_grad(set_to_none=True)
                with train.autocast_context(device, torch.float16):
                    l_ov = model(x, y)
                scaler.scale(l_ov).backward()
                next(model.parameters()).grad.fill_(float("inf"))
                _, _, consec_run, _, _ = train.step_optimizer_with_scaler(
                    model, opt, scaler, l_ov.detach().float(), 1.0, device, consecutive_skipped=consec_run,
                )

        # 4. Non-finite forward loss must fail fast immediately.
        with self.assertRaises(RuntimeError):
            train.step_optimizer_with_scaler(
                model, opt, scaler, torch.tensor(float("nan"), device=device), 1.0, device, 0,
            )

        # 5. Strict JSON logging & loss_plots.py compatibility when grad_norm is None.
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            train.log_metrics(out_dir, "start", step=0, total_steps=2, schedule={})
            train.log_metrics(
                out_dir, "train", step=1, tokens=163_840, stage="stable-L2",
                loss=float(loss.item()), averaged_steps=1, lr=1e-4,
                grad_norm=None, tokens_per_second=1000.0,
                candidate_min=10240, candidate_max=10240,
                grad_scale=scale_after, skipped_steps=1, step_skipped=True,
            )
            train.log_metrics(
                out_dir, "validation", step=1, tokens=163_840,
                loss=float(loss.item()), perplexity=100.0, sequences=128, full_vocabulary=True,
            )
            def _reject_nan(val):
                raise ValueError(f"Non-standard JSON constant: {val}")
            for line in (out_dir / "metrics.jsonl").read_text().splitlines():
                parsed = json.loads(line, parse_constant=_reject_nan)
                self.assertIsInstance(parsed, dict)
            loss_plots.save_loss_plots(out_dir)
            self.assertTrue((out_dir / "losses.png").exists())
            self.assertTrue((out_dir / "losses.svg").exists())

    def test_randomized_fuzzing_45_cases(self):
        rng = random.Random(2026)
        devices = [(torch.device("cpu"), torch.float32)]
        if torch.cuda.is_available():
            devices.append((torch.device("cuda"), torch.float16))

        for case_idx in range(45):
            dev, dt = devices[case_idx % len(devices)]
            attn_gate = rng.choice(["none", "headwise", "elementwise"])
            use_sink = rng.choice([False, True])
            attn_gate_bias = False if attn_gate == "none" else rng.choice([False, True])
            window = rng.choice([8, 16, 32])
            seq_len = rng.choice([window // 2, window, 2 * window, 3 * window, window + 5])
            d_ff = rng.choice([64, 96, 128, 160])
            pattern = "".join(rng.choice(["G", "L"]) for _ in range(2))

            with self.subTest(
                case=case_idx, device=str(dev), gate=attn_gate, sink=use_sink,
                bias=attn_gate_bias, T=seq_len, W=window, d_ff=d_ff, pat=pattern,
            ):
                torch.manual_seed(1000 + case_idx)
                cfg = _mini_cfg(
                    max_seq_len=max(seq_len, window),
                    n_layers=2,
                    d_model=64,
                    d_ff=d_ff,
                    n_heads=4,
                    n_kv_heads=2,
                    head_dim=16,
                    local_window=window,
                    attention_pattern=pattern,
                    use_attention_sink=use_sink,
                    attn_gate=attn_gate,
                    attn_gate_bias=attn_gate_bias,
                )
                model = MiniPLE(cfg).to(dev)
                with torch.no_grad():
                    for blk in model.blocks:
                        blk.attn.out_proj.weight.normal_(0.0, 0.02)
                x = torch.randint(0, cfg.vocab_size, (2, seq_len), device=dev)
                y = torch.randint(0, cfg.vocab_size, (2, seq_len), device=dev)
                with train.autocast_context(dev, dt):
                    loss = model(x, y)
                self.assertTrue(torch.isfinite(loss).item())
                loss.backward()
                for n, p in model.named_parameters():
                    self.assertIsNotNone(p.grad, msg=n)
                    self.assertTrue(torch.isfinite(p.grad).all().item(), msg=n)

                # Quick causality check on half of fuzz cases.
                if seq_len >= 4:
                    model.eval()
                    t_cut = seq_len // 2
                    x2 = x.clone()
                    x2[:, t_cut:] = (x2[:, t_cut:] + 3) % cfg.vocab_size
                    with torch.no_grad(), train.autocast_context(dev, dt):
                        l1 = model(x, return_logits=True)["logits"]
                        l2 = model(x2, return_logits=True)["logits"]
                    self.assertLessEqual((l1[:, :t_cut] - l2[:, :t_cut]).abs().max().item(), 1e-5)


if __name__ == "__main__":
    unittest.main()
