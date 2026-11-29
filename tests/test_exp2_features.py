"""Tests for Experiment 2 Phase A features: Value Residual, x0 Residual, MLP width bounds, and WSD cooldown schedules."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import math
from pathlib import Path
import random
import tempfile
import unittest

import numpy as np
import torch

from model import MiniPLE, MiniPLEConfig
from muon import MuonAdamW
import train


def _mini_cfg(
    *,
    vocab_size: int = 128,
    max_seq_len: int = 128,
    n_layers: int = 4,
    d_model: int = 64,
    d_ff: int = 128,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    head_dim: int = 16,
    local_window: int = 32,
    use_value_residual: bool = False,
    use_x0_residual: bool = False,
    gradient_checkpointing: bool = False,
    grad_ckpt_layers: int = -1,
    grad_ckpt_mode: str = "block",
) -> MiniPLEConfig:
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
        attention_pattern="GLGL"[:n_layers] if n_layers <= 4 else ("GL" * n_layers)[:n_layers],
        ple_dim=16,
        use_value_residual=use_value_residual,
        use_x0_residual=use_x0_residual,
        gradient_checkpointing=gradient_checkpointing,
        grad_ckpt_layers=grad_ckpt_layers,
        grad_ckpt_mode=grad_ckpt_mode,
        attn_backend="sdpa",
        loss_backend="chunked",
    )


class TestExp2Features(unittest.TestCase):
    def test_exact_parameter_counts_and_track_a_band(self):
        band_lo, band_hi = 131_846_415, 161_145_617
        cases = [
            ("control", dict(), 146_496_016),
            ("value_residual", dict(use_value_residual=True), 146_496_016 + 17 * 2),
            ("x0_residual", dict(use_x0_residual=True), 146_496_016 + 18 * 2),
            ("both_residuals", dict(use_value_residual=True, use_x0_residual=True), 146_496_016 + 70),
            ("dff_3648", dict(d_ff=3648), 159_767_056),
            ("dff_3696", dict(d_ff=3696), 160_872_976),
        ]
        for label, kwargs, expected in cases:
            with self.subTest(label=label):
                with torch.device("meta"):
                    m = MiniPLE(MiniPLEConfig(**kwargs))
                actual = m.num_parameters()
                self.assertEqual(actual, expected)
                self.assertGreaterEqual(actual, band_lo)
                self.assertLessEqual(actual, band_hi)

        # Confirm d_ff=3712 would exceed Track A +10% upper cap (guarding against accidental violation).
        with torch.device("meta"):
            over = MiniPLE(MiniPLEConfig(d_ff=3712)).num_parameters()
        self.assertGreater(over, band_hi)

    def test_v2_checkpoint_backward_compatibility_and_validation(self):
        with self.assertRaises(ValueError):
            MiniPLEConfig(use_value_residual=1).validate()  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            MiniPLEConfig(use_x0_residual=1).validate()  # type: ignore[arg-type]

        legacy = asdict(MiniPLEConfig())
        for k in ("use_value_residual", "use_x0_residual", "use_attention_sink", "attn_gate", "attn_gate_bias"):
            legacy.pop(k, None)
        loaded = MiniPLEConfig.from_checkpoint(legacy)
        self.assertFalse(loaded.use_value_residual)
        self.assertFalse(loaded.use_x0_residual)

    def test_x0_residual_exact_identity_at_init(self):
        torch.manual_seed(7)
        base = MiniPLE(_mini_cfg(use_x0_residual=False)).eval()
        x0m = MiniPLE(_mini_cfg(use_x0_residual=True)).eval()
        x0m.load_state_dict(base.state_dict(), strict=False)
        x = torch.randint(0, 128, (2, 32))
        with torch.no_grad():
            y_base = base(x, return_logits=True)["logits"]
            y_x0 = x0m(x, return_logits=True)["logits"]
        torch.testing.assert_close(y_x0, y_base, atol=1e-6, rtol=1e-6)

    def _check_causality(self, device: torch.device, dtype: torch.dtype):
        for vr, xr in ((True, False), (False, True), (True, True)):
            with self.subTest(device=str(device), vr=vr, xr=xr):
                torch.manual_seed(33)
                cfg = _mini_cfg(max_seq_len=96, local_window=32, use_value_residual=vr, use_x0_residual=xr)
                model = MiniPLE(cfg).to(device).eval()
                with torch.no_grad():
                    for blk in model.blocks:
                        blk.attn.out_proj.weight.normal_(0.0, 0.02)
                        if blk.attn.v_res_logit is not None:
                            blk.attn.v_res_logit.normal_(0.0, 0.5)
                        if blk.x0_resid_scale is not None:
                            blk.x0_resid_scale.fill_(0.25)
                x1 = torch.randint(0, cfg.vocab_size, (2, 96), device=device)
                x2 = x1.clone()
                t_cut = 51
                x2[:, t_cut:] = (x2[:, t_cut:] + 5) % cfg.vocab_size
                with torch.no_grad(), train.autocast_context(device, dtype):
                    y1 = model(x1, return_logits=True)["logits"]
                    y2 = model(x2, return_logits=True)["logits"]
                if device.type == "cpu":
                    self.assertTrue(torch.equal(y1[:, :t_cut], y2[:, :t_cut]))
                else:
                    self.assertLessEqual((y1[:, :t_cut] - y2[:, :t_cut]).abs().max().item(), 1e-6)

    def test_causality_cpu(self):
        self._check_causality(torch.device("cpu"), torch.float32)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_causality_cuda_fp16(self):
        self._check_causality(torch.device("cuda"), torch.float16)

    def test_grad_ckpt_block_and_mlp_exact_equivalence(self):
        torch.manual_seed(19)
        cfg_ref = _mini_cfg(max_seq_len=64, use_value_residual=True, use_x0_residual=True)
        ref = MiniPLE(cfg_ref)
        with torch.no_grad():
            for blk in ref.blocks:
                blk.attn.out_proj.weight.normal_(0.0, 0.02)
                blk.mlp.fc2.weight.normal_(0.0, 0.02)
                if blk.x0_resid_scale is not None:
                    blk.x0_resid_scale.fill_(0.15)
        x = torch.randint(0, cfg_ref.vocab_size, (2, 64))
        y = torch.randint(0, cfg_ref.vocab_size, (2, 64))

        loss_ref = ref(x, y)
        loss_ref.backward()

        for mode in ("block", "mlp"):
            with self.subTest(mode=mode):
                cfg_c = _mini_cfg(
                    max_seq_len=64,
                    use_value_residual=True,
                    use_x0_residual=True,
                    gradient_checkpointing=True,
                    grad_ckpt_layers=-1,
                    grad_ckpt_mode=mode,
                )
                chk = MiniPLE(cfg_c)
                chk.load_state_dict(ref.state_dict())
                loss_c = chk(x, y)
                loss_c.backward()
                torch.testing.assert_close(loss_c, loss_ref, atol=1e-6, rtol=1e-6)
                for (nr, pr), (nc, pc) in zip(ref.named_parameters(), chk.named_parameters()):
                    self.assertEqual(nr, nc)
                    torch.testing.assert_close(pc.grad, pr.grad, atol=1e-5, rtol=1e-4, msg=nr)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_compile_and_muon_adamw_steps_for_residuals(self):
        torch._dynamo.reset()
        try:
            torch.manual_seed(101)
            device = torch.device("cuda")
            cfg = _mini_cfg(max_seq_len=64, use_value_residual=True, use_x0_residual=True)
            raw = MiniPLE(cfg).to(device)
            opt = MuonAdamW(raw, lr=2e-3, muon_lr=3e-3, weight_decay=0.1, betas=(0.9, 0.95), compile_ns=True)
            aux_names = set(opt.param_groups[1]["param_names"])
            self.assertEqual(opt.param_groups[1]["weight_decay"], 0.0)
            for idx in range(cfg.n_layers):
                self.assertIn(f"blocks.{idx}.x_resid_scale", aux_names)
                self.assertIn(f"blocks.{idx}.x0_resid_scale", aux_names)
                if idx > 0:
                    self.assertIn(f"blocks.{idx}.attn.v_res_logit", aux_names)

            compiled = torch.compile(raw, mode="default", dynamic=False)
            scaler = torch.amp.GradScaler("cuda", enabled=True)
            x = torch.randint(0, cfg.vocab_size, (4, 64), device=device)
            y = torch.roll(x, shifts=-1, dims=1)
            losses = []
            consec = 0
            for _ in range(5):
                opt.zero_grad(set_to_none=True)
                with train.autocast_context(device, torch.float16):
                    loss = compiled(x, y)
                scaler.scale(loss).backward()
                _, _, consec, _, _ = train.step_optimizer_with_scaler(
                    raw, opt, scaler, loss.detach().float(), 1.0, device, consec,
                )
                losses.append(float(loss.item()))
            self.assertLess(losses[-1], losses[0])
        finally:
            torch._dynamo.reset()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_muon_multi_model_and_gt8_buckets_no_recompile_limit(self):
        """Regression for FailOnRecompileLimitHit when MuonAdamW(compile_ns=True) runs >8 buckets or multiple models."""
        torch._dynamo.reset()
        try:
            device = torch.device("cuda")
            configs = [
                _mini_cfg(max_seq_len=32, n_layers=4, d_model=64, d_ff=128, use_value_residual=True, use_x0_residual=True),
                _mini_cfg(max_seq_len=32, n_layers=3, d_model=64, d_ff=144, use_value_residual=True),
                MiniPLEConfig(
                    vocab_size=128, max_seq_len=32, n_layers=3, d_model=64, d_ff=160,
                    n_heads=4, n_kv_heads=2, head_dim=16, local_window=16,
                    attention_pattern="GLG", ple_dim=16,
                    use_attention_sink=False, attn_gate="headwise",
                    use_value_residual=True, use_x0_residual=True,
                    attn_backend="sdpa", loss_backend="chunked",
                ),
            ]
            for idx, cfg in enumerate(configs):
                with self.subTest(model_idx=idx, d_ff=cfg.d_ff, gate=cfg.attn_gate):
                    torch.manual_seed(200 + idx)
                    m = MiniPLE(cfg).to(device)
                    opt = MuonAdamW(m, lr=1e-3, muon_lr=2e-3, weight_decay=0.1, betas=(0.9, 0.95), compile_ns=True)
                    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0, enabled=True)
                    x = torch.randint(0, cfg.vocab_size, (2, 32), device=device)
                    y = torch.roll(x, shifts=-1, dims=1)
                    executed = 0
                    consec = 0
                    for _ in range(3):
                        opt.zero_grad(set_to_none=True)
                        with train.autocast_context(device, torch.float16):
                            loss = m(x, y)
                        scaler.scale(loss).backward()
                        _, skipped, consec, _, _ = train.step_optimizer_with_scaler(
                            m, opt, scaler, loss.detach().float(), 1.0, device, consec,
                        )
                        self.assertTrue(math.isfinite(float(loss.item())))
                        if not skipped:
                            executed += 1
                    self.assertGreaterEqual(executed, 1)
        finally:
            torch._dynamo.reset()

    def test_intensive_fuzzing_60_cases(self):
        """Intensive randomized fuzzing across 60 Exp-2 architecture, grad-ckpt, causality, and MuonAdamW configs."""
        rng = random.Random(20261128)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if device.type == "cuda" else torch.float32

        for case in range(60):
            n_layers = rng.choice([2, 3, 4, 5])
            head_dim = rng.choice([8, 16])
            n_kv_heads = rng.choice([1, 2])
            n_heads = n_kv_heads * rng.choice([2, 4])
            d_model = max(n_heads * head_dim, rng.choice([32, 48, 64]))
            # Include both mult-of-64 and mult-of-16 (like d_ff=3648 vs d_ff=3696)
            d_ff = rng.choice([64, 80, 96, 112, 128, 144])
            local_window = rng.choice([8, 16])
            seq_len = rng.choice([6, local_window, 2 * local_window, 3 * local_window, 2 * local_window + 5])
            pattern = rng.choice([
                "G" * n_layers,
                "L" * n_layers,
                "".join(rng.choice("GL") for _ in range(n_layers)),
            ])
            use_vr = rng.choice([False, True])
            use_xr = rng.choice([False, True])
            use_sink = rng.choice([False, True])
            attn_gate = rng.choice(["none", "headwise", "elementwise"])
            grad_ckpt = rng.choice([False, True])
            ckpt_mode = rng.choice(["block", "mlp"])
            ckpt_layers = rng.choice([-1, 0, 1, n_layers])
            bsz = rng.choice([1, 2])

            with self.subTest(
                case=case, n_layers=n_layers, d_model=d_model, d_ff=d_ff,
                seq_len=seq_len, pattern=pattern, vr=use_vr, xr=use_xr,
                sink=use_sink, gate=attn_gate, ckpt=grad_ckpt, mode=ckpt_mode,
            ):
                torch.manual_seed(1000 + case)
                cfg = MiniPLEConfig(
                    vocab_size=96,
                    max_seq_len=max(64, seq_len),
                    n_layers=n_layers,
                    d_model=d_model,
                    d_ff=d_ff,
                    n_heads=n_heads,
                    n_kv_heads=n_kv_heads,
                    head_dim=head_dim,
                    local_window=local_window,
                    attention_pattern=pattern,
                    ple_dim=rng.choice([8, 16]),
                    use_attention_sink=use_sink,
                    attn_gate=attn_gate,
                    use_value_residual=use_vr,
                    use_x0_residual=use_xr,
                    gradient_checkpointing=grad_ckpt,
                    grad_ckpt_layers=ckpt_layers,
                    grad_ckpt_mode=ckpt_mode,
                    attn_backend="sdpa",
                    loss_backend="chunked",
                )
                model = MiniPLE(cfg).to(device)
                # Non-zero residual projections so gradients flow on step 0 through all pathways.
                with torch.no_grad():
                    for blk in model.blocks:
                        blk.attn.out_proj.weight.normal_(0.0, 0.02)
                        blk.mlp.fc2.weight.normal_(0.0, 0.02)
                        if blk.attn.v_res_logit is not None:
                            blk.attn.v_res_logit.normal_(0.0, 0.3)
                        if blk.x0_resid_scale is not None:
                            blk.x0_resid_scale.fill_(0.1)

                # 1. Verify MuonAdamW partitioning invariants.
                opt = MuonAdamW(model, lr=1e-3, muon_lr=2e-3, weight_decay=0.1, betas=(0.9, 0.95), compile_ns=False)
                aux_names = set(opt.param_groups[1]["param_names"])
                self.assertEqual(opt.param_groups[1]["weight_decay"], 0.0)
                for idx in range(n_layers):
                    if use_vr and idx > 0:
                        self.assertIn(f"blocks.{idx}.attn.v_res_logit", aux_names)
                    if use_xr:
                        self.assertIn(f"blocks.{idx}.x_resid_scale", aux_names)
                        self.assertIn(f"blocks.{idx}.x0_resid_scale", aux_names)

                # 2. Forward + backward + optimizer step finite check.
                x = torch.randint(0, cfg.vocab_size, (bsz, seq_len), device=device)
                y = torch.randint(0, cfg.vocab_size, (bsz, seq_len), device=device)
                opt.zero_grad(set_to_none=True)
                with train.autocast_context(device, dtype):
                    loss = model(x, y)
                self.assertTrue(torch.isfinite(loss).item())
                loss.backward()
                for name, p in model.named_parameters():
                    self.assertIsNotNone(p.grad, f"Missing grad on {name}")
                    self.assertTrue(torch.isfinite(p.grad).all().item(), f"Non-finite grad on {name}")
                opt.step()

                # 3. Strict causal invariance on every 3rd case (20 full causal checks).
                if case % 3 == 0 and seq_len >= 4:
                    model.eval()
                    cut = rng.randint(1, seq_len - 1)
                    x2 = x.clone()
                    x2[:, cut:] = (x2[:, cut:] + 7) % cfg.vocab_size
                    with torch.no_grad(), train.autocast_context(device, dtype):
                        y1 = model(x, return_logits=True)["logits"]
                        y2 = model(x2, return_logits=True)["logits"]
                    tol = 0.0 if device.type == "cpu" else 2e-3
                    diff = (y1[:, :cut] - y2[:, :cut]).abs().max().item()
                    self.assertLessEqual(diff, tol, f"Causality leak diff={diff}")

    def test_prefix_incremental_equivalence_fuzzing_20_cases(self):
        """Fuzz 20 configs verifying exact prefix-vs-full logit equivalence for value_residual & x0_residual."""
        rng = random.Random(20261129)
        for case in range(20):
            n_layers = rng.choice([2, 3, 4])
            pattern = "".join(rng.choice("GL") for _ in range(n_layers))
            use_vr = rng.choice([True, False])
            use_xr = rng.choice([True, False])
            if not (use_vr or use_xr):
                use_vr = True
            seq_len = rng.choice([12, 24, 36])
            with self.subTest(case=case, pattern=pattern, vr=use_vr, xr=use_xr, seq_len=seq_len):
                torch.manual_seed(3000 + case)
                cfg = _mini_cfg(
                    max_seq_len=64,
                    n_layers=n_layers,
                    local_window=16,
                    use_value_residual=use_vr,
                    use_x0_residual=use_xr,
                )
                cfg.attention_pattern = pattern
                model = MiniPLE(cfg).eval()
                with torch.no_grad():
                    for blk in model.blocks:
                        blk.attn.out_proj.weight.normal_(0.0, 0.05)
                        blk.mlp.fc2.weight.normal_(0.0, 0.05)
                        if blk.attn.v_res_logit is not None:
                            blk.attn.v_res_logit.normal_(0.0, 0.5)
                        if blk.x0_resid_scale is not None:
                            blk.x0_resid_scale.fill_(0.2)
                x = torch.randint(0, cfg.vocab_size, (2, seq_len))
                with torch.no_grad():
                    full_logits = model(x, return_logits=True)["logits"]
                    for cut in rng.sample(range(1, seq_len), k=3):
                        pref_logits = model(x[:, :cut], return_logits=True)["logits"]
                        torch.testing.assert_close(pref_logits, full_logits[:, :cut], atol=1e-5, rtol=1e-5)

    def test_cooldown_branch_checkpoint_roundtrip_fuzzing_25_cases(self):
        """Fuzz 25 randomized WSD schedules + real stage1_end checkpoint save/branch/resume roundtrips."""
        rng = random.Random(20261130)
        for case in range(25):
            total = rng.randint(20, 200)
            stage1 = rng.randint(5, total - 3)
            warmup = rng.randint(1, max(1, stage1 - 1))
            base_lr = rng.uniform(1e-4, 3e-3)

            # All three cooldown schedules MUST be bit-for-bit identical on [0, stage1).
            for s in (0, warmup - 1, warmup, stage1 - 1):
                l_lin = train.wsd_lr(s, total, stage1, base_lr, warmup, "linear")
                l_sq = train.wsd_lr(s, total, stage1, base_lr, warmup, "sqrt")
                l_cos = train.wsd_lr(s, total, stage1, base_lr, warmup, "cosine")
                self.assertEqual(l_lin, l_sq)
                self.assertEqual(l_lin, l_cos)

            # Monotonicity and boundary values on [stage1, total - 1].
            for sched in ("linear", "sqrt", "cosine"):
                vals = [train.wsd_lr(s, total, stage1, base_lr, warmup, sched) for s in range(stage1, total)]
                self.assertAlmostEqual(vals[0], base_lr, places=10)
                self.assertAlmostEqual(vals[-1], 0.0, places=10)
                self.assertTrue(all(vals[i] >= vals[i + 1] - 1e-12 for i in range(len(vals) - 1)))

            # Guard invariants for randomized start_step.
            ckpt_sched = {"cooldown_schedule": "linear"}
            for target_sched in ("sqrt", "cosine"):
                train.validate_cooldown_resume(ckpt_sched, target_sched, stage1, stage1, allow_cooldown_branch=True)
                with self.assertRaises(ValueError):
                    train.validate_cooldown_resume(ckpt_sched, target_sched, stage1, stage1, allow_cooldown_branch=False)
                with self.assertRaises(ValueError):
                    train.validate_cooldown_resume(ckpt_sched, target_sched, stage1 + 1, stage1, allow_cooldown_branch=True)

        # Real checkpoint save at stage1_end -> reload -> verify exact linear continuity + valid sqrt/cosine branches.
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "stage1_end.pt"
            torch.manual_seed(42)
            cfg = _mini_cfg(max_seq_len=32, use_value_residual=True, use_x0_residual=True)
            data_x = [torch.randint(0, cfg.vocab_size, (2, 32)) for _ in range(8)]
            data_y = [torch.roll(t, shifts=-1, dims=1) for t in data_x]

            total_steps, stage1_steps, warmup_steps = 8, 3, 1
            base_lr, base_muon_lr = 1e-3, 2e-3

            # Uninterrupted reference run (linear).
            ref = MiniPLE(cfg)
            ref_opt = MuonAdamW(ref, lr=base_lr, muon_lr=base_muon_lr, weight_decay=0.1, betas=(0.9, 0.95), compile_ns=False)
            args_ns = argparse.Namespace(
                d_ff=cfg.d_ff, attention_sink=cfg.use_attention_sink,
                attn_gate=cfg.attn_gate, attn_gate_bias=cfg.attn_gate_bias,
                value_residual=True, x0_residual=True, cooldown_schedule="linear",
            )
            sched_dict = {"stage1_steps": stage1_steps, "total_steps": total_steps, "lr": base_lr, "cooldown_schedule": "linear"}
            ref_losses = []
            for step in range(total_steps):
                fac = train.wsd_lr(step, total_steps, stage1_steps, 1.0, warmup_steps, "linear")
                for g in ref_opt.param_groups:
                    g["lr"] = g["initial_lr"] * fac
                ref_opt.zero_grad(set_to_none=True)
                loss = ref(data_x[step], data_y[step])
                loss.backward()
                ref_opt.step()
                ref_losses.append(float(loss.item()))
                if step + 1 == stage1_steps:
                    cpu_scaler = torch.amp.GradScaler("cpu", enabled=False)
                    train.save_checkpoint(ckpt_path, ref, ref_opt, step, {}, args_ns, sched_dict, cpu_scaler)

            # Branch from stage1_end.pt into linear (exact match), sqrt, and cosine.
            branch_final_losses = {}
            for sched in ("linear", "sqrt", "cosine"):
                ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                loaded_cfg = MiniPLEConfig.from_checkpoint(ckpt["model_config"])
                train.validate_resume_model_config(loaded_cfg, args_ns)
                start_step = int(ckpt["step"]) + 1
                self.assertEqual(start_step, stage1_steps)
                train.validate_cooldown_resume(
                    ckpt["schedule"], sched, start_step, stage1_steps, allow_cooldown_branch=(sched != "linear")
                )
                m = MiniPLE(loaded_cfg)
                m.load_state_dict(ckpt["model"])
                o = MuonAdamW(m, lr=base_lr, muon_lr=base_muon_lr, weight_decay=0.1, betas=(0.9, 0.95), compile_ns=False)
                o.load_state_dict(ckpt["optimizer"])
                losses = []
                for step in range(start_step, total_steps):
                    fac = train.wsd_lr(step, total_steps, stage1_steps, 1.0, warmup_steps, sched)
                    for g in o.param_groups:
                        g["lr"] = g["initial_lr"] * fac
                    o.zero_grad(set_to_none=True)
                    loss = m(data_x[step], data_y[step])
                    loss.backward()
                    o.step()
                    losses.append(float(loss.item()))
                branch_final_losses[sched] = losses
                if sched == "linear":
                    for a, b in zip(losses, ref_losses[stage1_steps:]):
                        self.assertAlmostEqual(a, b, places=6)
                    for (nr, pr), (nm, pm) in zip(ref.named_parameters(), m.named_parameters()):
                        torch.testing.assert_close(pm, pr, atol=1e-6, rtol=1e-6, msg=nr)
                else:
                    self.assertTrue(all(math.isfinite(v) for v in losses))
            self.assertNotEqual(branch_final_losses["linear"][-1], branch_final_losses["sqrt"][-1])
            self.assertNotEqual(branch_final_losses["linear"][-1], branch_final_losses["cosine"][-1])

    def test_wsd_lr_cooldown_schedules(self):
        total, stage1, warmup = 100, 70, 10
        for sched in ("linear", "sqrt", "cosine"):
            with self.subTest(schedule=sched):
                self.assertAlmostEqual(train.wsd_lr(0, total, stage1, 1.0, warmup, sched), 0.1)
                self.assertAlmostEqual(train.wsd_lr(69, total, stage1, 1.0, warmup, sched), 1.0)
                self.assertAlmostEqual(train.wsd_lr(70, total, stage1, 1.0, warmup, sched), 1.0)
                self.assertAlmostEqual(train.wsd_lr(99, total, stage1, 1.0, warmup, sched), 0.0, places=6)
                vals = [train.wsd_lr(s, total, stage1, 1.0, warmup, sched) for s in range(70, 100)]
                self.assertTrue(all(vals[i] >= vals[i + 1] - 1e-12 for i in range(len(vals) - 1)))

        # Verify sqrt drops faster than linear early in cooldown, cosine stays higher early.
        mid = 75
        lr_lin = train.wsd_lr(mid, total, stage1, 1.0, warmup, "linear")
        lr_sqrt = train.wsd_lr(mid, total, stage1, 1.0, warmup, "sqrt")
        lr_cos = train.wsd_lr(mid, total, stage1, 1.0, warmup, "cosine")
        self.assertLess(lr_sqrt, lr_lin)
        self.assertGreater(lr_cos, lr_lin)
        with self.assertRaises(ValueError):
            train.wsd_lr(75, total, stage1, 1.0, warmup, "unknown")

    def test_resume_guards_for_residuals_and_cooldown_branch(self):
        cfg = _mini_cfg(use_value_residual=True, use_x0_residual=False)
        ok_args = argparse.Namespace(
            d_ff=cfg.d_ff,
            attention_sink=cfg.use_attention_sink,
            attn_gate=cfg.attn_gate,
            attn_gate_bias=cfg.attn_gate_bias,
            value_residual=True,
            x0_residual=False,
        )
        train.validate_resume_model_config(cfg, ok_args)
        with self.assertRaises(ValueError):
            train.validate_resume_model_config(cfg, argparse.Namespace(**{**vars(ok_args), "value_residual": False}))
        with self.assertRaises(ValueError):
            train.validate_resume_model_config(cfg, argparse.Namespace(**{**vars(ok_args), "x0_residual": True}))

        # Cooldown branch rules:
        ckpt_sched = {"cooldown_schedule": "linear"}
        train.validate_cooldown_resume(ckpt_sched, "linear", 1282, 1282, allow_cooldown_branch=False)
        with self.assertRaises(ValueError):
            train.validate_cooldown_resume(ckpt_sched, "sqrt", 1282, 1282, allow_cooldown_branch=False)
        # Allowed at stage1_end (step == stage1_steps) with explicit flag:
        train.validate_cooldown_resume(ckpt_sched, "sqrt", 1282, 1282, allow_cooldown_branch=True)
        train.validate_cooldown_resume(ckpt_sched, "cosine", 1000, 1282, allow_cooldown_branch=True)
        # Rejected once cooldown has already started (start_step > stage1_steps):
        with self.assertRaises(ValueError):
            train.validate_cooldown_resume(ckpt_sched, "sqrt", 1283, 1282, allow_cooldown_branch=True)


if __name__ == "__main__":
    unittest.main()
