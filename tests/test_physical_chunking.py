"""Tests for physical microbatch sub-chunking, eval batch sizing, and pilot subset validation."""
from __future__ import annotations

import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from model import MiniPLE, MiniPLEConfig
from muon import MuonAdamW
from sampled_softmax import CandidateBuilder
import train


def _make_small_config(vocab_size: int = 256, max_seq_len: int = 64) -> MiniPLEConfig:
    return MiniPLEConfig(
        vocab_size=vocab_size,
        max_seq_len=max_seq_len,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ff=128,
        ple_dim=16,
        local_window=32,
        attention_pattern="GL",
        attn_backend="sdpa",
        loss_backend="chunked",
    )


def _write_token_file(path: Path, count: int, vocab_size: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    tokens = rng.integers(0, vocab_size, size=count, dtype=np.uint16)
    tokens.tofile(path)


def _run_accum_step(
    model: MiniPLE,
    optimizer: MuonAdamW,
    loader: train.MemmapTokenLoader,
    grad_accum: int,
    phys_mb: int,
    device: torch.device,
    dtype: torch.dtype,
    sampled_builder: CandidateBuilder | None = None,
    requested_p: int = 0,
):
    micro_batch = loader.batch_size
    seq_len = loader.seq_len
    n_chunks = micro_batch // phys_mb
    loss_scale = grad_accum * n_chunks
    scaler = torch.amp.GradScaler(
        device.type, enabled=(device.type == "cuda" and dtype == torch.float16)
    )
    optimizer.zero_grad(set_to_none=True)
    loss_accum = torch.zeros((), device=device, dtype=torch.float32)

    for _ in range(grad_accum):
        if requested_p and sampled_builder is not None:
            x, y, cpu_targets = loader.next_batch(return_cpu_targets=True)
            candidates_np, target_pos_np, _ = sampled_builder.build(requested_p, cpu_targets)
            candidates = torch.from_numpy(candidates_np).to(device)
            target_pos = torch.from_numpy(target_pos_np).to(device)
            if n_chunks == 1:
                with train.autocast_context(device, dtype):
                    loss = model(
                        x, y, sampled_candidates=candidates, sampled_targets=target_pos
                    ) / loss_scale
                loss_accum.add_(loss.detach().float())
                scaler.scale(loss).backward()
            else:
                target_pos_2d = target_pos.view(micro_batch, seq_len)
                for c in range(n_chunks):
                    s = c * phys_mb
                    e = s + phys_mb
                    with train.autocast_context(device, dtype):
                        loss = model(
                            x[s:e], y[s:e],
                            sampled_candidates=candidates,
                            sampled_targets=target_pos_2d[s:e].reshape(-1),
                        ) / loss_scale
                    loss_accum.add_(loss.detach().float())
                    scaler.scale(loss).backward()
        else:
            x, y = loader.next_batch()
            if n_chunks == 1:
                with train.autocast_context(device, dtype):
                    loss = model(x, y) / loss_scale
                loss_accum.add_(loss.detach().float())
                scaler.scale(loss).backward()
            else:
                for c in range(n_chunks):
                    s = c * phys_mb
                    e = s + phys_mb
                    with train.autocast_context(device, dtype):
                        loss = model(x[s:e], y[s:e]) / loss_scale
                    loss_accum.add_(loss.detach().float())
                    scaler.scale(loss).backward()

    scaler.unscale_(optimizer)
    grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    scaler.step(optimizer)
    scaler.update()
    weights = {name: p.detach().clone() for name, p in model.named_parameters()}
    return float(loss_accum.item()), grads, weights


class TestPhysicalChunking(unittest.TestCase):
    def test_cli_validation_and_bounds(self):
        self.assertEqual(train.resolve_physical_micro_batch(20, 0), (20, 1))
        self.assertEqual(train.resolve_physical_micro_batch(20, 20), (20, 1))
        self.assertEqual(train.resolve_physical_micro_batch(20, 5), (5, 4))
        self.assertEqual(train.resolve_physical_micro_batch(20, 1), (1, 20))
        for bad in (-1, -5, 6, 7, 21, 40):
            with self.assertRaises(ValueError):
                train.resolve_physical_micro_batch(20, bad)

    def test_pilot_subset_mix_boundary_validation(self):
        meta = {"mix_start_tokens": 1_500_000_000}
        tokens_per_step = 163_840
        exact_steps = 1_500_000_000 // tokens_per_step

        # Strict mode (default): only exact match allowed.
        train.validate_mix_boundary(meta, exact_steps, tokens_per_step, allow_pilot_subset=False)
        with self.assertRaises(ValueError):
            train.validate_mix_boundary(meta, exact_steps - 1, tokens_per_step, allow_pilot_subset=False)
        with self.assertRaises(ValueError):
            train.validate_mix_boundary(meta, exact_steps + 1, tokens_per_step, allow_pilot_subset=False)

        # Pilot subset mode: <= allowed, > rejected.
        train.validate_mix_boundary(meta, 10, tokens_per_step, allow_pilot_subset=True)
        train.validate_mix_boundary(meta, exact_steps, tokens_per_step, allow_pilot_subset=True)
        with self.assertRaises(ValueError):
            train.validate_mix_boundary(meta, exact_steps + 1, tokens_per_step, allow_pilot_subset=True)

    def test_loader_and_candidate_builder_invariance(self):
        vocab_size = 256
        micro_batch = 8
        seq_len = 32
        grad_accum = 2
        device = torch.device("cpu")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, seed in (("l2.bin", 1), ("qa.bin", 2), ("style.bin", 3)):
                _write_token_file(root / name, 4096, vocab_size, seed)

            def make_mix():
                return train.DecayMixtureLoader(
                    train.MemmapTokenLoader(root / "l2.bin", micro_batch, seq_len, device, 10),
                    train.MemmapTokenLoader(root / "qa.bin", micro_batch, seq_len, device, 20),
                    train.MemmapTokenLoader(root / "style.bin", micro_batch, seq_len, device, 30),
                )

            mix_a, mix_b = make_mix(), make_mix()
            cb_a, cb_b = CandidateBuilder(vocab_size), CandidateBuilder(vocab_size)

            for _ in range(grad_accum * 2):
                xa, ya, ta = mix_a.next_batch(return_cpu_targets=True)
                xb, yb, tb = mix_b.next_batch(return_cpu_targets=True)
                self.assertTrue(torch.equal(xa, xb))
                self.assertTrue(torch.equal(ya, yb))
                np.testing.assert_array_equal(ta, tb)

                ca, pa, act_a = cb_a.build(64, ta)
                cb, pb, act_b = cb_b.build(64, tb)
                self.assertEqual(act_a, act_b)
                np.testing.assert_array_equal(ca, cb)
                np.testing.assert_array_equal(pa, pb)

            self.assertEqual(mix_a.state_dict()["index"], mix_b.state_dict()["index"])
            self.assertEqual(mix_a.state_dict()["pattern"], mix_b.state_dict()["pattern"])
            for k in ("l2", "qa", "style"):
                self.assertEqual(
                    mix_a.state_dict()["loaders"][k]["pos"],
                    mix_b.state_dict()["loaders"][k]["pos"],
                )
            self.assertEqual(cb_a.state_dict(), cb_b.state_dict())

    def _check_step_equivalence(
        self,
        device: torch.device,
        dtype: torch.dtype,
        requested_p: int,
        loss_atol: float,
        grad_atol: float,
        grad_rtol: float,
    ):
        torch.manual_seed(42)
        vocab_size = 2048
        micro_batch = 8
        phys_mb = 2
        seq_len = 64
        grad_accum = 2

        cfg = _make_small_config(vocab_size=vocab_size, max_seq_len=seq_len)
        model_ref = MiniPLE(cfg).to(device)
        model_chk = copy.deepcopy(model_ref).to(device)

        opt_ref = MuonAdamW(
            model_ref, lr=6e-4, muon_lr=8e-4, weight_decay=0.1, betas=(0.9, 0.95), compile_ns=False
        )
        opt_chk = MuonAdamW(
            model_chk, lr=6e-4, muon_lr=8e-4, weight_decay=0.1, betas=(0.9, 0.95), compile_ns=False
        )

        with tempfile.TemporaryDirectory() as tmp:
            data_path = Path(tmp) / "train.bin"
            _write_token_file(data_path, 4096, vocab_size, seed=7)
            loader_ref = train.MemmapTokenLoader(data_path, micro_batch, seq_len, device, 1337)
            loader_chk = train.MemmapTokenLoader(data_path, micro_batch, seq_len, device, 1337)

            cb_ref = CandidateBuilder(vocab_size, candidate_counts=(512, 1024)) if requested_p else None
            cb_chk = CandidateBuilder(vocab_size, candidate_counts=(512, 1024)) if requested_p else None

            loss_ref, grads_ref, weights_ref = _run_accum_step(
                model_ref, opt_ref, loader_ref, grad_accum, micro_batch,
                device, dtype, cb_ref, requested_p,
            )
            loss_chk, grads_chk, weights_chk = _run_accum_step(
                model_chk, opt_chk, loader_chk, grad_accum, phys_mb,
                device, dtype, cb_chk, requested_p,
            )

        self.assertAlmostEqual(loss_ref, loss_chk, delta=loss_atol)
        self.assertEqual(grads_ref.keys(), grads_chk.keys())
        for name in grads_ref:
            torch.testing.assert_close(
                grads_chk[name], grads_ref[name], atol=grad_atol, rtol=grad_rtol,
                msg=f"Gradient mismatch for {name}",
            )
        for name in weights_ref:
            torch.testing.assert_close(
                weights_chk[name], weights_ref[name], atol=grad_atol, rtol=grad_rtol,
                msg=f"Weight mismatch for {name}",
            )

    def test_cpu_fp32_full_softmax_equivalence(self):
        self._check_step_equivalence(
            torch.device("cpu"), torch.float32, requested_p=0,
            loss_atol=1e-5, grad_atol=1e-5, grad_rtol=1e-4,
        )

    def test_cpu_fp32_sampled_softmax_equivalence(self):
        self._check_step_equivalence(
            torch.device("cpu"), torch.float32, requested_p=512,
            loss_atol=1e-5, grad_atol=1e-5, grad_rtol=1e-4,
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_fp16_full_softmax_equivalence(self):
        self._check_step_equivalence(
            torch.device("cuda"), torch.float16, requested_p=0,
            loss_atol=2e-3, grad_atol=5e-3, grad_rtol=2e-2,
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_fp16_sampled_softmax_equivalence(self):
        self._check_step_equivalence(
            torch.device("cuda"), torch.float16, requested_p=512,
            loss_atol=2e-3, grad_atol=5e-3, grad_rtol=2e-2,
        )

    def test_evaluate_batch_size_invariance_and_state_restore(self):
        torch.manual_seed(99)
        vocab_size = 256
        seq_len = 32
        device = torch.device("cpu")
        cfg = _make_small_config(vocab_size=vocab_size, max_seq_len=seq_len)
        model = MiniPLE(cfg).to(device)
        model.train()

        with tempfile.TemporaryDirectory() as tmp:
            val_path = Path(tmp) / "val.bin"
            _write_token_file(val_path, 16 * seq_len + 1, vocab_size, seed=123)
            loader = train.MemmapTokenLoader(val_path, 8, seq_len, device, 50)
            loader.next_batch(batch_size=3)
            saved_pos = loader.pos

            ce_ref = train.evaluate(model, loader, sequences=12, device=device, dtype=torch.float32, batch_size=8)
            self.assertEqual(loader.pos, saved_pos)
            self.assertTrue(model.training)

            for bs in (4, 2, 5, 1):
                ce = train.evaluate(model, loader, sequences=12, device=device, dtype=torch.float32, batch_size=bs)
                self.assertAlmostEqual(ce, ce_ref, delta=1e-5)
                self.assertEqual(loader.pos, saved_pos)
                self.assertTrue(model.training)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_fp16_liger_real_scale_no_negative_class_underflow(self):
        """Regression test: Liger FP16 at real BT=10240, V=10240/32768 must not underflow negative-class grads."""
        from model import _LIGER_AVAILABLE
        if not _LIGER_AVAILABLE:
            self.skipTest("Liger Kernel not installed")

        device = torch.device("cuda")
        cfg = _make_small_config(vocab_size=1024, max_seq_len=32)
        cfg.loss_backend = "liger"
        model = MiniPLE(cfg).to(device)

        bt, h_dim = 10_240, 640
        scale = 65536.0 / 16.0  # GradScaler * 1/(grad_accum * n_chunks)

        for vocab_size, active_targets in ((10_240, 5_000), (32_768, 16_000)):
            with self.subTest(BT=bt, V=vocab_size):
                torch.manual_seed(42)
                h0 = torch.randn(bt, h_dim, device=device, dtype=torch.float16) + 0.3
                w0 = torch.randn(vocab_size, h_dim, device=device, dtype=torch.float32) * 0.02
                y = torch.randint(0, active_targets, (bt,), device=device)

                # Exact FP32 reference (chunked to bound VRAM on 8 GB GPUs).
                h_ref = h0.float().detach().requires_grad_(True)
                w_ref = w0.float().detach().requires_grad_(True)
                loss_ref = 0.0
                for s in range(0, bt, 1024):
                    e = min(s + 1024, bt)
                    part = torch.nn.functional.cross_entropy(
                        torch.nn.functional.linear(h_ref[s:e], w_ref), y[s:e], reduction="sum"
                    ) / bt
                    (part * scale).backward()
                    loss_ref += float(part.detach())
                gh_ref = h_ref.grad.detach() / scale
                gw_ref = w_ref.grad.detach() / scale

                h_act = h0.detach().clone().requires_grad_(True)
                w_act = w0.detach().clone().requires_grad_(True)
                with train.autocast_context(device, torch.float16):
                    loss_act = model._liger_linear_ce(w_act, h_act, y)
                (loss_act * scale).backward()
                gh_act = h_act.grad.float() / scale
                gw_act = w_act.grad.float() / scale

                self.assertAlmostEqual(float(loss_act.item()), loss_ref, delta=1e-3)
                self.assertTrue(torch.isfinite(gh_act).all())
                self.assertTrue(torch.isfinite(gw_act).all())

                rel_gh = ((gh_act - gh_ref).norm() / gh_ref.norm()).item()
                rel_gw = ((gw_act - gw_ref).norm() / gw_ref.norm()).item()
                # Check pure negative-class rows (never appearing as targets):
                # old reduction="mean" had rel_neg ~0.95 and sum_err ~7.2!
                neg_ref = gw_ref[active_targets:]
                neg_act = gw_act[active_targets:]
                rel_neg = ((neg_act - neg_ref).norm() / neg_ref.norm()).item()
                cos_neg = torch.nn.functional.cosine_similarity(
                    neg_act.flatten(), neg_ref.flatten(), dim=0
                ).item()
                sum_err = (gw_act.sum(0) - gw_ref.sum(0)).norm().item()

                self.assertLess(rel_gh, 5e-3)
                self.assertLess(rel_gw, 5e-3)
                self.assertLess(rel_neg, 5e-3)
                self.assertGreater(cos_neg, 0.9999)
                self.assertLess(sum_err, 5e-2)


if __name__ == "__main__":
    unittest.main()
