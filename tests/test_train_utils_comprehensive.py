"""Comprehensive unit and branch-coverage tests for train.py utilities and loaders."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from model import MiniPLE, MiniPLEConfig
from muon import MuonAdamW
from sampled_softmax import CandidateBuilder
from train import (
    DecayMixtureLoader,
    MemmapTokenLoader,
    all_loader_states,
    autocast_context,
    choose_device,
    choose_dtype,
    evaluate,
    log_metrics,
    restore_loader_states,
    save_checkpoint,
    wsd_lr,
)


def _write_tokens(path: Path, count: int, offset: int = 0) -> None:
    arr = ((np.arange(count, dtype=np.int64) + offset) % 1000).astype(np.uint16)
    arr.tofile(path)


def _tiny_model() -> MiniPLE:
    cfg = MiniPLEConfig(
        vocab_size=1024, max_seq_len=32, n_layers=2, d_model=32, d_ff=64,
        n_heads=4, n_kv_heads=2, head_dim=8, local_window=8,
        attention_pattern="GL", ple_dim=8, attn_backend="sdpa", loss_backend="chunked",
    )
    return MiniPLE(cfg)


class TrainScheduleAndDeviceTests(unittest.TestCase):
    def test_wsd_lr_warmup_stable_decay_and_edges(self):
        # Warmup ramps linearly to base_lr
        self.assertGreater(wsd_lr(0, total_steps=100, stage1_steps=70, base_lr=1.0, warmup_steps=10), 0.0)
        self.assertAlmostEqual(wsd_lr(9, total_steps=100, stage1_steps=70, base_lr=1.0, warmup_steps=10), 1.0)
        # Stable plateau holds base_lr
        self.assertAlmostEqual(wsd_lr(10, total_steps=100, stage1_steps=70, base_lr=1.0, warmup_steps=10), 1.0)
        self.assertAlmostEqual(wsd_lr(69, total_steps=100, stage1_steps=70, base_lr=1.0, warmup_steps=10), 1.0)
        # Decay decreases monotonically toward 0
        d_start = wsd_lr(70, total_steps=100, stage1_steps=70, base_lr=1.0, warmup_steps=10)
        d_mid = wsd_lr(85, total_steps=100, stage1_steps=70, base_lr=1.0, warmup_steps=10)
        d_end = wsd_lr(99, total_steps=100, stage1_steps=70, base_lr=1.0, warmup_steps=10)
        self.assertGreaterEqual(1.0, d_start)
        self.assertGreater(d_start, d_mid)
        self.assertGreater(d_mid, d_end)
        self.assertGreaterEqual(d_end, 0.0)
        # Zero warmup clamped to 1 step -> starts at base_lr
        self.assertAlmostEqual(wsd_lr(0, total_steps=100, stage1_steps=70, base_lr=0.5, warmup_steps=0), 0.5)

    def test_choose_device_dtype_and_autocast_branches(self):
        self.assertEqual(choose_device("cpu"), torch.device("cpu"))
        dev_auto = choose_device("auto")
        self.assertIn(dev_auto.type, {"cuda", "mps", "cpu"})

        cpu = torch.device("cpu")
        self.assertEqual(choose_dtype("fp32", cpu), torch.float32)
        self.assertEqual(choose_dtype("fp16", cpu), torch.float16)
        self.assertEqual(choose_dtype("bf16", cpu), torch.bfloat16)
        self.assertEqual(choose_dtype("auto", cpu), torch.float32)

        with autocast_context(cpu, torch.float32):
            pass
        if torch.cuda.is_available():
            cuda = torch.device("cuda")
            self.assertIn(choose_dtype("auto", cuda), {torch.bfloat16, torch.float16})
            with autocast_context(cuda, torch.float16):
                pass


class DataLoaderTests(unittest.TestCase):
    def test_memmap_loader_alignment_override_wrap_and_resume(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "stream.bin"
            _write_tokens(p, count=100)  # enough for 3 batches of 2x16 = 32 tokens + 1

            # File too short raises ValueError
            short_p = Path(td) / "short.bin"
            _write_tokens(short_p, count=10)
            with self.assertRaises(ValueError):
                MemmapTokenLoader(short_p, batch_size=2, seq_len=16, device=torch.device("cpu"), seed=1)

            loader = MemmapTokenLoader(p, batch_size=2, seq_len=16, device=torch.device("cpu"), seed=1337)
            x, y, cpu_tgt = loader.next_batch(return_cpu_targets=True)
            self.assertEqual(x.shape, (2, 16))
            self.assertEqual(y.shape, (2, 16))
            # Verify shifted-by-1 target alignment across the entire packed stream
            self.assertTrue(torch.equal(x.reshape(-1)[1:], y.reshape(-1)[:-1]))
            self.assertEqual(int(y[1, -1].item()), 32)
            self.assertTrue(np.array_equal(cpu_tgt, y.reshape(-1).numpy()))

            # Invalid batch_size override
            with self.assertRaises(ValueError):
                loader.next_batch(batch_size=0)
            with self.assertRaises(ValueError):
                loader.next_batch(batch_size=3)

            # Valid smaller batch_size override
            xs, ys = loader.next_batch(batch_size=1)
            self.assertEqual(xs.shape, (1, 16))

            # State save/restore determinism (including wrap-around)
            st = copy.deepcopy(loader.state_dict())
            loader2 = MemmapTokenLoader(p, batch_size=2, seq_len=16, device=torch.device("cpu"), seed=999)
            loader2.load_state_dict(st)
            for _ in range(5):  # triggers wrap-around
                x1, y1 = loader.next_batch()
                x2, y2 = loader2.next_batch()
                self.assertTrue(torch.equal(x1, x2))
                self.assertTrue(torch.equal(y1, y2))

            loader.reset(0)
            self.assertEqual(loader.pos, 0)

    def test_decay_mixture_loader_patterns_and_resume(self):
        with tempfile.TemporaryDirectory() as td:
            p_l2, p_qa, p_st = Path(td) / "l2.bin", Path(td) / "qa.bin", Path(td) / "st.bin"
            # Distinct offsets so each source produces unmistakable token ranges
            np.full(500, 10, dtype=np.uint16).tofile(p_l2)
            np.full(500, 20, dtype=np.uint16).tofile(p_qa)
            np.full(500, 30, dtype=np.uint16).tofile(p_st)

            dev = torch.device("cpu")
            mix = DecayMixtureLoader(
                MemmapTokenLoader(p_l2, 2, 8, dev, 1),
                MemmapTokenLoader(p_qa, 2, 8, dev, 2),
                MemmapTokenLoader(p_st, 2, 8, dev, 3),
            )
            # Stable pattern: ("l2", "l2", "l2", "qa", "l2", "l2", "l2", "style")
            seen_stable = [int(mix.next_batch()[0][0, 0].item()) for _ in range(8)]
            self.assertEqual(seen_stable, [10, 10, 10, 20, 10, 10, 10, 30])

            # Cooldown pattern: ("l2", "l2", "qa", "style")
            mix.set_pattern(DecayMixtureLoader.cooldown_pattern)
            self.assertEqual(mix.index, 0)
            seen_cool = [int(mix.next_batch()[0][0, 0].item()) for _ in range(4)]
            self.assertEqual(seen_cool, [10, 10, 20, 30])

            # Calling set_pattern with the SAME pattern does not reset index
            idx_before = mix.index
            mix.set_pattern(DecayMixtureLoader.cooldown_pattern)
            self.assertEqual(mix.index, idx_before)

            # Invalid pattern in load_state_dict raises ValueError
            bad_state = mix.state_dict()
            bad_state["pattern"] = ("l2", "unknown")
            with self.assertRaises(ValueError):
                mix.load_state_dict(bad_state)


class CheckpointAndEvaluateTests(unittest.TestCase):
    def test_evaluate_invariance_and_error_branches(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "val.bin"
            _write_tokens(p, count=300)
            dev = torch.device("cpu")
            model = _tiny_model().train()

            l1 = MemmapTokenLoader(p, batch_size=2, seq_len=16, device=dev, seed=1)
            l2 = MemmapTokenLoader(p, batch_size=5, seq_len=16, device=dev, seed=1)

            loss1 = evaluate(model, l1, sequences=7, device=dev, dtype=torch.float32)
            loss2 = evaluate(model, l2, sequences=7, device=dev, dtype=torch.float32)
            self.assertAlmostEqual(loss1, loss2, places=5)
            # Restores training mode and loader pos
            self.assertTrue(model.training)
            self.assertEqual(l1.pos, 0)

            with self.assertRaises(ValueError):
                evaluate(model, l1, sequences=0, device=dev, dtype=torch.float32)
            with self.assertRaises(ValueError):
                evaluate(model, l1, sequences=100, device=dev, dtype=torch.float32)

    def test_full_checkpoint_save_and_resume_equivalence(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            p = td_path / "train.bin"
            _write_tokens(p, count=4000)
            dev = torch.device("cpu")

            torch.manual_seed(1337)
            m_full = _tiny_model()
            m_res = _tiny_model()
            m_res.load_state_dict(m_full.state_dict())

            opt_full = MuonAdamW(m_full, lr=6e-4, muon_lr=8e-4, weight_decay=0.1, betas=(0.9, 0.95))
            opt_res = MuonAdamW(m_res, lr=6e-4, muon_lr=8e-4, weight_decay=0.1, betas=(0.9, 0.95))
            scaler_full = torch.amp.GradScaler("cpu", enabled=False)
            scaler_res = torch.amp.GradScaler("cpu", enabled=False)

            ld_full = MemmapTokenLoader(p, batch_size=2, seq_len=16, device=dev, seed=1337)
            ld_res = MemmapTokenLoader(p, batch_size=2, seq_len=16, device=dev, seed=1337)
            cb_full = CandidateBuilder(1024, candidate_counts=(64, 128), negative_stride=17)
            cb_res = CandidateBuilder(1024, candidate_counts=(64, 128), negative_stride=17)

            # 4 uninterrupted steps
            for _ in range(4):
                x, y, ct = ld_full.next_batch(return_cpu_targets=True)
                cand_np, tgt_np, _ = cb_full.build(128, ct)
                opt_full.zero_grad(set_to_none=True)
                loss = m_full(x, y, sampled_candidates=torch.from_numpy(cand_np),
                              sampled_targets=torch.from_numpy(tgt_np))
                loss.backward()
                opt_full.step()

            # 2 steps + save_checkpoint + reload + 2 steps
            for _ in range(2):
                x, y, ct = ld_res.next_batch(return_cpu_targets=True)
                cand_np, tgt_np, _ = cb_res.build(128, ct)
                opt_res.zero_grad(set_to_none=True)
                loss = m_res(x, y, sampled_candidates=torch.from_numpy(cand_np),
                             sampled_targets=torch.from_numpy(tgt_np))
                loss.backward()
                opt_res.step()

            ckpt_path = td_path / "latest.pt"
            mix_dummy = DecayMixtureLoader(ld_res, ld_res, ld_res)
            states = all_loader_states(ld_res, mix_dummy, ld_res, ld_res, sampled_builder=cb_res)
            save_checkpoint(
                ckpt_path, m_res, opt_res, step=2, loader_states=states,
                args=argparse.Namespace(seed=1337), schedule={"total_steps": 4}, scaler=scaler_res,
            )

            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            m_res2 = _tiny_model()
            m_res2.load_state_dict(ckpt["model"])
            opt_res2 = MuonAdamW(m_res2, lr=6e-4, muon_lr=8e-4, weight_decay=0.1, betas=(0.9, 0.95))
            opt_res2.load_state_dict(ckpt["optimizer"])
            ld_res2 = MemmapTokenLoader(p, batch_size=2, seq_len=16, device=dev, seed=999)
            mix_dummy2 = DecayMixtureLoader(ld_res2, ld_res2, ld_res2)
            cb_res2 = CandidateBuilder(1024, candidate_counts=(64, 128), negative_stride=17)
            restore_loader_states(ckpt["loader_states"], ld_res2, mix_dummy2, ld_res2, ld_res2, sampled_builder=cb_res2)

            for _ in range(2):
                x, y, ct = ld_res2.next_batch(return_cpu_targets=True)
                cand_np, tgt_np, _ = cb_res2.build(128, ct)
                opt_res2.zero_grad(set_to_none=True)
                loss = m_res2(x, y, sampled_candidates=torch.from_numpy(cand_np),
                              sampled_targets=torch.from_numpy(tgt_np))
                loss.backward()
                opt_res2.step()

            for (n1, p1), (n2, p2) in zip(m_full.named_parameters(), m_res2.named_parameters()):
                self.assertTrue(torch.allclose(p1, p2, atol=1e-6), f"Mismatch on {n1}")

            # Verify log_metrics writes valid JSONL
            log_metrics(td_path, "train", step=4, loss=1.23)
            rec = json.loads((td_path / "metrics.jsonl").read_text().strip())
            self.assertEqual(rec["event"], "train")
            self.assertEqual(rec["step"], 4)


if __name__ == "__main__":
    unittest.main()
