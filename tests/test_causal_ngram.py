"""Extensive static, causality, and randomized fuzz tests for Causal N-Gram PLE."""
from __future__ import annotations

import math
import random
from types import SimpleNamespace
import unittest

import torch

from model import MiniPLE, MiniPLEConfig, TRACK_A_MAX_PARAMS, max_d_ff_under_cap
from muon import MuonAdamW
from ngram_embeddings import CausalNgramPLE, compute_causal_bigram_ids
from train import validate_resume_model_config


def _tiny_cfg(**overrides) -> MiniPLEConfig:
    base = dict(
        vocab_size=128,
        max_seq_len=32,
        n_layers=2,
        d_model=64,
        d_ff=128,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        local_window=8,
        attention_pattern="GL",
        ple_dim=8,
        attn_backend="sdpa",
        loss_backend="chunked",
        bos_token_id=127,
        ngram_buckets=64,
    )
    base.update(overrides)
    return MiniPLEConfig(**base)


class CausalNgramStaticTests(unittest.TestCase):
    def test_exact_track_a_parameter_counts_and_max_dff(self):
        base_v5 = MiniPLEConfig(d_ff=3696, use_x0_residual=True)
        with torch.device("meta"):
            p_base = MiniPLE(base_v5).num_parameters()
            p_replace = MiniPLE(
                MiniPLEConfig(d_ff=3696, use_x0_residual=True, ngram_mode="replace", ngram_buckets=32_768)
            ).num_parameters()
            p_hybrid = MiniPLE(
                MiniPLEConfig(d_ff=3696, use_x0_residual=True, ngram_mode="hybrid", ngram_buckets=32_768)
            ).num_parameters()

        self.assertEqual(p_base, 160_873_012)
        self.assertEqual(p_replace, p_base)
        self.assertEqual(p_hybrid, p_base)
        self.assertLessEqual(p_replace, TRACK_A_MAX_PARAMS)
        self.assertLessEqual(p_hybrid, TRACK_A_MAX_PARAMS)
        self.assertEqual(max_d_ff_under_cap(MiniPLEConfig(use_x0_residual=True, ngram_mode="replace")), 3696)
        self.assertEqual(max_d_ff_under_cap(MiniPLEConfig(use_x0_residual=True, ngram_mode="hybrid")), 3696)

    def test_config_validation_and_v2_checkpoint_backward_compatibility(self):
        with self.assertRaises(ValueError):
            MiniPLEConfig(ngram_mode="invalid").validate()
        with self.assertRaises(ValueError):
            MiniPLEConfig(ngram_buckets=0).validate()
        with self.assertRaises(ValueError):
            MiniPLEConfig(ngram_mode="hybrid", ple_dim=1).validate()
        with self.assertRaises(ValueError):
            MiniPLEConfig(ngram_mode="replace", bos_token_id=32_768).validate()

        # Stock v2 checkpoint dict without new keys must load cleanly with defaults.
        stock_dict = {
            "architecture_version": 2,
            "vocab_size": 128,
            "max_seq_len": 32,
            "n_layers": 2,
            "d_model": 64,
            "d_ff": 128,
            "n_heads": 4,
            "n_kv_heads": 2,
            "head_dim": 16,
            "local_window": 8,
            "attention_pattern": "GL",
            "ple_dim": 8,
        }
        cfg = MiniPLEConfig.from_checkpoint(stock_dict)
        self.assertEqual(cfg.ngram_mode, "none")
        self.assertEqual(cfg.ngram_buckets, 32_768)

    def test_muon_grouping_puts_ngram_embeddings_in_adamw(self):
        for mode in ("replace", "hybrid"):
            model = MiniPLE(_tiny_cfg(ngram_mode=mode))
            opt = MuonAdamW(
                model, lr=1e-3, muon_lr=1e-3, weight_decay=0.1, betas=(0.9, 0.95)
            )
            aux_names = set(opt.param_groups[1]["param_names"])
            self.assertIn("ngram_ple.ngram_embedding.weight", aux_names)
            if mode == "hybrid":
                self.assertIn("ngram_ple.unigram_embedding.weight", aux_names)

    def test_resume_guard_rejects_ngram_mismatch(self):
        cfg = _tiny_cfg(ngram_mode="hybrid", ngram_buckets=64)
        args = SimpleNamespace(
            d_ff=128,
            attention_sink=True,
            attn_gate="none",
            attn_gate_bias=False,
            value_residual=False,
            x0_residual=False,
            ngram_mode="replace",
            ngram_buckets=64,
            mtp_mode="none",
            mtp_hidden_dim=1280,
        )
        with self.assertRaises(ValueError):
            validate_resume_model_config(cfg, args)

    def test_strict_causality_under_future_perturbation(self):
        torch.manual_seed(1337)
        for mode in ("replace", "hybrid"):
            model = MiniPLE(_tiny_cfg(ngram_mode=mode, use_x0_residual=True)).eval()
            x = torch.randint(0, 128, (2, 16))
            x_pert = x.clone()
            split = 9
            x_pert[:, split:] = (x_pert[:, split:] + 13) % 128
            with torch.no_grad():
                logits = model(x, return_logits=True)["logits"]
                logits_pert = model(x_pert, return_logits=True)["logits"]
            prefix_diff = (logits[:, :split] - logits_pert[:, :split]).abs().max().item()
            self.assertEqual(prefix_diff, 0.0, f"Future leakage detected in ngram_mode={mode}")

    def test_incremental_bigram_ids_match_full_sequence(self):
        torch.manual_seed(42)
        x = torch.randint(0, 128, (3, 12))
        full = compute_causal_bigram_ids(x, num_buckets=64, bos_token_id=127)
        pieces = []
        prev = None
        for t in range(x.size(1)):
            step_ids = compute_causal_bigram_ids(
                x[:, t:t + 1], num_buckets=64, bos_token_id=127, prev_token_ids=prev
            )
            pieces.append(step_ids)
            prev = x[:, t:t + 1]
        inc = torch.cat(pieces, dim=1)
        self.assertTrue(torch.equal(full, inc))


class CausalNgramFuzzAndGpuTests(unittest.TestCase):
    def test_fuzz_30_random_cases_causality_and_gradients_cpu(self):
        rng = random.Random(2026)
        torch.manual_seed(2026)
        for case in range(30):
            mode = rng.choice(["replace", "hybrid"])
            B = rng.choice([1, 2])
            T = rng.choice([4, 8, 12])
            V = rng.choice([32, 64, 128])
            buckets = rng.choice([16, 37, 64, 100])
            ple_dim = rng.choice([4, 6, 8])
            bos = V - 1

            cfg = _tiny_cfg(
                vocab_size=V,
                max_seq_len=max(16, T),
                ple_dim=ple_dim,
                ngram_mode=mode,
                ngram_buckets=buckets,
                bos_token_id=bos,
                use_x0_residual=rng.choice([False, True]),
            )
            model = MiniPLE(cfg)
            x = torch.randint(0, V, (B, T))
            y = torch.randint(0, V, (B, T))

            # Forward + backward finiteness and gradient flow into ngram table.
            loss = model(x, y)
            self.assertTrue(torch.isfinite(loss).item(), f"Non-finite loss in fuzz case {case}")
            loss.backward()
            ng_grad = model.ngram_ple.ngram_embedding.weight.grad
            self.assertIsNotNone(ng_grad)
            self.assertTrue(torch.isfinite(ng_grad).all())
            self.assertGreater(ng_grad.abs().sum().item(), 0.0)

            # Causality check at random cut point.
            model.eval()
            cut = rng.randint(1, T - 1)
            x2 = x.clone()
            x2[:, cut:] = (x2[:, cut:] + 1) % V
            with torch.no_grad():
                l1 = model(x, return_logits=True)["logits"]
                l2 = model(x2, return_logits=True)["logits"]
            self.assertEqual(
                (l1[:, :cut] - l2[:, :cut]).abs().max().item(),
                0.0,
                f"Causality broken in fuzz case {case}",
            )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_hash_determinism_compile_ckpt_and_descent(self):
        device = torch.device("cuda")
        dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
        torch.manual_seed(1337)

        # Bit-exact hash determinism CPU == CUDA.
        x_cpu = torch.randint(0, 32_768, (4, 64), dtype=torch.long)
        h_cpu = compute_causal_bigram_ids(x_cpu, num_buckets=32_768)
        h_gpu = compute_causal_bigram_ids(x_cpu.to(device), num_buckets=32_768).cpu()
        self.assertTrue(torch.equal(h_cpu, h_gpu))

        for mode in ("replace", "hybrid"):
            cfg = _tiny_cfg(
                ngram_mode=mode,
                use_x0_residual=True,
                attn_backend="auto",
                loss_backend="auto",
            )
            model = MiniPLE(cfg).to(device)
            opt = MuonAdamW(
                model, lr=1.2e-3, muon_lr=1.6e-3, weight_decay=0.1, betas=(0.9, 0.95)
            )
            scaler = torch.amp.GradScaler("cuda", enabled=(dtype == torch.float16))
            x = torch.randint(0, cfg.vocab_size, (4, 32), device=device)
            y = torch.randint(0, cfg.vocab_size, (4, 32), device=device)

            # Gradient checkpointing (mlp mode) equivalence.
            model.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
                ref_loss = model(x, y).float().item()
            model.train()
            model.cfg.gradient_checkpointing = True
            model.cfg.grad_ckpt_mode = "mlp"
            model.cfg.grad_ckpt_layers = 1
            with torch.autocast("cuda", dtype=dtype):
                ckpt_loss = model(x, y).float().item()
            self.assertAlmostEqual(ref_loss, ckpt_loss, places=3)

            # Compiled multi-step descent.
            compiled = torch.compile(model, mode="default")
            losses = []
            for _ in range(8):
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=dtype):
                    loss = compiled(x, y)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                losses.append(float(loss.item()))
            self.assertTrue(all(math.isfinite(v) for v in losses))
            self.assertLess(losses[-1], losses[0] - 0.3, f"Loss did not descend ({mode}): {losses}")


if __name__ == "__main__":
    unittest.main()
