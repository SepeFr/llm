"""Comprehensive unit + randomized property/fuzz tests for Experiment 4:
  - PLE-to-backbone reallocation (--ple-dim, --d-model, --n-layers, --n-heads, --n-kv-heads, --attention-pattern)
  - SwiGLU MLP (--mlp-type swiglu) with zero-init fc2, causality, gradient checkpointing equivalence, and Muon routing
  - Exact Track A parameter cap calculation (max_d_ff_under_cap) across randomized architectures
  - Checkpoint save/load roundtrip, legacy backward compatibility, and resume mismatch guards
"""

from __future__ import annotations

import pathlib
import random
import tempfile
import types
import unittest

import torch

from model import (
    MiniPLE,
    MiniPLEConfig,
    ReLU2MLP,
    SwiGLUMLP,
    TRACK_A_MAX_PARAMS,
    default_attention_pattern,
    max_d_ff_under_cap,
)
from muon import MuonAdamW
from train import validate_resume_model_config


def _tiny_cfg(**overrides) -> MiniPLEConfig:
    n_layers = overrides.get("n_layers", 4)
    base = dict(
        vocab_size=256,
        max_seq_len=32,
        n_layers=n_layers,
        d_model=64,
        d_ff=128,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        local_window=8,
        attention_pattern=default_attention_pattern(n_layers),
        ple_dim=16,
        attn_backend="sdpa",
        loss_backend="chunked",
    )
    base.update(overrides)
    return MiniPLEConfig(**base)


class TestExp4Features(unittest.TestCase):
    # ------------------------------------------------------------------
    # 1. Attention pattern generator (exhaustive + invalid inputs)
    # ------------------------------------------------------------------
    def test_default_attention_pattern_exhaustive_and_invalid(self) -> None:
        self.assertEqual(default_attention_pattern(18), "GGLLLGLLLGLLLGLLLG")
        for n in range(1, 65):
            pat = default_attention_pattern(n)
            self.assertEqual(len(pat), n)
            self.assertTrue(set(pat) <= {"L", "G"})
            self.assertEqual(pat[0], "G")
            self.assertEqual(pat[-1], "G")
            if n >= 2:
                self.assertEqual(pat[1], "G")
        for bad in (0, -1, -18):
            with self.assertRaises(ValueError):
                default_attention_pattern(bad)

    # ------------------------------------------------------------------
    # 2. SwiGLU forward/backward, zero-init, Muon 2D routing, grad-ckpt
    # ------------------------------------------------------------------
    def test_swiglu_forward_backward_zero_init_and_muon_routing(self) -> None:
        torch.manual_seed(0)
        cfg = _tiny_cfg(mlp_type="swiglu", use_x0_residual=True)
        model = MiniPLE(cfg)
        for block in model.blocks:
            self.assertIsInstance(block.mlp, SwiGLUMLP)
            self.assertEqual(float(block.mlp.fc2.weight.detach().abs().max()), 0.0)

        opt = MuonAdamW(model, lr=1e-3, muon_lr=1e-3, weight_decay=0.1, betas=(0.9, 0.95))
        muon_names = set()
        adam_names = set()
        for group in opt.param_groups:
            if group["kind"] == "muon":
                muon_names.update(group["param_names"])
            else:
                adam_names.update(group["param_names"])
        for i in range(cfg.n_layers):
            self.assertIn(f"blocks.{i}.mlp.fc1.weight", muon_names)
            self.assertIn(f"blocks.{i}.mlp.fc_up.weight", muon_names)
            self.assertIn(f"blocks.{i}.mlp.fc2.weight", muon_names)
            self.assertIn(f"blocks.{i}.mlp.norm.weight", adam_names)
            self.assertIn(f"blocks.{i}.x_resid_scale", adam_names)
            self.assertIn(f"blocks.{i}.x0_resid_scale", adam_names)

        x = torch.randint(0, cfg.vocab_size, (2, 16))
        y = torch.randint(0, cfg.vocab_size, (2, 16))
        out = model(x, targets=y)
        loss = out["loss"] if isinstance(out, dict) else out
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for block in model.blocks:
            self.assertIsNotNone(block.mlp.fc2.weight.grad)
            self.assertTrue(torch.isfinite(block.mlp.fc2.weight.grad).all())
        opt.step()

    def test_grad_checkpointing_mlp_and_block_equivalence_for_swiglu(self) -> None:
        torch.manual_seed(42)
        base_cfg = _tiny_cfg(mlp_type="swiglu", ple_dim=8, use_x0_residual=True)
        m_ref = MiniPLE(base_cfg)
        with torch.no_grad():
            for block in m_ref.blocks:
                block.mlp.fc2.weight.normal_(0.0, 0.02)

        x = torch.randint(0, base_cfg.vocab_size, (2, 16))
        y = torch.randint(0, base_cfg.vocab_size, (2, 16))
        loss_ref = m_ref(x, targets=y)
        loss_ref.backward()

        for ckpt_mode in ("mlp", "block"):
            ckpt_cfg = _tiny_cfg(
                mlp_type="swiglu",
                ple_dim=8,
                use_x0_residual=True,
                gradient_checkpointing=True,
                grad_ckpt_mode=ckpt_mode,
                grad_ckpt_layers=2,
            )
            m_ckpt = MiniPLE(ckpt_cfg)
            m_ckpt.load_state_dict(m_ref.state_dict())
            loss_ckpt = m_ckpt(x, targets=y)
            loss_ckpt.backward()
            self.assertTrue(torch.allclose(loss_ref.detach(), loss_ckpt.detach(), atol=1e-6))
            for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_ckpt.named_parameters()):
                self.assertEqual(n1, n2)
                self.assertTrue(torch.allclose(p1.grad, p2.grad, atol=1e-5), f"Grad mismatch in {n1} ({ckpt_mode})")

    # ------------------------------------------------------------------
    # 3. Randomized FUZZ testing of architecture configs & causality
    # ------------------------------------------------------------------
    def test_fuzz_random_architectures_forward_backward_and_causality(self) -> None:
        rng = random.Random(1337)
        torch.manual_seed(1337)
        for trial in range(15):
            n_layers = rng.choice([2, 3, 4, 5])
            d_model = rng.choice([64, 96, 128])
            head_dim = 16
            max_heads = d_model // head_dim
            valid_heads = [h for h in (2, 4, 6, 8) if h <= max_heads]
            n_heads = rng.choice(valid_heads)
            valid_kv = [kv for kv in (1, 2, 4) if kv <= n_heads and n_heads % kv == 0]
            n_kv_heads = rng.choice(valid_kv)
            ple_dim = rng.choice([4, 8, 16, 32])
            d_ff = rng.choice([64, 96, 128, 160])
            mlp_type = rng.choice(["relu2", "swiglu"])
            use_x0 = rng.choice([False, True])
            use_sink = rng.choice([False, True])

            cfg = _tiny_cfg(
                n_layers=n_layers,
                d_model=d_model,
                d_ff=d_ff,
                n_heads=n_heads,
                n_kv_heads=n_kv_heads,
                head_dim=head_dim,
                ple_dim=ple_dim,
                mlp_type=mlp_type,
                use_x0_residual=use_x0,
                use_attention_sink=use_sink,
            )
            model = MiniPLE(cfg)
            expected_cls = SwiGLUMLP if mlp_type == "swiglu" else ReLU2MLP
            self.assertIsInstance(model.blocks[0].mlp, expected_cls)

            # Perturb fc2 away from zero so MLP actively contributes to causality test
            with torch.no_grad():
                for block in model.blocks:
                    block.mlp.fc2.weight.normal_(0.0, 0.02)

            # Train step finiteness
            x = torch.randint(0, cfg.vocab_size, (2, 16))
            y = torch.randint(0, cfg.vocab_size, (2, 16))
            loss = model(x, targets=y)
            self.assertTrue(torch.isfinite(loss), f"Non-finite loss on fuzz trial {trial}")
            loss.backward()
            for name, p in model.named_parameters():
                if p.grad is not None:
                    self.assertTrue(torch.isfinite(p.grad).all(), f"Non-finite grad {name} on trial {trial}")

            # Strict causality check: mutating tokens [cut:] must not affect logits [:cut]
            model.eval()
            cut = rng.randint(4, 12)
            x1 = torch.randint(0, cfg.vocab_size, (1, 16))
            x2 = x1.clone()
            x2[0, cut:] = (x2[0, cut:] + 1) % cfg.vocab_size
            with torch.no_grad():
                l1 = model(x1)["logits"]
                l2 = model(x2)["logits"]
            self.assertTrue(
                torch.allclose(l1[:, :cut], l2[:, :cut], atol=1e-5),
                f"Causality violation on trial {trial} (mlp={mlp_type}, ple={ple_dim}, L={n_layers})",
            )

    # ------------------------------------------------------------------
    # 4. Exact Track A parameter cap + FUZZ over max_d_ff_under_cap
    # ------------------------------------------------------------------
    def test_exact_exp4_parameter_counts_and_isoparam_swiglu(self) -> None:
        with torch.device("meta"):
            p_v5 = MiniPLE(MiniPLEConfig(d_ff=3696, use_x0_residual=True, mlp_type="relu2")).num_parameters()
            p_swiglu_iso = MiniPLE(MiniPLEConfig(d_ff=2464, use_x0_residual=True, mlp_type="swiglu")).num_parameters()
            p_ple32 = MiniPLE(MiniPLEConfig(ple_dim=32, d_ff=4560, use_x0_residual=True, mlp_type="relu2")).num_parameters()
            p_ple32_swiglu = MiniPLE(MiniPLEConfig(ple_dim=32, d_ff=3040, use_x0_residual=True, mlp_type="swiglu")).num_parameters()
        self.assertEqual(p_v5, 160_873_012)
        self.assertEqual(p_swiglu_iso, p_v5)  # Exact single-parameter parity!
        self.assertEqual(p_ple32, 160_798_708)
        self.assertEqual(p_ple32_swiglu, p_ple32)  # Exact single-parameter parity!

    def test_fuzz_max_d_ff_under_cap(self) -> None:
        rng = random.Random(2026)
        for _ in range(20):
            n_layers = rng.choice([12, 16, 18, 22, 24])
            d_model = rng.choice([512, 640, 768])
            ple_dim = rng.choice([16, 32, 64])
            mlp_type = rng.choice(["relu2", "swiglu"])
            align = rng.choice([16, 32, 64])
            n_heads = 8 if d_model <= 640 else 12
            n_kv_heads = 2 if n_heads == 8 else 4
            cfg = MiniPLEConfig(
                n_layers=n_layers,
                d_model=d_model,
                n_heads=n_heads,
                n_kv_heads=n_kv_heads,
                attention_pattern=default_attention_pattern(n_layers),
                ple_dim=ple_dim,
                mlp_type=mlp_type,
                use_x0_residual=rng.choice([False, True]),
            )
            best_dff = max_d_ff_under_cap(cfg, max_params=TRACK_A_MAX_PARAMS, align=align)
            self.assertEqual(best_dff % align, 0)
            with torch.device("meta"):
                p_ok = MiniPLE(MiniPLEConfig(**{**cfg.__dict__, "d_ff": best_dff})).num_parameters()
                p_over = MiniPLE(MiniPLEConfig(**{**cfg.__dict__, "d_ff": best_dff + align})).num_parameters()
            self.assertLessEqual(p_ok, TRACK_A_MAX_PARAMS)
            self.assertGreater(p_over, TRACK_A_MAX_PARAMS)

    # ------------------------------------------------------------------
    # 5. Checkpoint roundtrip, backward compatibility & resume guards
    # ------------------------------------------------------------------
    def test_checkpoint_save_load_roundtrip_and_legacy_compat(self) -> None:
        torch.manual_seed(99)
        cfg = _tiny_cfg(n_layers=3, ple_dim=8, mlp_type="swiglu", use_x0_residual=True)
        m1 = MiniPLE(cfg).eval()
        with torch.no_grad():
            for b in m1.blocks:
                b.mlp.fc2.weight.normal_(0.0, 0.02)

        with tempfile.TemporaryDirectory() as td:
            ckpt_path = pathlib.Path(td) / "ckpt.pt"
            torch.save({"model_config": cfg.__dict__, "model": m1.state_dict()}, ckpt_path)
            loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            cfg2 = MiniPLEConfig.from_checkpoint(loaded["model_config"])
            m2 = MiniPLE(cfg2).eval()
            m2.load_state_dict(loaded["model"])

        x = torch.randint(0, cfg.vocab_size, (2, 12))
        with torch.no_grad():
            self.assertTrue(torch.equal(m1(x)["logits"], m2(x)["logits"]))

        # Legacy checkpoint without mlp_type defaults cleanly to relu2
        legacy_dict = MiniPLEConfig().__dict__.copy()
        legacy_dict.pop("mlp_type")
        legacy_cfg = MiniPLEConfig.from_checkpoint(legacy_dict)
        self.assertEqual(legacy_cfg.mlp_type, "relu2")

    def test_validate_resume_guards_full_and_partial_legacy_args(self) -> None:
        # 1. Partial legacy SimpleNamespace (missing n_layers/d_model/ple_dim/mlp_type) must NOT false-fail
        tiny_cfg = _tiny_cfg(n_layers=2, d_model=64, d_ff=128)
        legacy_args = types.SimpleNamespace(
            d_ff=128,
            attention_sink=True,
            attn_gate="none",
            attn_gate_bias=False,
            value_residual=False,
            x0_residual=False,
        )
        validate_resume_model_config(tiny_cfg, legacy_args)

        # 2. Full CLI namespace must reject any single architectural mismatch
        cfg = MiniPLEConfig(ple_dim=32, mlp_type="swiglu", d_ff=2560, use_x0_residual=True)
        full_args = types.SimpleNamespace(
            n_layers=18,
            d_model=640,
            d_ff=2560,
            n_heads=8,
            n_kv_heads=2,
            attention_pattern="",
            ple_dim=32,
            mlp_type="swiglu",
            attention_sink=True,
            attn_gate="none",
            attn_gate_bias=False,
            value_residual=False,
            x0_residual=True,
            ngram_mode="none",
            ngram_buckets=32_768,
            mtp_mode="none",
            mtp_hidden_dim=1280,
        )
        validate_resume_model_config(cfg, full_args)
        for field, bad_val in (
            ("ple_dim", 64),
            ("mlp_type", "relu2"),
            ("d_model", 768),
            ("n_layers", 22),
            ("n_heads", 10),
            ("n_kv_heads", 4),
            ("attention_pattern", "G" * 18),
        ):
            bad_args = types.SimpleNamespace(**{**full_args.__dict__, field: bad_val})
            with self.assertRaises(ValueError, msg=f"Failed to reject mismatch on {field}"):
                validate_resume_model_config(cfg, bad_args)

if __name__ == "__main__":
    unittest.main()
