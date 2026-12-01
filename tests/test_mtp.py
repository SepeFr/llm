"""Extensive static, FP64 gradient-identity, and fuzz tests for Hard-MTP and Soft-MTP."""
from __future__ import annotations

import math
import random
from types import SimpleNamespace
import unittest

import torch
import torch.nn.functional as F

from model import MiniPLE, MiniPLEConfig, TRACK_A_MAX_PARAMS, max_d_ff_under_cap
from mtp import MTPProjectionHead, soft_mtp_route
from muon import MuonAdamW
from sampled_softmax import CandidateBuilder
from train import validate_resume_model_config


def _tiny_cfg(**overrides) -> MiniPLEConfig:
    base = dict(
        vocab_size=96,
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
        bos_token_id=95,
        mtp_hidden_dim=128,
    )
    base.update(overrides)
    return MiniPLEConfig(**base)


class MTPStaticAndMathTests(unittest.TestCase):
    def test_exact_track_a_parameter_counts_and_hard_soft_parity(self):
        cfg_hard = MiniPLEConfig(use_x0_residual=True, mtp_mode="hard", mtp_hidden_dim=1280)
        cfg_soft = MiniPLEConfig(use_x0_residual=True, mtp_mode="soft", mtp_hidden_dim=1280)
        dff_hard = max_d_ff_under_cap(cfg_hard, max_params=TRACK_A_MAX_PARAMS, align=16)
        dff_soft = max_d_ff_under_cap(cfg_soft, max_params=TRACK_A_MAX_PARAMS, align=16)
        self.assertEqual(dff_hard, 3632)
        self.assertEqual(dff_soft, 3632)

        cfg_hard.d_ff = dff_hard
        cfg_soft.d_ff = dff_soft
        with torch.device("meta"):
            mh = MiniPLE(cfg_hard)
            ms = MiniPLE(cfg_soft)
            bh = mh.parameter_breakdown()
            bs = ms.parameter_breakdown()

        self.assertEqual(bh, bs)
        self.assertEqual(bh["total"], 161_038_132)
        self.assertEqual(bh["auxiliary"], 1_639_680)
        self.assertEqual(bh["deployed"], 159_398_452)
        self.assertLessEqual(bh["total"], TRACK_A_MAX_PARAMS)

    def test_config_validation_and_resume_guards(self):
        with self.assertRaises(ValueError):
            MiniPLEConfig(mtp_mode="invalid").validate()
        with self.assertRaises(ValueError):
            MiniPLEConfig(mtp_weight=-0.1).validate()
        with self.assertRaises(ValueError):
            MiniPLEConfig(mtp_soft_alpha=1.5).validate()
        with self.assertRaises(ValueError):
            MiniPLEConfig(mtp_hidden_dim=0).validate()

        cfg = _tiny_cfg(mtp_mode="soft")
        args = SimpleNamespace(
            d_ff=128,
            attention_sink=True,
            attn_gate="none",
            attn_gate_bias=False,
            value_residual=False,
            x0_residual=False,
            ngram_mode="none",
            ngram_buckets=32_768,
            mtp_mode="hard",
            mtp_hidden_dim=128,
        )
        with self.assertRaises(ValueError):
            validate_resume_model_config(cfg, args)

    def test_muon_grouping_includes_mtp_projection_matrices(self):
        model = MiniPLE(_tiny_cfg(mtp_mode="soft"))
        opt = MuonAdamW(model, lr=1e-3, muon_lr=1e-3, weight_decay=0.1, betas=(0.9, 0.95))
        muon_names = set(opt.param_groups[0]["param_names"])
        aux_names = set(opt.param_groups[1]["param_names"])
        self.assertIn("mtp_head.fc1.weight", muon_names)
        self.assertIn("mtp_head.fc2.weight", muon_names)
        self.assertIn("mtp_head.norm1.weight", aux_names)
        self.assertIn("mtp_head.out_norm.weight", aux_names)

    def test_eval_mode_uses_pure_ntp_only_and_is_causal(self):
        torch.manual_seed(1337)
        model = MiniPLE(_tiny_cfg(mtp_mode="soft", mtp_weight=0.5))
        x = torch.randint(0, 96, (2, 12))
        y = torch.randint(0, 96, (2, 12))

        model.eval()
        with torch.no_grad():
            eval_loss = model(x, y)
            out_dict = model(x, y, return_logits=True)
            explicit_ntp = F.cross_entropy(
                out_dict["logits"].reshape(-1, 96).float(), y.reshape(-1)
            )
        self.assertAlmostEqual(eval_loss.item(), explicit_ntp.item(), places=5)

        # Causality: changing future tokens cannot affect earlier logits.
        x2 = x.clone()
        x2[:, 6:] = (x2[:, 6:] + 7) % 96
        with torch.no_grad():
            l1 = model(x, return_logits=True)["logits"]
            l2 = model(x2, return_logits=True)["logits"]
        self.assertEqual((l1[:, :6] - l2[:, :6]).abs().max().item(), 0.0)

    def test_fp64_soft_mtp_exact_gradient_identity_against_explicit_kl(self):
        """Verify Soft-MTP straight-through routing equals explicit (1-a)CE + a*KL(sg(p_T)||p_S) to FP64 precision."""
        torch.manual_seed(2026)
        B, T, D, V = 3, 9, 24, 48
        lam = 0.3
        alpha = 0.65

        W = torch.randn(V, D, dtype=torch.float64)
        h_backbone = torch.randn(B, T, D, dtype=torch.float64)
        y = torch.randint(0, V, (B, T))
        mtp_head = MTPProjectionHead(D, hidden_dim=32).double()

        # Path 1: Explicit reference: L_ntp + lam * [ (1-alpha)*CE(z_mtp, y_{t+1}) + alpha*KL(sg(p_T) || p_S) ]
        h1 = h_backbone.clone().requires_grad_(True)
        head1 = MTPProjectionHead(D, hidden_dim=32).double()
        head1.load_state_dict(mtp_head.state_dict())

        z_ntp_1 = F.linear(h1, W)
        loss_ntp_1 = F.cross_entropy(z_ntp_1.reshape(-1, V), y.reshape(-1))

        h_mtp_1 = head1(h1[:, :-1, :])
        z_mtp_1 = F.linear(h_mtp_1, W)
        y_mtp = y[:, 1:]
        ce_mtp_1 = F.cross_entropy(z_mtp_1.reshape(-1, V), y_mtp.reshape(-1))
        p_teacher = F.softmax(z_ntp_1[:, 1:, :].detach(), dim=-1)
        log_p_student = F.log_softmax(z_mtp_1, dim=-1)
        # KL(p_T || p_S) = sum_v p_T * (log p_T - log p_S); gradient wrt z_mtp is identical to -sum p_T log p_S.
        kl_1 = F.kl_div(
            log_p_student.reshape(-1, V),
            p_teacher.reshape(-1, V),
            reduction="batchmean",
            log_target=False,
        )
        total_1 = loss_ntp_1 + lam * ((1.0 - alpha) * ce_mtp_1 + alpha * kl_1)
        total_1.backward()

        # Path 2: Straight-through soft_mtp_route with two plain linear CE calls (no [B,T,V] KL!).
        h2 = h_backbone.clone().requires_grad_(True)
        head2 = MTPProjectionHead(D, hidden_dim=32).double()
        head2.load_state_dict(mtp_head.state_dict())

        h_mtp_2 = head2(h2[:, :-1, :])
        h_ntp_r, h_mtp_r = soft_mtp_route(h2, h_mtp_2, mtp_weight=lam, soft_alpha=alpha)
        loss_ntp_2 = F.cross_entropy(F.linear(h_ntp_r, W).reshape(-1, V), y.reshape(-1))
        loss_mtp_2 = F.cross_entropy(F.linear(h_mtp_r, W).reshape(-1, V), y_mtp.reshape(-1))
        total_2 = loss_ntp_2 + lam * loss_mtp_2
        total_2.backward()

        # Backbone input gradient and every MTP head parameter gradient must match to FP64 machine precision!
        h_diff = (h1.grad - h2.grad).abs().max().item()
        self.assertLess(h_diff, 1e-12, f"Soft-MTP backbone grad mismatch: {h_diff}")
        for (name, p1), (_, p2) in zip(head1.named_parameters(), head2.named_parameters()):
            p_diff = (p1.grad - p2.grad).abs().max().item()
            self.assertLess(p_diff, 1e-12, f"Soft-MTP head param {name} grad mismatch: {p_diff}")


class MTPFuzzAndGpuTests(unittest.TestCase):
    def test_fuzz_30_random_cases_hard_and_soft_mtp_cpu(self):
        rng = random.Random(2027)
        torch.manual_seed(2027)
        for case in range(30):
            mode = rng.choice(["hard", "soft"])
            B = rng.choice([1, 2])
            T = rng.choice([4, 8, 12])
            V = rng.choice([32, 64, 96])
            lam = rng.uniform(0.05, 0.5)
            alpha = rng.uniform(0.0, 1.0)
            use_sampled = rng.choice([False, True])

            cfg = _tiny_cfg(
                vocab_size=V,
                max_seq_len=max(16, T),
                mtp_mode=mode,
                mtp_weight=lam,
                mtp_soft_alpha=alpha,
                use_x0_residual=rng.choice([False, True]),
                bos_token_id=V - 1,
            )
            model = MiniPLE(cfg).train()
            x = torch.randint(0, V, (B, T))
            y = torch.randint(0, V, (B, T))

            if use_sampled:
                builder = CandidateBuilder(V)
                cand_np, pos_np, _ = builder.build(max(16, V // 2), y.numpy())
                if cand_np is not None:
                    res = model(
                        x, y,
                        sampled_candidates=torch.from_numpy(cand_np),
                        sampled_targets=torch.from_numpy(pos_np),
                        return_loss_components=True,
                    )
                else:
                    res = model(x, y, return_loss_components=True)
            else:
                res = model(x, y, return_loss_components=True)

            loss = res["loss"]
            self.assertTrue(torch.isfinite(loss).item(), f"Non-finite loss in case {case}")
            self.assertIsNotNone(res["ntp_loss"])
            self.assertIsNotNone(res["mtp_loss"])
            loss.backward()
            for name, p in model.named_parameters():
                self.assertIsNotNone(p.grad, f"Missing grad for {name} in case {case}")
                self.assertTrue(torch.isfinite(p.grad).all(), f"Non-finite grad for {name}")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_hard_and_soft_mtp_compile_ckpt_and_descent(self):
        device = torch.device("cuda")
        dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
        torch.manual_seed(1337)

        for mode in ("hard", "soft"):
            cfg = _tiny_cfg(
                mtp_mode=mode,
                mtp_weight=0.2,
                mtp_soft_alpha=0.5,
                use_x0_residual=True,
                attn_backend="auto",
                loss_backend="auto",
                gradient_checkpointing=True,
                grad_ckpt_mode="mlp",
                grad_ckpt_layers=1,
            )
            model = MiniPLE(cfg).to(device)
            opt = MuonAdamW(
                model, lr=1.2e-3, muon_lr=1.6e-3, weight_decay=0.1, betas=(0.9, 0.95)
            )
            scaler = torch.amp.GradScaler("cuda", enabled=(dtype == torch.float16))
            x = torch.randint(0, cfg.vocab_size, (4, 32), device=device)
            y = torch.randint(0, cfg.vocab_size, (4, 32), device=device)

            compiled = torch.compile(model, mode="default")
            losses = []
            for _ in range(8):
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=dtype):
                    res = compiled(x, y, return_loss_components=True)
                    loss = res["loss"]
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                losses.append(float(res["ntp_loss"].item()))
            self.assertTrue(all(math.isfinite(v) for v in losses))
            self.assertLess(losses[-1], losses[0] - 0.3, f"NTP loss did not descend ({mode}): {losses}")


if __name__ == "__main__":
    unittest.main()
