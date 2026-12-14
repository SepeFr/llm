"""Stdlib-unittest checks for mHC learned static residual mixing (--mhc-static-res).

Covers: default dynamic path bit-exact against a frozen copy of the original
coefficients, static-path differential fuzz (forward + gradients) against an
independent float64 reference, causality, shifted targets, accumulation,
checkpointing, KV cache, Muon/AdamW routing, parameter counts, checkpoint
roundtrip and resume guards. CUDA-only Triton parity auto-skips on CPU.
"""
from __future__ import annotations

import copy
import random
import sys
import tempfile
import types
import unittest
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import model as M  # noqa: E402
import train as T  # noqa: E402
from muon import MuonAdamW  # noqa: E402


def _tiny_cfg(**kw) -> M.MiniPLEConfig:
    base = dict(
        vocab_size=128, max_seq_len=64, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2,
        head_dim=16, d_ff=128, ple_dim=8, attention_pattern="GL", loss_backend="chunked",
        attn_backend="sdpa",
    )
    base.update(kw)
    return M.MiniPLEConfig(**base)


def _pilot_cfg(**kw) -> M.MiniPLEConfig:
    base = dict(
        n_layers=20, d_model=768, n_heads=12, n_kv_heads=4, ple_dim=16,
        attention_pattern=M.default_attention_pattern(20), mhc_sinkhorn_iters=20,
    )
    base.update(kw)
    return M.MiniPLEConfig(**base)


def _original_dynamic_coefficients(conn: M.MHCConn, x: torch.Tensor):
    """Frozen copy of MHCConn.coefficients before static mode was added."""
    b, t, n, d = x.shape
    x_flat = x.reshape(b * t, n * d)
    inv_rms = conn._rms_scale / (
        torch.linalg.vector_norm(x_flat, dim=-1, keepdim=True, dtype=torch.float32) + conn.rms_eps
    )
    proj = conn.phi(x_flat).float() * inv_rms
    raw_pre, raw_post, raw_res = proj.split((n, n, n * n), dim=-1)
    h_pre = torch.sigmoid(conn.alpha[0] * raw_pre + conn.b_pre)
    h_post = 2.0 * torch.sigmoid(conn.alpha[1] * raw_post + conn.b_post)
    logits = conn.alpha[2] * raw_res.view(b * t, n, n) + conn.b_res
    m = M._sinkhorn_knopp(logits, conn.sinkhorn_iters)
    return h_pre, h_post, m


def _ref_sinkhorn(logits: torch.Tensor, iters: int) -> torch.Tensor:
    m = torch.exp(logits - logits.amax(dim=-1, keepdim=True))
    for _ in range(iters):
        m = m / (m.sum(dim=-1, keepdim=True) + 1e-12)
        m = m / (m.sum(dim=-2, keepdim=True) + 1e-12)
    return m


def _ref_static_conn(x, y, phi_w, alpha, b_pre, b_post, b_res, iters, rms_eps):
    """Independent einsum reference: static H_res, dynamic H_pre/H_post, full mix."""
    b, t, n, d = x.shape
    xf = x.reshape(b, t, n * d)
    rms = xf.norm(dim=-1, keepdim=True) / (n * d) ** 0.5
    proj = (xf @ phi_w.t()) / (rms + rms_eps / (n * d) ** 0.5)
    h_pre = torch.sigmoid(alpha[0] * proj[..., :n] + b_pre)
    h_post = 2.0 * torch.sigmoid(alpha[1] * proj[..., n:] + b_post)
    h_res = _ref_sinkhorn(b_res, iters)
    mixed_in = torch.einsum("btn,btnd->btd", h_pre, x)
    out = torch.einsum("ij,btjd->btid", h_res, x) + h_post.unsqueeze(-1) * y.unsqueeze(2)
    return mixed_in, out, h_res


class DefaultPathUnchanged(unittest.TestCase):
    def test_dynamic_shapes_and_state_dict_keys_unchanged(self):
        for n in (2, 3, 4):
            conn = M.MHCConn(64, n, 20)
            sd = conn.state_dict()
            self.assertEqual(sorted(sd), ["alpha", "b_post", "b_pre", "b_res", "phi.weight"])
            self.assertEqual(tuple(sd["phi.weight"].shape), (n * n + 2 * n, n * 64))
            self.assertEqual(tuple(sd["alpha"].shape), (3,))
            self.assertFalse(conn.static_res)

    def test_dynamic_coefficients_bit_exact_vs_original_fuzz(self):
        rng = random.Random(1234)
        for trial in range(24):
            n = rng.choice((2, 3, 4))
            torch.manual_seed(trial)
            conn = M.MHCConn(rng.choice((16, 64)), n, rng.choice((1, 5, 20)))
            with torch.no_grad():
                conn.alpha.uniform_(-2, 2)
                conn.b_res.normal_(0, rng.choice((0.5, 3.0)))
            d = conn.phi.in_features // n
            x = (torch.randn(2, rng.randint(1, 9), n, d) * rng.choice((1e-3, 1.0, 50.0))).requires_grad_()
            new = conn.coefficients(x)
            sum(o.square().sum() for o in new).backward()
            g_new = [p.grad.clone() for p in conn.parameters()] + [x.grad.clone()]
            conn.zero_grad(set_to_none=True)
            x.grad = None
            old = _original_dynamic_coefficients(conn, x)
            sum(o.square().sum() for o in old).backward()
            g_old = [p.grad.clone() for p in conn.parameters()] + [x.grad.clone()]
            for a, b in zip(new, old):
                self.assertTrue(torch.equal(a, b))
            for a, b in zip(g_new, g_old):
                self.assertTrue(torch.equal(a, b))

    def test_legacy_checkpoint_config_loads_as_dynamic(self):
        cfg = asdict(_tiny_cfg(mhc_streams=4))
        cfg.pop("mhc_static_res")
        loaded = M.MiniPLEConfig.from_checkpoint(cfg)
        self.assertFalse(loaded.mhc_static_res)
        torch.manual_seed(0)
        a = M.MiniPLE(_tiny_cfg(mhc_streams=4))
        b = M.MiniPLE(loaded)
        b.load_state_dict(a.state_dict(), strict=True)

    def test_pilot_parameter_counts(self):
        with torch.device("meta"):
            counts = {
                name: M.MiniPLE(cfg).parameter_breakdown()
                for name, cfg in {
                    "default": M.MiniPLEConfig(),
                    "mhc4_dff2928": _pilot_cfg(d_ff=2928, mhc_streams=4),
                    "mhc2_dff3008": _pilot_cfg(d_ff=3008, mhc_streams=2),
                    "mhc4_static_dff2928": _pilot_cfg(d_ff=2928, mhc_streams=4, mhc_static_res=True),
                }.items()
            }
        self.assertEqual(counts["default"]["total"], 146_496_016)
        self.assertEqual(counts["mhc4_dff2928"]["total"], 160_795_240)
        self.assertEqual(counts["mhc2_dff3008"]["total"], 160_794_600)
        # 40 connections drop n*n rows of phi (n*n*n*d) and one alpha gain each.
        freed = 40 * (4 * 4 * 4 * 768 + 1)
        self.assertEqual(counts["mhc4_static_dff2928"]["total"], 160_795_240 - freed)
        self.assertEqual(counts["mhc4_static_dff2928"]["total"], 158_829_120)
        for c in counts.values():
            self.assertEqual(c["auxiliary"], 0)
            self.assertEqual(c["total"], c["trainable"])
            self.assertEqual(c["total"], c["deployed"])
            self.assertLessEqual(c["total"], M.TRACK_A_MAX_PARAMS)


class StaticConnection(unittest.TestCase):
    def test_config_validation(self):
        with self.assertRaises(ValueError):
            _tiny_cfg(mhc_streams=1, mhc_static_res=True).validate()
        with self.assertRaises(ValueError):
            _tiny_cfg(mhc_streams=4, mhc_static_res=1).validate()
        _tiny_cfg(mhc_streams=2, mhc_static_res=True).validate()

    def test_static_shapes_and_token_independent_doubly_stochastic(self):
        for n in (2, 3, 4):
            torch.manual_seed(n)
            conn = M.MHCConn(32, n, 20, static_res=True)
            self.assertEqual(tuple(conn.phi.weight.shape), (2 * n, n * 32))
            self.assertEqual(tuple(conn.alpha.shape), (2,))
            self.assertEqual(tuple(conn.b_res.shape), (n, n))
            with torch.no_grad():
                conn.b_res.normal_(0, 2.0)
            x = torch.randn(3, 5, n, 32)
            _, _, h = conn.coefficients(x)
            self.assertEqual(tuple(h.shape), (15, n, n))
            self.assertTrue(h.is_contiguous())
            self.assertTrue(torch.equal(h, h[:1].expand_as(h)))
            _, _, h2 = conn.coefficients(torch.randn(1, 2, n, 32) * 100)
            self.assertTrue(torch.equal(h[0], h2[0]))
            # Sinkhorn ends on a column normalization; rows converge only approximately
            # for ill-conditioned logits (same finite-iteration behavior as dynamic mHC).
            torch.testing.assert_close(h[0].sum(-2), torch.ones(n), atol=1e-5, rtol=0)
            torch.testing.assert_close(h[0], _ref_sinkhorn(conn.b_res.detach(), 20), atol=1e-6, rtol=1e-5)
            self.assertLess((h[0].sum(-1) - 1).abs().max().item(), 0.05)

    def test_init_matches_dynamic_identity_init(self):
        for n in (2, 4):
            torch.manual_seed(0)
            s = M.MHCConn(64, n, 20, static_res=True)
            x = torch.randn(2, 6, n, 64)
            hp, hpo, hr = s.coefficients(x)
            torch.testing.assert_close(hr[0], _ref_sinkhorn(s.b_res.detach(), 20))
            self.assertTrue((torch.diagonal(hr[0]) > 0.85).all())
            # alpha=0.01 and std 0.02 phi: gates start near 1/n and 1.
            self.assertLess((hp - 1.0 / n).abs().max().item(), 0.05)
            self.assertLess((hpo - 1.0).abs().max().item(), 0.05)

    def test_static_forward_backward_differential_fuzz_float64(self):
        rng = random.Random(4321)
        for trial in range(40):
            n = rng.choice((2, 3, 4))
            d = rng.choice((8, 16, 48))
            iters = rng.choice((1, 3, 20))
            torch.manual_seed(1000 + trial)
            conn = M.MHCConn(d, n, iters, static_res=True)
            with torch.no_grad():
                conn.phi.weight.normal_(0, rng.choice((0.02, 0.5)))
                conn.alpha.uniform_(-3, 3)
                conn.b_pre.normal_()
                conn.b_post.normal_()
                conn.b_res.normal_(0, rng.choice((0.1, 2.0, 8.0)))
            b, t = rng.randint(1, 3), rng.randint(1, 7)
            scale = rng.choice((1e-4, 1.0, 1e3))
            x = (torch.randn(b, t, n, d) * scale).requires_grad_()
            y = torch.randn(b, t, d).requires_grad_()
            w_in, w_out = torch.randn(b, t, d), torch.randn(b, t, n, d)

            # Model path (FP32 module, the dtype it runs routing in).
            hp, hpo, hr = conn.coefficients(x)
            mi = conn.mix_in(x, hp)
            mo = conn.mix_out(x, y, hr, hpo)
            ((mi * w_in).sum() + (mo * w_out).sum()).backward()
            pnames = ("phi.weight", "alpha", "b_pre", "b_post", "b_res")
            named = dict(conn.named_parameters())
            self.assertEqual(sorted(named), sorted(pnames))
            got = [mi.detach(), mo.detach(), x.grad.clone(), y.grad.clone()] + [
                named[k].grad.clone() for k in pnames
            ]

            # Independent float64 reference.
            xr = x.detach().double().requires_grad_()
            yr = y.detach().double().requires_grad_()
            params = [named[k].detach().double().requires_grad_() for k in pnames]
            phi_w, alpha, b_pre, b_post, b_res = params
            mir, mor, _ = _ref_static_conn(xr, yr, phi_w, alpha, b_pre, b_post, b_res, iters, conn.rms_eps)
            ((mir * w_in.double()).sum() + (mor * w_out.double()).sum()).backward()
            want = [mir.detach(), mor.detach(), xr.grad, yr.grad] + [p.grad for p in params]
            names = ["mix_in", "mix_out", "dx", "dy", "dphi", "dalpha", "db_pre", "db_post", "db_res"]
            for name, a, w in zip(names, got, want):
                w = w.float()
                tol = 1e-4 * max(1.0, w.abs().max().item())
                self.assertTrue(
                    torch.allclose(a, w, atol=tol, rtol=1e-3),
                    f"trial {trial} {name}: max err {(a - w).abs().max().item():.3e}",
                )

    def test_static_sinkhorn_gradcheck(self):
        torch.manual_seed(5)
        for n in (2, 4):
            b_res = (torch.randn(n, n, dtype=torch.float64) * 2).requires_grad_()
            self.assertTrue(torch.autograd.gradcheck(
                lambda z: M._sinkhorn_knopp(z.unsqueeze(0), 20).expand(6, n, n).contiguous(), (b_res,)
            ))


class StaticModel(unittest.TestCase):
    def _model(self, seed=0, **kw):
        torch.manual_seed(seed)
        return M.MiniPLE(_tiny_cfg(mhc_streams=kw.pop("mhc_streams", 4), mhc_static_res=True, **kw))

    def test_causal_prefix_invariance_fuzz(self):
        rng = random.Random(9)
        for trial in range(6):
            m = self._model(trial, mhc_streams=rng.choice((2, 4)), use_x0_residual=rng.random() < 0.5)
            # Make residual mixing and out projections non-trivial.
            with torch.no_grad():
                for p in m.parameters():
                    p.add_(torch.randn_like(p) * 0.02)
            m.eval()
            t = rng.randint(4, 40)
            cut = rng.randint(1, t - 1)
            x1 = torch.randint(0, 128, (2, t))
            x2 = x1.clone()
            x2[:, cut:] = torch.randint(0, 128, (2, t - cut))
            with torch.no_grad():
                l1, l2 = m(x1)["logits"], m(x2)["logits"]
            torch.testing.assert_close(l1[:, :cut], l2[:, :cut], atol=1e-5, rtol=1e-5)

    def test_shifted_target_loss_matches_manual_ce(self):
        m = self._model(1)
        with torch.no_grad():
            for p in m.parameters():
                p.add_(torch.randn_like(p) * 0.02)
        x = torch.randint(0, 128, (3, 17))
        loss = m(x[:, :-1], targets=x[:, 1:])
        logits = m(x[:, :-1])["logits"]
        manual = F.cross_entropy(logits.float().reshape(-1, 128), x[:, 1:].reshape(-1))
        torch.testing.assert_close(loss, manual, atol=1e-5, rtol=1e-5)

    def test_accumulation_equivalence(self):
        m = self._model(2)
        opt = MuonAdamW(m, lr=1e-3, muon_lr=2e-3, weight_decay=0.1, betas=(0.9, 0.95))
        x = torch.randint(0, 128, (4, 13))
        opt.zero_grad(set_to_none=True)
        m(x[:, :-1], targets=x[:, 1:]).backward()
        opt.step()  # make zero-init projections non-zero
        opt.zero_grad(set_to_none=True)
        m(x[:, :-1], targets=x[:, 1:]).backward()
        full = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
        opt.zero_grad(set_to_none=True)
        for chunk in x.split(2):
            (m(chunk[:, :-1], targets=chunk[:, 1:]) / 2).backward()
        for n, p in m.named_parameters():
            if n in full:
                torch.testing.assert_close(p.grad, full[n], atol=1e-5, rtol=1e-4, msg=n)

    def test_routing_and_all_mhc_params_receive_gradients(self):
        m = self._model(3)
        opt = MuonAdamW(m, lr=1e-3, muon_lr=2e-3, weight_decay=0.1, betas=(0.9, 0.95))
        muon = set(opt.param_groups[0]["param_names"])
        adam = set(opt.param_groups[1]["param_names"])
        mhc = {n for n, _ in m.named_parameters() if ".mhc_" in n}
        self.assertEqual(len(mhc), 2 * 2 * 5)
        self.assertTrue(mhc.isdisjoint(muon) and mhc <= adam)
        self.assertEqual(opt.param_groups[1]["weight_decay"], 0.0)
        x = torch.randint(0, 128, (2, 16))
        for step in range(2):
            opt.zero_grad(set_to_none=True)
            m(x[:, :-1], targets=x[:, 1:]).backward()
            if step == 0:
                opt.step()
        # The final connection's H_res is followed only by the stream mean; with unit
        # column sums mean(H_res @ x) == mean(x), so its b_res has no gradient by design.
        last = f"blocks.{m.cfg.n_layers - 1}.mhc_mlp.b_res"
        self.assertLess(dict(m.named_parameters())[last].grad.abs().max().item(), 1e-6)
        for n, p in m.named_parameters():
            if ".mhc_" in n and n != last:
                self.assertIsNotNone(p.grad, n)
                self.assertTrue(torch.isfinite(p.grad).all(), n)
                self.assertGreater(p.grad.abs().sum().item(), 0.0, n)

    def test_grad_checkpointing_equivalence(self):
        for mode in ("block", "mlp"):
            ref = self._model(4)
            ck = copy.deepcopy(ref)
            ck.cfg.gradient_checkpointing = True
            ck.cfg.grad_ckpt_mode = mode
            ck.cfg.grad_ckpt_layers = 1
            x = torch.randint(0, 128, (2, 16))
            lr_, lc = ref(x[:, :-1], targets=x[:, 1:]), ck(x[:, :-1], targets=x[:, 1:])
            lr_.backward()
            lc.backward()
            torch.testing.assert_close(lr_, lc, atol=1e-6, rtol=1e-6)
            for (n, a), (_, b) in zip(ref.named_parameters(), ck.named_parameters()):
                if a.grad is None:
                    self.assertIsNone(b.grad, n)
                else:
                    torch.testing.assert_close(a.grad, b.grad, atol=1e-5, rtol=1e-5, msg=n)

    def test_forward_cached_projection_matches_full_forward(self):
        # A true KV cache needs CUDA FlashAttention (see StaticTritonParity); on CPU,
        # caches=None make forward_cached a context-free prefill of the given tokens.
        m = self._model(5)
        with torch.no_grad():
            for p in m.parameters():
                p.add_(torch.randn_like(p) * 0.02)
        m.eval()
        seq = torch.randint(0, 128, (2, 12))
        with torch.no_grad():
            full = m(seq)["logits"]
            for end in (1, 7, 12):
                out = m.forward_cached(seq[:, :end], [None] * m.cfg.n_layers, None)
                torch.testing.assert_close(out, full[:, end - 1], atol=1e-5, rtol=1e-5)

    def test_train_checkpoint_roundtrip_and_resume_equivalence(self):
        args = types.SimpleNamespace(
            d_ff=128, attention_sink=True, attn_gate="none", attn_gate_bias=False,
            value_residual=False, x0_residual=False, mhc_streams=4, mhc_sinkhorn_iters=20,
            mhc_static_res=True, v_embed_dim=0, ngram_mode="none", ngram_buckets=32_768,
            mtp_mode="none", mtp_hidden_dim=1280,
        )
        scaler = types.SimpleNamespace(state_dict=lambda: {})
        m1 = self._model(6)
        m2 = copy.deepcopy(m1)
        o1 = MuonAdamW(m1, lr=1e-3, muon_lr=2e-3, weight_decay=0.1, betas=(0.9, 0.95))
        o2 = MuonAdamW(m2, lr=1e-3, muon_lr=2e-3, weight_decay=0.1, betas=(0.9, 0.95))
        batches = [torch.randint(0, 128, (2, 16)) for _ in range(4)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "latest.pt"
            for i, b in enumerate(batches):
                for m, o in ((m1, o1), (m2, o2)):
                    o.zero_grad(set_to_none=True)
                    m(b[:, :-1], targets=b[:, 1:]).backward()
                    o.step()
                if i == 1:
                    T.save_checkpoint(path, m2, o2, i + 1, {}, args, {}, scaler)
                    ck = torch.load(path, map_location="cpu", weights_only=False)
                    cfg = M.MiniPLEConfig.from_checkpoint(ck["model_config"])
                    self.assertTrue(cfg.mhc_static_res)
                    T.validate_resume_model_config(cfg, args)
                    m2 = M.MiniPLE(cfg)
                    m2.load_state_dict(ck["model"], strict=True)
                    o2 = MuonAdamW(m2, lr=1e-3, muon_lr=2e-3, weight_decay=0.1, betas=(0.9, 0.95))
                    o2.load_state_dict(ck["optimizer"])
        for (n, a), (_, b) in zip(m1.named_parameters(), m2.named_parameters()):
            self.assertTrue(torch.equal(a, b), n)

    def test_resume_guard_and_cli(self):
        cfg = _tiny_cfg(mhc_streams=4, mhc_static_res=True)
        base = dict(
            d_ff=128, attention_sink=True, attn_gate="none", attn_gate_bias=False,
            value_residual=False, x0_residual=False, mhc_streams=4, mhc_sinkhorn_iters=20,
            v_embed_dim=0, ngram_mode="none", ngram_buckets=32_768, mtp_mode="none", mtp_hidden_dim=1280,
        )
        with self.assertRaisesRegex(ValueError, "mhc_static_res"):
            T.validate_resume_model_config(cfg, types.SimpleNamespace(**base, mhc_static_res=False))
        with self.assertRaisesRegex(ValueError, "mhc_static_res"):
            T.validate_resume_model_config(cfg, types.SimpleNamespace(**base))  # legacy args
        dyn = _tiny_cfg(mhc_streams=4)
        T.validate_resume_model_config(dyn, types.SimpleNamespace(**base))
        with self.assertRaisesRegex(ValueError, "mhc_static_res"):
            T.validate_resume_model_config(dyn, types.SimpleNamespace(**base, mhc_static_res=True))
        old_argv = sys.argv
        try:
            sys.argv = ["train.py", "--data-dir", "x", "--mhc-streams", "4", "--mhc-static-res"]
            self.assertTrue(T.parse_args().mhc_static_res)
            sys.argv = ["train.py", "--data-dir", "x"]
            self.assertFalse(T.parse_args().mhc_static_res)
        finally:
            sys.argv = old_argv

    def test_random_config_fuzz_finite_and_training_stability(self):
        rng = random.Random(77)
        for trial in range(8):
            n = rng.choice((2, 3, 4))
            m = self._model(
                100 + trial, mhc_streams=n, use_x0_residual=rng.random() < 0.5,
                use_value_residual=rng.random() < 0.5, mlp_type=rng.choice(("relu2", "swiglu")),
            )
            with torch.no_grad():
                for blk in m.blocks:
                    for c in (blk.mhc_attn, blk.mhc_mlp):
                        c.b_res.normal_(0, rng.choice((0.5, 5.0, 30.0)))
            t = rng.randint(1, 23)
            x = torch.randint(0, 128, (2, t + 1))
            loss = m(x[:, :-1], targets=x[:, 1:])
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            for name, p in m.named_parameters():
                if p.grad is not None:
                    self.assertTrue(torch.isfinite(p.grad).all(), f"{trial} {name}")
        m = self._model(999, use_x0_residual=True)
        opt = MuonAdamW(m, lr=3e-3, muon_lr=4e-3, weight_decay=0.1, betas=(0.9, 0.95))
        x = torch.randint(0, 128, (4, 24))
        losses = []
        for _ in range(12):
            opt.zero_grad(set_to_none=True)
            loss = m(x[:, :-1], targets=x[:, 1:])
            loss.backward()
            opt.step()
            losses.append(loss.item())
        self.assertTrue(all(map(lambda v: v == v, losses)))
        self.assertLess(losses[-1], losses[0])
        for blk in m.blocks:
            for c in (blk.mhc_attn, blk.mhc_mlp):
                _, _, h = c.coefficients(torch.randn(1, 2, 4, 64))
                self.assertLessEqual(torch.linalg.svdvals(h[0]).max().item(), 1.0 + 1e-3)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Triton mHC kernels")
class StaticTritonParity(unittest.TestCase):
    def test_triton_static_path_matches_cpu(self):
        torch.manual_seed(0)
        cpu = M.MHCConn(768, 4, 20, static_res=True)
        with torch.no_grad():
            cpu.b_res.normal_(0, 2.0)
            cpu.alpha.fill_(0.5)
        gpu = copy.deepcopy(cpu).cuda()
        x = torch.randn(2, 64, 4, 768)
        y = torch.randn(2, 64, 768)
        outs = []
        for conn, dev in ((cpu, "cpu"), (gpu, "cuda")):
            xd = x.to(dev).detach().requires_grad_()
            yd = y.to(dev).detach().requires_grad_()
            hp, hpo, hr = conn.coefficients(xd)
            out = conn.mix_out(xd, yd + conn.mix_in(xd, hp), hr, hpo)
            out.square().mean().backward()
            outs.append([out.detach().cpu(), xd.grad.cpu(), conn.b_res.grad.cpu(), conn.phi.weight.grad.cpu()])
        for a, b in zip(*outs):
            torch.testing.assert_close(b, a, atol=1e-4, rtol=1e-3)

    def test_cuda_kv_cache_matches_full_forward(self):
        torch.manual_seed(0)
        cfg = _tiny_cfg(mhc_streams=4, mhc_static_res=True, attn_backend="auto", loss_backend="auto")
        m = M.MiniPLE(cfg).cuda().half().eval()
        with torch.no_grad():
            for p in m.parameters():
                p.add_(torch.randn_like(p) * 0.02)
        seq = torch.randint(0, 128, (2, 12), device="cuda")
        shape = (2, cfg.max_seq_len, cfg.n_kv_heads, cfg.head_dim)
        cache = [(torch.zeros(shape, device="cuda", dtype=torch.half),
                  torch.zeros(shape, device="cuda", dtype=torch.half)) for _ in m.blocks]
        lengths = torch.zeros(2, device="cuda", dtype=torch.int32)
        with torch.no_grad():
            full = m(seq)["logits"].float()
            torch.testing.assert_close(m.forward_cached(seq[:, :8], cache, lengths).float(), full[:, 7], atol=2e-2, rtol=2e-2)
            for pos in range(8, 12):
                out = m.forward_cached(seq[:, pos:pos + 1], cache, lengths).float()
                torch.testing.assert_close(out, full[:, pos], atol=2e-2, rtol=2e-2)


if __name__ == "__main__":
    unittest.main()
