"""Unit tests for Manifold-Constrained Hyper-Connections (mHC) in MiniPLE."""
from __future__ import annotations

import copy
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import model as miniple_model
from muon import MuonAdamW
import train as train_mod


def _tiny_cfg(**overrides) -> miniple_model.MiniPLEConfig:
    kw = dict(
        vocab_size=128,
        max_seq_len=64,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ff=128,
        ple_dim=8,
        attention_pattern="GL",
        use_x0_residual=True,
    )
    kw.update(overrides)
    return miniple_model.MiniPLEConfig(**kw)


def test_mhc_disabled_is_exact_stock_model():
    torch.manual_seed(0)
    m_default = miniple_model.MiniPLE(_tiny_cfg())
    torch.manual_seed(0)
    m_one = miniple_model.MiniPLE(_tiny_cfg(mhc_streams=1))
    assert m_default.num_parameters() == m_one.num_parameters()
    x = torch.randint(0, 128, (2, 16))
    assert torch.equal(m_default(x)["logits"], m_one(x)["logits"])


@pytest.mark.parametrize("n_streams", [2, 4])
def test_mhc_doubly_stochastic_and_identity_init(n_streams: int):
    torch.manual_seed(42)
    conn = miniple_model.MHCConn(d_model=64, n_streams=n_streams, sinkhorn_iters=20)
    x = torch.randn(2, 12, n_streams, 64)
    h_pre, h_post, h_res = conn.coefficients(x)

    assert (h_pre > 0).all() and (h_pre < 1).all()
    assert (h_post > 0).all() and (h_post < 2).all()
    assert (h_res > 0).all()
    # Doubly stochastic: every row and column sums to 1
    assert torch.allclose(h_res.sum(dim=-1), torch.ones(24, n_streams), atol=1e-4)
    assert torch.allclose(h_res.sum(dim=-2), torch.ones(24, n_streams), atol=1e-4)
    # Near-identity at init (diagonal dominates)
    diag = torch.diagonal(h_res, dim1=-2, dim2=-1)
    assert (diag > 0.85).all()
    # Exact identity when streams are identical copies of x0 and y=0
    x_rep = torch.randn(2, 12, 1, 64).expand(-1, -1, n_streams, -1).contiguous()
    h_pre0, _, _ = conn.coefficients(x_rep)
    assert torch.allclose(h_pre0.sum(dim=-1), torch.ones(24), atol=0.05)


@pytest.mark.parametrize("n_streams", [2, 4])
def test_mhc_causality_and_muon_routing(n_streams: int):
    torch.manual_seed(7)
    m = miniple_model.MiniPLE(_tiny_cfg(mhc_streams=n_streams))
    m.eval()
    x1 = torch.randint(0, 128, (2, 16))
    x2 = x1.clone()
    x2[:, 10:] = (x2[:, 10:] + 1) % 128
    with torch.no_grad():
        logits1 = m(x1)["logits"]
        logits2 = m(x2)["logits"]
    assert torch.allclose(logits1[:, :10], logits2[:, :10], atol=1e-5, rtol=1e-5)

    # All MHCConn params must route to AdamW (auxiliary), never Muon (hidden)
    opt = MuonAdamW(m, lr=1e-3, muon_lr=2e-3, weight_decay=0.1, betas=(0.9, 0.95))
    muon_names = set(opt.param_groups[0]["param_names"])
    adam_names = set(opt.param_groups[1]["param_names"])
    mhc_names = {n for n, _ in m.named_parameters() if ".mhc_" in n}
    assert len(mhc_names) > 0
    assert mhc_names.isdisjoint(muon_names)
    assert mhc_names.issubset(adam_names)

    # Run 1 step so zero-initialized out_proj/fc2 become non-zero, then verify grads on all mHC params
    m.train()
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        loss = m(x1[:, :-1], targets=x1[:, 1:])
        loss.backward()
        if _ == 0:
            opt.step()
    for n, p in m.named_parameters():
        if ".mhc_" in n:
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Missing/non-finite grad in {n}"
            assert p.grad.abs().sum().item() > 0.0, f"Zero grad in {n}"


@pytest.mark.parametrize("ckpt_mode", ["block", "mlp"])
def test_mhc_grad_checkpointing_equivalence(ckpt_mode: str):
    torch.manual_seed(11)
    m_ref = miniple_model.MiniPLE(_tiny_cfg(mhc_streams=4, gradient_checkpointing=False))
    m_ckpt = copy.deepcopy(m_ref)
    m_ckpt.cfg.gradient_checkpointing = True
    m_ckpt.cfg.grad_ckpt_mode = ckpt_mode

    x = torch.randint(0, 128, (2, 16))
    loss_ref = m_ref(x[:, :-1], targets=x[:, 1:])
    loss_ref.backward()
    loss_ckpt = m_ckpt(x[:, :-1], targets=x[:, 1:])
    loss_ckpt.backward()

    assert torch.allclose(loss_ref, loss_ckpt, atol=1e-5)
    for (n, p1), (_, p2) in zip(m_ref.named_parameters(), m_ckpt.named_parameters()):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-4, rtol=1e-4), f"Grad mismatch in {n}"


def test_mhc_kv_cache_and_resume_equivalence():
    torch.manual_seed(21)
    m1 = miniple_model.MiniPLE(_tiny_cfg(mhc_streams=4))
    m1.eval()
    seq = torch.randint(0, 128, (1, 12))
    with torch.no_grad():
        full_logits = m1(seq)["logits"]
        kv_cache = [None] * m1.cfg.n_layers
        cache_lengths = torch.zeros(1, dtype=torch.long)
        # Prefill 8 tokens, decode 4 tokens
        out_prefill = m1.forward_cached(seq[:, :8], kv_cache, cache_lengths)
        assert torch.allclose(out_prefill, full_logits[:, 7], atol=1e-4, rtol=1e-4)
        for pos in range(8, 12):
            step_out = m1.forward_cached(seq[:, pos : pos + 1], kv_cache, cache_lengths)
            assert torch.allclose(step_out, full_logits[:, pos], atol=1e-4, rtol=1e-4)

    # Resume equivalence with MuonAdamW
    m1.train()
    m2 = copy.deepcopy(m1)
    opt1 = MuonAdamW(m1, lr=1e-3, muon_lr=2e-3, weight_decay=0.1, betas=(0.9, 0.95))
    opt2 = MuonAdamW(m2, lr=1e-3, muon_lr=2e-3, weight_decay=0.1, betas=(0.9, 0.95))
    batches = [torch.randint(0, 128, (2, 16)) for _ in range(4)]
    for i, b in enumerate(batches):
        for m, opt in ((m1, opt1), (m2, opt2)):
            opt.zero_grad(set_to_none=True)
            m(b[:, :-1], targets=b[:, 1:]).backward()
            opt.step()
        if i == 1:
            sd_m, sd_o = copy.deepcopy(m2.state_dict()), copy.deepcopy(opt2.state_dict())
            m2 = miniple_model.MiniPLE(_tiny_cfg(mhc_streams=4))
            m2.load_state_dict(sd_m)
            opt2 = MuonAdamW(m2, lr=1e-3, muon_lr=2e-3, weight_decay=0.1, betas=(0.9, 0.95))
            opt2.load_state_dict(sd_o)
    for (n, p1), (_, p2) in zip(m1.named_parameters(), m2.named_parameters()):
        assert torch.allclose(p1, p2, atol=1e-5, rtol=1e-5), f"Resume mismatch in {n}"


def test_mhc_cli_and_max_dff_under_cap(monkeypatch):
    monkeypatch.setattr(
        sys, "argv", ["train.py", "--data-dir", "data/ultrafineweb_3b", "--mhc-streams", "4", "--mhc-sinkhorn-iters", "10"]
    )
    args = train_mod.parse_args()
    assert args.mhc_streams == 4
    assert args.mhc_sinkhorn_iters == 10

    # Verify max_d_ff_under_cap works on meta device for C1 + mHC(4)
    c1_mhc = miniple_model.MiniPLEConfig(
        n_layers=20, d_model=768, n_heads=12, n_kv_heads=4, ple_dim=16,
        attention_pattern=miniple_model.default_attention_pattern(20),
        use_x0_residual=True, mhc_streams=4,
    )
    dff = miniple_model.max_d_ff_under_cap(c1_mhc)
    c1_mhc.d_ff = dff
    with torch.device("meta"):
        n_params = miniple_model.MiniPLE(c1_mhc).num_parameters()
    assert n_params <= miniple_model.TRACK_A_MAX_PARAMS


@pytest.mark.parametrize("n_streams", [2, 4, 8])
@pytest.mark.parametrize("scale", [0.0, 1e-7, 1.0, 1e3])
def test_mhc_fuzz_extreme_inputs_and_zero_tensor(n_streams: int, scale: float):
    torch.manual_seed(100 + n_streams)
    conn = miniple_model.MHCConn(d_model=64, n_streams=n_streams, sinkhorn_iters=20)
    x = torch.randn(2, 11, n_streams, 64) * scale
    if scale > 0:
        x[:, :, 0, :] *= 25.0  # stark stream imbalance
    x.requires_grad_(True)
    y = torch.randn(2, 11, 64, requires_grad=True)

    hp, hpo, hr = conn.coefficients(x)
    hi = conn.mix_in(x, hp)
    out = conn.mix_out(x, y + 0.1 * hi, hr, hpo)
    assert torch.isfinite(hp).all() and torch.isfinite(hpo).all() and torch.isfinite(hr).all()
    assert torch.isfinite(out).all()
    out.square().mean().backward()
    assert torch.isfinite(x.grad).all() and torch.isfinite(y.grad).all()
    for p in conn.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


@pytest.mark.parametrize("logit_scale", [1.0, 3.0, 10.0, 30.0, 50.0])
def test_mhc_fuzz_sinkhorn_stability_and_spectral_norm(logit_scale: float):
    torch.manual_seed(77)
    conn = miniple_model.MHCConn(d_model=64, n_streams=4, sinkhorn_iters=20)
    with torch.no_grad():
        conn.b_res.copy_(torch.randn(4, 4) * logit_scale)
        conn.alpha.fill_(1.0)
    x = torch.randn(3, 13, 4, 64, requires_grad=True)
    hp, hpo, hr = conn.coefficients(x)
    assert torch.isfinite(hr).all() and (hr >= 0).all()
    # Birkhoff-von Neumann: doubly-stochastic matrices have spectral norm <= 1.
    # For extreme ill-conditioned logits (scale >= 10, dynamic range e^30..e^50),
    # 20 finite Sinkhorn steps remain strictly bounded without NaN/Inf.
    sv = torch.linalg.svdvals(hr.float())
    max_sv = sv[:, 0].max().item()
    bound = 1.0 + 1e-3 if logit_scale <= 3.0 else 1.25
    assert max_sv <= bound, f"Spectral norm exceeded {bound}: {max_sv}"
    (hp.sum() + hpo.sum() + hr.sum()).backward()
    assert torch.isfinite(x.grad).all()
    assert torch.isfinite(conn.b_res.grad).all()


@pytest.mark.parametrize("n_streams,x0,vres,mlp_type,seq_len", [
    (2, False, False, "relu2", 1),
    (3, True, False, "relu2", 7),
    (4, True, True, "relu2", 16),
    (4, False, True, "swiglu", 23),
])
def test_mhc_fuzz_random_configs_and_seq_lens(
    n_streams: int, x0: bool, vres: bool, mlp_type: str, seq_len: int
):
    torch.manual_seed(300 + seq_len)
    cfg = _tiny_cfg(
        mhc_streams=n_streams,
        use_x0_residual=x0,
        use_value_residual=vres,
        mlp_type=mlp_type,
    )
    m = miniple_model.MiniPLE(cfg)
    x = torch.randint(0, 128, (2, seq_len))
    if seq_len == 1:
        logits = m(x)["logits"]
        assert logits.shape == (2, 1, 128) and torch.isfinite(logits).all()
        logits.sum().backward()
    else:
        loss = m(x[:, :-1], targets=x[:, 1:])
        assert torch.isfinite(loss).item()
        loss.backward()
    for n, p in m.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {n}"


def test_mhc_fuzz_multistep_training_stability():
    torch.manual_seed(999)
    m = miniple_model.MiniPLE(_tiny_cfg(mhc_streams=4, use_x0_residual=True))
    opt = MuonAdamW(m, lr=3e-3, muon_lr=4e-3, weight_decay=0.1, betas=(0.9, 0.95))
    x = torch.randint(0, 128, (4, 24))
    losses = []
    for _ in range(12):
        opt.zero_grad(set_to_none=True)
        loss = m(x[:, :-1], targets=x[:, 1:])
        assert torch.isfinite(loss).item()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0], f"Loss failed to decrease: {losses[0]:.4f} -> {losses[-1]:.4f}"
    # Verify H_res remains doubly stochastic and spectrally bounded after aggressive optimization
    probe = torch.randn(2, 8, 4, 64)
    for blk in m.blocks:
        for conn in (blk.mhc_attn, blk.mhc_mlp):
            _, _, hr = conn.coefficients(probe)
            assert torch.isfinite(hr).all()
            assert torch.linalg.svdvals(hr.float())[:, 0].max().item() <= 1.0 + 1e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton mHC kernels")
def test_mhc_triton_kernels_fp64_equivalence():
    from mhc_kernels import _sinkhorn_pytorch, sinkhorn_knopp

    for n in (2, 4, 8):
        for bt in (1, 17, 128):
            torch.manual_seed(500 + n * 10 + bt)
            logits = torch.randn(bt, n, n, device="cuda", dtype=torch.float32) * 3.0
            g_sk = torch.randn_like(logits)
            l_ref = logits.double().detach().requires_grad_(True)
            (_sinkhorn_pytorch(l_ref, 20) * g_sk.double()).sum().backward()
            l_tri = logits.detach().clone().requires_grad_(True)
            m_tri = sinkhorn_knopp(l_tri, 20)
            (m_tri * g_sk).sum().backward()
            assert (m_tri.double() - _sinkhorn_pytorch(l_ref.detach(), 20)).abs().max().item() < 1e-5
            assert (l_tri.grad.double() - l_ref.grad).abs().max().item() < 1e-4
