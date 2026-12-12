"""Unit tests for v8 optimizations on top of mHC4: v_embed, Polar Express, CLI flags."""
from __future__ import annotations

import copy
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import model as miniple_model
from muon import MuonAdamW, orthogonalize
import train as train_mod


def _tiny_cfg(**overrides) -> miniple_model.MiniPLEConfig:
    kw = dict(
        vocab_size=128, max_seq_len=64, d_model=64, n_layers=2,
        n_heads=4, n_kv_heads=2, head_dim=16, d_ff=128, ple_dim=8,
        attention_pattern="GL", use_x0_residual=True, mhc_streams=4,
    )
    kw.update(overrides)
    return miniple_model.MiniPLEConfig(**kw)


def test_v_embed_causality_grads_and_ckpt():
    torch.manual_seed(0)
    m_ref = miniple_model.MiniPLE(_tiny_cfg(v_embed_dim=16))
    m_ref.eval()
    x1 = torch.randint(0, 128, (2, 16))
    x2 = x1.clone()
    x2[:, 9:] = (x2[:, 9:] + 1) % 128
    with torch.no_grad():
        assert torch.allclose(m_ref(x1)["logits"][:, :9], m_ref(x2)["logits"][:, :9], atol=1e-5)

    # Grad flow + block checkpoint equivalence
    m_ref.train()
    m_ckpt = copy.deepcopy(m_ref)
    m_ckpt.cfg.gradient_checkpointing = True
    m_ckpt.cfg.grad_ckpt_mode = "block"
    opt = MuonAdamW(m_ref, lr=1e-3, muon_lr=2e-3, weight_decay=0.1, betas=(0.9, 0.95))
    for step in range(2):
        opt.zero_grad(set_to_none=True)
        loss = m_ref(x1[:, :-1], targets=x1[:, 1:])
        loss.backward()
        if step == 0:
            opt.step()
    assert m_ref.v_embed.weight.grad.abs().sum().item() > 0
    assert m_ref.v_embed_proj.weight.grad.abs().sum().item() > 0
    assert m_ref.blocks[0].attn.v_embed_scale.grad.abs().sum().item() > 0

    m_ckpt.load_state_dict(m_ref.state_dict())
    l1 = m_ref(x1[:, :-1], targets=x1[:, 1:])
    l2 = m_ckpt(x1[:, :-1], targets=x1[:, 1:])
    assert torch.allclose(l1, l2, atol=1e-5)


def test_polar_express_orthogonality_and_muon_step():
    torch.manual_seed(42)
    g = torch.randn(4, 16, 24)
    u_pe = orthogonalize(g, steps=5, polar_express=True)
    assert torch.isfinite(u_pe).all()
    gram = u_pe @ u_pe.mT
    eye = torch.eye(16).expand_as(gram)
    assert (gram - eye).abs().mean().item() < 0.15

    m = miniple_model.MiniPLE(_tiny_cfg())
    opt = MuonAdamW(
        m, lr=1e-3, muon_lr=2e-3, weight_decay=0.1, betas=(0.9, 0.95),
        normuon=True, polar_express=True,
    )
    x = torch.randint(0, 128, (2, 16))
    opt.zero_grad(set_to_none=True)
    m(x[:, :-1], targets=x[:, 1:]).backward()
    opt.step()
    for p in m.parameters():
        assert torch.isfinite(p).all()


def test_v8_cli_and_max_dff_under_cap(monkeypatch):
    monkeypatch.setattr(
        sys, "argv",
        ["train.py", "--data-dir", "data/ultrafineweb_3b",
         "--v-embed-dim", "32", "--polar-express",
         "--muon-beta-warmup-steps", "150", "--cooldown-ema", "0.99"],
    )
    args = train_mod.parse_args()
    assert args.v_embed_dim == 32
    assert args.polar_express is True
    assert args.muon_beta_warmup_steps == 150
    assert args.cooldown_ema == pytest.approx(0.99)

    cfg = miniple_model.MiniPLEConfig(
        n_layers=20, d_model=768, n_heads=12, n_kv_heads=4, ple_dim=16,
        attention_pattern=miniple_model.default_attention_pattern(20),
        use_x0_residual=True, mhc_streams=4, v_embed_dim=32,
    )
    dff = miniple_model.max_d_ff_under_cap(cfg)
    cfg.d_ff = dff
    with torch.device("meta"):
        assert miniple_model.MiniPLE(cfg).num_parameters() <= miniple_model.TRACK_A_MAX_PARAMS
