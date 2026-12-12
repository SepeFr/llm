"""CPU unit tests for Phase D Muon variants: Cautious Weight Decay (--cautious-wd) and NorMuon (--normuon)."""
from __future__ import annotations

import copy
import math
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import model as miniple_model
from muon import MuonAdamW, orthogonalize, update_bucket
import train as train_mod


def _tiny_model(seed: int = 0) -> miniple_model.MiniPLE:
    torch.manual_seed(seed)
    cfg = miniple_model.MiniPLEConfig(
        vocab_size=128,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ff=128,
        ple_dim=8,
        use_x0_residual=True,
        attention_pattern="GL",
    )
    return miniple_model.MiniPLE(cfg)


def test_cautious_wd_only_decays_aligned_entries():
    torch.manual_seed(42)
    w0 = torch.randn(16, 16)
    g = torch.randn(16, 16)
    lr = torch.tensor(0.05)
    wd = 0.2
    beta = 0.9

    # Compute expected orthogonalized update
    buf_ref = torch.zeros_like(w0)
    buf_ref.lerp_(g, 1.0 - beta)
    direction = g.lerp(buf_ref, beta).unsqueeze(0)
    u = orthogonalize(direction, steps=5).float().squeeze(0)
    scale = 0.2 * math.sqrt(max(w0.shape))

    w_cwd = w0.clone()
    buf_cwd = torch.zeros_like(w0)
    update_bucket([w_cwd], [g], [buf_cwd], lr, beta, wd, 5, cautious_wd=True)

    mask = (u * w0 > 0).float()
    expected = w0 - lr * wd * w0 * mask - lr * scale * u
    assert torch.allclose(w_cwd, expected, atol=1e-6, rtol=1e-5)

    # Confirm cautious WD differs from standard WD on misaligned entries
    w_std = w0.clone()
    buf_std = torch.zeros_like(w0)
    update_bucket([w_std], [g], [buf_std], lr, beta, wd, 5, cautious_wd=False)
    assert not torch.allclose(w_cwd, w_std)


def test_normuon_preserves_frobenius_norm_and_updates_v_buffer():
    torch.manual_seed(7)
    w = torch.randn(12, 16)
    # Create an imbalanced gradient where row 0 is 20x larger than other rows
    g = torch.randn(12, 16) * 0.1
    g[0] *= 20.0
    lr = torch.tensor(0.01)

    buf_base = torch.zeros_like(w)
    u_base = update_bucket([w.clone()], [g], [buf_base], lr, 0.95, 0.0, 5, normuon_beta2=0.95)

    buf_nm = torch.zeros_like(w)
    v_buf = torch.zeros((12, 1), dtype=torch.float32)
    u_nm = update_bucket([w.clone()], [g], [buf_nm], lr, 0.95, 0.0, 5, v_buffers=[v_buf], normuon_beta2=0.95)

    assert torch.isfinite(u_nm).all()
    assert (v_buf > 0).all()
    # Frobenius norm per matrix must be preserved to keep Moonlight LR scaling intact
    assert torch.allclose(u_nm.norm(), u_base.norm(), atol=1e-5, rtol=1e-4)
    # Row-wise RMS spread across rows of matrix 0 should be tighter after NorMuon normalization
    row_rms_base = u_base[0].square().mean(dim=-1).sqrt()
    row_rms_nm = u_nm[0].square().mean(dim=-1).sqrt()
    assert row_rms_nm.std() < row_rms_base.std()
    assert row_rms_nm.max() < row_rms_base.max()


@pytest.mark.parametrize("cautious_wd,normuon", [(True, False), (False, True), (True, True)])
def test_muon_variants_resume_equivalence(cautious_wd: bool, normuon: bool):
    m1 = _tiny_model(seed=123)
    m2 = copy.deepcopy(m1)
    opt1 = MuonAdamW(
        m1, lr=1e-3, muon_lr=2e-3, weight_decay=0.1, betas=(0.9, 0.95),
        cautious_wd=cautious_wd, normuon=normuon,
    )
    opt2 = MuonAdamW(
        m2, lr=1e-3, muon_lr=2e-3, weight_decay=0.1, betas=(0.9, 0.95),
        cautious_wd=cautious_wd, normuon=normuon,
    )

    torch.manual_seed(99)
    batches = [torch.randint(0, 128, (2, 16)) for _ in range(4)]

    # Step 0 & 1 on both, then checkpoint+resume m2/opt2, then step 2 & 3
    for i, x in enumerate(batches):
        for m, opt in ((m1, opt1), (m2, opt2)):
            opt.zero_grad(set_to_none=True)
            loss = m(x[:, :-1], targets=x[:, 1:])
            loss.backward()
            opt.step()
        if i == 1:
            sd_m = copy.deepcopy(m2.state_dict())
            sd_o = copy.deepcopy(opt2.state_dict())
            m2 = _tiny_model(seed=999)
            m2.load_state_dict(sd_m)
            opt2 = MuonAdamW(
                m2, lr=1e-3, muon_lr=2e-3, weight_decay=0.1, betas=(0.9, 0.95),
                cautious_wd=cautious_wd, normuon=normuon,
            )
            opt2.load_state_dict(sd_o)

    for (n1, p1), (n2, p2) in zip(m1.named_parameters(), m2.named_parameters()):
        assert n1 == n2
        assert torch.allclose(p1, p2, atol=1e-6, rtol=1e-5), f"Mismatch in {n1}"


def test_checkpoint_mismatch_guard_for_muon_variants():
    m = _tiny_model(seed=5)
    opt_std = MuonAdamW(m, lr=1e-3, muon_lr=2e-3, weight_decay=0.1, betas=(0.9, 0.95))
    opt_cwd = MuonAdamW(m, lr=1e-3, muon_lr=2e-3, weight_decay=0.1, betas=(0.9, 0.95), cautious_wd=True)
    opt_nm = MuonAdamW(m, lr=1e-3, muon_lr=2e-3, weight_decay=0.1, betas=(0.9, 0.95), normuon=True)

    with pytest.raises(ValueError, match="cautious_wd"):
        opt_cwd.load_state_dict(opt_std.state_dict())
    with pytest.raises(ValueError, match="normuon"):
        opt_nm.load_state_dict(opt_std.state_dict())


def test_train_cli_parses_phase_d_flags(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["train.py", "--data-dir", "data/ultrafineweb_3b", "--cautious-wd", "--normuon", "--normuon-beta2", "0.97"],
    )
    args = train_mod.parse_args()
    assert args.cautious_wd is True
    assert args.normuon is True
    assert args.normuon_beta2 == pytest.approx(0.97)
