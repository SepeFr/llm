"""Offline CPU diagnostic only. Run from repository root with python -m esperimento_4.probe_mhc."""
from dataclasses import replace
from pathlib import Path
import hashlib

import numpy as np
import torch

from model import MHCConn, MiniPLE, MiniPLEConfig, max_d_ff_under_cap
from validation_reference import VALIDATION_SHA256


@torch.inference_mode()
def main():
    path = Path("runs/pilot_300m_v8_mhc4_no_x0/final_l3_mix.pt")
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != "1e701b13aaea18fc6b90f30b4e29d7d44c845d3c48a904e0f6fa51a995f93460":
        raise ValueError("Unexpected checkpoint")
    print("checkpoint", digest)
    state = torch.load(path, map_location="cpu", weights_only=False)
    cfg = MiniPLEConfig.from_checkpoint(state["model_config"])
    cfg.attn_backend, cfg.loss_backend, cfg.gradient_checkpointing = "sdpa", "chunked", False
    model = MiniPLE(cfg).eval()
    model.load_state_dict(state["model"], strict=True)
    del state
    small = replace(cfg, mhc_streams=2)
    for c in (cfg, small, replace(small, d_ff=max_d_ff_under_cap(small))):
        with torch.device("meta"):
            print("streams, d_ff, params", c.mhc_streams, c.d_ff, MiniPLE(c).num_parameters())
    val = Path("data/ultrafineweb_3b/val_l2.bin")
    assert hashlib.sha256(val.read_bytes()).hexdigest() == VALIDATION_SHA256
    tokens = torch.from_numpy(np.fromfile(val, dtype=np.uint16).astype(np.int64))
    routers = [m for m in model.modules() if isinstance(m, MHCConn)]
    original = MHCConn.coefficients
    stats = []
    eye = torch.eye(4)

    def coefficients(self, x):
        pre, post, matrix = original(self, x)
        if mode == "reference":
            z = x.flatten(0, 1)
            gram = z @ z.transpose(-1, -2)
            eig = torch.linalg.eigvalsh(gram)
            stats.append(torch.stack([
                matrix.diagonal(dim1=-2, dim2=-1).mean(),
                matrix.std(dim=0).mean(),
                (eig[:, -2:].sum(1) / eig.sum(1).clamp_min(1e-12)).mean(),
                (matrix.sum(-1) - 1).abs().max(),
            ]))
        if mode == "identity":
            matrix = eye.expand_as(matrix)
        if mode == "static":
            matrix = means[self].expand_as(matrix)
        if mode == "calibrate":
            means[self] = matrix.mean(0)
        return pre, post, matrix

    means = {}
    MHCConn.coefficients = coefficients
    try:
        # Calibrate static matrices on a disjoint training prefix, never on validation.
        train = np.fromfile(val.with_name("stage1_l2.bin"), dtype=np.uint16, count=2048)
        mode = "calibrate"
        model._decoder(torch.from_numpy(train.astype(np.int64))[None])
        for mode, iters in (("reference", 20), ("sk5", 5), ("sk10", 10), ("static", 20), ("identity", 20)):
            for router in routers:
                router.sinkhorn_iters = iters
            losses = []
            for i in (0, 32, 64, 96):
                seq = tokens[i*2048:(i+1)*2048+1][None]
                losses.append(model(seq[:, :-1], seq[:, 1:]).item())
            print(mode, losses, "mean", np.mean(losses))
            if mode == "reference":
                rows = torch.stack(stats).reshape(4, len(routers), 4)
                print("router index, diagonal, token std, top2 energy, max row error")
                for i, row in enumerate(rows.mean(0)):
                    print(i, *row[:3].tolist(), rows[:, i, 3].max().item())
    finally:
        MHCConn.coefficients = original


if __name__ == "__main__":
    main()
