"""Paired FP32 CPU intervention. Run from repository root with -m esperimento_4.probe_streams."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from model import MiniPLE, MiniPLEConfig
from validation_reference import VALIDATION_SHA256


@torch.inference_mode()
def probe(name, tokens):
    record = json.loads((Path(__file__).parent / "results" / name / "validation.json").read_text())
    path = Path(record["checkpoint"])
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != record["checkpoint_sha256"]:
        raise ValueError("Unexpected checkpoint")
    state = torch.load(path, map_location="cpu", weights_only=False)
    cfg = MiniPLEConfig.from_checkpoint(state["model_config"])
    cfg.attn_backend, cfg.loss_backend, cfg.gradient_checkpointing = "sdpa", "chunked", False
    model = MiniPLE(cfg).eval()
    model.load_state_dict(state["model"], strict=True)
    del state
    print(name, digest)
    for depth, strength in [(0, 1), (1, 0), (10, .5), (10, 0), (19, 0), (20, 0)]:
        fractions, losses = [], []

        def collapse(module, args, x):
            mean = x.mean(dim=2, keepdim=True)
            diff = x - mean
            fractions.append((diff.square().sum() / x.square().sum()).item())
            return mean + strength * diff

        hook = model.blocks[depth - 1].register_forward_hook(collapse) if depth else None
        try:
            for i in (0, 32, 64, 96):
                seq = tokens[i*2048:(i+1)*2048+1][None]
                losses.append(model(seq[:, :-1], seq[:, 1:]).item())
        finally:
            if hook:
                hook.remove()
        if not depth:
            baseline = np.array(losses)
        delta = np.array(losses) - baseline
        if not np.isfinite(delta).all() or (depth == 20 and abs(delta).max() > 1e-5):
            raise ValueError("Invalid losses or failed mean-pooling control")
        print(depth, strength, fractions, losses, "mean_delta_mN", 1000 * delta.mean())


if __name__ == "__main__":
    val = Path("data/ultrafineweb_3b/val_l2.bin")
    if hashlib.sha256(val.read_bytes()).hexdigest() != VALIDATION_SHA256:
        raise ValueError("Unexpected validation stream")
    ids = torch.from_numpy(np.fromfile(val, dtype=np.uint16).astype(np.int64))
    for run in ("pilot_300m_v8_mhc4_no_x0", "pilot_300m_v9_mhc2_dff3008"):
        probe(run, ids)
