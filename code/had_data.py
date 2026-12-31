"""Continuous v2 loader and history-only feature construction for TASK-003."""
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/trainval_v2"


class Windows(Dataset):
    def __init__(self, split):
        if split not in ("train", "val"):
            raise ValueError(split)
        self.path = DATA / f"nuscenes_trainval_{split}_v2.npz"
        with np.load(self.path, allow_pickle=False) as src:
            self.tensors = {k: torch.from_numpy(src[k]) for k in
                            ("history", "future", "agent_mask", "agent_type", "dt_sec")}
            self.scenes = set(src["scene_tokens"])
            self.tokens = set(src["sample_tokens"])
        d = self.tensors
        d["agent_mask"] = d["agent_mask"].bool()
        d["dt_sec"] = d["dt_sec"].float()
        n = len(self)
        valid = d["agent_mask"]
        if (d["history"].shape != (n, 64, 5, 2) or d["future"].shape != (n, 64, 12, 2)
                or d["dt_sec"].shape != (n, 16) or valid.shape != (n, 64)
                or d["agent_type"].shape != valid.shape or len(self.tokens) != n):
            raise ValueError("Unexpected v2 schema or duplicate sample")
        if not (((d["dt_sec"] >= .35) & (d["dt_sec"] <= .65)).all()
                and valid.any(1).all() and (d["agent_type"][valid] >= 1).all()
                and (d["agent_type"][valid] <= 3).all()
                and all(torch.isfinite(d[k][valid]).all() for k in ("history", "future"))):
            raise ValueError("Invalid interval, type, mask or coordinate")
        # Only the training runner crops trailing padding. Forward accepts arbitrary slots.
        self.widths = (valid.long() * torch.arange(1, 65)).amax(1)

    def __len__(self):
        return len(self.tensors["history"])

    def __getitem__(self, index):
        return {k: v[index] for k, v in self.tensors.items()}

    def batches(self, size, device, seed=None):
        order = torch.arange(len(self))
        if seed is not None:
            order = torch.randperm(len(self), generator=torch.Generator().manual_seed(seed))
        for ids in order.split(size):
            width = int(self.widths[ids].max())
            yield {k: (v[ids] if k == "dt_sec" else v[ids, :width]).to(device)
                   for k, v in self.tensors.items()}


def inputs(batch):
    """Explicit allowlist. Neither target coordinates nor future dt enter a model."""
    return (batch["history"], batch["agent_mask"], batch["agent_type"], batch["dt_sec"][:, :4])


def offsets(batch):
    return (batch["future"] - batch["history"][:, :, -1:]).masked_fill(
        ~batch["agent_mask"][..., None, None], 0.)


def features(history, mask, types, hist_dt):
    """Return [B,N,T,9] states, clean positions, and class IDs (0 for padding)."""
    p = history.masked_fill(~mask[..., None, None], 0.)
    cls = types.masked_fill(~mask, 0)
    # At each prefix end t, use displacement from its start to t.
    # Subtracting the final t0 from earlier inputs would violate prefix causality.
    rel = p - p[:, :, :1]
    dt = hist_dt[:, None, :, None]
    v = p.diff(dim=2) / dt
    a = v.diff(dim=2) / ((dt[:, :, 1:] + dt[:, :, :-1]) * .5)
    speed = v.norm(dim=-1)
    valid = (speed[:, :, 1:] >= .3) & (speed[:, :, :-1] >= .3)
    u, w = v[:, :, :-1], v[:, :, 1:]
    cross = u[..., 0] * w[..., 1] - u[..., 1] * w[..., 0]
    turn = torch.atan2(cross, (u * w).sum(-1)).masked_fill(~valid, 0.)
    second = torch.cat((a, valid[..., None], speed.diff(dim=2).abs()[..., None],
                        turn[..., None]), dim=-1)
    velocity = torch.cat((torch.zeros_like(p[:, :, :1]), v), dim=2)
    kin = torch.nn.functional.pad(second, (0, 0, 2, 0))
    return torch.cat((rel, velocity, kin), dim=-1), p, cls


def interaction_geometry(p, velocity, mask):
    """Rows are receivers i, columns are senders j. Units are m and m/s."""
    dp = p[:, None] - p[:, :, None]
    dv = velocity[:, None] - velocity[:, :, None]
    dist = dp.norm(dim=-1)
    pairs = mask[:, :, None] & mask[:, None, :] & (dist <= 20.)
    pairs = pairs & ~torch.eye(p.shape[1], dtype=torch.bool, device=p.device)
    return torch.cat((dp, dv, dist[..., None]), -1), pairs
