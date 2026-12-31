"""Agent-window weighted metrics, evaluated at prefixes of one 12-step forecast."""
import torch

HORIZONS = (3, 4, 6, 12)
GROUPS = ("All", "Vehicle", "Pedestrian", "Smooth", "Abrupt_SpeedJump>1.0", "Dynamic_Close_VP")


def group_masks(history, mask, types):
    # The historical strata reproduce TASK-002 nominal-dt definitions independently
    # of the choice of dt for model features.
    p = history.masked_fill(~mask[..., None, None], 0.)
    speed = (p - p[:, :, -1:]).diff(dim=2).norm(dim=-1) / .5
    abrupt = speed.diff(dim=2).abs().amax(-1) > 1.
    moving = (((p.diff(dim=2).norm(dim=-1) / .5 >= .3).sum(-1) >= 2)
              | ((p[:, :, -1] - p[:, :, 0]).norm(dim=-1) >= 1.))
    v, ped = mask & (types == 1), mask & (types == 2)
    vp = (v & moving)[:, :, None] & (ped & moving)[:, None, :]
    nearby = ((p[:, :, None] - p[:, None]).square().sum(-1).amin(-1) <= 100.)
    edges = vp & nearby
    return torch.stack((mask, v, ped, mask & ~abrupt, mask & abrupt,
                        edges.any(1) | edges.any(2)), -1)


class Evaluator:
    def __init__(self, device):
        self.totals = torch.zeros(len(GROUPS), 13, dtype=torch.float64, device=device)

    def update(self, pred, target, groups):
        dist = (pred - target).norm(dim=-1).masked_fill(~groups[..., :1], 0.)
        weights = groups.flatten(0, 1).double().T
        self.totals[:, 0] += weights.sum(1)
        self.totals[:, 1:] += weights @ dist.flatten(0, 1).double()

    def result(self):
        if not self.totals.isfinite().all():
            raise FloatingPointError("Non-finite validation metrics")
        result = {}
        for group, row in zip(GROUPS, self.totals.cpu().tolist()):
            n = int(row[0])
            result[group] = {"n": n, "horizons": {
                str(h): {"ADE_m": sum(row[1:h+1]) / (n*h) if n else None,
                         "FDE_m": row[h] / n if n else None} for h in HORIZONS}}
        return result
