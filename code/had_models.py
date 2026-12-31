"""Controlled trajectory prediction family. Each forward returns t0-relative offsets."""
import torch
from torch import nn
from had_data import features, interaction_geometry

FAMILY = ("CV", "LSTM_Std", "LSTM_Std_Matched", "LSTM_InputConcat",
          "LSTM_OutputGate", "HAD_LSTM_Sym", "HAD_LSTM", "HAD_LSTM_Lag")
WIDTHS = {"LSTM_Std_Matched": 66, "LSTM_InputConcat": 60}
EMB = 8


class CV(nn.Module):
    def forward(self, history, mask, types, hist_dt, trace=False):
        p = history.masked_fill(~mask[..., None, None], 0.)
        v = (p[:, :, -1] - p[:, :, -2]) / hist_dt[:, -1, None, None]
        steps = torch.arange(1, 13, device=p.device, dtype=p.dtype) * .5
        pred = v[:, :, None] * steps[:, None]
        return (pred, {}) if trace else pred


class Interaction(nn.Module):
    """Shared geometry and class-specific motion. W is a learned diagonal map per ordered pair."""
    def __init__(self, name, hidden):
        super().__init__()
        self.symmetric = name == "HAD_LSTM_Sym"
        self.lagged = name == "HAD_LSTM_Lag"
        self.enc = nn.Linear(9, 3 * 2 * EMB)
        self.geometry = nn.Linear(5, EMB)
        self.direction = nn.Embedding(1 if self.symmetric else 9, EMB)
        nn.init.normal_(self.direction.weight, mean=1., std=.1)
        if self.lagged:
            self.past = nn.Linear(hidden, EMB, bias=False)
            self.lag_logits = nn.Embedding(9, 3)
            nn.init.zeros_(self.lag_logits.weight)

    def encode(self, x, cls):
        # Three disjoint banks of rows implement the three class encoders.
        code = (cls - 1).clamp_min(0)
        b, n, t, _ = x.shape
        idx = code[:, :, None, None, None].expand(-1, -1, t, 1, 2 * EMB)
        banks = self.enc(x).view(b, n, t, 3, 2 * EMB)
        motion, sync = banks.gather(3, idx).squeeze(3).tanh().chunk(2, -1)
        ordered = 3 * code[:, None, :] + code[:, :, None]
        if self.symmetric:
            ordered = torch.zeros_like(ordered)
        return motion, sync, ordered

    def forward(self, pos, vel, mask, sync, ordered, past):
        geom, pairs = interaction_geometry(pos, vel, mask)
        source = sync[:, None, :, :]
        if self.lagged and past:
            # Only existing states participate in normalization. No same-step h.
            weights = self.lag_logits(ordered)[..., :1 + len(past)].softmax(-1)
            source = weights[..., :1] * source
            for k, state in enumerate(reversed(past), start=1):
                source = source + weights[..., k:k+1] * self.past(state)[:, None]
        message = self.direction(ordered) * source + self.geometry(geom).tanh()
        weight = pairs.to(pos.dtype) * torch.exp(-geom[..., -1] / 20.)
        norm = weight.sum(2, keepdim=True).clamp_min(1e-8)
        return (message * (weight / norm)[..., None]).sum(2)


class TrajectoryLSTM(nn.Module):
    """Explicit LSTM gates in i,f,g,o order, exposing every recurrent prefix for tests."""
    def __init__(self, name):
        super().__init__()
        self.name = name
        self.hidden_dim = h = WIDTHS.get(name, 64)
        self.concat = name == "LSTM_InputConcat"
        self.social = None if name in FAMILY[1:3] else Interaction(name, h)
        self.x_gate = nn.Linear(4 + (2 * EMB if self.concat else 0), 4 * h)
        self.h_gate = nn.Linear(h, 4 * h)
        if self.social and not self.concat:
            self.mod = nn.Linear(2 * EMB, h, bias=False)
        self.decoder = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 24))

    def forward(self, history, mask, types, hist_dt, trace=False):
        x, p, cls = features(history, mask, types, hist_dt)
        b, n, t, _ = x.shape
        active = mask[..., None]
        h = x.new_zeros((b, n, self.hidden_dim))
        c = torch.zeros_like(h)
        states, forget = [], []
        if self.social:
            motion, sync, ordered = self.social.encode(x, cls)
        for step in range(t):
            base = x[:, :, step, :4]
            if self.social:
                z = self.social(p[:, :, step], base[..., 2:4], mask,
                                sync[:, :, step], ordered, states[-2:])
                context = torch.cat((motion[:, :, step], z), -1)
                if self.concat:
                    base = torch.cat((base, context), -1)
            i, f, g, o = (self.x_gate(base) + self.h_gate(h)).chunk(4, -1)
            if self.social and not self.concat:
                if self.name == "LSTM_OutputGate":
                    o = o + self.mod(context)
                else:
                    f = f + self.mod(context)
            f = f.sigmoid() * active
            c = (f * c + i.sigmoid() * g.tanh()) * active
            h = o.sigmoid() * c.tanh()
            states.append(h)
            if trace:
                forget.append(f)
        pred = (self.decoder(h) * active).view(b, n, 12, 2)
        if trace:
            return pred, {"hidden": torch.stack(states, 2), "forget": torch.stack(forget, 2)}
        return pred


def build_model(name):
    if name not in FAMILY:
        raise ValueError(f"Unknown model {name}")
    return CV() if name == "CV" else TrajectoryLSTM(name)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
