"""P3 Pre-experiment: Standard LSTMCell baseline & forget-gate probe across motion/interaction regimes."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from preexp_common import DEFAULT_TRAIN_NPZ, DEFAULT_VAL_NPZ, DT_SEC, load_multiagent_npz, save_json

OUT_DIR = Path(r"d:\Projects\my-paper\data\preexp")
SEED = 42
HIDDEN_DIM = 64
EPOCHS = 30
BATCH_SIZE = 16
LR = 1e-3
CLOSE_VP_DIST_M = 10.0


class ProbeLSTM(nn.Module):
    """Minimal displacement-predicting LSTMCell baseline that exposes exact forget gate vectors."""

    def __init__(self, input_dim: int = 4, hidden_dim: int = HIDDEN_DIM, pred_len: int = 12) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.pred_len = pred_len
        self.cell = nn.LSTMCell(input_dim, hidden_dim)
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, pred_len * 2),
        )

    def forward(self, seq_feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run LSTMCell over [M, T_obs, F] and return predicted future offsets + forget gates [M, T_obs, H]."""
        bsz, t_obs, _ = seq_feat.shape
        device = seq_feat.device
        h = torch.zeros(bsz, self.hidden_dim, device=device)
        c = torch.zeros(bsz, self.hidden_dim, device=device)

        # Extract exact weights from LSTMCell (PyTorch gate order: input, forget, cell, output)
        w_ih, w_hh = self.cell.weight_ih, self.cell.weight_hh
        b_ih, b_hh = self.cell.bias_ih, self.cell.bias_hh
        hs = self.hidden_dim

        forget_gates = []
        for t in range(t_obs):
            x_t = seq_feat[:, t, :]
            gates = x_t @ w_ih.t() + b_ih + h @ w_hh.t() + b_hh
            f_t = torch.sigmoid(gates[:, hs : 2 * hs])
            forget_gates.append(f_t)
            h, c = self.cell(x_t, (h, c))

        pred_offsets = self.decoder(h).view(bsz, self.pred_len, 2)
        return pred_offsets, torch.stack(forget_gates, dim=1)


def prepare_agent_tensors(npz_path: Path) -> Dict[str, np.ndarray]:
    """Flatten valid agents into step-feature tensors [M, 5, 4] (rel_x, rel_y, vx, vy) + future."""
    data = load_multiagent_npz(npz_path)
    hist = data["history"]  # [S, N, 5, 2]
    fut = data["future"]  # [S, N, 12, 2]
    mask = data["agent_mask"] > 0.5
    atype = data["agent_type"]

    # Identify history-only close V-P interaction (<10 m) and abrupt motion flags per agent
    s_cnt, n_cnt = mask.shape
    is_close_vp = np.zeros((s_cnt, n_cnt), dtype=bool)
    for s in range(s_cnt):
        v_idx = np.where(mask[s] & (atype[s] == 1))[0]
        p_idx = np.where(mask[s] & (atype[s] == 2))[0]
        if v_idx.size == 0 or p_idx.size == 0:
            continue
        d = np.linalg.norm(hist[s, v_idx][:, None, :, :] - hist[s, p_idx][None, :, :, :], axis=-1).min(axis=-1)
        v_close = d.min(axis=1) <= CLOSE_VP_DIST_M
        p_close = d.min(axis=0) <= CLOSE_VP_DIST_M
        is_close_vp[s, v_idx] = v_close
        is_close_vp[s, p_idx] = p_close

    valid_hist = hist[mask]  # [M, 5, 2]
    valid_fut = fut[mask]  # [M, 12, 2]
    valid_type = atype[mask]
    valid_close_vp = is_close_vp[mask]

    # Local origin at last observed step t0 so position inputs are translation-invariant
    origin = valid_hist[:, -1:, :]
    rel_hist = valid_hist - origin
    rel_fut = valid_fut - origin

    vel = np.zeros_like(rel_hist)
    vel[:, 1:, :] = np.diff(rel_hist, axis=1) / DT_SEC
    speed = np.linalg.norm(vel[:, 1:, :], axis=-1)
    abrupt_flag = np.max(np.abs(np.diff(speed, axis=-1)), axis=-1) > 1.0

    feat = np.concatenate([rel_hist, vel], axis=-1).astype(np.float32)  # [M, 5, 4]
    return {
        "feat": feat,
        "target": rel_fut.astype(np.float32),
        "agent_type": valid_type,
        "close_vp": valid_close_vp,
        "abrupt": abrupt_flag,
    }


def evaluate_groups(
    pred: np.ndarray,
    target: np.ndarray,
    fgates: np.ndarray,
    atype: np.ndarray,
    close_vp: np.ndarray,
    abrupt: np.ndarray,
) -> Dict[str, Dict]:
    """Compute ADE, FDE, and forget-gate mean/std across subgroups."""
    err = np.linalg.norm(pred - target, axis=-1)  # [M, 12]
    ade = err.mean(axis=-1)
    fde = err[:, -1]
    fg_mean = fgates.mean(axis=(1, 2))
    fg_last = fgates[:, -1, :].mean(axis=-1)

    groups = {
        "All": np.ones(len(ade), dtype=bool),
        "Vehicle": atype == 1,
        "Pedestrian": atype == 2,
        "Smooth": ~abrupt,
        "Abrupt_SpeedJump>1.0": abrupt,
        "Close_VP_<=10m": close_vp,
        "Non_Close_VP": ~close_vp,
    }
    summary = {}
    for name, gmask in groups.items():
        n = int(gmask.sum())
        if n == 0:
            continue
        summary[name] = {
            "n_agents": n,
            "ade_m": round(float(ade[gmask].mean()), 4),
            "fde_m": round(float(fde[gmask].mean()), 4),
            "forget_gate_mean": round(float(fg_mean[gmask].mean()), 4),
            "forget_gate_last_step": round(float(fg_last[gmask].mean()), 4),
            "forget_gate_std": round(float(fg_mean[gmask].std()), 4),
        }
    return summary


def main() -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr = prepare_agent_tensors(DEFAULT_TRAIN_NPZ)
    va = prepare_agent_tensors(DEFAULT_VAL_NPZ)

    loader = DataLoader(
        TensorDataset(torch.from_numpy(tr["feat"]), torch.from_numpy(tr["target"])),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    model = ProbeLSTM(input_dim=4, hidden_dim=HIDDEN_DIM, pred_len=12).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            pred, _ = model(bx)
            loss = loss_fn(pred, by)
            loss.backward()
            opt.step()
            total_loss += float(loss.item()) * bx.size(0)
        if epoch in (1, 15, EPOCHS):
            print(f"[P3] Epoch {epoch:2d}/{EPOCHS} train_mse={total_loss / len(tr['feat']):.4f}")

    model.eval()
    with torch.no_grad():
        val_x = torch.from_numpy(va["feat"]).to(device)
        val_pred, val_fg = model(val_x)
        val_pred_np = val_pred.cpu().numpy()
        val_fg_np = val_fg.cpu().numpy()

    metrics = evaluate_groups(
        val_pred_np,
        va["target"],
        val_fg_np,
        va["agent_type"],
        va["close_vp"],
        va["abrupt"],
    )

    out_json = OUT_DIR / "p3_lstm_probe.json"
    out_csv = OUT_DIR / "p3_stratified_metrics.csv"
    save_json(
        {
            "experiment": "P3_standard_lstm_forget_gate_probe",
            "device": str(device),
            "seed": SEED,
            "epochs": EPOCHS,
            "train_agents": int(len(tr["feat"])),
            "val_agents": int(len(va["feat"])),
            "val_metrics": metrics,
        },
        out_json,
    )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["group", "n_agents", "ade_m", "fde_m", "forget_gate_mean", "forget_gate_last_step", "forget_gate_std"],
        )
        writer.writeheader()
        for gname, vals in metrics.items():
            writer.writerow({"group": gname, **vals})

    print(f"[P3] Saved JSON -> {out_json}")
    print(f"[P3] Saved CSV  -> {out_csv}")
    for gname, vals in metrics.items():
        print(
            f"  {gname:22s}: n={vals['n_agents']:4d}, ADE={vals['ade_m']:.4f} m, FDE={vals['fde_m']:.4f} m, "
            f"f_mean={vals['forget_gate_mean']:.4f}, f_last={vals['forget_gate_last_step']:.4f}"
        )


if __name__ == "__main__":
    main()
