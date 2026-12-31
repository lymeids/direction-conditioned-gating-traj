"""P2 Pre-experiment: Directional asymmetric lag analysis for Vehicle-Pedestrian interactions.

Important methodological safeguards (per HAD-LSTM research plan):
1. Pair selection uses ONLY history-window criteria (<= t0) to avoid future leakage.
2. Evaluates partial correlation controlling for the target agent's own lag-1 autocorrelation.
3. Includes permutation / time-shuffle control (seed=42) to flag spurious 2 Hz co-variation.
4. Explicitly discloses 2 Hz (0.5 s/step) resolution limit: sub-0.5 s lags collapse into lag-0.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from preexp_common import (
    DEFAULT_TRAIN_NPZ,
    DEFAULT_VAL_NPZ,
    DT_SEC,
    compute_kinematics,
    get_full_trajectory,
    load_multiagent_npz,
    save_json,
)

OUT_DIR = Path(r"d:\Projects\my-paper\data\preexp")
DIST_THRESHOLD_M = 12.0
LAGS = (0, 1, 2, 3)  # k=0..3 steps => 0.0, 0.5, 1.0, 1.5 s
N_PERM = 200
SEED = 42


def extract_vp_pairs(
    npz_path: Path,
    dist_thresh: float = DIST_THRESHOLD_M,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract close Vehicle-Pedestrian interaction pairs filtered strictly on history <= t0.

    Returns:
        veh_speed: [P, T_speed] vehicle speed sequence across history+future (T_speed = 16).
        ped_speed: [P, T_speed] pedestrian speed sequence across history+future (T_speed = 16).
        min_hist_dist: [P] minimum pairwise distance in the observed history window.
    """
    data = load_multiagent_npz(npz_path)
    full_xy, mask, atype = get_full_trajectory(data)  # [S, N, 17, 2]
    hist_xy = data["history"]  # [S, N, 5, 2]

    kin = compute_kinematics(full_xy, dt=DT_SEC)
    speed = kin["speed"]  # [S, N, 16]

    veh_seqs: List[np.ndarray] = []
    ped_seqs: List[np.ndarray] = []
    min_dists: List[float] = []

    for s_idx in range(full_xy.shape[0]):
        v_idx = np.where(mask[s_idx] & (atype[s_idx] == 1))[0]
        p_idx = np.where(mask[s_idx] & (atype[s_idx] == 2))[0]
        if v_idx.size == 0 or p_idx.size == 0:
            continue

        # Pairwise distance across history steps [|V|, |P|, 5]
        v_hist = hist_xy[s_idx, v_idx][:, None, :, :]
        p_hist = hist_xy[s_idx, p_idx][None, :, :, :]
        dists = np.linalg.norm(v_hist - p_hist, axis=-1)
        pair_min = dists.min(axis=-1)

        # Require at least minimal motion in history by either party to avoid parked-car pairs
        v_hist_speed = speed[s_idx, v_idx, :4].max(axis=-1)
        p_hist_speed = speed[s_idx, p_idx, :4].max(axis=-1)

        for i_v, vi in enumerate(v_idx):
            for i_p, pj in enumerate(p_idx):
                if pair_min[i_v, i_p] <= dist_thresh and (v_hist_speed[i_v] >= 0.3 or p_hist_speed[i_p] >= 0.3):
                    veh_seqs.append(speed[s_idx, vi])
                    ped_seqs.append(speed[s_idx, pj])
                    min_dists.append(float(pair_min[i_v, i_p]))

    if not veh_seqs:
        return np.empty((0, 16)), np.empty((0, 16)), np.empty((0,))
    return np.stack(veh_seqs), np.stack(ped_seqs), np.array(min_dists, dtype=np.float32)


def partial_corr_with_lag1(target: np.ndarray, source: np.ndarray, self_lag1: np.ndarray) -> float:
    """Compute Pearson correlation between target and source after regressing out self_lag1."""
    if target.size < 10:
        return float("nan")
    X = np.column_stack([np.ones_like(self_lag1), self_lag1])
    beta_y, *_ = np.linalg.lstsq(X, target, rcond=None)
    beta_x, *_ = np.linalg.lstsq(X, source, rcond=None)
    res_y = target - X @ beta_y
    res_x = source - X @ beta_x
    denom = np.linalg.norm(res_y) * np.linalg.norm(res_x)
    if denom < 1e-12:
        return 0.0
    return float(np.dot(res_y, res_x) / denom)


def evaluate_directional_lags(
    src_delta: np.ndarray,
    tgt_delta: np.ndarray,
    rng: np.random.Generator,
) -> List[Dict]:
    """Evaluate partial correlation at lags k=0..3 with partner-permutation null control.

    Args:
        src_delta: [P, T_d] source speed change sequence.
        tgt_delta: [P, T_d] target speed change sequence.
    """
    results: List[Dict] = []
    n_pairs, t_len = tgt_delta.shape

    for k in LAGS:
        # Target t starts at max(1, k) so self_lag1 (t-1) and source (t-k) are both valid
        t_start = max(1, k)
        y = tgt_delta[:, t_start:].reshape(-1)
        y_lag1 = tgt_delta[:, t_start - 1 : t_len - 1].reshape(-1)
        x = src_delta[:, t_start - k : t_len - k].reshape(-1)

        obs_r = partial_corr_with_lag1(y, x, y_lag1)

        # Pair-level permutation control (breaks true interactive coupling while preserving autocorrelation)
        null_rs = np.empty(N_PERM, dtype=np.float64)
        for p in range(N_PERM):
            perm_idx = rng.permutation(n_pairs)
            x_perm = src_delta[perm_idx, t_start - k : t_len - k].reshape(-1)
            null_rs[p] = partial_corr_with_lag1(y, x_perm, y_lag1)

        p_val = float((np.sum(np.abs(null_rs) >= abs(obs_r)) + 1) / (N_PERM + 1))
        results.append(
            {
                "lag_steps": k,
                "lag_sec": round(k * DT_SEC, 2),
                "n_samples": int(y.size),
                "partial_corr": round(obs_r, 5),
                "perm_null_mean": round(float(np.mean(null_rs)), 5),
                "perm_null_std": round(float(np.std(null_rs)), 5),
                "perm_p_value": round(p_val, 4),
            }
        )
    return results


def run_split(split_name: str, npz_path: Path, rng: np.random.Generator) -> Dict:
    veh_spd, ped_spd, min_dists = extract_vp_pairs(npz_path)
    if veh_spd.shape[0] == 0:
        return {"split": split_name, "num_pairs": 0, "v_to_p": [], "p_to_v": []}

    # Use speed-change magnitude (or signed delta_v) to measure behavioral adjustment
    veh_dv = np.diff(veh_spd, axis=-1)  # [P, 15]
    ped_dv = np.diff(ped_spd, axis=-1)

    v_to_p = evaluate_directional_lags(veh_dv, ped_dv, rng)
    p_to_v = evaluate_directional_lags(ped_dv, veh_dv, rng)

    return {
        "split": split_name,
        "num_pairs": int(veh_spd.shape[0]),
        "dist_threshold_m": DIST_THRESHOLD_M,
        "median_min_hist_dist_m": round(float(np.median(min_dists)), 3),
        "v_to_p_delta_v": v_to_p,
        "p_to_v_delta_v": p_to_v,
    }


def main() -> None:
    rng = np.random.default_rng(SEED)
    reports = [
        run_split("mini_train", DEFAULT_TRAIN_NPZ, rng),
        run_split("mini_val", DEFAULT_VAL_NPZ, rng),
    ]
    out_json = OUT_DIR / "p2_lag_analysis.json"
    out_csv = OUT_DIR / "p2_lag_table.csv"

    save_json(
        {
            "experiment": "P2_asymmetric_lag_analysis",
            "dt_sec": DT_SEC,
            "resolution_warning": "nuScenes is 2 Hz (0.5 s/step); reaction delays < 0.5 s cannot be resolved separately from lag-0 co-variation.",
            "reports": reports,
        },
        out_json,
    )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["split", "num_pairs", "direction", "lag_steps", "lag_sec", "partial_corr", "perm_null_std", "perm_p_value"],
        )
        writer.writeheader()
        for rep in reports:
            for dkey, dlabel in [("v_to_p_delta_v", "V->P"), ("p_to_v_delta_v", "P->V")]:
                for row in rep[dkey]:
                    writer.writerow({"split": rep["split"], "num_pairs": rep["num_pairs"], "direction": dlabel, **{k: row[k] for k in ["lag_steps", "lag_sec", "partial_corr", "perm_null_std", "perm_p_value"]}})

    print(f"[P2] Saved JSON -> {out_json}")
    print(f"[P2] Saved CSV  -> {out_csv}")
    for rep in reports:
        print(f"\n--- {rep['split']} (V-P pairs={rep['num_pairs']}, median min_dist={rep.get('median_min_hist_dist_m')} m) ---")
        for dkey, dlabel in [("v_to_p_delta_v", "V->P"), ("p_to_v_delta_v", "P->V")]:
            line = " | ".join(f"k={r['lag_steps']}({r['lag_sec']}s): r={r['partial_corr']:+.4f}(p={r['perm_p_value']:.3f})" for r in rep[dkey])
            print(f"  {dlabel}: {line}")


if __name__ == "__main__":
    main()
