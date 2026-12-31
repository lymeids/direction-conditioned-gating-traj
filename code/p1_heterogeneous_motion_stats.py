"""P1 Pre-experiment: Heterogeneous motion statistics across Vehicles, Pedestrians, and 2-Wheelers."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List

import numpy as np

from preexp_common import (
    DEFAULT_TRAIN_NPZ,
    DEFAULT_VAL_NPZ,
    DT_SEC,
    LOW_SPEED_THRESHOLD_MPS,
    TYPE_NAMES,
    compute_kinematics,
    load_multiagent_npz,
    save_json,
    summarize_array,
)

OUT_DIR = Path(r"d:\Projects\my-paper\data\preexp")


def analyze_split(split_name: str, npz_path: Path) -> Dict:
    """Compute per-class and speed-stratified motion statistics on history windows."""
    data = load_multiagent_npz(npz_path)
    hist = data["history"]  # [S, N, 5, 2]
    mask = data["agent_mask"] > 0.5
    atype = data["agent_type"]

    kin = compute_kinematics(hist, dt=DT_SEC, low_speed_thresh=LOW_SPEED_THRESHOLD_MPS)
    speed = kin["speed"]  # [S, N, 4]
    accel_mag = kin["accel_mag"]  # [S, N, 3]
    speed_delta = kin["speed_delta"]  # [S, N, 3]
    hdg_deg = kin["heading_delta_deg"]  # [S, N, 3]

    split_report: Dict = {
        "split": split_name,
        "source_npz": str(npz_path),
        "num_windows": int(hist.shape[0]),
        "classes": {},
    }

    speed_bins = [
        ("stationary_<0.3", 0.0, 0.3),
        ("slow_0.3_1.5", 0.3, 1.5),
        ("medium_1.5_5.0", 1.5, 5.0),
        ("fast_>5.0", 5.0, float("inf")),
    ]

    for tid, tname in TYPE_NAMES.items():
        cls_mask = mask & (atype == tid)
        n_agents = int(cls_mask.sum())
        if n_agents == 0:
            continue

        cls_speed = speed[cls_mask]
        cls_accel = accel_mag[cls_mask]
        cls_sdelta = speed_delta[cls_mask]
        cls_hdg = hdg_deg[cls_mask]
        stationary_ratio = float(np.mean(cls_speed < LOW_SPEED_THRESHOLD_MPS))

        # Abrupt motion: speed jump > 1.0 m/s or valid heading change > 30 deg in 0.5 s
        abrupt_speed = cls_sdelta > 1.0
        abrupt_turn = np.where(np.isfinite(cls_hdg), cls_hdg > 30.0, False)
        abrupt_any = abrupt_speed | abrupt_turn

        regimes = {}
        ref_speed = cls_speed[:, :-1]  # align with diff-2 shape [n_agents, 3]
        for label, lo, hi in speed_bins:
            in_bin = (ref_speed >= lo) & (ref_speed < hi)
            regimes[label] = {
                "step_count": int(in_bin.sum()),
                "accel_mag_mps2": summarize_array(cls_accel[in_bin]),
                "heading_delta_deg": summarize_array(cls_hdg[in_bin]),
            }

        split_report["classes"][tname] = {
            "agent_instances": n_agents,
            "stationary_step_ratio": stationary_ratio,
            "abrupt_step_ratio": float(np.mean(abrupt_any)),
            "speed_mps": summarize_array(cls_speed),
            "moving_speed_mps": summarize_array(cls_speed[cls_speed >= LOW_SPEED_THRESHOLD_MPS]),
            "accel_mag_mps2": summarize_array(cls_accel),
            "speed_delta_mps": summarize_array(cls_sdelta),
            "heading_delta_deg_masked": summarize_array(cls_hdg),
            "speed_regimes": regimes,
        }

    return split_report


def write_summary_csv(reports: List[Dict], csv_path: Path) -> None:
    """Save compact comparison CSV across splits and agent classes."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "split",
        "class",
        "agent_instances",
        "stationary_step_ratio",
        "abrupt_step_ratio",
        "speed_median",
        "speed_p90",
        "moving_speed_median",
        "accel_median",
        "accel_p90",
        "heading_deg_valid_n",
        "heading_deg_median",
        "heading_deg_p90",
    ]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rep in reports:
            for cls_name, stats in rep["classes"].items():
                writer.writerow(
                    {
                        "split": rep["split"],
                        "class": cls_name,
                        "agent_instances": stats["agent_instances"],
                        "stationary_step_ratio": round(stats["stationary_step_ratio"], 4),
                        "abrupt_step_ratio": round(stats["abrupt_step_ratio"], 4),
                        "speed_median": round(stats["speed_mps"]["median"], 4),
                        "speed_p90": round(stats["speed_mps"]["p90"], 4),
                        "moving_speed_median": round(stats["moving_speed_mps"]["median"], 4),
                        "accel_median": round(stats["accel_mag_mps2"]["median"], 4),
                        "accel_p90": round(stats["accel_mag_mps2"]["p90"], 4),
                        "heading_deg_valid_n": stats["heading_delta_deg_masked"]["n"],
                        "heading_deg_median": round(stats["heading_delta_deg_masked"]["median"], 4),
                        "heading_deg_p90": round(stats["heading_delta_deg_masked"]["p90"], 4),
                    }
                )


def main() -> None:
    reports = [
        analyze_split("mini_train", DEFAULT_TRAIN_NPZ),
        analyze_split("mini_val", DEFAULT_VAL_NPZ),
    ]
    out_json = OUT_DIR / "p1_stats.json"
    out_csv = OUT_DIR / "p1_summary.csv"
    save_json({"experiment": "P1_heterogeneous_motion_stats", "dt_sec": DT_SEC, "reports": reports}, out_json)
    write_summary_csv(reports, out_csv)
    print(f"[P1] Saved JSON -> {out_json}")
    print(f"[P1] Saved CSV  -> {out_csv}")
    for rep in reports:
        print(f"\n--- {rep['split']} ({rep['num_windows']} windows) ---")
        for cname, st in rep["classes"].items():
            print(
                f"  {cname:18s}: n={st['agent_instances']:4d}, "
                f"stat={st['stationary_step_ratio']:.3f}, abrupt={st['abrupt_step_ratio']:.3f}, "
                f"v_med={st['speed_mps']['median']:.3f}, v_mov_med={st['moving_speed_mps']['median']:.3f}, "
                f"a_p90={st['accel_mag_mps2']['p90']:.3f}, dtheta_p90={st['heading_delta_deg_masked']['p90']:.2f} deg"
            )


if __name__ == "__main__":
    main()
