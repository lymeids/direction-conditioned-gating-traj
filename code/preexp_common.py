"""Shared utilities for HAD-LSTM P1/P2/P3 pre-experiments on nuScenes multi-agent NPZ."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

DEFAULT_TRAIN_NPZ = Path(r"D:\Project\test_anaconda\third_week\outputs\nuscenes_train_multiagent.npz")
DEFAULT_VAL_NPZ = Path(r"D:\Project\test_anaconda\third_week\outputs\nuscenes_val_multiagent.npz")
DT_SEC = 0.5
LOW_SPEED_THRESHOLD_MPS = 0.3

TYPE_NAMES = {
    1: "Vehicle",
    2: "Pedestrian",
    3: "Bicycle/Motorcycle",
}


def load_multiagent_npz(npz_path: Path) -> Dict[str, np.ndarray]:
    """Load nuScenes multi-agent NPZ with standard field validation."""
    if not npz_path.exists():
        raise FileNotFoundError(f"NPZ file not found: {npz_path}")
    raw = np.load(npz_path, allow_pickle=True)
    required = {"history", "future", "agent_mask", "agent_type", "num_agents"}
    missing = required - set(raw.files)
    if missing:
        raise KeyError(f"Missing keys in {npz_path}: {sorted(missing)}")
    return {k: raw[k] for k in raw.files}


def wrap_angle_rad(angle: np.ndarray) -> np.ndarray:
    """Wrap angle differences into [-pi, pi]."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def compute_kinematics(
    traj_xy: np.ndarray,
    dt: float = DT_SEC,
    low_speed_thresh: float = LOW_SPEED_THRESHOLD_MPS,
) -> Dict[str, np.ndarray]:
    """Compute velocity, speed, acceleration, and speed-masked heading changes.

    Args:
        traj_xy: Position tensor of shape [..., T, 2] in meters.
        dt: Sampling interval in seconds (0.5 s for nuScenes 2 Hz).
        low_speed_thresh: Speed threshold below which heading is marked invalid.

    Returns:
        Dictionary of kinematic arrays aligned to step differences.
    """
    vel = np.diff(traj_xy, axis=-2) / dt  # [..., T-1, 2]
    speed = np.linalg.norm(vel, axis=-1)  # [..., T-1]
    accel_vec = np.diff(vel, axis=-2) / dt  # [..., T-2, 2]
    accel_mag = np.linalg.norm(accel_vec, axis=-1)  # [..., T-2]
    speed_delta = np.abs(np.diff(speed, axis=-1))  # [..., T-2]

    heading = np.arctan2(vel[..., 1], vel[..., 0])  # [..., T-1]
    raw_dtheta = np.abs(wrap_angle_rad(np.diff(heading, axis=-1)))  # [..., T-2]
    heading_valid = (speed[..., 1:] >= low_speed_thresh) & (speed[..., :-1] >= low_speed_thresh)
    heading_delta_deg = np.where(heading_valid, np.degrees(raw_dtheta), np.nan)

    return {
        "vel": vel,
        "speed": speed,
        "accel_mag": accel_mag,
        "speed_delta": speed_delta,
        "heading_valid": heading_valid,
        "heading_delta_deg": heading_delta_deg,
    }


def summarize_array(values: np.ndarray) -> Dict[str, float]:
    """Return robust summary statistics ignoring NaNs."""
    clean = values[np.isfinite(values)]
    if clean.size == 0:
        return {"n": 0, "mean": float("nan"), "std": float("nan"), "median": float("nan"), "p90": float("nan"), "max": float("nan")}
    return {
        "n": int(clean.size),
        "mean": float(np.mean(clean)),
        "std": float(np.std(clean)),
        "median": float(np.median(clean)),
        "p90": float(np.percentile(clean, 90)),
        "max": float(np.max(clean)),
    }


def save_json(data: dict, out_path: Path) -> None:
    """Write formatted JSON with UTF-8 encoding."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def get_full_trajectory(dataset: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Concatenate history and future into [S, N, T_total, 2] alongside mask and type."""
    full_xy = np.concatenate([dataset["history"], dataset["future"]], axis=2)
    mask = dataset["agent_mask"] > 0.5
    agent_type = dataset["agent_type"]
    return full_xy, mask, agent_type
