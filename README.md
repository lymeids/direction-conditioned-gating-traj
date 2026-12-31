# Direction-Conditioned Gating for Heterogeneous Vehicle–Pedestrian Trajectory Prediction

Official code, keyframe-continuity audit manifests, and aggregated validation tables for:

> **Direction-Conditioned Gating for Heterogeneous Vehicle–Pedestrian Trajectory Prediction: A Controlled Comparison of Input Concatenation, Forget-Gate, Output-Gate, and Decoupled Dual-Gate Routing**

## 1. Repository Contents
- `code/`:
  - Benchmark construction & continuity audit: `build_trainval_v2.py`, `audit_trainval_v2.py`
  - Controlled models & unit tests: `had_data.py`, `had_models.py`, `m5_ablation_models.py`, `test_had_suite.py`, `test_m5_ablation.py`
  - Training & evaluation: `run_m5_formal.py`, `run_m5_ablation.py`, `eval_m5_formal.py`, `eval_m5_ablation.py`
  - Figure generation: `plot_m6_method_figures.py`, `plot_m5_ablation.py`, `plot_m5_results.py`
- Root manifests & aggregated validation results:
  - `dataset_manifest_v2.json`, `independent_audit_v2.json`, `split_manifest.json`
  - `m5_combined_main_table.csv`, `m5_combined_horizon_breakdown.csv`, `m5_combined_paired_scene_stats.csv`, `m5_combined_physical_metrics.csv`, `m5_combined_scene_ade12.csv`, `m5_combined_last_epoch.csv`

## 2. Environment
Tested with `Python 3.10`, `PyTorch 2.5.1` (`CUDA 12.4`), and `NumPy 1.26.4`.

## 3. Data Notice
Raw `nuScenes v1.0-trainval` data are **not redistributed** in this repository and must be downloaded from the official [nuScenes website](https://www.nuscenes.org/) under its official terms of use. After placing the raw dataset locally and updating local paths in the scripts, run `code/build_trainval_v2.py` and `code/audit_trainval_v2.py` to reproduce the zero-skip `trainval_v2` splits (`fit_train` 620 / `dev` 69 / `val` 147 scenes).
