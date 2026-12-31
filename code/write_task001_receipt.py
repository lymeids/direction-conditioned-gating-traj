"""Assemble TASK-001 receipt tables directly from executed JSON/CSV outputs."""
import csv,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads((ROOT/p).read_text(encoding='utf-8'))
def table(rows,cols):
    return '\n'.join(['| '+' | '.join(cols)+' |','| '+' | '.join(['---']*len(cols))+' |']+['| '+' | '.join(str(r[c]) for c in cols)+' |' for r in rows])
def main():
    manifest=read('data/trainval/dataset_manifest.json');audit=read('data/trainval/independent_audit.json');p2=read('data/preexp_trainval/p2_lag_analysis.json');p3=read('data/preexp_trainval/p3_lstm_probe.json')
    lines=['# TASK-001 Execution & Independent Review Receipt','',
    '- Agent: Codex; date: 2026-12-12 (Asia/Shanghai).',
    '- Execution: COMPLETE; scientific interpretation: PROVISIONAL, temporal continuity repair required.',
    '- M3 acceptance remains with Antigravity. STATUS.md, TASK.md and manuscript files were not edited.',
    '- TASK-000 initial receipt preserved as handoff/RECEIPT.task000.md.',
    '', '## Critical finding: annotation-chain gaps', '',
    'The exact reference extractor follows annotation prev/next pointers, which may skip sample keyframes. It assumes a uniform 0.5-second interval afterward. Independent audit against raw metadata found:', '',
    table([dict(split=s,**{k:v for k,v in a.items() if k in ['agent_windows_checked','history_windows_with_skipped_keyframes','full_windows_with_skipped_keyframes']},max_interval_seconds=a['interval_seconds']['max']) for s,a in audit['splits'].items()],['split','agent_windows_checked','history_windows_with_skipped_keyframes','full_windows_with_skipped_keyframes','max_interval_seconds']), '',
    'Affected trajectories can have different effective times at matching array indices, so pair speed correlations can compare nonsynchronous observations. Nominal 2-second history / 6-second future and lag seconds are not valid for every retained track. The required reference-compatible outputs are preserved, but no H2 mechanism should be frozen from them. Fix shared sample-grid alignment and retain timestamps/masks in a versioned dataset, then rerun sensitivity analyses. This review identifies the repair; it does not silently change the requested reference protocol.', '',
    '## Dataset and leakage verification','',
    table([dict(split=s,assigned_scenes=a['official_scene_count'],represented_scenes=a['represented_scene_count'],windows=a['windows'],agent_windows=a['agent_windows']) for s,a in manifest['splits'].items()],['split','assigned_scenes','represented_scenes','windows','agent_windows']), '',
    f"Raw metadata: {manifest['raw_scenes']} scenes, {manifest['raw_samples']} samples. All 850 scenes were visited; 12 yield no eligible window. Overlap independently checked: {audit['overlap']}.",
    'Reference functions are loaded as AST function definitions only, avoiding source module top-level directory creation and bytecode writes. SHA256 of both reference scripts was identical before and after extraction. No truncation above 64 agents occurred. NPZ includes original required fields plus scene_tokens and instance_tokens.',
    'Shape, finiteness, mask counts, sample uniqueness and scene mapping passed. Future-label perturbation on 1,000 actual validation windows left P2 pair membership and P3 features/subgroups unchanged. Optimized partial correlation agreed with least-squares residual correlation (see selection_verification.json).',
    'Cohort eligibility nevertheless requires complete future annotations; this is retrospective survivorship selection, not a fully prospective cohort. Adjacent windows and repeated agents are not independent replicates.', '',
    '## P1: descriptive motion heterogeneity','']
    with (ROOT/'data/preexp_trainval/p1_summary.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    lines += [table(rows,['split','class','agent_instances','stationary_step_ratio','moving_speed_median','heading_deg_p90','abrupt_step_ratio']), '',
    'H1: category-related motion differences are descriptively supported in both splits. They do not prove physical turning bounds or that pedestrians have universally more abrupt motion: the composite abrupt ratio is higher for vehicles in this extraction. Speed distribution, annotation quality, low-speed heading masks and temporal gaps require controlled interpretation.', '',
    '## P2: all-close and dynamic-only directional associations','',
    'Signed speed changes over history+future; partial correlation controls target lag-1. Thresholds use history only. Dynamic requires EACH partner to have >=0.3 m/s in >=2 historical steps OR >=1 m net historical displacement. Close distance <=12 m; all-close permits either partner moving. 200 partner permutations (seed42); 500 paired scene bootstrap replicates (seed43).', '',
    table([dict(split=r['split'],subset=r['subset'],pair_windows=r['num_pair_windows'],scenes=r['num_scenes']) for r in p2['reports']],['split','subset','pair_windows','scenes']), '',
    'Full exact r, p, BH q and scene intervals for all 32 comparisons are in data/preexp_trainval/p2_lag_table.csv. Dynamic-only results:', '',
    table([r for r in p2['table'] if r['subset']=='dynamic_only'],['split','direction','lag_steps','partial_corr','perm_p_value','scene_boot_ci_low','scene_boot_ci_high']), '',
    'H2: weak exploratory directional structure, not established asymmetric reaction times. Dynamic lag1 has a small negative P->V correlation in both splits, while V->P is close to zero; the unadjusted paired scene contrast excludes zero in both splits. Lag2 directional contrast does not replicate. Lag0 is the largest association, but cannot establish temporal ordering. Global partner permutation is not a calibrated population test under shared scenes, repeated windows and common stimuli; BH does not correct that design problem, and bootstrap percentile intervals are not multiplicity-adjusted. Temporal gaps further undermine interpreting k as k*0.5 seconds.', '',
    '## P3: standard LSTM probe','',
    f"Device: {p3['device_name']}; PyTorch {p3['torch_version']}; seed {p3['seed']}; epochs {p3['epochs']}; batch {p3['batch_size']}; lr {p3['learning_rate']}; training time {p3['train_seconds']} seconds. Same ProbeLSTM architecture; batch increased from mini's16 to1024. Fixed final checkpoint, no validation-based epoch selection.",
    f"Training MSE: {p3['training_history'][0]['train_mse']} -> {p3['training_history'][-1]['train_mse']}. Single run, not proof of optimal convergence.", '',
    table([dict(group=g,**m) for g,m in p3['val_metrics'].items()],['group','n_agents','n_scenes','ade_m','fde_m','forget_gate_mean','forget_gate_last_step']), '',
    'H3: historical speed-jump cases show larger baseline errors; this motivates further controlled comparisons but does not validate HAD-LSTM or causal usefulness of a forget gate. The mini finding that all close V-P cases have higher error DOES NOT replicate: Close_VP ADE is below Non_Close_VP. Dynamic close cases have higher error but speed/category composition can explain it. Smooth means no historical speed jump >1 m/s, not a turn-free trajectory. The probe contains no social interaction input; additional features, parameter count and gate placement need matched ablations.', '',
    '## 2 Hz / inD recommendation','',
    'nuScenes 2 Hz annotations are verified in the [official tutorial](https://www.nuscenes.org/tutorials/nuscenes_tutorial.html). The inD author paper reports 25 Hz (Table I), and track-wide Bayesian smoothing (section IV.D): [paper](https://arxiv.org/pdf/1911.07602). [Current official format](https://levelxdata.com/wp-content/uploads/2024/03/inD-Format_1_1.pdf) provides recording frameRate metadata.',
    'Recommendation: first repair continuity and narrow H2 to predictive direction-dependent historical weighting if staying with nuScenes. If the intended contribution remains fine reaction-delay identification, use higher-rate observations such as inD after access and metadata checks, with event definitions and smoothing sensitivity; 25 Hz alone does not prove causal latency. Interpolating 2 Hz data cannot add measured temporal information. No inD acquisition was performed.', '',
    '## Commands, outputs and verification','',
    'Working directory D:/Projects/my-paper; interpreter D:/anaconda/envs/tuduipytorch/python.exe. Successful build, P1, P2, bootstrap, P3, audit rerun and selection verification have retained logs. The first audit run was interrupted after detecting inefficient repeated NPZ decompression; it produced no accepted audit, and the corrected run completed. A process-list diagnostic was denied by the sandbox; cancellation used the owned execution session.', '',
    'Reproduction commands below use -B to suppress bytecode caches. Actual specialist P2/P3 commands omitted -B; actual bootstrap ran separately, as recorded in stats-task001.md. Final P2 entry point now includes bootstrap, so the separate bootstrap command is optional.', '',
    '```powershell',
    "& 'D:/anaconda/envs/tuduipytorch/python.exe' -u -B code/build_trainval_multiagent.py",
    "& 'D:/anaconda/envs/tuduipytorch/python.exe' -u -B code/p1_trainval.py",
    "& 'D:/anaconda/envs/tuduipytorch/python.exe' -u -B code/p2_trainval.py",
    "& 'D:/anaconda/envs/tuduipytorch/python.exe' -u -B -c \"import sys; sys.path.insert(0,'code'); import p2_trainval; p2_trainval.scene_bootstrap()\"",
    "& 'D:/anaconda/envs/tuduipytorch/python.exe' -u -B code/p3_trainval.py",
    "& 'D:/anaconda/envs/tuduipytorch/python.exe' -u -B code/audit_trainval.py",
    "& 'D:/anaconda/envs/tuduipytorch/python.exe' -u -B code/verify_task001_selection.py", '```', '',
    'Builder refuses to overwrite existing NPZ. Other experiment reruns target their trainval result paths; archive existing outputs before a revised run. Exact artifacts and SHA256 are in data/preexp_trainval/task001_artifact_manifest.json. Statistical specialist return and execution record are in handoff/stats-task001.md and its linked records. Original mini scripts/results were preserved.', '',
    '## Next action for Antigravity','',
    'Review this receipt and dispatch a versioned temporal-continuity repair and rerun before accepting M3 or freezing H2. Stage decision and manuscript changes remain with Antigravity.']
    receipt=ROOT/'handoff/RECEIPT.md'; backup=ROOT/'handoff/RECEIPT.task000.md'
    if not backup.exists():backup.write_bytes(receipt.read_bytes())
    receipt.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    paths=list((ROOT/'data/trainval').glob('*'))+list((ROOT/'data/preexp_trainval').glob('*'))+list((ROOT/'handoff').glob('task001*'))+list((ROOT/'handoff').glob('stats-task001*'))+[ROOT/'code'/n for n in ['build_trainval_multiagent.py','p1_trainval.py','p2_trainval.py','p3_trainval.py','audit_trainval.py','verify_task001_selection.py','write_task001_receipt.py']]+[ROOT/'literature/task001-temporal-resolution-verification.md']
    paths += [ROOT/'code'/n for n in ['preexp_common.py','p1_heterogeneous_motion_stats.py','p2_asymmetric_lag_analysis.py','p3_lstm_forget_gate_probe.py']]
    inventory=[]
    for p in paths:
        if p.is_file() and p.name!='task001_artifact_manifest.json':
            inventory.append(dict(path=str(p),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    (ROOT/'data/preexp_trainval/task001_artifact_manifest.json').write_text(json.dumps(inventory,indent=2),encoding='utf-8')
    print(f'Receipt written, {len(inventory)} inventoried files')

if __name__=='__main__':main()
