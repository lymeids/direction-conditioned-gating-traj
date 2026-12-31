"""Verify final output consistency and record exact artifact hashes for TASK-002."""
import csv,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'data/preexp_trainval_v2'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def main():
    checks={}
    for stem in ('p2_lag','p2_accel_lag'):
        result=json.loads((OUT/f'{stem}_analysis.json').read_text(encoding='utf-8'))
        with (OUT/f'{stem}_table.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
        assert len(rows)==len(result['table'])==32
        for row,r in zip(rows,result['table']):
            for k in ('partial_corr','perm_p_value','scene_boot_ci_low','scene_boot_ci_high'):assert float(row[k])==r[k]
        checks[stem+'_csv_json_match']=True
    p3=json.loads((OUT/'p3_lstm_probe.json').read_text(encoding='utf-8'))
    with (OUT/'p3_stratified_metrics.csv').open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            for k in ('n_agents','ade_m','fde_m','forget_gate_mean','forget_gate_last_step'):assert float(row[k])==p3['val_metrics'][row['group']][k]
    assert (p3['epochs'],p3['seed'],p3['batch_size'],p3['learning_rate'],p3['device'])==(30,42,1024,.001,'cuda')
    checks['p3_csv_json_and_settings_match']=True
    checks['receipt_archive_hash_matches']=sha(ROOT/'handoff/RECEIPT.task001.md')=='91762cf2ea9ac54271dcce7d7f0cd1c2f89d819de4025a945f91b3b2a155f965'
    assert checks['receipt_archive_hash_matches']
    manifest=json.loads((ROOT/'data/trainval_v2/dataset_manifest_v2.json').read_text())
    for split in ('train','val'):assert sha(Path(manifest['splits'][split]['path']))==manifest['splits'][split]['sha256']
    checks['dataset_manifest_hashes_match']=True
    checks['independent_audit_pass']=json.loads((ROOT/'data/trainval_v2/independent_audit_v2.json').read_text())['all_pass']
    checks['protected_files_unchanged']=json.loads((ROOT/'handoff/task002-preservation-result.json').read_text())['unchanged']
    assert all(checks.values())
    (OUT/'final_verification.json').write_text(json.dumps(dict(all_pass=True,checks=checks),indent=2),encoding='utf-8')
    paths=list((ROOT/'data/trainval_v2').glob('*'))+list(OUT.glob('*'))+list((ROOT/'handoff').glob('task002*'))+[ROOT/'handoff/RECEIPT.md',ROOT/'handoff/RECEIPT.task001.md',ROOT/'handoff/stats-task002.md']
    sources=['build_trainval_v2.py','audit_trainval_v2.py','p1_trainval_v2.py','p2_trainval_v2.py','p3_trainval_v2.py','compare_task002_cohorts.py','compare_task002_fixed_model.py','verify_task002.py','write_task002_receipt.py','task002_preservation.py','finalize_task002.py','p1_heterogeneous_motion_stats.py','p3_lstm_forget_gate_probe.py','preexp_common.py']
    paths += [ROOT/'code'/s for s in sources]
    inventory=[dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(set(paths)) if p.is_file() and p.name!='task002_artifact_manifest.json']
    (OUT/'task002_artifact_manifest.json').write_text(json.dumps(inventory,indent=2),encoding='utf-8')
    print(json.dumps(dict(all_pass=True,checks=checks,artifacts=len(inventory))))
if __name__=='__main__':main()
