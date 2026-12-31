"""Perturb future labels in memory to check history-only selection, using real validation windows."""
import json
from pathlib import Path
import numpy as np
import p2_trainval as p2
import p3_trainval as p3
import p3_lstm_forget_gate_probe as baseline
from preexp_common import load_multiagent_npz
ROOT=Path(__file__).resolve().parents[1]

def main():
    path=ROOT/'data/trainval/nuscenes_trainval_val.npz'
    d={k:v[:1000].copy() for k,v in load_multiagent_npz(path).items()}
    for mod in (p2,p3,baseline):mod.load_multiagent_npz=lambda path:d
    original=p2.extract(path)
    before=baseline.prepare_agent_tensors(path)
    dyn_before=p3.dynamic_close(path)
    # Deliberate destructive perturbation of in-memory labels only, never saved as research data.
    d['future'][:]=np.nan
    altered=p2.extract(path)
    after=baseline.prepare_agent_tensors(path)
    dyn_after=p3.dynamic_close(path)
    checks={f'p2_{name}_unchanged':bool(np.array_equal(original[i],altered[i])) for i,name in [(2,'dynamic_mask'),(3,'scene_ids'),(4,'window_ids')]}
    checks.update({f'p3_{name}_unchanged':bool(np.array_equal(before[name],after[name])) for name in ('feat','agent_type','close_vp','abrupt')})
    checks['p3_dynamic_close_unchanged']=bool(np.array_equal(dyn_before[0],dyn_after[0]))
    # Compare optimized partial correlation with ordinary least squares on real finite values.
    y=original[1][:100,1:].ravel();x=original[0][:100,1:].ravel();z=original[1][:100,:-1].ravel()
    design=np.column_stack([np.ones(len(z)),z]);rx=x-design@np.linalg.lstsq(design,x,rcond=None)[0];ry=y-design@np.linalg.lstsq(design,y,rcond=None)[0]
    err=abs(p2.pcorr(y,x,z)-float(np.corrcoef(rx,ry)[0,1]))
    checks['partial_corr_matches_lstsq']=bool(err<1e-10)
    result=dict(checks=checks,all_pass=all(checks.values()),validation_windows=1000,partial_corr_absolute_error=err,boundary='Tests thresholds/features only. Future annotation availability still determines source cohort; temporal continuity audit is separate.')
    assert result['all_pass']
    (ROOT/'data/preexp_trainval/selection_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
