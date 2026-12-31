"""Independent checks on real v2 inputs and recorded results; perturb future only in memory."""
import json
from pathlib import Path
import numpy as np
import p2_trainval_v2 as p2
import p3_trainval_v2 as p3
import p3_lstm_forget_gate_probe as baseline
ROOT=Path(__file__).resolve().parents[1]
def main():
    path=ROOT/'data/trainval_v2/nuscenes_trainval_val_v2.npz'
    d={k:v[:1000].copy() for k,v in p2.load_multiagent_npz(path).items()}
    for mod in (p2,p3,baseline):mod.load_multiagent_npz=lambda path:d
    before=p2.extract(path);feat=baseline.prepare_agent_tensors(path);close=p3.dynamic_close(path)
    d['future'][:]=np.nan
    after=p2.extract(path);feat_after=baseline.prepare_agent_tensors(path);close_after=p3.dynamic_close(path)
    checks={f'p2_{name}':bool(np.array_equal(before[i],after[i])) for i,name in [(2,'dynamic_mask'),(3,'scene_ids'),(4,'window_ids')]}
    checks.update({f'p3_{k}':bool(np.array_equal(feat[k],feat_after[k])) for k in ('feat','agent_type','close_vp','abrupt')})
    checks['p3_dynamic_close']=bool(np.array_equal(close[0],close_after[0]))
    y=before[1][:100,1:].ravel();x=before[0][:100,1:].ravel();z=before[1][:100,:-1].ravel()
    X=np.column_stack([np.ones(len(z)),z]);rx=x-X@np.linalg.lstsq(X,x,rcond=None)[0];ry=y-X@np.linalg.lstsq(X,y,rcond=None)[0]
    err=abs(p2.pcorr(y,x,z)-np.corrcoef(rx,ry)[0,1]);checks['pcorr_lstsq']=bool(err<1e-10)
    result=dict(all_pass=all(checks.values()),checks=checks,validation_windows=1000,partial_corr_absolute_error=float(err),scope='Threshold/feature independence from future labels within already selected cohort; not prospective cohort proof.')
    assert result['all_pass'];(ROOT/'data/preexp_trainval_v2/selection_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(result)
if __name__=='__main__':main()
