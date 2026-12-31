"""Use saved v1 predictions on unchanged retained trajectories to separate cohort from retraining effects."""
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def ids(path):
    with np.load(path) as z:
        mask=z['agent_mask']>0;tokens=z['sample_tokens'];inst=z['instance_tokens']
    return [(str(tokens[w]),str(inst[w,j])) for w,j in zip(*np.where(mask))]
def load(path):
    with np.load(path) as z:return {k:z[k] for k in z.files}
def main():
    a=ids(ROOT/'data/trainval/nuscenes_trainval_val.npz');b=ids(ROOT/'data/trainval_v2/nuscenes_trainval_val_v2.npz');index={k:i for i,k in enumerate(a)};ix=np.array([index[k] for k in b])
    old=load(ROOT/'data/preexp_trainval/p3_agent_metrics.npz');new=load(ROOT/'data/preexp_trainval_v2/p3_agent_metrics.npz')
    assert len(ix)==len(new['ade']);assert np.array_equal(old['abrupt'][ix],new['abrupt'])
    masks=dict(All=np.ones(len(ix),bool),Vehicle=new['agent_type']==1,Pedestrian=new['agent_type']==2,Smooth=~new['abrupt'],Abrupt=new['abrupt'],Close_VP=new['close_vp'],Non_Close_VP=~new['close_vp'],Dynamic_Close_VP=new['dynamic_close_vp'])
    result={}
    for g,m in masks.items():
        result[g]=dict(n=int(m.sum()),v1_model_on_v2_cohort={k:float(old[k][ix][m].mean()) for k in ('ade','fde','forget_gate_mean','forget_gate_last_step')},v2_model_on_v2_cohort={k:float(new[k][m].mean()) for k in ('ade','fde','forget_gate_mean','forget_gate_last_step')})
    removed=np.ones(len(a),bool);removed[ix]=False;ra=removed&old['abrupt']
    output=dict(method='Cache-based matched evaluation: trajectories/features identical and ProbeLSTM is agent-local. Same v2 subgroup masks applied to both models; no additional training.',groups=result,removed_v1_abrupt=dict(n=int(ra.sum()),ade=float(old['ade'][ra].mean()),fde=float(old['fde'][ra].mean())),caveat='One seed; between-model difference also includes changed minibatch order and optimization after cohort change, not an isolated causal effect.')
    (ROOT/'data/preexp_trainval_v2/p3_fixed_model_comparison.json').write_text(json.dumps(output,indent=2),encoding='utf-8');print(json.dumps(output))
if __name__=='__main__':main()
