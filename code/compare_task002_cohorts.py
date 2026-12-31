"""Match real v1/v2 agent-windows and quantify abrupt attrition without retraining confounding."""
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def load(path):
    with np.load(path) as z:return {k:z[k] for k in ('history','future','agent_mask','sample_tokens','instance_tokens')}
def abrupt(h):
    speed=np.linalg.norm(np.diff(h,axis=-2),axis=-1)/.5
    return np.max(np.abs(np.diff(speed,axis=-1)),axis=-1)>1.
def main():
    result={}
    for split in ('train','val'):
        a=load(ROOT/f'data/trainval/nuscenes_trainval_{split}.npz');b=load(ROOT/f'data/trainval_v2/nuscenes_trainval_{split}_v2.npz')
        am=a['agent_mask']>0;bm=b['agent_mask']>0;aa=abrupt(a['history']);ba=abrupt(b['history'])
        lookup={(str(tok),str(a['instance_tokens'][w,j])):(w,j) for w,tok in enumerate(a['sample_tokens']) for j in np.flatnonzero(am[w])}
        matched=set();diff_hist=diff_fut=changed_flag=0
        for w,tok in enumerate(b['sample_tokens']):
            for j in np.flatnonzero(bm[w]):
                key=(str(tok),str(b['instance_tokens'][w,j]));assert key in lookup
                aw,aj=lookup[key];matched.add(key)
                diff_hist+=int(not np.array_equal(a['history'][aw,aj],b['history'][w,j]))
                diff_fut+=int(not np.array_equal(a['future'][aw,aj],b['future'][w,j]))
                changed_flag+=int(aa[aw,aj]!=ba[w,j])
        removed=set(lookup)-matched;removed_abrupt=sum(int(aa[lookup[k]]) for k in removed)
        result[split]=dict(v1_agent_windows=int(am.sum()),v2_agent_windows=int(bm.sum()),removed_agent_windows=len(removed),v1_abrupt=int(aa[am].sum()),v2_abrupt=int(ba[bm].sum()),removed_abrupt=int(removed_abrupt),matched_history_differences=diff_hist,matched_future_differences=diff_fut,matched_abrupt_flag_changes=changed_flag,all_v2_keys_in_v1=True)
        assert diff_hist==diff_fut==changed_flag==0
        print(split,result[split],flush=True)
    (ROOT/'data/preexp_trainval_v2/cohort_comparison.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
if __name__=='__main__':main()
