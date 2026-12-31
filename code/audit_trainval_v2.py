"""Independently audit every v2 annotation against raw identities, grid, times and coordinates."""
import json,time
from pathlib import Path
import numpy as np
from pyquaternion import Quaternion
from nuscenes.nuscenes import NuScenes
ROOT=Path(__file__).resolve().parents[1]
def main():
    start=time.perf_counter()
    n=NuScenes(version='v1.0-trainval',dataroot='D:/task/datasets/nuscenes/transformer',verbose=True)
    reports={};sets={}
    for split in ('train','val'):
        path=ROOT/f'data/trainval_v2/nuscenes_trainval_{split}_v2.npz'
        with np.load(path) as z:d={k:z[k] for k in z.files}
        mask=d['agent_mask']>0;assert np.array_equal(mask.sum(1),d['num_agents'])
        assert np.isfinite(d['history']).all() and np.isfinite(d['future']).all()
        checked=0;maxerr=0.;edges=0
        for w in range(len(mask)):
            grid=d['sample_grid_tokens'][w];times=np.array([n.get('sample',t)['timestamp'] for t in grid]);assert np.array_equal(times,d['timestamps_us'][w])
            assert grid[4]==d['sample_tokens'][w]
            for a,b in zip(grid,grid[1:]):
                assert n.get('sample',a)['next']==b and n.get('sample',b)['prev']==a;edges+=1
            assert all(n.get('sample',t)['scene_token']==d['scene_tokens'][w] for t in grid)
            dt=np.diff(times)/1e6;assert np.array_equal(dt,d['dt_sec'][w]);assert ((dt>=.35)&(dt<=.65)).all()
            cur=n.get('sample',grid[4]);sd=n.get('sample_data',cur['data']['LIDAR_TOP']);ego=n.get('ego_pose',sd['ego_pose_token'])
            origin=np.array(ego['translation'][:2],dtype=np.float32);rot=Quaternion(ego['rotation']).rotation_matrix[:2,:2]
            valid=np.flatnonzero(mask[w]);assert len(set(d['instance_tokens'][w,valid]))==len(valid)
            for j in valid:
                anns=[n.get('sample_annotation',t) for t in d['annotation_tokens'][w,j]]
                assert all(a['sample_token']==t and a['instance_token']==d['instance_tokens'][w,j] for a,t in zip(anns,grid))
                assert all(a['next']==b['token'] and b['prev']==a['token'] for a,b in zip(anns,anns[1:]))
                xy=np.array([a['translation'][:2] for a in anns],dtype=np.float32)
                expected=((xy-origin)@rot).astype(np.float32)
                actual=np.concatenate([d['history'][w,j],d['future'][w,j]])
                err=float(np.max(np.abs(expected-actual)));maxerr=max(maxerr,err);assert err<=1e-5;checked+=1
            if w%3000==0:print(split,w,'audited',flush=True)
        sets[split]={k:set(d[k].ravel())-{''} for k in ('scene_tokens','sample_tokens','sample_grid_tokens','instance_tokens')}
        assert len(sets[split]['sample_tokens'])==len(mask)
        all_dt=d['dt_sec'].ravel();reports[split]=dict(windows=len(mask),agent_windows=checked,grid_edges_checked=edges,skipped_keyframe_windows=0,skipped_keyframe_agent_windows=0,out_of_bounds_dt_windows=0,annotation_identity_checks=checked*17,max_coordinate_error_m=maxerr,dt_sec=dict(min=float(all_dt.min()),median=float(np.median(all_dt)),max=float(all_dt.max())),unique_instances=len(sets[split]['instance_tokens']))
        print(json.dumps(reports[split]),flush=True);del d
    overlap={k:len(sets['train'][k]&sets['val'][k]) for k in sets['train']};assert not any(overlap.values())
    result=dict(task_id='TASK-002',all_pass=True,splits=reports,overlap=overlap,elapsed_seconds=time.perf_counter()-start,caveat='Future availability is still a retrospective cohort criterion; no claim of wholly prospective sampling.')
    (ROOT/'data/trainval_v2/independent_audit_v2.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
if __name__=='__main__':main()
