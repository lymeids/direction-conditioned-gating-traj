"""TASK-002: strictly synchronized sample-grid windows with raw timestamp provenance."""
import ast,json,time,hashlib
from pathlib import Path
import numpy as np
from pyquaternion import Quaternion
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.splits import create_splits_scenes
ROOT=Path(__file__).resolve().parents[1]
REF=Path('D:/Project/test_anaconda/third_week')
OUT=ROOT/'data/trainval_v2'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    start=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True)
    for split in ('train','val'):
        if (OUT/f'nuscenes_trainval_{split}_v2.npz').exists():raise FileExistsError('v2 output already exists')
    ns=dict(np=np,Quaternion=Quaternion,MAX_AGENTS=64,OBS_LEN=5,PRED_LEN=12)
    refs={}
    for p in [REF/'build_multiagent_sample.py',REF/'build_multiagent_dataset.py']:
        refs[str(p)]=sha(p);tree=ast.parse(p.read_text(encoding='utf-8-sig'))
        exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef)],type_ignores=[]),str(p),'exec'),ns)
    nusc=NuScenes(version='v1.0-trainval',dataroot='D:/task/datasets/nuscenes/transformer',verbose=True)
    splits=create_splits_scenes();reports={};sets={}
    for split in ('train','val'):
        scenes=[s for s in nusc.scene if s['name'] in splits[split]]
        fields=('history','future','agent_mask','agent_type','num_agents','original_num_agents','sample_tokens','scene_tokens','instance_tokens','timestamps_us','dt_sec','sample_grid_tokens','annotation_tokens')
        out={k:[] for k in fields};bad_dt=0;incomplete=0;candidates=0;fewer_two=0
        for si,scene in enumerate(scenes):
            grid=[];tok=scene['first_sample_token']
            while tok:
                s=nusc.get('sample',tok);assert s['scene_token']==scene['token'];grid.append(s);tok=s['next']
            by_instance=[{nusc.get('sample_annotation',a)['instance_token']:nusc.get('sample_annotation',a) for a in s['anns']} for s in grid]
            for t0 in range(4,len(grid)-12):
                window=grid[t0-4:t0+13];timestamps=np.array([s['timestamp'] for s in window],dtype=np.int64);dt=np.diff(timestamps)/1e6;candidates+=1
                if np.any((dt<.35)|(dt>.65)):
                    bad_dt+=1;continue
                ego=ns['get_ego_pose'](nusc,grid[t0]);hist=[];future=[];cats=[];ids=[];anns=[]
                for inst,a0 in by_instance[t0].items():
                    cat=a0['category_name']
                    if not ns['is_valid_agent'](cat) or ns['get_distance_to_ego'](a0['translation'],ego)>50:continue
                    chain=[by_instance[j].get(inst) for j in range(t0-4,t0+13)]
                    if any(a is None for a in chain):incomplete+=1;continue
                    assert all(a['sample_token']==s['token'] for a,s in zip(chain,window))
                    # Preserve reference rounding and coordinate convention for matched sensitivity.
                    xy=np.array([a['translation'][:2] for a in chain],dtype=np.float32)
                    xy=ns['global_to_ego'](xy,ego)
                    hist.append(xy[:5]);future.append(xy[5:]);cats.append(cat);ids.append(inst);anns.append([a['token'] for a in chain])
                if len(hist)<2:fewer_two+=1;continue
                result=dict(history=np.stack(hist),future=np.stack(future),categories=cats)
                values=ns['pad_multiagent_sample'](result)
                keep=np.arange(len(ids)) if len(ids)<=64 else np.argsort(np.linalg.norm(result['history'][:,-1],axis=1))[:64]
                idpad=np.full(64,'',dtype='<U32');apad=np.full((64,17),'',dtype='<U32')
                idpad[:len(keep)]=np.array(ids)[keep];apad[:len(keep)]=np.array(anns)[keep]
                for k,v in zip(fields[:6],values):out[k].append(v)
                for k,v in dict(sample_tokens=grid[t0]['token'],scene_tokens=scene['token'],instance_tokens=idpad,timestamps_us=timestamps,dt_sec=dt,sample_grid_tokens=[s['token'] for s in window],annotation_tokens=apad).items():out[k].append(v)
            if (si+1)%50==0:print(split,si+1,'/',len(scenes),'windows',len(out['history']),flush=True)
        arrays={k:np.asarray(v) for k,v in out.items()};dest=OUT/f'nuscenes_trainval_{split}_v2.npz';np.savez_compressed(dest,**arrays)
        sets[split]={k:set(arrays[k].ravel())-{''} for k in ('scene_tokens','sample_tokens','instance_tokens','sample_grid_tokens')}
        dts=arrays['dt_sec'].ravel();reports[split]=dict(path=str(dest),sha256=sha(dest),official_scenes=len(scenes),represented_scenes=len(sets[split]['scene_tokens']),windows=len(arrays['history']),agent_windows=int(arrays['agent_mask'].sum()),candidate_grid_windows=candidates,excluded_dt_windows=bad_dt,excluded_incomplete_agent_candidates=incomplete,excluded_fewer_than_two_windows=fewer_two,dt_sec=dict(min=float(dts.min()),median=float(np.median(dts)),max=float(dts.max())),class_agent_windows={str(i):int(((arrays['agent_type']==i)&(arrays['agent_mask']>0)).sum()) for i in (1,2,3)},truncated_windows=int((arrays['original_num_agents']>64).sum()),shapes={k:list(a.shape) for k,a in arrays.items()})
        print(json.dumps(reports[split]),flush=True)
    overlap={k:len(sets['train'][k]&sets['val'][k]) for k in sets['train']};assert not any(overlap.values())
    for p,h in refs.items():assert sha(Path(p))==h
    result=dict(task_id='TASK-002',version='v1.0-trainval',raw_scenes=len(nusc.scene),raw_samples=len(nusc.sample),obs_len=5,pred_len=12,max_agents=64,nominal_dt_sec=.5,dt_acceptance_bounds=[.35,.65],alignment='Exact consecutive scene sample tokens, no interpolation, full annotation coverage',splits=reports,overlap=overlap,reference_sha256=refs,builder_sha256=sha(Path(__file__)),elapsed_seconds=time.perf_counter()-start,caveat='Complete-future cohort selection persists. Actual intervals vary; primary matched analyses use nominal 0.5s.')
    (OUT/'dataset_manifest_v2.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
if __name__=='__main__':main()
