"""Aggregate TASK-004. Distances in metres. Rates are fractions in [0,1]."""
import csv
import json
import numpy as np
from had_data import DATA
from had_eval import GROUPS, HORIZONS
from had_models import FAMILY
from run_m5_formal import RUN, OUT, SEEDS, save, sha

VAL = DATA/'nuscenes_trainval_val_v2.npz'
MAIN = 'HAD_LSTM'


def write(name, rows):
    with (OUT/name).open('w', encoding='utf8',newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def stats(key, values):
    return {key+'_mean':float(np.mean(values)),
            key+'_sd':float(np.std(values,ddof=1)) if len(values)>1 else None}


def prepare():
    with np.load(VAL) as z:
        m = z['agent_mask'].astype(bool)
        w,slot = np.where(m)
        p = z['history'][m].astype(float)
        types = z['agent_type'][m]
        dt = z['dt_sec'][w,3,None]
        scenes, sid = np.unique(z['scene_tokens'][w],return_inverse=True)
        gt = z['future'][m].astype(float)
    assert len(scenes)==147 and len(w)==38879
    # Packed row-major active agents, each unordered pair counted once per window.
    pairs = np.hstack([np.array(np.triu_indices(len(ids),1))+ids[0]
                       for ids in np.split(np.arange(len(w)),m.sum(1).cumsum()[:-1])])
    i,j = pairs
    assert np.all(w[i]==w[j]) and np.all(i<j)
    r = np.array([0,1.,.3,.5])[types]
    masks = {'all':np.ones(len(i),bool),'vp':types[i]*types[j]==2,
             'vv':(types[i]==1)&(types[j]==1)}
    context = dict(veh=types==1, v0=(p[:,-1]-p[:,-2])/dt, pairs=pairs,
                   threshold=(r[i]+r[j])**2, masks=masks,w=w)
    return gt,p[:,-1:],scenes,sid,context


def physical(pos, origin, veh, v0, pairs, threshold, masks, w):
    vel = np.diff(pos[veh],axis=1,prepend=origin[veh])/.5
    prev = np.concatenate([v0[veh,None],vel[:,:-1]],axis=1)
    speed = np.linalg.norm(vel,axis=2)
    old = np.linalg.norm(prev,axis=2)
    fast = speed>30.
    accel = np.linalg.norm(vel-prev,axis=2)/.5>8.
    turn = ((speed>=1.5)&(old>=1.5)&
            ((vel*prev).sum(2)<speed*old*np.cos(np.pi/4)))
    flag = fast|accel|turn
    rates = dict(kin_frame=flag.mean(),kin_window=flag.any(1).mean(),speed_frame=fast.mean(),
                 accel_frame=accel.mean(),heading_frame=turn.mean())
    rates.update({f'kin_t{k+1}':x for k,x in enumerate(flag.mean(0))})
    i,j = pairs
    hit = np.zeros(len(i),bool)
    for start in range(0,len(i),16384):
        s = slice(start,start+16384)
        delta = pos[i[s]] - pos[j[s]]
        hit[s] = (np.einsum('ijk,ijk->ij',delta,delta)<threshold[s,None]).any(1)
    for name,mask in masks.items():
        rates['pair_'+name] = hit[mask].mean()
    rates['agent_involved'] = len(np.unique(pairs[:,hit]))/len(w)
    rates['window_any_pair'] = len(np.unique(w[i[hit]]))/(w[-1]+1)
    return {k:float(v) for k,v in rates.items()}


def aggregate():
    gt,origin,scenes,sid,ctx = prepare()
    denom = dict(vehicle_windows=int(ctx['veh'].sum()),vehicle_frames=int(ctx['veh'].sum())*12,
                 agents=len(gt),windows=int(ctx['w'][-1])+1,
                 **{'pairs_'+k:int(m.sum()) for k,m in ctx['masks'].items()})
    print('denominators',denom)
    physical_runs = {'GT':[physical(gt,origin,**ctx)]}
    table, main, final, scene_rows = [],[],[],[]
    per_scene = {}
    summary = dict(denominators=denom,models={},rates='fractions',sd='sample, ddof=1; null for singletons')
    groups = np.load(RUN/'CV.npz')['groups']
    for name in FAMILY:
        keys = [name] if name=='CV' else [f'{name}_{s}' for s in SEEDS]
        runs,errors,phys = [],[],[]
        for key in keys:
            rec = json.loads((RUN/(key+'.json')).read_text())
            assert all(sha(RUN/k)==v for k,v in rec['files'].items())
            if 'protocol' not in summary:
                summary['protocol'] = rec['protocol']
            assert rec['protocol']==summary['protocol']
            runs.append(rec)
            with np.load(RUN/(key+'.npz')) as a:
                assert np.array_equal(groups,a['groups'])
                errors.append(a['errors'].astype(float))
                phys.append(physical(a['pred']+origin,origin,**ctx))
        physical_runs[name] = phys
        errors = np.array(errors)
        base = dict(model=name,replicates=len(keys),params=runs[0]['params'],
                    **stats('ms',[r['inference']['ms'] for r in runs]))
        entry = dict(**base,selected=[r['selected'] for r in runs],runs=keys,metrics={})
        summary['models'][name] = entry
        for g,group in enumerate(GROUPS):
            take = groups[:,g]
            sizes = np.bincount(sid[take],minlength=len(scenes))
            keep = sizes>0
            entry['metrics'][group] = {}
            for h in HORIZONS:
                part = errors[:,take,:h]
                row = dict(**base,group=group,h=h,seconds=h*.5,n=int(take.sum()),scenes=int(keep.sum()))
                seed_values = {}
                for metric,values in [('ADE',part.mean(2)),('FDE',part[:,:,-1])]:
                    vals = values.mean(1)
                    by_scene = np.stack([np.bincount(sid[take],weights=x,minlength=len(scenes))[keep]/sizes[keep]
                                         for x in values])
                    row.update(stats(metric,vals))
                    row.update(stats('scene_'+metric,by_scene.mean(1)))
                    seed_values[metric] = vals.tolist()
                    if group=='All' and h==12 and metric=='ADE':
                        per_scene[name] = by_scene.mean(0)
                table.append(row)
                entry['metrics'][group][str(h)] = dict(**row,by_run=seed_values)
                if group=='All':
                    main.append(row)
                if name!='CV':
                    final.append(dict(model=name,group=group,h=h,**{
                        k:v for m in ('ADE','FDE') for k,v in stats(m,[
                            r['last_val'][group]['horizons'][str(h)][m+'_m'] for r in runs]).items()}))
        print(name,entry['selected'],entry['metrics']['All']['12']['ADE_mean'],flush=True)
    for idx,scene in enumerate(scenes):
        scene_rows.append(dict(scene=scene,n=int((sid==idx).sum()),**{k:v[idx] for k,v in per_scene.items()}))
    draws = np.random.default_rng(43).integers(len(scenes),size=(500,len(scenes)))
    paired = []
    for name in FAMILY[2:]:
        if name==MAIN:
            continue
        delta = per_scene[name]-per_scene[MAIN]
        lo,hi = np.percentile(delta[draws].mean(1),[2.5,97.5])
        paired.append(dict(baseline=name,target=MAIN,group='All',h=12,scenes=len(scenes),
                           delta_ADE_m=delta.mean(),lo95=lo,hi95=hi,
                           had_wins=int((delta>0).sum()),ties=int((delta==0).sum()),B=len(draws),seed=43))
    rates = [dict(model=name,replicates=len(rows),**denom,**{
        k:v for m in rows[0] for k,v in stats(m,[r[m] for r in rows]).items()})
        for name,rows in physical_runs.items()]
    write('m5_main_table.csv',main)
    write('m5_horizon_breakdown.csv',table)
    write('m5_last_epoch.csv',final)
    write('m5_scene_ade12.csv',scene_rows)
    write('m5_paired_scene_stats.csv',paired)
    write('m5_physical_metrics.csv',rates)
    summary.update(physical_by_run=physical_runs,physical=rates,paired=paired,last_epoch=final)
    save(OUT/'m5_summary.json',summary)
    print('summary complete',len(table),len(paired),len(rates))


if __name__=='__main__':
    aggregate()
