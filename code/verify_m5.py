"""Independent M5 audit. No import of the training runner or aggregation functions."""
import csv
import itertools
import json
from pathlib import Path
import numpy as np
import torch
from guard_m5 import ROOT, OUT, snapshot, sha
from had_models import build_model

DATA = ROOT/'data/trainval_v2'
RUN = OUT/'runs'
FAMILY = ('CV','LSTM_Std','LSTM_Std_Matched','LSTM_InputConcat','LSTM_OutputGate',
          'HAD_LSTM_Sym','HAD_LSTM','HAD_LSTM_Lag')
GROUPS = ('All','Vehicle','Pedestrian','Smooth','Abrupt_SpeedJump>1.0','Dynamic_Close_VP')
H = [3,4,6,12]


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def rows(file):
    with (OUT/file).open(encoding='utf8') as fp:
        return list(csv.DictReader(fp))


def near(a,b,tol=1e-9):
    assert np.allclose(a,b,rtol=0,atol=tol), (a,b)


def check_split():
    m = read(OUT/'split_manifest.json')
    sets = {}
    for label in ['train','val']:
        p = DATA/f'nuscenes_trainval_{label}_v2.npz'
        assert sha(p)==m['sha256'][label]
        with np.load(p) as z:
            tokens = z['scene_tokens']
            if label=='train':
                names = np.unique(tokens)
                np.random.default_rng(42).shuffle(names)
                parts = {'fit_train':names[69:],'dev':names[:69]}
            else:
                parts = {'val':np.unique(tokens)}
            for part,names in parts.items():
                sel = np.isin(tokens,names)
                rec = m['partitions'][part]
                assert sorted(names)==rec['scenes'] and sel.sum()==rec['windows']
                mask = z['agent_mask'][sel].astype(bool)
                assert mask.sum()==rec['agents']
                sets[part] = [set(names),set(z['sample_tokens'][sel]),
                              set(z['instance_tokens'][sel][mask]),set(z['sample_grid_tokens'][sel].flat)]
                assert '' not in set.union(*sets[part])
    overlap = {a+'_'+b:[len(i & j) for i,j in zip(sets[a],sets[b])]
               for a,b in itertools.combinations(sets,2)}
    assert all(not any(row) for row in overlap.values())
    return overlap


def check_checkpoint(key,rec):
    hist = rec['epochs']
    assert [r['epoch'] for r in hist]==list(range(1,31))
    for ep in hist:
        for label in ['fit_train','dev']:
            part = read(OUT/'split_manifest.json')['partitions'][label]
            assert all(ep[label][k]==part[k] for k in ['windows','agents'])
            assert ep[label]['mse']>0 and np.isfinite(ep[label]['ade'])
    best = min(hist,key=lambda x:x['dev']['ade'])
    b,l = [torch.load(RUN/(key+'.'+tag+'.pt'),weights_only=True,map_location='cpu')
           for tag in ('best','last')]
    assert rec['selected']==best['epoch']==b['epoch']==l['selected']
    assert best['dev']['ade']==b['dev_ade']==l['best_ade']
    assert hist==l['history'] and rec['protocol']==l['protocol']
    assert all(torch.equal(v,l['best'][k]) for k,v in b['model'].items())
    net = build_model(rec['model'])
    for weights in [l['model'],b['model']]:
        net.load_state_dict(weights)
        assert all(p.isfinite().all() for p in net.parameters())
    assert rec['params']==sum(p.numel() for p in net.parameters())
    assert all(int(s['step'])==30*((hist[0]['fit_train']['windows']+63)//64)
               for s in l['optimizer']['state'].values())
    if b['epoch']==30:
        assert rec['val']==rec['last_val']


def check_proxy(pos,history,dt,typ,w,pairs):
    vehicle = typ==1
    v = np.diff(np.concatenate([history[vehicle,-2:],pos[vehicle]],1),axis=1)
    v[:,0] /= dt[vehicle,None]
    v[:,1:] *= 2
    speeds = np.hypot(v[:,:,0],v[:,:,1])
    angles = np.arctan2(v[:,:,1],v[:,:,0])
    change = np.abs(np.diff(np.unwrap(angles,axis=1),axis=1))
    acc = np.diff(v,axis=1)*2
    bad = ((speeds[:,1:]>30)|(np.hypot(acc[:,:,0],acc[:,:,1])>8)|
           ((change>np.pi/4)&(np.minimum(speeds[:,1:],speeds[:,:-1])>=1.5)))
    a,b = pairs
    radii = np.choose(typ-1,[1.,.3,.5])
    hit = np.zeros(len(a),bool)
    for step in range(12):
        x,y = (pos[a,step]-pos[b,step]).T
        hit |= np.hypot(x,y)<radii[a]+radii[b]
    vp = ((typ[a]==1)&(typ[b]==2))|((typ[a]==2)&(typ[b]==1))
    vv = (typ[a]==1)&(typ[b]==1)
    return dict(kin_frame=bad.mean(),kin_window=bad.max(axis=1).mean(),pair_all=hit.mean(),
                pair_vp=hit[vp].mean(),pair_vv=hit[vv].mean(),
                agent_involved=len(np.union1d(a[hit],b[hit]))/len(w),
                window_any_pair=len(np.unique(w[a[hit]]))/len(np.unique(w)))


def audit():
    torch.set_num_threads(2)
    assert snapshot()==read(OUT/'protected_before.json')
    overlap = check_split()
    print('overlaps',overlap,flush=True)
    summary = read(OUT/'m5_summary.json')
    pro = summary['protocol']
    assert pro['split']==sha(OUT/'split_manifest.json') and pro['plan']==sha(OUT/'analysis_plan.md')
    assert all(sha(ROOT/'code'/k)==v for k,v in pro['sources'].items())
    assert pro['epochs']==30 and pro['seeds']==[42,43,44] and pro['batch']==64 and pro['lr']==.001
    with np.load(DATA/'nuscenes_trainval_val_v2.npz') as z:
        mask = z['agent_mask'].astype(bool)
        w,slot = np.nonzero(mask)
        history = z['history'][mask]
        gt = z['future'][mask]
        target = gt-history[:,-1:]
        typ = z['agent_type'][mask]
        scene = z['scene_tokens'][w]
        dt = z['dt_sec'][w,3].astype(float)
    with np.load(ROOT/'data/preexp_trainval_v2/p3_agent_metrics.npz') as ref:
        assert np.array_equal(typ,ref['agent_type']) and np.array_equal(scene,ref['scene_tokens'])
        groups = [typ>0,typ==1,typ==2,~ref['abrupt'],ref['abrupt'],ref['dynamic_close_vp']]
    unique = np.unique(scene)
    assert len(unique)==147
    # Independently enumerate co-occurring slots in the original padded grid.
    active = np.flatnonzero(mask.ravel())
    block,left,right = np.where(np.triu(mask[:,:,None]&mask[:,None,:],k=1))
    pairs = [np.searchsorted(active,block*mask.shape[1]+s) for s in (left,right)]
    assert len(left)==summary['denominators']['pairs_all']
    proxy_args = history.astype(float),dt,typ,w,pairs
    proxy = {'GT':[check_proxy(gt.astype(float),*proxy_args)]}
    table = rows('m5_horizon_breakdown.csv')
    assert [r for r in table if r['group']=='All']==rows('m5_main_table.csv')
    index = {(r['model'],r['group'],int(r['h'])):r for r in table}
    assert len(index)==len(table)==192
    last = {(r['model'],r['group'],int(r['h'])):r for r in rows('m5_last_epoch.csv')}
    assert len(last)==168
    worst = worst_pos = 0.
    scenes = {}
    selected = {}
    for name in FAMILY:
        all_errors = []
        proxy[name] = []
        selected[name] = []
        keys = ['CV'] if name=='CV' else [name+'_'+str(i) for i in [42,43,44]]
        model = summary['models'][name]
        assert model['runs']==keys
        records = []
        for key in keys:
            rec = read(RUN/(key+'.json'))
            records.append(rec)
            assert rec['protocol']==pro and rec['model']==name and rec['inference']['ms']>0
            assert all(sha(RUN/k)==v for k,v in rec['files'].items())
            if name!='CV':
                check_checkpoint(key,rec)
                selected[name].append(rec['selected'])
            with np.load(RUN/(key+'.npz')) as z:
                assert np.array_equal(z['groups'],np.stack(groups,1))
                pred,errors,f = z['pred'],z['errors'],z['forget']
                assert errors.shape==(len(w),12) and np.isfinite(errors).all()
                assert f.shape==(len(w),0 if name=='CV' else 5) and ((f>=0)&(f<=1)).all()
            rounded = np.linalg.norm(pred.astype(float)-target,axis=-1)
            near(errors,rounded,5e-5)
            worst_pos = max(worst_pos, float(np.max(np.abs(errors-rounded))))
            proxy[name].append(check_proxy(pred.astype(float)+history[:,-1:],*proxy_args))
            all_errors.append(errors.astype(float))
            for g,sel in zip(GROUPS,groups):
                for h in H:
                    r = rec['val'][g]['horizons'][str(h)]
                    near([r['ADE_m'],r['FDE_m']],[errors[sel,:h].mean(dtype=float),
                                                   errors[sel,h-1].mean(dtype=float)],1e-7)
        assert [r['selected'] for r in records]==model['selected']
        near(np.mean([r['inference']['ms'] for r in records]),model['ms_mean'])
        data = np.array(all_errors)
        scenes[name] = np.array([data[:,scene==s].mean() for s in unique])
        for g,sel in zip(GROUPS,groups):
            for h in H:
                row = index[name,g,h]
                sm = model['metrics'][g][str(h)]
                assert int(row['n'])==sel.sum()==sm['n']
                for k,mat in [('ADE',data[:,sel,:h].mean(axis=2)),('FDE',data[:,sel,h-1])]:
                    v = mat.mean(axis=1)
                    near(v,sm['by_run'][k])
                    if name!='CV':
                        final = np.array([r['last_val'][g]['horizons'][str(h)][k+'_m'] for r in records])
                        frow = last[name,g,h]
                        near([final.mean(),final.std(ddof=1)],[float(frow[k+'_mean']),float(frow[k+'_sd'])])
                    _,idx,counts = np.unique(scene[sel],return_inverse=True,return_counts=True)
                    equal = (mat/counts[idx]).sum(1)/len(counts)
                    near(equal.mean(),float(row['scene_'+k+'_mean']))
                    if len(equal)>1:
                        near(equal.std(ddof=1),float(row['scene_'+k+'_sd']))
                    for suffix,value in [('mean',v.mean()),('sd',v.std(ddof=1) if len(v)>1 else None)]:
                        col = k+'_'+suffix
                        if value is None:
                            assert sm[col] is None and not row[col]
                        else:
                            near(value,sm[col])
                            near(value,float(row[col]))
                            worst = max(worst,abs(float(row[col])-value))
        print('verified',name,selected[name],flush=True)
    for r in rows('m5_physical_metrics.csv'):
        name = r['model']
        for k in proxy[name][0]:
            vs = [p[k] for p in proxy[name]]
            near(vs,[p[k] for p in summary['physical_by_run'][name]])
            near(np.mean(vs),float(r[k+'_mean']))
            if len(vs)>1:
                near(np.std(vs,ddof=1),float(r[k+'_sd']))
    comparisons = rows('m5_paired_scene_stats.csv')
    assert len(comparisons)==5
    for row in comparisons:
        d = scenes[row['baseline']]-scenes['HAD_LSTM']
        rng = np.random.default_rng(43)
        means = [rng.choice(d,size=len(d),replace=True).mean() for _ in range(500)]
        near([d.mean(),*np.quantile(means,[.025,.975])],
             [float(row[k]) for k in ['delta_ADE_m','lo95','hi95']])
    assert len(rows('m5_physical_metrics.csv'))==9
    for r in rows('m5_scene_ade12.csv'):
        for name,values in scenes.items():
            near(float(r[name]),values[np.searchsorted(unique,r['scene'])])
    evidence = dict(overlaps=overlap,protected=True,selected=selected,epochs_checked=630,
                    rows=len(table),worst_aggregate_m=float(worst),worst_point_m=worst_pos,
                    proxy_series=sum(map(len,proxy.values())),paired=len(comparisons),
                    summary_sha256=sha(OUT/'m5_summary.json'))
    (OUT/'verification.json').write_text(json.dumps(evidence,indent=2))
    print(evidence)


if __name__=='__main__':
    audit()
