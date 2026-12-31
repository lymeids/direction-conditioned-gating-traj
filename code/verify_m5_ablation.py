"""Independent reaggregation of all 31 validation series and GT (no evaluator import)."""
import json
from unittest.mock import patch
import numpy as np
import torch
import verify_m5 as audit
from verify_m5 import near,read,check_proxy,DATA,GROUPS,H
from guard_m5_ablation import OUT,FORMAL,ROOT,inventory,sha
from m5_ablation_models import GateAblation,VARIANTS


def rows(label):
    return audit.rows(OUT/f'm5_combined_{label}.csv')


def check_stats(row,k,v):
    near(float(row[k+'_mean']),np.mean(v))
    if len(v)==1:
        assert row[k+'_sd'] in ('',None)
    else:
        near(float(row[k+'_sd']),np.std(v,ddof=1))


@torch.inference_mode()
def replay_dev():
    """Replay selected checkpoints on dev only, using independent indexing and reduction."""
    manifest = read(FORMAL/'split_manifest.json')
    with np.load(DATA/'nuscenes_trainval_train_v2.npz') as z:
        take = np.isin(z['scene_tokens'],manifest['partitions']['dev']['scenes'])
        hist,gt,typ,dt = [torch.from_numpy(z[k][take]) for k in
                          ('history','future','agent_type','dt_sec')]
        valid = torch.from_numpy(z['agent_mask'][take].astype(bool))
    assert int(valid.sum())==manifest['partitions']['dev']['agents']
    dev_errors = {}
    for name in VARIANTS:
        net = GateAblation(name).cuda().eval()
        for seed in (42,43,44):
            key = f'{name}_{seed}'
            state = torch.load(OUT/'runs'/(key+'.best.pt'),map_location='cpu',weights_only=True)
            net.load_state_dict(state['model'])
            total = 0.
            for i in range(0,len(valid),64):
                batch = slice(i,i+64)
                width = 1+int(valid[batch].nonzero()[:,1].max())
                mask = valid[batch,:width]
                h = hist[batch,:width]
                pred = net(h.cuda(),mask.cuda(),typ[batch,:width].cuda(),dt[batch,:4].float().cuda())
                residual = pred.cpu()[mask]-(gt[batch,:width]-h[:,:,-1:])[mask]
                total += residual.double().norm(dim=-1).sum().item()
            actual = total/(12*int(valid.sum()))
            near(actual,state['dev_ade'],2e-6)
            dev_errors[key] = abs(actual-state['dev_ade'])
    return dev_errors


def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    assert read(OUT/'protected_before.json')==inventory()
    s = read(OUT/'m5_combined_summary.json')
    assert s['formal_sha256']==sha(FORMAL/'m5_summary.json')
    assert sha(OUT/'split_manifest.json')==sha(FORMAL/'split_manifest.json')==s['protocol']['split']
    assert s['protocol']['plan']==sha(OUT/'analysis_plan.md')
    assert all(sha(ROOT/'code'/k)==v for k,v in s['protocol']['sources'].items())
    overlap = audit.check_split()
    with np.load(DATA/'nuscenes_trainval_val_v2.npz') as z:
        valid = z['agent_mask'].astype(bool)
        w,slot = np.where(valid)
        typ = z['agent_type'][valid]
        scene = z['scene_tokens'][w]
        p = z['history'][valid]
        dt = z['dt_sec'][w,3].astype(float)
        gt = z['future'][valid]
        offset = gt-p[:,-1:]
    with np.load(ROOT/'data/preexp_trainval_v2/p3_agent_metrics.npz') as ref:
        assert np.array_equal(typ,ref['agent_type']) and np.array_equal(scene,ref['scene_tokens'])
        masks = (typ>0,typ==1,typ==2,~ref['abrupt'],ref['abrupt'],ref['dynamic_close_vp'])
    scenes = np.unique(scene)
    assert len(scenes)==147 and len(w)==38879
    packed = np.flatnonzero(valid.ravel())
    window,i,j = np.where(np.triu(valid[:,:,None]&valid[:,None,:],k=1))
    pair = [np.searchsorted(packed,window*valid.shape[1]+a) for a in (i,j)]
    proxy_args = p.astype(float),dt,typ,w,pair
    proxies = {'GT':[check_proxy(gt.astype(float),*proxy_args)]}
    assert len(i)==s['denominators']['pairs_all']
    table = rows('horizon_breakdown')
    assert [r for r in table if r['group']=='All']==rows('main_table')
    index = {(r['model'],r['group'],int(r['h'])):r for r in table}
    last = {(r['model'],r['group'],int(r['h'])):r for r in rows('last_epoch')}
    assert len(index)==len(table)==264 and len(last)==240
    by_scene,selected = {},{}
    worst = point = 0.
    for name in audit.FAMILY+VARIANTS:
        new = name in VARIANTS
        src = (OUT if new else FORMAL)/'runs'
        model = s['models'][name]
        keys = ['CV'] if name=='CV' else [f'{name}_{seed}' for seed in (42,43,44)]
        assert model['runs']==keys
        records,errors,proxies[name] = [],[],[]
        for key in keys:
            f = src/(key+'.json')
            assert sha(f)==s['run_hashes'][key]
            r = read(f)
            assert r['model']==name and r['params']==model['params']
            assert r['protocol']==s['protocol' if new else 'formal_protocol']
            assert all(sha(src/path)==digest for path,digest in r['files'].items())
            assert r['inference']['ms']>0 and r['inference']['repeats']==10 and r['inference']['warmup']==3
            if new:
                assert r['seed']==int(key[-2:])
                with patch.multiple(audit,RUN=src,OUT=OUT,build_model=GateAblation):
                    audit.check_checkpoint(key,r)
            elif name!='CV':
                audit.check_checkpoint(key,r)
            records.append(r)
            with np.load(src/(key+'.npz')) as a:
                assert np.array_equal(a['groups'],np.stack(masks,axis=1))
                pred,err = a['pred'].astype(float),a['errors'].astype(float)
                assert err.shape==(len(w),12) and np.isfinite(err).all()
                assert np.all((a['forget']>=0)&(a['forget']<=1))
            d = np.hypot(*(pred-offset).transpose(2,0,1))
            point = max(point,float(abs(d-err).max()))
            assert point<5e-5
            errors.append(err)
            proxies[name].append(check_proxy(pred+p[:,-1:],*proxy_args))
        selected[name] = [r['selected'] for r in records]
        assert selected[name]==model['selected']
        check_stats(model,'ms',[r['inference']['ms'] for r in records])
        err = np.stack(errors)
        by_scene[name] = np.array([err[:,scene==t].mean() for t in scenes])
        for group,take in zip(GROUPS,masks):
            _,idx,n = np.unique(scene[take],return_inverse=True,return_counts=True)
            for h in H:
                row = index[name,group,h]
                sm = model['metrics'][group][str(h)]
                assert int(row['n'])==take.sum()==sm['n'] and int(row['scenes'])==len(n)
                for k,values in [('ADE',err[:,take,:h].mean(2)),('FDE',err[:,take,h-1])]:
                    v = values.mean(1)
                    equal = (values/n[idx]).sum(1)/len(n)
                    near(v,[r['val'][group]['horizons'][str(h)][k+'_m'] for r in records],1e-7)
                    near(v,sm['by_run'][k])
                    for dest in (row,sm):
                        check_stats(dest,k,v)
                        check_stats(dest,'scene_'+k,equal)
                    worst = max(worst,float(abs(v.mean()-float(row[k+'_mean']))))
                    if name!='CV':
                        check_stats(last[name,group,h],k,[
                            r['last_val'][group]['horizons'][str(h)][k+'_m'] for r in records])
        print('verified',name,selected[name],flush=True)
    assert len(rows('physical_metrics'))==12
    for r in rows('physical_metrics'):
        name = r['model']
        for k in proxies[name][0]:
            values = [v[k] for v in proxies[name]]
            near(values,[v[k] for v in s['physical_by_run'][name]])
            check_stats(r,k,values)
            check_stats(next(a for a in s['physical'] if a['model']==name),k,values)
    scene_rows = rows('scene_ade12')
    assert np.array_equal([r['scene'] for r in scene_rows],scenes)
    for name,v in by_scene.items():
        near(v,[float(r[name]) for r in scene_rows])
    checks = rows('paired_scene_stats')
    expected = {'LSTM_OutputGate':{'OutputGate_Sym'},
                'BothGates':{'LSTM_OutputGate','HAD_LSTM'},
                'Decoupled_DualGate':{'LSTM_OutputGate','HAD_LSTM','LSTM_Std_Matched'}}
    assert len(checks)==len(s['paired'])==6
    for row,sm in zip(checks,s['paired']):
        target,base = row['target'],row['baseline']
        expected[target].remove(base)
        delta = by_scene[base]-by_scene[target]
        rng = np.random.default_rng(43)
        boot = [rng.choice(delta,size=len(delta),replace=True).mean() for _ in range(500)]
        for record in [row,sm]:
            assert (target,base)==(record['target'],record['baseline'])
            assert int(record['target_wins'])==(delta>0).sum()
            near([delta.mean(),*np.quantile(boot,[.025,.975])],
                 [float(record[k]) for k in ['delta_ADE_m','lo95','hi95']])
    evidence = dict(summary_sha256=sha(OUT/'m5_combined_summary.json'),overlap=overlap,
                    dev_replay_abs_m=replay_dev(),
                    protected=True,epochs_new=sum(len(read(p)['epochs']) for p in (OUT/'runs').glob('*.json')),
                    selected=selected,point_max_m=point,aggregate_max_m=worst,
                    rows=len(index),paired=len(checks),proxy_series=sum(map(len,proxies.values())))
    assert evidence['epochs_new']==270
    (OUT/'verification.json').write_text(json.dumps(evidence,indent=2))
    print(evidence)


if __name__=='__main__':
    main()
