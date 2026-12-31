"""Combined controlled ablation. All input runs are read-only."""
import csv
import json
import numpy as np
from guard_m5_ablation import OUT,FORMAL,sha
from m5_ablation_models import VARIANTS
from had_models import FAMILY
from had_eval import GROUPS,HORIZONS
from eval_m5_formal import prepare,physical,stats,save,SEEDS

# (target, comparator). Positive delta favors target throughout.
CONTRASTS = [('LSTM_OutputGate','OutputGate_Sym'),
             ('Decoupled_DualGate','LSTM_OutputGate'),
             ('Decoupled_DualGate','HAD_LSTM'),
             ('Decoupled_DualGate','LSTM_Std_Matched'),
             ('BothGates','LSTM_OutputGate'),('BothGates','HAD_LSTM')]


def write(label,rows):
    with (OUT/f'm5_combined_{label}.csv').open('w',encoding='utf8',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    original = json.loads((FORMAL/'m5_summary.json').read_text())
    assert sha(FORMAL/'split_manifest.json')==sha(OUT/'split_manifest.json')==original['protocol']['split']
    gt,p0,scenes,sid,ctx = prepare()
    with np.load(FORMAL/'runs/CV.npz') as a:
        groups = a['groups']
    denom = original['denominators']
    assert len(gt)==denom['agents'] and ctx['pairs'].shape[1]==denom['pairs_all']
    summary = dict(task='TASK-005',formal_sha256=sha(FORMAL/'m5_summary.json'),
                   denominators=denom,models={},rates='fractions',sd=original['sd'],
                   formal_protocol=original['protocol'],run_hashes={})
    rates = {'GT':[physical(gt,p0,**ctx)]}
    breakdown,last,scene_ade,paired = [],[],{},[]
    for name in FAMILY+VARIANTS:
        old = name in FAMILY
        src = (FORMAL if old else OUT)/'runs'
        keys = ['CV'] if name=='CV' else [f'{name}_{seed}' for seed in SEEDS]
        runs,errors,rates[name] = [],[],[]
        for key in keys:
            path = src/(key+'.json')
            r = json.loads(path.read_text())
            summary['run_hashes'][key] = sha(path)
            assert r['model']==name and all(sha(src/k)==v for k,v in r['files'].items())
            if not old:
                summary.setdefault('protocol',r['protocol'])
                assert r['protocol']==summary['protocol']
            for k,v in original['protocol'].items():
                if k not in ('plan','sources'):
                    assert r['protocol'][k]==v
            runs.append(r)
            with np.load(src/(key+'.npz')) as a:
                assert np.array_equal(groups,a['groups'])
                errors.append(a['errors'].astype(float))
                rates[name].append(physical(p0+a['pred'],p0,**ctx))
        errors = np.stack(errors)
        base = dict(model=name,replicates=len(keys),params=runs[0]['params'],
                    **stats('ms',[r['inference']['ms'] for r in runs]))
        entry = dict(**base,selected=[r['selected'] for r in runs],runs=keys,metrics={})
        for col,group in enumerate(GROUPS):
            take = groups[:,col]
            counts = np.bincount(sid[take],minlength=len(scenes))
            keep = counts>0
            entry['metrics'][group] = {}
            for h in HORIZONS:
                e = errors[:,take,:h]
                row = dict(**base,group=group,h=h,seconds=h*.5,n=int(take.sum()),scenes=int(keep.sum()))
                by_run = {}
                for k,values in [('ADE',e.mean(2)),('FDE',e[:,:,-1])]:
                    v = values.mean(1)
                    sc = np.stack([np.bincount(sid[take],weights=x,minlength=len(scenes))[keep]/counts[keep]
                                   for x in values])
                    by_run[k] = v.tolist()
                    row.update(stats(k,v))
                    row.update(stats('scene_'+k,sc.mean(1)))
                    if (group,h,k)==('All',12,'ADE'):
                        scene_ade[name] = sc.mean(0)
                breakdown.append(row)
                entry['metrics'][group][str(h)] = dict(**row,by_run=by_run)
                if name!='CV':
                    last.append(dict(model=name,group=group,h=h,**{
                        field:value for m in ('ADE','FDE') for field,value in stats(m,[
                            r['last_val'][group]['horizons'][str(h)][m+'_m'] for r in runs]).items()}))
        if old:
            assert entry==original['models'][name],name
            assert rates[name]==original['physical_by_run'][name]
        entry['source'] = 'm5_formal' if old else 'm5_ablation'
        summary['models'][name] = entry
        print(name,entry['selected'],entry['metrics']['All']['12']['ADE_mean'],flush=True)
    assert rates['GT']==original['physical_by_run']['GT']
    assert len(scenes)==147
    indices = np.random.default_rng(43).integers(len(scenes),size=(500,len(scenes)))
    for target,baseline in CONTRASTS:
        diff = scene_ade[baseline]-scene_ade[target]
        lo,hi = np.percentile(diff[indices].mean(1),[2.5,97.5])
        paired.append(dict(target=target,baseline=baseline,group='All',h=12,scenes=len(scenes),
                           delta_ADE_m=diff.mean(),lo95=lo,hi95=hi,target_wins=int((diff>0).sum()),
                           ties=int((diff==0).sum()),B=len(indices),seed=43))
    phys = [dict(model=name,replicates=len(data),**denom,**{
            field:value for metric in data[0] for field,value in stats(metric,[r[metric] for r in data]).items()})
            for name,data in rates.items()]
    write('scene_ade12',[dict(scene=s,n=int((sid==i).sum()),**{k:v[i] for k,v in scene_ade.items()})
                          for i,s in enumerate(scenes)])
    write('main_table',[r for r in breakdown if r['group']=='All'])
    write('horizon_breakdown',breakdown)
    write('paired_scene_stats',paired)
    write('physical_metrics',phys)
    write('last_epoch',last)
    summary.update(physical_by_run=rates,physical=phys,last_epoch=last,paired=paired,
                   delta_definition='baseline - target, positive favors target')
    save(OUT/'m5_combined_summary.json',summary)
    print('validated formal rows and GT; combined',len(breakdown),len(paired),len(phys))


if __name__=='__main__':
    main()
