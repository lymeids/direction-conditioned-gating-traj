"""TASK-002 continuous-grid trainval v2 directional lag analysis; exploratory overlapping pair-window estimates."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import csv, json, time, hashlib
from pathlib import Path
import numpy as np
from preexp_common import load_multiagent_npz, save_json
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/preexp_trainval_v2'
SIGNAL='signed_delta_v'
JSON_NAME='p2_lag_analysis.json'
CSV_NAME='p2_lag_table.csv'

def load_multiagent_npz(path):
    # Provenance arrays can occupy gigabytes; load only analysis inputs.
    with np.load(path,allow_pickle=False) as raw:
        return {k:raw[k] for k in ['history','future','agent_mask','agent_type','scene_tokens','timestamps_us']}

def extract(path):
    d=load_multiagent_npz(path); h=d['history']; mask=d['agent_mask']>.5; typ=d['agent_type']
    speed=np.linalg.norm(np.diff(np.concatenate([h,d['future']],axis=2),axis=2),axis=-1)/.5
    moving=(np.sum(speed[:,:,:4]>=.3,axis=-1)>=2)|(np.linalg.norm(h[:,:,-1]-h[:,:,0],axis=-1)>=1.)
    # Cohort selection remains nominal0.5s/history-only for exact v1 comparison.
    if SIGNAL=='vector_accel_magnitude_actual_dt':
        dt=np.diff(d['timestamps_us'].astype(np.float64),axis=1)/1e6
        assert np.all((dt>=.35)&(dt<=.65)), 'Timestamp audit failed'
        vel=np.diff(np.concatenate([h,d['future']],axis=2).astype(np.float64),axis=2)/dt[:,None,:,None]
        midpoint_dt=(dt[:,1:]+dt[:,:-1])/2
        signal=np.linalg.norm(np.diff(vel,axis=2)/midpoint_dt[:,None,:,None],axis=-1)
    else:
        # Match v1: speed computed float32 then signed diff promoted to float64.
        signal=None
    vs=[]; ps=[]; dyn=[]; scenes=[]; windows=[]
    for s in range(len(h)):
        v=np.where(mask[s]&(typ[s]==1))[0]; p=np.where(mask[s]&(typ[s]==2))[0]
        if not len(v) or not len(p):continue
        dist=np.linalg.norm(h[s,v][:,None]-h[s,p][None,:],axis=-1).min(axis=-1)
        close=(dist<=12)&((speed[s,v,:4].max(axis=-1)[:,None]>=.3)|(speed[s,p,:4].max(axis=-1)[None,:]>=.3))
        a,b=np.where(close)
        if not len(a):continue
        vs.extend(speed[s,v[a]] if signal is None else signal[s,v[a]]); ps.extend(speed[s,p[b]] if signal is None else signal[s,p[b]])
        dyn.extend(moving[s,v[a]]&moving[s,p[b]])
        scenes.extend([d['scene_tokens'][s]]*len(a)); windows.extend([s]*len(a))
    v=np.array(vs,dtype=np.float64); p=np.array(ps,dtype=np.float64)
    if signal is None:v=np.diff(v,axis=-1);p=np.diff(p,axis=-1)
    return v,p,np.array(dyn),np.array(scenes),np.array(windows)

def pcorr(y,x,z):
    y=y-y.mean(); x=x-x.mean(); z=z-z.mean(); zz=np.sum(z*z)
    if zz>1e-20:
        y=y-z*(np.sum(y*z)/zz); x=x-z*(np.sum(x*z)/zz)
    den=np.sqrt(np.sum(y*y)*np.sum(x*x))
    return float(np.sum(y*x)/den) if den>1e-20 else None

def evaluate(src,tgt,rng):
    rows=[]
    for k in range(4):
        st=max(1,k); y=tgt[:,st:].ravel(); z=tgt[:,st-1:-1].ravel(); xx=src[:,st-k:src.shape[1]-k]
        y=y-y.mean(); z=z-z.mean(); zz=np.sum(z*z)
        if zz>1e-20:y=y-z*np.sum(y*z)/zz
        yy=np.sum(y*y)
        def calc(x):
            x=x.ravel(); x=x-x.mean(); var=np.sum(x*x)
            if zz>1e-20:var-=np.sum(x*z)**2/zz
            den=np.sqrt(max(0,var)*yy)
            return float(np.sum(x*y)/den) if den>1e-20 else float('nan')
        r=calc(xx); null=np.array([calc(xx[rng.permutation(len(xx))]) for _ in range(200)])
        rows.append(dict(lag_steps=k,lag_sec=k*.5,n_temporal_rows=len(y),partial_corr=r,perm_null_mean=float(null.mean()),perm_null_std=float(null.std()),perm_p_value=float((1+np.sum(abs(null)>=abs(r)))/201)))
    return rows

def main():
    started=time.perf_counter(); OUT.mkdir(parents=True,exist_ok=True); rng=np.random.default_rng(42); reports=[]; table=[]
    for split in ['train','val']:
        path=ROOT/f'data/trainval_v2/nuscenes_trainval_{split}_v2.npz'; v,p,dyn,sc,wi=extract(path)
        for subset,sel in [('all_close',np.ones(len(v),dtype=bool)),('dynamic_only',dyn)]:
            rep=dict(split=split,subset=subset,num_pair_windows=int(sel.sum()),num_scenes=int(len(np.unique(sc[sel]))),num_windows=int(len(np.unique(wi[sel]))))
            for name,src,tgt in [('V->P',v,p),('P->V',p,v)]:
                rows=evaluate(src[sel],tgt[sel],rng) if sel.any() else []
                rep[name]=rows
                for row in rows:table.append(dict(split=split,subset=subset,direction=name,num_pair_windows=rep['num_pair_windows'],num_scenes=rep['num_scenes'],**row))
            reports.append(rep); print(json.dumps(rep),flush=True)
    # BH adjustment across the complete 32-row exploratory family, not a fix for non-exchangeability.
    ps=np.array([r['perm_p_value'] for r in table]); order=np.argsort(ps); q=np.minimum.accumulate((ps[order]*len(ps)/np.arange(1,len(ps)+1))[::-1])[::-1]
    for i,val in zip(order,q):table[i]['perm_bh_q_value']=float(min(1,val))
    save_json(dict(experiment='P2_trainval_v2',signal=SIGNAL,exploratory=(SIGNAL!='signed_delta_v'),lag_sec_is_nominal=True,multiplicity_family='32 rows within this signal; secondary signal exploratory, no cross-signal confirmatory claim',seed=42,n_perm=200,dt_sec=.5,reports=reports,table=table,elapsed_seconds=time.perf_counter()-started,selection='min history distance<=12m and either history max speed>=0.3m/s; dynamic requires EACH agent >=0.3m/s for >=2 steps OR net history displacement>=1m',analysis=('signed speed changes using nominal0.5s' if SIGNAL=='signed_delta_v' else 'vector acceleration magnitude using actual timestamps: diff(position)/dt then diff(velocity)/midpoint separation; units m/s^2')+' over history+future; partial correlation controlling target lag1',limitations=['Pair windows/time rows repeat tracks and scenes and are NOT independent units. Global partner permutation is an exploratory null, not a calibrated population p-value.','BH over 32 comparisons does not repair cluster dependence or exchangeability. No scene-level uncertainty computed.','Directions with different target controls are not a direct asymmetry significance test.','Only subgroup thresholds use history; dataset eligibility requires future annotation continuity, a survivorship selection.','0.5s sampling does not identify sub-frame reaction times or causality.']),OUT/JSON_NAME)
    with (OUT/CSV_NAME).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)


def scene_bootstrap(n_boot=500):
    """Scene-cluster percentile intervals, paired directional contrasts; conditions on sampled scenes."""
    path=OUT/JSON_NAME; result=json.loads(path.read_text(encoding='utf-8')); rng=np.random.default_rng(43); boots=[]
    def stats(x,y,z,inv,nsc):
        # Additive sufficient statistics for partial Pearson correlation with intercept.
        rows=np.stack([np.full(len(x),x.shape[1]),x.sum(1),y.sum(1),z.sum(1),(x*x).sum(1),(y*y).sum(1),(z*z).sum(1),(x*y).sum(1),(x*z).sum(1),(y*z).sum(1)],axis=1)
        out=np.zeros((nsc,10));np.add.at(out,inv,rows);return out
    def corr(a):
        n,sx,sy,sz,sxx,syy,szz,sxy,sxz,syz=a.T
        xx=sxx-sx*sx/n;yy=syy-sy*sy/n;zz=szz-sz*sz/n;xy=sxy-sx*sy/n;xz=sxz-sx*sz/n;yz=syz-sy*sz/n
        safe=np.where(zz>1e-20,zz,np.inf)
        return (xy-xz*yz/safe)/np.sqrt(np.maximum(0,xx-xz*xz/safe)*np.maximum(0,yy-yz*yz/safe))
    for split in ['train','val']:
        v,p,dyn,sc,wi=extract(ROOT/f'data/trainval_v2/nuscenes_trainval_{split}_v2.npz')
        for subset,sel in [('all_close',np.ones(len(v),bool)),('dynamic_only',dyn)]:
            scenes,inv=np.unique(sc[sel],return_inverse=True);nsc=len(scenes)
            counts=rng.multinomial(nsc,np.ones(nsc)/nsc,size=n_boot)
            for k in range(4):
                st=max(1,k);rs={}; cis={}
                for label,src,tgt in [('V->P',v[sel],p[sel]),('P->V',p[sel],v[sel])]:
                    ss=stats(src[:,st-k:src.shape[1]-k],tgt[:,st:],tgt[:,st-1:-1],inv,nsc)
                    rs[label]=corr(counts@ss);cis[label]=np.quantile(rs[label],[.025,.975]).tolist()
                    row=next(r for r in result['table'] if r['split']==split and r['subset']==subset and r['direction']==label and r['lag_steps']==k)
                    row['scene_boot_ci_low'],row['scene_boot_ci_high']=cis[label]
                diff=rs['V->P']-rs['P->V']
                boots.append(dict(split=split,subset=subset,lag_steps=k,n_scenes=nsc,n_boot=n_boot,direction_difference_ci95=np.quantile(diff,[.025,.975]).tolist(),direction_cis95=cis))
    result['scene_bootstrap']=dict(seed=43,n_boot=n_boot,method='percentile scene-cluster bootstrap; pair-window weighting preserved; same scene weights for both directions',contrasts=boots)
    result['limitations']=[s.replace('No scene-level uncertainty computed.','Scene percentile bootstrap intervals supplied, conditional on represented scenes; correlated scenes and selection bias remain.') for s in result['limitations']]
    save_json(result,path)
    with (OUT/CSV_NAME).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(result['table'][0]));w.writeheader();w.writerows(result['table'])
    print(json.dumps(result['scene_bootstrap']),flush=True)

if __name__=='__main__':
    main()
    scene_bootstrap()
    SIGNAL='vector_accel_magnitude_actual_dt'
    JSON_NAME='p2_accel_lag_analysis.json'; CSV_NAME='p2_accel_lag_table.csv'
    main()
    scene_bootstrap()




