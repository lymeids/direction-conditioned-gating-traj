"""TASK-004 formal training. Re-run to resume an interrupted run."""
import copy
import itertools
import json
import time
import platform
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from had_data import DATA, Windows, inputs, offsets
from had_models import FAMILY, build_model, count_params
from had_eval import group_masks, Evaluator
from guard_m5 import OUT, sha

RUN = OUT/'runs'
SEEDS = (42, 43, 44)
BS = 64
EPOCHS = 30


def save(path, obj):
    tmp = path.with_suffix('.tmp')
    if path.suffix == '.pt':
        torch.save(obj, tmp)
    elif path.suffix == '.npz':
        with tmp.open('wb') as f:
            np.savez(f, **obj)
    else:
        tmp.write_text(json.dumps(obj, allow_nan=False, indent=2), encoding='utf8')
    tmp.replace(path)


def split():
    train, val = Windows('train'), Windows('val')
    dev = np.random.default_rng(42).permutation(sorted(train.scenes))[:69]
    parts, ids, info = {}, {}, {}
    hashes = {}
    expected = json.loads((DATA/'dataset_manifest_v2.json').read_text(encoding='utf-8-sig'))
    for label, data in [('train', train), ('val', val)]:
        hashes[label] = sha(data.path)
        assert hashes[label].lower() == expected['splits'][label]['sha256'].lower()
        with np.load(data.path) as z:
            cols = {k:z[k] for k in ('scene_tokens','sample_tokens','instance_tokens','sample_grid_tokens')}
        in_dev = np.isin(cols['scene_tokens'], dev)
        sets = {'fit_train':~in_dev, 'dev':in_dev} if label=='train' else {'val':np.ones(len(val),bool)}
        for name, select in sets.items():
            ids[name] = {k:set(v[select].ravel())-{'',b''} for k,v in cols.items()}
            sub = copy.copy(data)
            sub.tensors = {k:v[select] for k,v in data.tensors.items()}
            sub.widths = data.widths[select]
            sub.scenes = ids[name]['scene_tokens']
            sub.tokens = ids[name]['sample_tokens']
            parts[name] = sub
            info[name] = dict(scenes=sorted(sub.scenes), windows=len(sub),
                              agents=int(sub.tensors['agent_mask'].sum()),
                              counts={k:len(v) for k,v in ids[name].items()})
    assert [len(d.scenes) for d in parts.values()] == [620,69,147]
    overlaps = {a+'_'+b:{k:len(s & ids[b][k]) for k,s in ids[a].items()}
                for a,b in itertools.combinations(parts,2)}
    assert not any(n for row in overlaps.values() for n in row.values())
    manifest = dict(seed=42, rule='first 69 of default_rng permutation of sorted train scenes to dev',
                    partitions=info, overlaps=overlaps, sha256=hashes)
    path = OUT/'split_manifest.json'
    if path.exists():
        assert json.loads(path.read_text()) == manifest
    else:
        save(path, manifest)
    print('split', [(k,v['windows'],v['agents']) for k,v in info.items()],overlaps)
    return parts['fit_train'], parts['dev'], parts['val']


def epoch(model, dataset, opt=None, seed=None):
    model.train(opt is not None)
    total = torch.zeros(3,device='cuda',dtype=torch.float64)
    with torch.set_grad_enabled(opt is not None):
        for b in dataset.batches(BS, 'cuda', seed):
            if opt is not None:
                opt.zero_grad(set_to_none=True)
            mask = b['agent_mask']
            d = (model(*inputs(b))-offsets(b)).masked_fill(~mask[...,None,None],0.)
            n = mask.sum()
            sq = d.square().sum()
            if opt is not None:
                (sq/(24*n)).backward()
                opt.step()
            total += torch.stack((sq.detach(),d.detach().norm(dim=-1).sum(),n)).double()
    sse, dist, n = total.tolist()
    assert n == int(dataset.tensors['agent_mask'].sum()) and np.isfinite(sse+dist)
    return dict(windows=len(dataset),agents=int(n),mse=sse/(24*n),ade=dist/(12*n))


@torch.inference_mode()
def validate(model, val, collect):
    model.eval()
    ev = Evaluator('cuda')
    arrays = []
    for b in val.batches(BS,'cuda'):
        x = inputs(b)
        target = offsets(b)
        groups = group_masks(*x[:3])
        if collect:
            pred, trace = model(*x,trace=True)
            mask = x[1]
            f = trace['forget'].mean(-1)[mask] if trace else pred[mask][:,:0,0]
            arrays.append((pred[mask], (pred-target).norm(dim=-1)[mask], f, groups[mask]))
        else:
            pred = model(*x)
        ev.update(pred,target,groups)
    a = {k:torch.cat(v).cpu().numpy() for k,v in
         zip(('pred','errors','forget','groups'),zip(*arrays))}
    return ev.result(), a


@torch.inference_mode()
def latency(model,val):
    x = inputs(next(val.batches(BS,'cuda')))
    model.eval()
    for _ in range(3):
        model(*x)
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(10):
        model(*x)
    end.record()
    end.synchronize()
    return dict(ms=start.elapsed_time(end)/10, warmup=3, repeats=10, shape=list(x[0].shape))


def train(name, seed, fit, dev, val, protocol):
    key = name if seed is None else f'{name}_{seed}'
    done, progress, best, raw = [RUN/(key+s) for s in ('.json','.last.pt','.best.pt','.npz')]
    if done.exists():
        record = json.loads(done.read_text())
        assert record['protocol'] == protocol and all(sha(RUN/k)==v for k,v in record['files'].items())
        print('verified completed', key)
        return
    torch.manual_seed(seed or 0)
    model = build_model(name).cuda()
    history = []
    paths = [raw]
    last_val = None
    selected = None
    if seed is not None:
        opt = torch.optim.Adam(model.parameters(), lr=.001)
        best_ade = float('inf')
        if progress.exists():
            state = torch.load(progress,weights_only=True,map_location='cpu')
            assert state['protocol']==protocol and state['key']==key
            history, weights = state['history'], state['best']
            best_ade, selected = state['best_ade'],state['selected']
            model.load_state_dict(state['model'])
            opt.load_state_dict(state['optimizer'])
        for e in range(len(history)+1,EPOCHS+1):
            t = time.perf_counter()
            tr = epoch(model, fit, opt, seed*1000+e)
            dv = epoch(model, dev)
            history.append(dict(epoch=e,fit_train=tr,dev=dv,seconds=time.perf_counter()-t))
            if dv['ade'] < best_ade:
                best_ade, selected = dv['ade'], e
                weights = copy.deepcopy(model.state_dict())
            save(progress,dict(key=key,protocol=protocol,model=model.state_dict(),optimizer=opt.state_dict(),
                               history=history,best=weights,best_ade=best_ade,selected=selected))
            print(key,e,'fit MSE',round(tr['mse'],6),'dev ADE',round(dv['ade'],6),'best',selected,
                  'seconds',round(history[-1]['seconds'],2),flush=True)
        save(best,dict(epoch=selected,model=weights,dev_ade=best_ade))
        paths.extend([best,progress])
        if selected != EPOCHS:
            last_val,_ = validate(model,val,False)
        model.load_state_dict(weights)
    metrics,arrays = validate(model,val,True)
    if selected == EPOCHS:
        last_val = metrics
    save(raw,arrays)
    save(done,dict(protocol=protocol,model=name,seed=seed,params=count_params(model),epochs=history,
                   selected=selected,val=metrics,last_val=last_val,inference=latency(model,val),
                   files={p.name:sha(p) for p in paths},finished=datetime.now().astimezone().isoformat()))
    print('completed',key,flush=True)


if __name__=='__main__':
    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    RUN.mkdir(parents=True,exist_ok=True)
    datasets = split()
    protocol = dict(device=torch.cuda.get_device_name(),torch=str(torch.__version__),python=platform.python_version(),
                    numpy=np.__version__,cuda=torch.version.cuda,batch=BS,epochs=EPOCHS,seeds=list(SEEDS),
                    optimizer='Adam',lr=.001,loss='valid agent coordinate MSE',shuffle='seed*1000+epoch',
                    selector='first minimum dev ADE12',split=sha(OUT/'split_manifest.json'),
                    plan=sha(OUT/'analysis_plan.md'),sources={p:sha(Path(__file__).with_name(p)) for p in
                    ['had_data.py','had_models.py','had_eval.py','run_m5_formal.py']})
    print(datetime.now().astimezone(),protocol)
    for name in FAMILY:
        for seed in (SEEDS if name!='CV' else (None,)):
            train(name,seed,*datasets,protocol)
    print('FINISHED',datetime.now().astimezone())
