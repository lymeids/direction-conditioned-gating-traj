"""Independent NPZ integrity and annotation time-continuity audit, TASK-001."""
import json
import hashlib
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RAW=Path('D:/task/datasets/nuscenes/transformer/v1.0-trainval')

def main():
    samples={s['token']:s for s in json.loads((RAW/'sample.json').read_text())}
    tracks=defaultdict(list)
    for a in json.loads((RAW/'sample_annotation.json').read_text()):
        tracks[a['instance_token']].append(a['sample_token'])
    seqs={i:sorted(ts,key=lambda t:samples[t]['timestamp']) for i,ts in tracks.items()}
    indices={i:{t:j for j,t in enumerate(ts)} for i,ts in seqs.items()}
    reports={}
    sets={}
    for split in ('train','val'):
        path=ROOT/f'data/trainval/nuscenes_trainval_{split}.npz'
        with np.load(path) as raw:
            d={k:raw[k] for k in raw.files}
        mask=d['agent_mask']>0
        assert np.isfinite(d['history']).all() and np.isfinite(d['future']).all()
        assert np.all(mask.sum(1)==d['num_agents'])
        assert len(set(d['sample_tokens']))==len(d['sample_tokens'])
        gap_hist=gap_full=0
        durations=[]
        checked=0
        for w,tok in enumerate(d['sample_tokens']):
            assert samples[tok]['scene_token']==d['scene_tokens'][w]
            for inst in d['instance_tokens'][w,mask[w]]:
                j=indices[inst][tok]
                ts=seqs[inst][j-4:j+13]
                assert len(ts)==17 and ts[4]==tok
                gaps=[samples[a]['next'] != b for a,b in zip(ts,ts[1:])]
                gap_hist+=int(any(gaps[:4]))
                gap_full+=int(any(gaps))
                durations.extend((samples[b]['timestamp']-samples[a]['timestamp'])/1e6 for a,b in zip(ts,ts[1:]))
                checked+=1
        sets[split]={k:set(d[k].reshape(-1))-{''} for k in ('sample_tokens','scene_tokens','instance_tokens')}
        arr=np.asarray(durations)
        reports[split]=dict(agent_windows_checked=checked,history_windows_with_skipped_keyframes=gap_hist,full_windows_with_skipped_keyframes=gap_full,interval_seconds=dict(min=float(arr.min()),median=float(np.median(arr)),max=float(arr.max()),outside_0_4_to_0_6=int(((arr<.4)|(arr>.6)).sum())),unique_instances=len(sets[split]['instance_tokens']),shape_finiteness_mask_and_scene_mapping='PASS')
        print(split,reports[split],flush=True)
    overlap={k:len(sets['train'][k]&sets['val'][k]) for k in sets['train']}
    assert not any(overlap.values())
    result=dict(splits=reports,overlap=overlap,selection_audit='Pair and P3 group thresholds inspect only history; cohort eligibility still requires future annotation availability.',dt_policy='Existing pipeline uses nominal 0.5 s rather than actual timestamps. Audit reports departures; no silent input alteration.')
    (ROOT/'data/trainval/independent_audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')

if __name__=='__main__':main()
