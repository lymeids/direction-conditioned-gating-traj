"""Check rendered files, input digests and selection rule against raw validation windows."""
import json
import numpy as np
from PIL import Image
from guard_m5 import OUT, ROOT, sha

trace = json.loads((OUT/'figure_traceability.json').read_text())
assert len(trace['figures'])==4 and trace['source_sha256']==sha(ROOT/'code/plot_m5_results.py')
for name,fig in trace['figures'].items():
    for filename,digest in {**fig['inputs'],**fig['outputs']}.items():
        assert sha(ROOT/filename)==digest
    path = ROOT/'figures/m5'/name
    with Image.open(path.with_suffix('.png')) as im:
        assert abs(im.info['dpi'][0]-300)<1
        assert np.max(abs(np.asarray(im.size)-np.array(fig['canvas_inches'])*300))<=1
        print(name,im.size,im.info['dpi'])
        im.verify()
    doc = path.with_suffix('.pdf').read_bytes()
    assert doc.startswith(b'%PDF') and doc.rstrip().endswith(b'%%EOF')
with np.load(ROOT/'data/trainval_v2/nuscenes_trainval_val_v2.npz') as val:
    mask = val['agent_mask'].astype(bool)
    w,slot = np.where(mask)
    scenes = val['scene_tokens'][w]
    target = val['future'][mask]-val['history'][mask][:,-1:]
cases = json.loads((OUT/'case_selection.json').read_text())
assert len(cases)==4
def ade(key):
    with np.load(OUT/'runs'/(key+'.npz')) as z:
        err = z['errors']
        assert np.allclose(np.linalg.norm(z['pred']-target,axis=-1),err,atol=1e-5)
        return err.astype(float).mean(axis=1)

diff = ade('LSTM_OutputGate_42') - ade('HAD_LSTM_42')
seen = set()
with np.load(ROOT/'data/preexp_trainval_v2/p3_agent_metrics.npz') as ref:
    for j,row in enumerate(cases):
        eligible = ref['abrupt' if j<2 else 'dynamic_close_vp'] & (diff*(-1)**j>0)
        med = np.median(diff[eligible])
        winner = min((k for k in np.where(eligible)[0] if scenes[k] not in seen),
                     key=lambda k:(abs(diff[k]-med),k))
        assert winner==row['flat'] and row['scene']==scenes[winner]
        assert (row['window'],row['slot'])==(w[winner],slot[winner])
        assert row['delta']==diff[winner] and row['eligible']==eligible.sum()
        seen.add(row['scene'])
print('PASS: four distinct cases, raw errors, source, inputs and exports')
