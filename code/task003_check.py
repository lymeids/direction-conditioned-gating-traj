"""Audit protected inputs before/after TASK-003 and verify delivered smoke evidence."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/m4_smoke'
ARCHIVE = ROOT / 'handoff/RECEIPT.task002.md'


def sha(path):
    with path.open('rb') as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
        return digest.hexdigest()


def snapshot():
    result = {}
    for folder in (ROOT/'data', ROOT/'manuscript', Path('D:/Project/test_anaconda/third_week')):
        rows = []
        for p in sorted(folder.rglob('*')):
            if OUT in p.parents or not p.is_file():
                continue
            st = p.stat()
            content = sha(p) if folder.parent == ROOT or p.suffix == '.py' else None
            rows.append((str(p), st.st_size, st.st_mtime_ns, content))
        result[str(folder)] = dict(files=len(rows), digest=hashlib.sha256(json.dumps(rows).encode()).hexdigest())
    for name in ('AGENTS.md', 'handoff/STATUS.md', 'handoff/TASK.md', 'handoff/RECEIPT.task002.md'):
        result[name] = sha(ROOT/name)
    return result


def audit_smoke():
    import numpy as np
    import torch
    from had_data import Windows, inputs, offsets
    from had_models import FAMILY, build_model, count_params
    from had_eval import GROUPS, HORIZONS

    s = json.loads((OUT/'smoke_summary.json').read_text())
    assert tuple(s['models']) == FAMILY and s['epochs'] == 2 and s['seed'] == 42
    torch.set_num_threads(4)
    val = Windows("val")
    first = next(val.batches(s['batch_size'], "cuda"))
    with np.load(ROOT/'data/preexp_trainval_v2/p3_agent_metrics.npz') as ref:
        types = ref['agent_type']
        masks = (np.ones(len(types), bool), types == 1, types == 2, ~ref['abrupt'],
                 ref['abrupt'], ref['dynamic_close_vp'])
    worst = 0.
    replay = {}
    checked = 0
    for name, row in s['models'].items():
        assert row == json.loads((OUT/f'{name}.json').read_text())
        assert row['device'] == 'cuda' and row['inference_batch']['mean_ms'] > 0
        assert len(row['epochs']) == (0 if name == 'CV' else 2)
        for e in row['epochs']:
            assert e['agent_windows'] == 211599 and e['windows'] == 15556
            assert np.isfinite(e['train_mse'])
        model = build_model(name).cuda().eval()
        assert count_params(model) == row['parameters']
        if name != 'CV':
            model.load_state_dict(torch.load(OUT/f'{name}.pt', weights_only=True, map_location='cuda'))
        err = np.load(OUT/f'{name}_errors.npy')
        assert err.shape == (38879, 12) and np.isfinite(err).all()
        with torch.inference_mode():
            dist = (model(*inputs(first))-offsets(first)).norm(dim=-1)[first['agent_mask']].cpu().numpy()
        replay[name] = float(np.abs(dist - err[:len(dist)]).max())
        assert replay[name] < 1e-5
        for group, mask in zip(GROUPS, masks):
            record = row['metrics'][group]
            assert record['n'] == mask.sum()
            errors = err[mask].astype('float64')
            for h in HORIZONS:
                got = record['horizons'][str(h)]
                worst = max(worst, abs(errors[:, :h].mean() - got['ADE_m']),
                            abs(errors[:, h-1].mean() - got['FDE_m']))
                checked += 2
    assert worst < 1e-8 and checked == 384
    result = dict(protected_paths_unchanged=True, metrics_checked=checked,
                  max_metric_error_m=float(worst), first_batch_cuda_replay_max_error_m=replay,
                  task002_receipt_sha256=sha(ARCHIVE),
                  sha256={str(p.relative_to(ROOT)):sha(p) for p in
                          [*sorted(OUT.glob('*')), *[ROOT/'code'/f for f in
                           ('had_data.py','had_models.py','had_eval.py','test_had_suite.py','train_had.py','task003_check.py')]]
                          if p.is_file() and p.name != 'verification.json'})
    (OUT/'verification.json').write_text(json.dumps(result, indent=2))
    print({k:v for k,v in result.items() if k != 'sha256'})


if __name__ == '__main__':
    baseline = ROOT / 'handoff/task003-before.json'
    current = snapshot()
    if '--before' in sys.argv:
        assert sha(ARCHIVE) == sha(ROOT/'handoff/RECEIPT.md')
        with baseline.open('x') as f:
            json.dump(current, f, indent=2)
        print(current)
    else:
        assert current == json.loads(baseline.read_text())
        print('Protected paths and archived receipt unchanged')
        audit_smoke()
