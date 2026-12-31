"""TASK-004 preservation record. The external dataset is inventoried, not copied."""
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'data/m5_formal'


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(2**20), b''):
            h.update(b)
    return h.hexdigest()


def snapshot():
    result = {}
    for k in ['data/trainval','data/trainval_v2','data/m4_smoke','manuscript',
              'D:/Project/test_anaconda/third_week']:
        folder = ROOT/k
        rows = []
        for p in sorted(folder.rglob('*')):
            if p.is_file():
                s = p.stat()
                content = sha(p) if ROOT in p.parents or p.suffix == '.py' else None
                rows.append([str(p), s.st_size, s.st_mtime_ns, content])
        assert rows, folder
        result[k] = dict(files=len(rows), digest=hashlib.sha256(json.dumps(rows).encode()).hexdigest())
    for k in ('AGENTS.md','handoff/STATUS.md','handoff/TASK.md','handoff/RECEIPT.task003.md',
              'code/had_data.py','code/had_models.py','code/had_eval.py','code/train_had.py',
              'code/test_had_suite.py'):
        result[k] = sha(ROOT/k)
    return result


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    before = OUT/'protected_before.json'
    rec = snapshot()
    if sys.argv[1:] == ['--before']:
        assert sha(ROOT/'handoff/RECEIPT.md') == rec['handoff/RECEIPT.task003.md']
        with before.open('x') as f:
            json.dump(rec, f, indent=2)
    else:
        assert rec == json.loads(before.read_text()), rec
        (OUT/'protected_after.json').write_text(json.dumps(rec, indent=2))
    print(rec)
