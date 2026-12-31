"""Extended protection inventory for TASK-005."""
import hashlib
import json
import sys
from guard_m5 import snapshot, sha, ROOT, OUT as FORMAL

OUT = ROOT/'data/m5_ablation'
FIG = ROOT/'figures/m5_ablation'
ARCHIVE = ROOT/'handoff/RECEIPT.task004.md'


def inventory():
    result = snapshot()
    for folder in [FORMAL, ROOT/'figures/m5']:
        rows = [(p.relative_to(ROOT).as_posix(), p.stat().st_size, p.stat().st_mtime_ns, sha(p))
                for p in sorted(folder.rglob('*')) if p.is_file()]
        assert rows
        result[folder.relative_to(ROOT).as_posix()] = dict(files=len(rows),
                digest=hashlib.sha256(json.dumps(rows).encode()).hexdigest())
    for p in [ARCHIVE, ROOT/'data/preexp_trainval_v2/p3_agent_metrics.npz',
              *[ROOT/'code'/n for n in ('run_m5_formal.py','eval_m5_formal.py','plot_m5_results.py',
                                         'verify_m5.py','guard_m5.py')]]:
        result[p.relative_to(ROOT).as_posix()] = sha(p)
    return result


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    baseline = OUT/'protected_before.json'
    current = inventory()
    if sys.argv[1:]==['--before']:
        assert sha(ARCHIVE)==sha(ROOT/'handoff/RECEIPT.md')
        with baseline.open('x') as f:
            json.dump(current,f,indent=2)
    else:
        assert current==json.loads(baseline.read_text())
        (OUT/'protected_after.json').write_text(json.dumps(current,indent=2))
    print(current)
