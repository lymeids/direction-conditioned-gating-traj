"""Snapshot protected paths before TASK-002 and compare after execution."""
import json,hashlib,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def snapshot():
    result={}
    for base in [ROOT/'data/trainval',ROOT/'data/preexp_trainval',Path('D:/Project/test_anaconda/third_week')]:
        for p in base.rglob('*'):
            if p.is_file():
                st=p.stat(); row=dict(bytes=st.st_size,mtime_ns=st.st_mtime_ns)
                if base.parent==ROOT/'data' or p.suffix=='.py':row['sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
                result[str(p)]=row
    for p in [ROOT/'handoff/STATUS.md',ROOT/'handoff/TASK.md']+list((ROOT/'manuscript').rglob('*')):
        if p.is_file():result[str(p)]=dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    return result
if __name__=='__main__':
    path=ROOT/'handoff/task002-preservation-before.json';now=snapshot()
    if '--check' in sys.argv:
        before=json.loads(path.read_text(encoding='utf-8'));diff=[p for p in set(before)|set(now) if before.get(p)!=now.get(p)]
        result=dict(files_checked=len(now),unchanged=not diff,changed_paths=diff)
        (ROOT/'handoff/task002-preservation-result.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(result);assert not diff
    else:
        if path.exists():raise FileExistsError(path)
        path.write_text(json.dumps(now,indent=2),encoding='utf-8');print('Protected files recorded:',len(now))
