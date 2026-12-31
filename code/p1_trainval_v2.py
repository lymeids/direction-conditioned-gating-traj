"""TASK-002 matched P1 sensitivity: identical nominal-dt formulas, continuous v2 cohort."""
from pathlib import Path
import time
from p1_heterogeneous_motion_stats import analyze_split,write_summary_csv
from preexp_common import save_json
import numpy as np
import p1_heterogeneous_motion_stats as original
ROOT=Path(__file__).resolve().parents[1]
def load_selected(path):
    with np.load(path) as d:return {k:d[k] for k in ('history','agent_mask','agent_type')}
if __name__=='__main__':
    original.load_multiagent_npz=load_selected
    start=time.perf_counter()
    reports=[analyze_split(s,ROOT/f'data/trainval_v2/nuscenes_trainval_{s}_v2.npz') for s in ('train','val')]
    out=ROOT/'data/preexp_trainval_v2'
    save_json(dict(experiment='P1_trainval_v2',task_id='TASK-002',dt_sec=.5,reports=reports,elapsed_seconds=time.perf_counter()-start,unit='Overlapping agent-windows and steps, not independent replicates',timing='Primary matched-v1 nominal0.5s; actual timestamp bounds audited separately'),out/'p1_stats.json')
    write_summary_csv(reports,out/'p1_summary.csv')
    print((out/'p1_summary.csv').read_text(encoding='utf-8-sig'))
