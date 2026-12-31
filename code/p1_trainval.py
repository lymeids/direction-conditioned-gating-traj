"""Preserve mini outputs and run unchanged history-only P1 on trainval."""
from pathlib import Path
import time
from p1_heterogeneous_motion_stats import analyze_split, write_summary_csv
from preexp_common import save_json

ROOT = Path(__file__).resolve().parents[1]
if __name__ == '__main__':
    start = time.perf_counter()
    reports = [analyze_split(s, ROOT / f'data/trainval/nuscenes_trainval_{s}.npz') for s in ('train','val')]
    out = ROOT / 'data/preexp_trainval'
    save_json(dict(experiment='P1_heterogeneous_motion_stats',dt_sec=0.5,reports=reports,elapsed_seconds=time.perf_counter()-start,unit='Overlapping agent-windows and steps; not independent people or scenes',inference='Descriptive only; no inferential p-values'),out/'p1_stats.json')
    write_summary_csv(reports,out/'p1_summary.csv')
    print((out/'p1_summary.csv').read_text(encoding='utf-8-sig'))
