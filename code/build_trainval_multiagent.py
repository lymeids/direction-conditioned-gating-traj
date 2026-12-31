"""TASK-001: reuse reference functions without executing source-repo side effects."""
import ast
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from pyquaternion import Quaternion
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.splits import create_splits_scenes

ROOT = Path(__file__).resolve().parents[1]
REF = Path('D:/Project/test_anaconda/third_week')
OUT = ROOT / 'data/trainval'

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()

def main():
    start = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    sources = [REF / 'build_multiagent_sample.py', REF / 'build_multiagent_dataset.py']
    before = {str(p): sha(p) for p in sources}
    ns = dict(np=np, Quaternion=Quaternion, OBS_LEN=5, PRED_LEN=12, MAX_DISTANCE=50., MAX_AGENTS=64)
    for p in sources:
        tree = ast.parse(p.read_text(encoding='utf-8-sig'))
        funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        exec(compile(ast.Module(body=funcs, type_ignores=[]), str(p), 'exec'), ns)
    nusc = NuScenes(version='v1.0-trainval', dataroot='D:/task/datasets/nuscenes/transformer', verbose=True)
    splits = create_splits_scenes()
    reports = {}
    token_sets = {}
    for split in ('train', 'val'):
        dest = OUT / f'nuscenes_trainval_{split}.npz'
        if dest.exists():
            raise FileExistsError(f'Refusing to overwrite {dest}')
        scenes = [s for s in nusc.scene if s['name'] in splits[split]]
        arrays = {k: [] for k in ('history','future','agent_mask','agent_type','num_agents','original_num_agents','sample_tokens','scene_tokens','instance_tokens')}
        visited = 0
        for si, scene in enumerate(scenes):
            token = scene['first_sample_token']
            while token:
                sample = nusc.get('sample', token)
                visited += 1
                result = ns['build_sample'](nusc, sample)
                if result is not None and len(result['history']) >= 2:
                    values = ns['pad_multiagent_sample'](result)
                    for key, value in zip(list(arrays)[:6], values):
                        arrays[key].append(value)
                    arrays['sample_tokens'].append(token)
                    arrays['scene_tokens'].append(scene['token'])
                    ids = np.array(result['instance_tokens'])
                    if len(ids) > 64:
                        ids = ids[np.argsort(np.linalg.norm(result['history'][:, -1], axis=1))[:64]]
                    pad = np.full(64, '', dtype='<U32')
                    pad[:len(ids)] = ids
                    arrays['instance_tokens'].append(pad)
                token = sample['next']
            if (si + 1) % 25 == 0:
                print(split, si + 1, '/', len(scenes), 'windows', len(arrays['history']), flush=True)
        arrays = {k: np.asarray(v) for k, v in arrays.items()}
        np.savez_compressed(dest, **arrays)
        token_sets[split] = {k: set(arrays[k].tolist()) for k in ('sample_tokens','scene_tokens')}
        reports[split] = dict(path=str(dest), sha256=sha(dest), official_scene_count=len(scenes), represented_scene_count=len(token_sets[split]['scene_tokens']), visited_samples=visited, windows=len(arrays['history']), agent_windows=int(arrays['agent_mask'].sum()), class_agent_windows={str(i): int(np.sum((arrays['agent_mask'] > 0) & (arrays['agent_type'] == i))) for i in (1,2,3)}, truncated_windows=int(np.sum(arrays['original_num_agents'] > 64)), shapes={k:list(v.shape) for k,v in arrays.items()})
        print(json.dumps(reports[split]), flush=True)
    overlap = {k:len(token_sets['train'][k] & token_sets['val'][k]) for k in ('sample_tokens','scene_tokens')}
    assert not any(overlap.values())
    after = {str(p): sha(p) for p in sources}
    assert before == after
    manifest = dict(version='v1.0-trainval', raw_scenes=len(nusc.scene), raw_samples=len(nusc.sample), obs_len=5, pred_len=12, max_agents=64, dt_sec_assumed=0.5, reference_sha256=before, reference_unchanged=before==after, builder_sha256=sha(Path(__file__)), splits=reports, overlap=overlap, elapsed_seconds=time.perf_counter()-start, selection_caveat='Reference requires complete past and future annotations; retrospective survivorship selection. Pair/subgroup thresholds use history only. Full quaternion top-left 2x2 projection preserved.', executed_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    (OUT/'dataset_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')

if __name__ == '__main__':
    main()
