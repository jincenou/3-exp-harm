"""Summarize existing frame scores; do not rerun or redefine any metric."""
from pathlib import Path
import numpy as np
from harmonizer_eval.common import lines, read_json, save_json, sha


def main():
    root = Path('runs/scene_20261206')
    evaluation = root / 'seven/evaluation'
    manifest = lines(evaluation / 'evaluation_manifest.jsonl')
    frames = lines(evaluation / 'per_frame_scores.jsonl')
    scores = {(r['method'], r['record_id']): r for r in frames}
    result = {}
    summary = read_json(evaluation / 'metrics_summary.json')['groups']
    methods = sorted({row['method'] for row in frames})
    selections = []
    for group in summary:
        members = [r for r in manifest if f"{r['cohort']}/{r['split']}/{r['quality']}" == group]
        scenes = sorted({r['scene'] for r in members})
        by_scene = {}
        for scene in scenes:
            ids = [r['id'] for r in members if r['scene'] == scene]
            by_scene[scene] = {
                method: {metric: float(np.mean([scores[method, rid][metric] for rid in ids]))
                         for metric in ('LPIPS', 'DINO')}
                for method in methods
            }
            ordered = sorted(ids, key=lambda rid: scores['predicted', rid]['LPIPS'] - scores['uniform8', rid]['LPIPS'])
            for sign, rid in [('lowest_delta', ordered[0]), ('highest_delta', ordered[-1])]:
                selections.append({'group': group, 'scene': scene, 'selection': sign,
                    'record_id': rid, 'delta_lpips': scores['predicted', rid]['LPIPS'] - scores['uniform8', rid]['LPIPS'],
                    'scores': {m: scores[m, rid]['LPIPS'] for m in methods}})
        for method in methods:
            for metric in ('LPIPS', 'DINO'):
                aggregate = np.mean([by_scene[s][method][metric] for s in scenes])
                if abs(aggregate - summary[group][method][metric]) > 1e-12:
                    raise RuntimeError('Scene aggregation differs from frozen main score')
        result[group] = by_scene
    train = lines(root / 'data/train.jsonl')
    val = lines(root / 'data/val.jsonl')
    shared_logs = {r['log_token'] for r in manifest}
    overlaps = {name: sorted(shared_logs & {r['log_token'] for r in rows})
                for name, rows in [('train', train), ('val', val)]}
    if any(overlaps.values()):
        raise RuntimeError('Shared test acquisition log appeared in training/validation')
    save_json(root / 'reports/shared_scene_scores.json', {
        'scope': 'Existing seven-metric LPIPS/DINO, identical per-scene aggregation; no new quality metric',
        'source_sha256': sha(evaluation / 'per_frame_scores.jsonl'),
        'groups': result, 'shared_test_log_overlap': overlaps})
    save_json(root / 'reports/shared_visual_candidates.json', {
        'selection': 'Post-hoc minimum and maximum predicted-minus-uniform8 LPIPS within every scene and condition; diagnostic extremes, not representative estimates',
        'cases': selections})
    print('SHARED_SCENE_AGGREGATION_VERIFIED', flush=True)
    print(result['long_multi/test/30k'], flush=True)


if __name__ == '__main__':
    main()
