"""Post-hoc scene-description grouping of existing seven-point metrics; no inference."""
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter, defaultdict
import csv
import hashlib
import json
import re
import statistics

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/scene_types'
SCENES = Path('/mnt/public_data/nuScenes/v1.0-trainval/scene.json')
GRID = [50, 100, 175, 250, 350, 500, 750]
RULES = {
    'night': ('明确夜间', r'\bnight\b'),
    'rain': ('明确降雨', r'\brain\b'),
    'intersection': ('明确路口', r'\bintersection\b'),
    'parking': ('停车区域', r'\bparking lots?\b|\bcar park\b'),
    'construction': ('施工相关', r'\bconstruction\b'),
    'congestion': ('明确拥堵', r'\bcongestion\b|\bdense traffic\b'),
}


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def load_csv(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def summarize(rows):
    assert rows
    grouped = defaultdict(dict)
    for row in rows:
        key = row['scene']
        tau = int(row['tau'])
        assert tau not in grouped[key]
        grouped[key][tau] = row
    assert all(set(r) == set(GRID) for r in grouped.values())
    curves = {t: {m: statistics.mean(float(r[t][m]) for r in grouped.values())
                  for m in ['lpips', 'psnr', 'ssim']} for t in GRID}
    best = min(GRID, key=lambda t: (curves[t]['lpips'], abs(t-250), t))
    loss = curves[250]['lpips'] - curves[best]['lpips']
    single = {s: min(GRID, key=lambda t: (float(r[t]['lpips']), abs(t-250), t))
              for s, r in grouped.items()}
    representatives = [r[250] for r in grouped.values()]
    return dict(n_scenes=len(grouped), n_logs=len({r['log_token'] for r in rows}),
                n_exposures=sum(int(r['n_exposures']) for r in representatives),
                splits=dict(Counter(r['split'] for r in representatives)),
                scenes=sorted(grouped), curves=curves, best_tau=best,
                lpips_250=curves[250]['lpips'], lpips_best=curves[best]['lpips'],
                absolute_gain_vs250=loss, relative_gain_vs250=loss/curves[250]['lpips'],
                scene_best_tau=single, scene_best_histogram=dict(Counter(single.values())))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {s['name']: s for s in json.loads(SCENES.read_text())}
    sources = {'official_scene': {'path': str(SCENES), 'sha256': sha(SCENES)}}
    labels, results, curves, scene_stats = {}, [], [], []
    for exp in ['A', 'B', 'next50']:
        p = ROOT/f'reports/{exp}/all_coarse_scene_curves.csv'
        sources[exp] = {'path': str(p), 'sha256': sha(p)}
        rows = load_csv(p)
        for scene in sorted({r['scene'] for r in rows}):
            record = meta[scene]
            tags = [key for key, (_, pattern) in RULES.items() if re.search(pattern, record['description'], re.I)]
            assert all(r['log_token'] == record['log_token'] for r in rows if r['scene'] == scene)
            labels[scene] = dict(description=record['description'], log_token=record['log_token'], tags=tags)
        all_rules = list(RULES) + ['rain_without_night_mention']
        for category in all_rules:
            def selected(r):
                tags = labels[r['scene']]['tags']
                return 'rain' in tags and 'night' not in tags if category == 'rain_without_night_mention' else category in tags
            subset = [r for r in rows if selected(r)]
            for version in sorted({r['version'] for r in subset}):
                r = [x for x in subset if x['version'] == version]
                item = dict(experiment=exp, category=category, version=version, **summarize(r))
                logs = sorted({x['log_token'] for x in r})
                item['leave_one_log_out'] = {log: summarize([x for x in r if x['log_token'] != log])['best_tau'] for log in logs} if len(logs)>1 else {}
                item['by_split'] = {split: summarize([x for x in r if x['split'] == split]) for split in sorted({x['split'] for x in r})}
                results.append(item)
                for tau, metrics in item['curves'].items():
                    curves.append(dict(experiment=exp, category=category, version=version, tau=tau,
                                       n_scenes=item['n_scenes'], n_logs=item['n_logs'], **metrics))
        for version in sorted({r['version'] for r in rows}):
            for scene in sorted({r['scene'] for r in rows}):
                r = [x for x in rows if x['scene']==scene and x['version']==version]
                if r:
                    single = summarize(r)
                    scene_stats.append(dict(experiment=exp, scene=scene, version=version, split=r[0]['split'],
                                            tags=labels[scene]['tags'], **{k:single[k] for k in ['best_tau','lpips_250','lpips_best','absolute_gain_vs250','relative_gain_vs250']}))
    result = dict(status='complete', created_utc=datetime.now(timezone.utc).isoformat(),
                  analysis_role='Post-hoc exploratory description; all available splits. No new inference or development-selected type policy.',
                  rules={k:dict(label_zh=v[0], regex=v[1]) for k,v in RULES.items()},
                  rule_notes=['Labels may overlap; absence is unannotated, not negative.', 'rain_without_night_mention excludes scene1081, but does not assert the remainder is daytime.', 'Weather and road-type labels are description-level proxies, not exhaustive frame-level annotations.'],
                  sources=sources, labels=labels, summaries=results, per_scene=scene_stats,
                  script_sha256=sha(__file__))
    (OUT/'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    for name, data in [('type_curves.csv',curves),('per_scene.csv',scene_stats)]:
        with (OUT/name).open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    print(json.dumps({'status':'complete','scenes':len(labels),'type_version_summaries':len(results),'new_inference_calls':0}))


if __name__ == '__main__':
    main()
