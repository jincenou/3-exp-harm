"""Independent real-table arithmetic check; imports no experiment analysis code."""
from collections import defaultdict, Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import math
import re

ROOT = Path(__file__).resolve().parents[1]
GRID = [100, 175, 250, 350, 400]
METRICS = ['lpips', 'psnr', 'ssim']
checks = 0
largest_error = 0.0


def equal(a, b):
    global checks, largest_error
    checks += 1
    if isinstance(a, float):
        error = abs(a - b)
        largest_error = max(largest_error, error)
        assert math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-11), (a, b)
    else:
        assert a == b, (a, b)


def mean(values):
    values = list(values)
    return math.fsum(values) / len(values)


def best(values):
    return min(GRID, key=lambda t: (values[t], abs(t - 250), t))


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def included(tags, category):
    if category == 'all':
        return True
    if category == 'night_rain':
        return {'night', 'rain'} <= set(tags)
    if category == 'rain_without_night_mention':
        return 'rain' in tags and 'night' not in tags
    return category in tags


def main():
    report = json.loads((ROOT / 'reports/summary.json').read_text())
    official = {s['name']: s for s in json.loads(Path(report['sources']['official_scenes']['path']).read_text())}
    exposures = defaultdict(lambda: defaultdict(list))
    cameras = {}
    n_rows = 0
    for line in (ROOT / 'tables/metrics.jsonl').open():
        row = json.loads(line)
        k = (row['experiment'], row['version'], row['scene'], row['exposure_token'])
        if k in cameras:
            equal(cameras[k], row['camera'])
        cameras[k] = row['camera']
        equal(official[row['scene']]['log_token'], row['log_token'])
        exposures[k][row['tau']].append(tuple(row[m] for m in METRICS))
        n_rows += 1
    equal(n_rows, 243500)
    by_scene = defaultdict(list)
    for k, candidates in exposures.items():
        equal(sorted(candidates), GRID)
        curve = {t: [mean(v[i] for v in candidates[t]) for i in range(3)] for t in GRID}
        by_scene[k[:3]].append(curve)
    computed = {}
    for s in report['per_scene']:
        k = (s['experiment'], s['version'], s['scene'])
        curves = by_scene[k]
        equal(len(curves), s['n_exposures'])
        values = {t: [mean(c[t][i] for c in curves) for i in range(3)] for t in GRID}
        computed[k] = values
        for t in GRID:
            for i, m in enumerate(METRICS):
                equal(values[t][i], s['curves'][str(t)][m])
        bt = best({t: values[t][0] for t in GRID})
        equal(bt, s['best_tau'])
        equal(values[250][0] - values[bt][0], s['oracle_gap_D_s'])
        equal(mean(min(c[t][0] for t in GRID) for c in curves), s['per_exposure_oracle_lpips'])
        desc = official[s['scene']]['description']
        patterns = {'night': r'\bnight\b', 'rain': r'\brain\b', 'intersection': r'\bintersection\b',
                    'parking': r'\bparking lots?\b|\bcar park\b', 'construction': r'\bconstruction\b',
                    'congestion': r'\bcongestion\b|\bdense traffic\b'}
        equal([t for t, p in patterns.items() if re.search(p, desc, re.I)], s['tags'])
    folds_checked = 0
    for s in report['summaries']:
        exp, version, category = s['experiment'], s['version'], s['category']
        population = [x for x in report['per_scene'] if x['experiment'] == exp and x['version'] == version]
        subset = [x for x in population if included(x['tags'], category)]
        equal(sorted(x['scene'] for x in subset), sorted(s['scenes']))
        get = lambda x, t, i: computed[(exp, version, x['scene'])][t][i]
        for t in GRID:
            for i, m in enumerate(METRICS):
                equal(mean(get(x, t, i) for x in subset), s['curves'][str(t)][m])
        choose = lambda pool: best({t: mean(get(x, t, 0) for x in pool) for t in GRID})
        equal(choose(subset), s['best_tau'])
        cv = s['cross_validation']
        scored = []
        for f in cv['folds']:
            log = f['heldout_log']
            train = [x for x in population if x['log_token'] != log]
            train_tag = [x for x in train if included(x['tags'], category)]
            heldout = [x for x in subset if x['log_token'] == log]
            global_tau = choose(train)
            eligible = len({x['log_token'] for x in train_tag}) >= 2
            tag_tau = choose(train_tag) if eligible else None
            equal(global_tau, f['global_selected_tau'])
            equal(tag_tau, f['tag_selected_tau'])
            equal(not eligible, f['fallback'])
            for x in heldout:
                one = next(v for v in cv['scene_scores'] if v['scene'] == x['scene'])
                vals = {}
                for method, tau in [('fixed250', 250), ('global_selected', global_tau),
                                    ('tag_selected_with_fallback', tag_tau if eligible else global_tau)]:
                    vals[method] = [get(x, tau, i) for i in range(3)]
                    for i, m in enumerate(METRICS):
                        equal(vals[method][i], one[method][m])
                scored.append((eligible, vals))
            folds_checked += 1
        for name, rows in [('all_scenes_with_fallback', scored), ('eligible_tag_scenes_only', [x for x in scored if x[0]])]:
            if not rows:
                equal(cv[name], None)
                continue
            for method in ['fixed250', 'global_selected', 'tag_selected_with_fallback']:
                for i, m in enumerate(METRICS):
                    equal(mean(v[method][i] for _, v in rows), cv[name]['metrics'][method][m])
            g = mean(v['global_selected'][0] for _, v in rows)
            t = mean(v['tag_selected_with_fallback'][0] for _, v in rows)
            equal(g - t, cv[name]['tag_gain_vs_global']['absolute'])
            equal((g - t) / g, cv[name]['tag_gain_vs_global']['relative'])
    result = {'status': 'passed', 'created_utc': datetime.now(timezone.utc).isoformat(),
              'table_sha256': sha(ROOT / 'tables/metrics.jsonl'),
              'report_sha256': sha(ROOT / 'reports/summary.json'), 'script_sha256': sha(__file__),
              'checked_rows': n_rows, 'checked_scene_version_units': len(computed),
              'checked_type_summaries': len(report['summaries']), 'checked_log_selection_folds': folds_checked,
              'assertions': checks, 'max_numeric_difference': largest_error,
              'checks': ['Actual table variants-to-exposure-to-scene arithmetic for LPIPS/PSNR/SSIM',
                         'Camera identity invariant within physical exposure', 'Official description tags and log identity',
                         'All scene and type minima; per-exposure GT oracle',
                         'All global/type leave-one-log-out decisions independently recomputed',
                         'Heldout scene scores and scene-equal gains, including unsupported fallback groups'],
              'scope': 'Main five-point real table; source and sensitivity-pool checks additionally in table_verification and analysis audits.'}
    (ROOT / 'audit/real_results_verification.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
