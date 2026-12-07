#!/usr/bin/env python3
"""Exploratory five-timestep, scene-equal analysis with leave-one-log-out selection.

Input JSONL: key, experiment, scene, log_token, split, exposure_token, version,
tau, lpips, psnr, ssim. Optional provenance fields are ignored by computation.
The producer must use the same eligible records for all five candidates; B means
both-visible edits only. No input baseline rows. No dependencies outside stdlib.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

ROOT = Path(__file__).resolve().parents[1]
GRID = (100, 175, 250, 350, 400)
METRICS = ('lpips', 'psnr', 'ssim')
REGIONAL_METRICS = tuple(region + '_' + metric for region in ('asset', 'background') for metric in METRICS)
ALL_METRICS = METRICS + REGIONAL_METRICS
NEAR_OPTIMAL_LPIPS_DELTA = 0.001
RULES = {
    'night': ('描述明确夜间', r'\bnight\b'),
    'rain': ('描述明确降雨', r'\brain\b'),
    'intersection': ('描述明确路口', r'\bintersection\b'),
    'parking': ('停车区域', r'\bparking lots?\b|\bcar park\b'),
    'construction': ('施工相关', r'\bconstruction\b'),
    'congestion': ('描述明确拥堵', r'\bcongestion\b|\bdense traffic\b'),
}
CATEGORY_LABELS = {'all': '全部场景', **{k: v[0] for k, v in RULES.items()},
                   'night_rain': '同时明确夜间和降雨',
                   'rain_without_night_mention': '降雨且描述未提夜间'}
CATEGORIES = tuple(CATEGORY_LABELS)
ROLE = '探索性留一采集 log 交叉验证；使用全部既有 split，非未触碰测试集结果。'


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def mean(values):
    return statistics.fmean(values)


def optional_mean(values):
    present = [v for v in values if v is not None]
    return mean(present) if present else None


def best_tau(curves, metric='lpips'):
    """Primary LPIPS; secondary metrics maximize. Deterministic ties favor 250."""
    direction = 1 if metric == 'lpips' else -1
    return min(GRID, key=lambda t: (direction * curves[t][metric], abs(t - 250), t))


def tags_for(description):
    return [k for k, (_, pattern) in RULES.items() if re.search(pattern, description, re.I)]


def belongs(scene, category):
    tags = scene['tags']
    if category == 'all':
        return True
    if category == 'night_rain':
        return 'night' in tags and 'rain' in tags
    if category == 'rain_without_night_mention':
        return 'rain' in tags and 'night' not in tags
    return category in tags


def average_curves(scenes):
    if not scenes:
        raise ValueError('Cannot average empty scene set')
    return {t: {m: optional_mean(s['curves'][t].get(m) for s in scenes) for m in ALL_METRICS} for t in GRID}


def gains(baseline, candidate):
    absolute = baseline - candidate
    return {'absolute': absolute, 'relative': absolute / baseline if baseline else None}


def load_table(path, official_path):
    official = {s['name']: s for s in json.loads(Path(official_path).read_text())}
    jobs = {}
    n_rows = 0
    for lineno, line in enumerate(Path(path).open(), 1):
        if not line.strip():
            continue
        r = json.loads(line)
        required = ('key', 'experiment', 'scene', 'log_token', 'split',
                    'exposure_token', 'version', 'tau', *METRICS)
        absent = [k for k in required if k not in r]
        if absent:
            raise ValueError(f'Line {lineno}: missing {absent}')
        if r['experiment'] not in ('A', 'B', 'next50'):
            raise ValueError(f'Line {lineno}: unknown experiment')
        if r['version'] not in ('production', '5k') or (r['experiment'] == 'next50' and r['version'] != 'production'):
            raise ValueError(f'Line {lineno}: unknown version')
        if type(r['tau']) is not int or r['tau'] not in GRID:
            raise ValueError(f'Line {lineno}: unexpected tau {r["tau"]}')
        if r['scene'] not in official or official[r['scene']]['log_token'] != r['log_token']:
            raise ValueError(f'Line {lineno}: scene/log mismatch with official metadata')
        if r['experiment'] == 'B':
            if 'edited' in r and r['edited'] is not True:
                raise ValueError(f'Line {lineno}: B contains an unedited record')
            if r.get('visibility_class', 'both_visible') != 'both_visible':
                raise ValueError(f'Line {lineno}: B contains a non-both-visible record')
        vals = {}
        for m in METRICS:
            if isinstance(r[m], bool) or not isinstance(r[m], (float, int)) or not math.isfinite(r[m]):
                raise ValueError(f'Line {lineno}: non-finite/non-numeric {m}')
            vals[m] = float(r[m])
        for m in REGIONAL_METRICS:
            value = r.get(m)
            if value is not None and (isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value)):
                raise ValueError(f'Line {lineno}: invalid regional metric {m}')
            vals[m] = float(value) if value is not None else None
        region_presence = {}
        for region in ('asset', 'background'):
            present = [vals[region + '_' + metric] is not None for metric in METRICS]
            if any(present) and not all(present):
                raise ValueError(f'Line {lineno}: {region} metrics must be present/absent as a complete triplet')
            region_presence[region] = all(present)
        baseline = {m: r.get('input_' + m) for m in METRICS}
        if any(v is not None for v in baseline.values()):
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in baseline.values()):
                raise ValueError(f'Line {lineno}: incomplete/non-finite input baseline')
        flags = {k: r.get(k) for k in ('edited', 'b_visible_exposure', 'log_independent_of_main34')}
        if flags['log_independent_of_main34'] is not None and type(flags['log_independent_of_main34']) is not bool:
            raise ValueError(f'Line {lineno}: log_independent_of_main34 must be boolean')
        if vals['lpips'] < 0 or not -1 <= vals['ssim'] <= 1:
            raise ValueError(f'Line {lineno}: metric outside allowed range')
        jk = (r['experiment'], r['key'], r['version'])
        metadata = tuple(r[k] for k in ('scene', 'log_token', 'split', 'exposure_token'))
        if jk not in jobs:
            jobs[jk] = {'metadata': metadata, 'candidates': {}, 'input_metrics': baseline, 'flags': flags, 'region_presence': region_presence}
        job = jobs[jk]
        if job['metadata'] != metadata:
            raise ValueError(f'Line {lineno}: metadata changes across candidates')
        if job['region_presence'] != region_presence:
            raise ValueError(f'Line {lineno}: regional availability changes across candidates')
        if job['input_metrics'] != baseline or job['flags'] != flags:
            raise ValueError(f'Line {lineno}: input baseline or flags change across candidates')
        if r['tau'] in job['candidates']:
            raise ValueError(f'Line {lineno}: duplicate key/version/tau')
        job['candidates'][r['tau']] = vals
        n_rows += 1
    if not jobs:
        raise ValueError('Empty table')
    for jk, job in jobs.items():
        if set(job['candidates']) != set(GRID):
            raise ValueError(f'{jk}: incomplete candidate coverage {sorted(job["candidates"])}')
    # Enforce paired views and identical metadata across production and 5k.
    for (exp, key, version), job in jobs.items():
        if exp in ('A', 'B'):
            other = jobs.get((exp, key, '5k' if version == 'production' else 'production'))
            if other is None or other['metadata'] != job['metadata']:
                raise ValueError(f'{exp}/{key}: unmatched paired versions')
            if other['region_presence'] != job['region_presence']:
                raise ValueError(f'{exp}/{key}: paired versions disagree on regional availability')
    # The official log was checked above; independence is recomputed from main
    # A/B support, then matched to the frozen manifest declaration.
    main_logs = {job['metadata'][1] for (exp, _, _), job in jobs.items() if exp in ('A', 'B')}
    independence_checked = independence_missing = 0
    for (exp, key, _), job in jobs.items():
        if exp != 'next50':
            continue
        declared = job['flags']['log_independent_of_main34']
        if declared is None:
            independence_missing += 1
            job['flags']['verified_main_log_independent'] = None
            continue
        if not main_logs:
            raise ValueError('Cannot validate declared Next50 independence without main A/B log support in the table')
        computed = job['metadata'][1] not in main_logs
        if computed != declared:
            raise ValueError(f'{key}: declared Next50 log independence disagrees with official log/main A/B support')
        job['flags']['verified_main_log_independent'] = computed
        independence_checked += 1
    scenes = aggregate_jobs(jobs, official)
    sensitivity_pools = {}
    for name, condition in [('A_on_B_visible', lambda key, job: key[0] == 'A' and job['flags'].get('b_visible_exposure') is True),
                            ('next50_edited_true', lambda key, job: key[0] == 'next50' and job['flags'].get('edited') is True),
                            ('next50_edited_false', lambda key, job: key[0] == 'next50' and job['flags'].get('edited') is False),
                            ('Next50_main_log_independent', lambda key, job: key[0] == 'next50' and job['flags'].get('verified_main_log_independent') is True)]:
        selected = {key: job for key, job in jobs.items() if condition(key, job)}
        if selected:
            sensitivity_pools[name] = aggregate_jobs(selected, official)
    counts = Counter(exp for exp, _, _ in jobs)
    return scenes, {'n_rows': n_rows, 'n_jobs': len(jobs), 'n_jobs_by_experiment': dict(counts),
                    'n_scene_version_units': len(scenes), 'n_scenes': len({s['scene'] for s in scenes}),
                    'n_logs': len({s['log_token'] for s in scenes}),
                    'main_ab_support_logs': sorted(main_logs),
                    'next50_independence_checked_jobs': independence_checked,
                    'next50_independence_missing_flag_jobs': independence_missing}, sensitivity_pools


def aggregate_jobs(jobs, official):
    exposures = defaultdict(list)
    for (exp, key, version), job in jobs.items():
        scene, log, split, exposure = job['metadata']
        exposures[(exp, version, scene, log, exposure)].append((key, split, job['candidates'], job['input_metrics']))
    scene_exposures = defaultdict(list)
    for (exp, version, scene, log, exposure), variants in exposures.items():
        # First average editing variants of the same physical camera exposure.
        curves = {t: {m: optional_mean(c[t].get(m) for _, _, c, _ in variants) for m in ALL_METRICS} for t in GRID}
        input_metrics = {m: optional_mean(b[m] for _, _, _, b in variants) for m in METRICS}
        oracle_tau = best_tau(curves)
        per_exposure_oracle = curves[oracle_tau]['lpips']
        scene_exposures[(exp, version, scene, log)].append({
            'curves': curves, 'n_variants': len(variants),
            'splits': sorted({sp for _, sp, _, _ in variants}),
            'per_exposure_oracle_lpips': per_exposure_oracle, 'oracle_tau': oracle_tau,
            'input_metrics': input_metrics,
        })
    scenes = []
    for (exp, version, scene, log), values in sorted(scene_exposures.items()):
        curves = average_curves(values)
        for tau in GRID:
            for metric in ALL_METRICS:
                curves[tau][metric + '_n_exposures'] = sum(e['curves'][tau].get(metric) is not None for e in values)
        desc = official[scene]['description']
        t = best_tau(curves)
        scenes.append({
            'experiment': exp, 'version': version, 'scene': scene, 'log_token': log,
            'splits': sorted({sp for e in values for sp in e['splits']}),
            'description': desc, 'tags': tags_for(desc), 'n_exposures': len(values),
            'n_variants': sum(e['n_variants'] for e in values), 'curves': curves,
            'best_tau': t, 'best_tau_by_metric': {m: best_tau(curves, m) for m in METRICS},
            'lpips_250': curves[250]['lpips'], 'lpips_best': curves[t]['lpips'],
            'gain_vs250': gains(curves[250]['lpips'], curves[t]['lpips']),
            'oracle_gap_D_s': curves[250]['lpips'] - curves[t]['lpips'],
            'near_optimal_tau': [tau for tau in GRID if curves[tau]['lpips'] - curves[t]['lpips'] <= NEAR_OPTIMAL_LPIPS_DELTA + 1e-12],
            'input_metrics': {m: optional_mean(e['input_metrics'][m] for e in values) for m in METRICS},
            'per_exposure_oracle_lpips': mean(e['per_exposure_oracle_lpips'] for e in values),
            'exposure_oracle_tau_histogram': dict(sorted(Counter(e['oracle_tau'] for e in values).items())),
        })
    return scenes


def descriptive(scenes):
    curves = average_curves(scenes)
    for tau in GRID:
        for metric in ALL_METRICS:
            curves[tau][metric + '_n_scenes'] = sum(s['curves'][tau].get(metric) is not None for s in scenes)
            curves[tau][metric + '_n_exposures'] = sum(s['curves'][tau].get(metric + '_n_exposures', s['n_exposures'] if s['curves'][tau].get(metric) is not None else 0) for s in scenes)
    t = best_tau(curves)
    logs = sorted({s['log_token'] for s in scenes})
    lolo = []
    for log in logs:
        remaining = [s for s in scenes if s['log_token'] != log]
        if remaining:
            rc = average_curves(remaining)
            lolo.append({'heldout_log': log, 'n_remaining_scenes': len(remaining),
                         'n_remaining_logs': len({s['log_token'] for s in remaining}),
                         'best_tau': best_tau(rc)})
    oracle = mean(s['per_exposure_oracle_lpips'] for s in scenes)
    scene_oracle = mean(s['lpips_best'] for s in scenes)
    return {'n_scenes': len(scenes), 'n_logs': len(logs),
            'n_exposures': sum(s['n_exposures'] for s in scenes),
            'n_variants': sum(s['n_variants'] for s in scenes),
            'original_split_scene_counts': dict(Counter(sp for s in scenes for sp in s['splits'])),
            'scenes': [s['scene'] for s in scenes], 'logs': logs, 'curves': curves,
            'best_tau': t, 'best_tau_by_metric': {m: best_tau(curves, m) for m in METRICS},
            'near_optimal_tau': [tau for tau in GRID if curves[tau]['lpips'] - curves[t]['lpips'] <= NEAR_OPTIMAL_LPIPS_DELTA + 1e-12],
            'input_metrics': {m: optional_mean(s.get('input_metrics', {}).get(m) for s in scenes) for m in METRICS},
            'gain_vs250': gains(curves[250]['lpips'], curves[t]['lpips']),
            'scene_best_tau': {s['scene']: s['best_tau'] for s in scenes},
            'scene_best_histogram': dict(sorted(Counter(s['best_tau'] for s in scenes).items())),
            'leave_one_log_out_stability': lolo,
            'stability_best_tau_histogram': dict(sorted(Counter(x['best_tau'] for x in lolo).items())),
            'stability_match_full_best_fraction': mean(x['best_tau'] == t for x in lolo) if lolo else None,
            'generalization_note': '只有 1 个采集 log，无该类型的跨 log 泛化证据。' if len(logs) == 1 else
                                   '删除单个 log 的最低点稳定性是描述性诊断；泛化参见交叉验证。',
            'oracle_posthoc_only': {'scene_oracle_lpips': scene_oracle,
                                   'per_exposure_oracle_lpips': oracle,
                                   'within_scene_potential_vs_scene_oracle': gains(scene_oracle, oracle),
                                   'note': '事后使用 GT 选择；先按同曝光编辑变体平均各 tau 分数，再逐曝光选 tau，最后曝光→场景平均。不是逐编辑输入选择器，也非类型 CV 策略。'}}


def scored_summary(scores):
    if not scores:
        return None
    values = {policy: {m: mean(r[policy][m] for r in scores) for m in METRICS}
              for policy in ('fixed250', 'global_selected', 'tag_selected_with_fallback')}
    return {'n_scenes': len(scores), 'n_logs': len({r['log_token'] for r in scores}),
            'metrics': values,
            'global_gain_vs250': gains(values['fixed250']['lpips'], values['global_selected']['lpips']),
            'tag_gain_vs250': gains(values['fixed250']['lpips'], values['tag_selected_with_fallback']['lpips']),
            'tag_gain_vs_global': gains(values['global_selected']['lpips'], values['tag_selected_with_fallback']['lpips'])}


def cross_validate(all_scenes, category, min_tag_training_logs=2):
    """Heldout log is excluded before selecting either global or tag tau."""
    selected = [s for s in all_scenes if belongs(s, category)]
    folds, scores = [], []
    for log in sorted({s['log_token'] for s in selected}):
        heldout = [s for s in selected if s['log_token'] == log]
        training = [s for s in all_scenes if s['log_token'] != log]
        tagged_training = [s for s in training if belongs(s, category)]
        n_tag_logs = len({s['log_token'] for s in tagged_training})
        if not training:
            folds.append({'heldout_log': log, 'status': 'no_other_log', 'n_test_scenes': len(heldout)})
            continue
        gtau = best_tau(average_curves(training))
        eligible = n_tag_logs >= min_tag_training_logs
        ttau = best_tau(average_curves(tagged_training)) if eligible else None
        effective = ttau if eligible else gtau
        fold = {'heldout_log': log, 'status': 'complete', 'n_train_scenes': len(training),
                'n_train_logs': len({s['log_token'] for s in training}),
                'n_tag_train_scenes': len(tagged_training), 'n_tag_train_logs': n_tag_logs,
                'n_test_scenes': len(heldout), 'global_selected_tau': gtau,
                'tag_selected_tau': ttau, 'effective_tag_tau': effective,
                'fallback': not eligible,
                'fallback_reason': None if eligible else 'fewer_than_2_other_logs_with_same_tag'}
        fold_scores = []
        for s in heldout:
            score = {'scene': s['scene'], 'log_token': log, 'splits': s['splits'],
                     'n_exposures': s['n_exposures'], 'global_selected_tau': gtau,
                     'tag_selected_tau': ttau, 'effective_tag_tau': effective, 'fallback': not eligible,
                     'fixed250': s['curves'][250], 'global_selected': s['curves'][gtau],
                     'tag_selected_with_fallback': s['curves'][effective]}
            scores.append(score); fold_scores.append(score)
        fold['heldout_metrics'] = scored_summary(fold_scores)
        folds.append(fold)
    eligible_scores = [s for s in scores if not s['fallback']]
    def sign_counts(values):
        values = list(values)
        return {'positive': sum(v > 1e-12 for v in values), 'negative': sum(v < -1e-12 for v in values),
                'zero': sum(abs(v) <= 1e-12 for v in values), 'n_logs': len(values)}
    completed = [f for f in folds if f['status'] == 'complete']
    eligible_folds = [f for f in completed if not f['fallback']]
    return {'selection_role': ROLE,
            'global_vs250_log_sign_counts': sign_counts(f['heldout_metrics']['global_gain_vs250']['absolute'] for f in completed),
            'tag_vs_global_eligible_log_sign_counts': sign_counts(f['heldout_metrics']['tag_gain_vs_global']['absolute'] for f in eligible_folds),
            'tag_vs250_eligible_log_sign_counts': sign_counts(f['heldout_metrics']['tag_gain_vs250']['absolute'] for f in eligible_folds), 'minimum_other_logs_for_tag_selection': min_tag_training_logs,
            'evaluation_weighting': '每个留出场景一票；不按 log 等权，不按帧数加权。',
            'n_expected_scenes': len(selected), 'n_scored_scenes': len(scores),
            'n_tag_eligible_scenes': len(eligible_scores),
            'n_fallback_scenes': len(scores) - len(eligible_scores),
            'tag_evaluable_scene_fraction': len(eligible_scores) / len(scores) if scores else None,
            'type_generalization_status': 'some_folds_evaluable' if eligible_scores else 'insufficient_same_tag_log_support',
            'all_scenes_with_fallback': scored_summary(scores),
            'eligible_tag_scenes_only': scored_summary(eligible_scores),
            'folds': folds, 'scene_scores': scores}


def build_results(scenes):
    summaries = []
    for exp in ('A', 'B', 'next50'):
        for version in ('production', '5k'):
            data = [s for s in scenes if s['experiment'] == exp and s['version'] == version]
            if not data:
                continue
            for category in CATEGORIES:
                subset = [s for s in data if belongs(s, category)]
                if subset:
                    summaries.append({'experiment': exp, 'version': version, 'category': category,
                                      'category_zh': CATEGORY_LABELS[category], **descriptive(subset),
                                      'cross_validation': cross_validate(data, category)})
    shifts, group_shifts, sensitivity = [], [], []
    for exp in ('A', 'B'):
        p = {s['scene']: s for s in scenes if s['experiment'] == exp and s['version'] == 'production'}
        k = {s['scene']: s for s in scenes if s['experiment'] == exp and s['version'] == '5k'}
        if p.keys() != k.keys():
            raise ValueError(f'{exp}: scene coverage differs between versions')
        for name in sorted(p):
            ps, ks = p[name], k[name]
            pt, kt = ps['best_tau'], ks['best_tau']
            shifts.append({'experiment': exp, 'scene': name, 'log_token': ps['log_token'],
                           'splits': ps['splits'], 'tags': ps['tags'], 'n_exposures': ps['n_exposures'],
                           'production_best_tau': pt, '5k_best_tau': kt,
                           'delta_tau_5k_minus_production': kt - pt,
                           'delta_grid_slots': GRID.index(kt) - GRID.index(pt),
                           'production_cross_tau_penalty': ps['curves'][kt]['lpips'] - ps['curves'][pt]['lpips'],
                           '5k_cross_tau_penalty': ks['curves'][pt]['lpips'] - ks['curves'][kt]['lpips'],
                           'role': '同场景事后最低点位移；不是未见场景选择策略'})
        for category in CATEGORIES:
            matches = [x for x in summaries if x['experiment'] == exp and x['category'] == category]
            byversion = {x['version']: x for x in matches}
            if not {'production', '5k'} <= byversion.keys():
                continue
            ps, ks = byversion['production'], byversion['5k']
            pt, kt = ps['best_tau'], ks['best_tau']
            detail = [s for s in shifts if s['experiment'] == exp and s['scene'] in ps['scenes']]
            group_shifts.append({'experiment': exp, 'category': category, 'n_scenes': len(detail),
                                 'production_best_tau': pt, '5k_best_tau': kt,
                                 'delta_tau_5k_minus_production': kt - pt,
                                 'delta_grid_slots': GRID.index(kt) - GRID.index(pt),
                                 'production_cross_tau_penalty': ps['curves'][kt]['lpips'] - ps['curves'][pt]['lpips'],
                                 '5k_cross_tau_penalty': ks['curves'][pt]['lpips'] - ks['curves'][kt]['lpips'],
                                 'scene_displacement_histogram': dict(sorted(Counter(x['delta_tau_5k_minus_production'] for x in detail).items()))})
        for version in ('production', '5k'):
            groups = {x['category']: x for x in summaries if x['experiment'] == exp and x['version'] == version}
            if 'rain' not in groups or 'rain_without_night_mention' not in groups:
                continue
            rain, no_night = groups['rain'], groups['rain_without_night_mention']
            sensitivity.append({'experiment': exp, 'version': version,
                                'rain_n_scenes': rain['n_scenes'], 'rain_n_logs': rain['n_logs'],
                                'rain_best_tau': rain['best_tau'],
                                'excluded_night_scenes': sorted(set(rain['scenes']) - set(no_night['scenes'])),
                                'no_night_mention_n_scenes': no_night['n_scenes'],
                                'no_night_mention_n_logs': no_night['n_logs'],
                                'no_night_mention_best_tau': no_night['best_tau'],
                                'delta_best_tau_after_exclusion': no_night['best_tau'] - rain['best_tau'],
                                'rain_gain_vs250': rain['gain_vs250'],
                                'no_night_mention_gain_vs250': no_night['gain_vs250'],
                                'note': '未提夜间不等于确认白天；这里只改变雨组样本范围。'})
    return {'summaries': summaries, 'per_scene': scenes, 'paired_scene_version_shifts': shifts,
            'paired_group_version_shifts': group_shifts, 'rain_without_night_sensitivity': sensitivity}


def save_csv(path, rows):
    rows = list(rows)
    if not rows:
        Path(path).write_text('')
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: json.dumps(v, ensure_ascii=False, separators=(',', ':')) if isinstance(v, (dict, list, tuple)) else v
                        for k, v in row.items()})


def export(out, result):
    out.mkdir(parents=True, exist_ok=True)
    (out / 'summary.json').write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
    curves, folds, scores, scene_curves, scene_best, type_summary, stability = [], [], [], [], [], [], []
    for s in result['summaries']:
        common = {k: s[k] for k in ('experiment', 'version', 'category', 'n_scenes', 'n_logs')}
        for tau, vals in s['curves'].items():
            curves.append({**common, 'tau': tau, **vals})
        cv = s['cross_validation']
        tr = {**common, 'best_tau': s['best_tau'], 'near_optimal_tau': s['near_optimal_tau'],
              'lpips_gain_vs250': s['gain_vs250']['absolute'],
              'lpips_relative_gain_vs250': s['gain_vs250']['relative'],
              'scene_best_histogram': s['scene_best_histogram'],
              'cv_status': cv['type_generalization_status'],
              'cv_n_tag_eligible_scenes': cv['n_tag_eligible_scenes'],
              'cv_n_fallback_scenes': cv['n_fallback_scenes'],
              'cv_global_vs250_log_sign_counts': cv['global_vs250_log_sign_counts'],
              'cv_tag_vs_global_eligible_log_sign_counts': cv['tag_vs_global_eligible_log_sign_counts']}
        if cv['all_scenes_with_fallback']:
            cvm = cv['all_scenes_with_fallback']
            for policy, metrics in cvm['metrics'].items():
                tr.update({f'cv_{policy}_{m}': metrics[m] for m in METRICS})
            for field in ('global_gain_vs250', 'tag_gain_vs250', 'tag_gain_vs_global'):
                tr['cv_' + field] = cvm[field]['absolute']
        type_summary.append(tr)
        for row in s['leave_one_log_out_stability']:
            stability.append({**common, **row})
        for f in cv['folds']:
            fr = {**common, **f}
            if 'heldout_metrics' in f:
                fm = fr.pop('heldout_metrics')
                for policy, metrics in fm['metrics'].items():
                    fr.update({f'{policy}_{m}': metrics[m] for m in METRICS})
                for field in ('global_gain_vs250', 'tag_gain_vs250', 'tag_gain_vs_global'):
                    fr[field] = fm[field]['absolute']
                    fr[field + '_relative'] = fm[field]['relative']
            folds.append(fr)
        for score in s['cross_validation']['scene_scores']:
            row = {**common, **{k: v for k, v in score.items() if k not in ('fixed250', 'global_selected', 'tag_selected_with_fallback')}}
            for policy in ('fixed250', 'global_selected', 'tag_selected_with_fallback'):
                row.update({f'{policy}_{m}': score[policy][m] for m in METRICS})
            scores.append(row)
    for s in result['per_scene']:
        common = {k: s[k] for k in ('experiment', 'version', 'scene', 'log_token', 'splits', 'tags', 'n_exposures', 'n_variants')}
        scene_best.append({**common, **{k: s[k] for k in ('best_tau', 'best_tau_by_metric', 'lpips_250', 'lpips_best', 'gain_vs250', 'oracle_gap_D_s', 'near_optimal_tau', 'input_metrics', 'per_exposure_oracle_lpips', 'exposure_oracle_tau_histogram')}})
        for tau, vals in s['curves'].items():
            scene_curves.append({**common, 'tau': tau, **vals})
    for name, rows in [('type_summary', type_summary), ('leave_one_log_out_stability', stability), ('type_curves', curves), ('per_scene_curves', scene_curves), ('per_scene_best', scene_best),
                       ('cv_folds', folds), ('cv_scene_scores', scores),
                       ('paired_scene_version_shifts', result['paired_scene_version_shifts']),
                       ('paired_group_version_shifts', result['paired_group_version_shifts']),
                       ('rain_without_night_sensitivity', result['rain_without_night_sensitivity'])]:
        save_csv(out / f'{name}.csv', rows)
    lines = ['# 场景类型与时间步：五点探索性分析', '',
             '候选为 100、175、250、350、400。以 LPIPS 最小选步，PSNR/SSIM 同时报告。', '',
             '**' + ROLE + '** A、B、Next50 分开计算，production/5k 分开；多标签分别报告，不能加总成一个选择策略。', '',
             '先对同一真实曝光的编辑变体平均，再对场景内曝光平均，最后场景等权。留一 log 时，留出 log 的所有场景都不参加选步；其余同类型不足 2 个 log 时回退到其余场景选出的全局时间步。', '',
             '| 数据 / 版本 | 类型 | 场景 / log | 描述性最低点 | 较 250 LPIPS 降幅 | CV 类型较全局降幅 | 类型可选步场景 / 全部 |',
             '|---|---|---:|---:|---:|---:|---:|']
    for s in result['summaries']:
        cv = s['cross_validation']; vals = cv['all_scenes_with_fallback']
        gain = ('不支持（全局回退）' if cv['n_tag_eligible_scenes'] == 0 else f"{vals['tag_gain_vs_global']['absolute']:.6f}") if vals else '不可评估'
        lines.append(f"| {s['experiment']} / {s['version']} | {s['category_zh']} | {s['n_scenes']} / {s['n_logs']} | {s['best_tau']} | {s['gain_vs250']['absolute']:.6f} | {gain} | {cv['n_tag_eligible_scenes']} / {cv['n_expected_scenes']} |")
    lines += ['', '表中 CV 数值按所有留出场景平均并包含明确回退；可选步比例为 0 时，零增益表示无法检验类型策略，不能解释成“类型无效”。只在有足够同类型训练 log 的场景上计算的结果另见 summary.json 的 eligible_tag_scenes_only。', '',
              '≤0.001 的近最优候选集合只是曲线形状的描述，不是实用效果门槛。每场景 D_s = LPIPS(250) − 最低 LPIPS，见 per_scene_best.csv。各类型留一 log 的正、负、零收益 log 数在 summary.json；未检验统计显著性。', '',
              'Next50 与 Main34 的采集 log 有重叠，主池仅作内部交叉验证。其 main-log-independent 子集另存 sensitivity/Next50_main_log_independent，只有 1 个 log 时内部 CV 不可估计。A、B 全部样本的曝光构成不同，不能直接把总体差归因于编辑；附加 A_on_B_visible 与 Next50 edited 分层也另存 sensitivity。', '',
              '明确夜间与降雨只来自官方场景描述，未出现关键词不等于负标签；例如“未提夜间”不等于白天。夜雨只有 1 个 log 时没有该类型的跨 log 泛化证据。', '',
              'production→5k 同场景最低点位移及交叉使用代价见 paired_scene_version_shifts.csv；类型曲线、逐场景曲线、选步折和留出评分均单独导出。去除夜间描述后的雨组敏感性见 rain_without_night_sensitivity.csv。', '',
              '逐曝光/逐场景 GT oracle 只是事后收益上限；B 先按同曝光各变体平均曲线再选步，不能解释成逐编辑图像选择器。即使最低点不同，也需要看 LPIPS 代价与跨 log 选步收益，不能只根据时间步标签宣称需要自适应网络。', '']
    (out / '场景类型时间步分析.md').write_text('\n'.join(lines))


def self_test():
    # Deliberately uneven scene counts per log: heldout scores must remain scene-equal.
    def make(name, log, tag, preferred, baseline):
        c = {t: {'lpips': baseline + abs(GRID.index(t) - GRID.index(preferred)) * .1,
                 'psnr': 30 - abs(t - preferred) / 100, 'ssim': .9 - abs(t - preferred) / 1000} for t in GRID}
        bt = best_tau(c)
        return {'experiment': 'next50', 'version': 'production', 'scene': name, 'log_token': log,
                'splits': ['external'], 'tags': tag, 'description': '', 'n_exposures': 1,
                'n_variants': 1, 'curves': c, 'best_tau': bt, 'lpips_best': c[bt]['lpips'],
                'per_exposure_oracle_lpips': c[bt]['lpips']}
    scenes = [make('a', 'la', ['rain'], 100, .3), make('b', 'lb', ['rain'], 350, .2),
              make('c', 'lc', ['rain'], 350, .2), make('d', 'ld', [], 250, .1)]
    cv = cross_validate(scenes, 'rain')
    heldout_a = next(s for s in cv['scene_scores'] if s['scene'] == 'a')
    assert heldout_a['tag_selected_tau'] == 350, 'Heldout preference leaked into selection'
    assert not any(s['fallback'] for s in cv['scene_scores'])
    cv2 = cross_validate(scenes[:2] + [scenes[3]], 'rain')
    assert cv2['n_tag_eligible_scenes'] == 0 and cv2['n_fallback_scenes'] == 2
    assert all(s['effective_tag_tau'] == s['global_selected_tau'] for s in cv2['scene_scores'])
    single = cross_validate([scenes[0], scenes[3]], 'rain')
    assert single['type_generalization_status'] == 'insufficient_same_tag_log_support'
    same_log_extra = make('a2', 'la', ['rain'], 100, .1)
    cv_extra = cross_validate(scenes + [same_log_extra], 'rain')
    assert all(s['tag_selected_tau'] == 350 for s in cv_extra['scene_scores'] if s['log_token'] == 'la')
    expected = mean(s['tag_selected_with_fallback']['lpips'] for s in cv_extra['scene_scores'])
    assert math.isclose(expected, cv_extra['all_scenes_with_fallback']['metrics']['tag_selected_with_fallback']['lpips'])
    equal_curves = {t: {m: .5 for m in METRICS} for t in GRID}
    assert best_tau(equal_curves) == 250
    assert tags_for('Night, rain, construction, intersection') == ['night', 'rain', 'intersection', 'construction']
    # Check B aggregation and oracle ordering with conflicting editing variants.
    import tempfile
    with tempfile.TemporaryDirectory(prefix='dh_scene_tau_analysis_test_') as tmp:
        tmp = Path(tmp)
        official = [{'name': 'scene-test', 'log_token': 'test-log', 'description': 'Night, rain'}]
        (tmp / 'scene.json').write_text(json.dumps(official))
        rows = []
        variant_values = [('v1', 'e1', [0., 1., .8, .8, .8]),
                          ('v2', 'e1', [1., 0., .8, .8, .8]),
                          ('v3', 'e2', [.7, .9, 1., 1., 1.])]
        for version in ('production', '5k'):
            for key, exposure, vals in variant_values:
                for tau, lpips_value in zip(GRID, vals):
                    rows.append(dict(key=key, experiment='B', scene='scene-test', log_token='test-log',
                                     split='train', exposure_token=exposure, version=version, tau=tau,
                                     lpips=lpips_value, psnr=20., ssim=.7, edited=True,
                                     input_lpips=.9, input_psnr=19., input_ssim=.6))
        table = tmp / 'metrics.jsonl'
        table.write_text(''.join(json.dumps(row) + '\n' for row in rows))
        units, coverage, _ = load_table(table, tmp / 'scene.json')
        assert coverage['n_rows'] == 30 and len(units) == 2
        for unit in units:
            assert math.isclose(unit['curves'][100]['lpips'], .6)
            assert math.isclose(unit['curves'][175]['lpips'], .7)
            assert math.isclose(unit['per_exposure_oracle_lpips'], .6), 'Oracle must follow exposure-variant aggregation'
            assert unit['near_optimal_tau'] == [100]
        built = build_results(units)
        export(tmp / 'report', built)
        assert (tmp / 'report/summary.json').is_file()
        # Optional region metrics must use the same support at every timestep.
        regional = [{**row, 'asset_lpips': .4, 'asset_psnr': 20., 'asset_ssim': .7} for row in rows]
        regional[0].update(asset_lpips=None, asset_psnr=None, asset_ssim=None)
        table.write_text(''.join(json.dumps(row) + '\n' for row in regional))
        try:
            load_table(table, tmp / 'scene.json')
        except ValueError as err:
            assert 'regional availability changes' in str(err)
        else:
            raise AssertionError('Cross-timestep region support mismatch was accepted')
        regional[0].update(asset_lpips=.4, asset_psnr=None, asset_ssim=.7)
        table.write_text(''.join(json.dumps(row) + '\n' for row in regional))
        try:
            load_table(table, tmp / 'scene.json')
        except ValueError as err:
            assert 'complete triplet' in str(err)
        else:
            raise AssertionError('Partial regional metric triplet was accepted')
        # Independently recompute the Next50/main log split; a one-log independent
        # subset has descriptive curves but no heldout-log selection estimate.
        official.append({'name': 'scene-independent', 'log_token': 'independent-log', 'description': 'Parking lot'})
        (tmp / 'scene.json').write_text(json.dumps(official))
        next_rows = []
        for tau in GRID:
            next_rows.append(dict(key='next-independent', experiment='next50', scene='scene-independent',
                                  log_token='independent-log', split='external', exposure_token='next-e',
                                  version='production', tau=tau, lpips=.2, psnr=25., ssim=.8,
                                  edited=False, log_independent_of_main34=True))
        table.write_text(''.join(json.dumps(row) + '\n' for row in rows + next_rows))
        _, checked, pools = load_table(table, tmp / 'scene.json')
        assert checked['next50_independence_checked_jobs'] == 1
        independent = build_results(pools['Next50_main_log_independent'])
        assert all(g['n_logs'] == 1 and g['cross_validation']['n_scored_scenes'] == 0 for g in independent['summaries'])
        assert all(g['cross_validation']['all_scenes_with_fallback'] is None for g in independent['summaries'])
        invalid_next = [{**row, 'log_independent_of_main34': False} for row in next_rows]
        table.write_text(''.join(json.dumps(row) + '\n' for row in rows + invalid_next))
        try:
            load_table(table, tmp / 'scene.json')
        except ValueError as err:
            assert 'independence disagrees' in str(err)
        else:
            raise AssertionError('Incorrect Next50 independence flag was accepted')
        # Missing 400 must fail rather than silently become a four-point analysis.
        table.write_text(''.join(json.dumps(row) + '\n' for row in rows if row['tau'] != 400))
        try:
            load_table(table, tmp / 'scene.json')
        except ValueError as err:
            assert 'incomplete candidate' in str(err)
        else:
            raise AssertionError('Missing 400 was accepted')
    print('self-test passed: heldout exclusion, fallback, tags/ties, B weighting/oracle order, strict five-point coverage, CSV/JSON/MD exports')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--table', type=Path, default=ROOT / 'tables/metrics.jsonl')
    p.add_argument('--official-scenes', type=Path, default=Path('/mnt/public_data/nuScenes/v1.0-trainval/scene.json'))
    p.add_argument('--out', type=Path, default=ROOT / 'reports')
    p.add_argument('--self-test', action='store_true')
    args = p.parse_args()
    if args.self_test:
        self_test(); return
    scenes, counts, sensitivity_pools = load_table(args.table, args.official_scenes)
    result = {'status': 'complete', 'created_utc': datetime.now(timezone.utc).isoformat(),
              'analysis_role': ROLE, 'grid': GRID, 'selection_metric': 'lpips',
              'near_optimal_definition': {'lpips_absolute_delta_at_most': NEAR_OPTIMAL_LPIPS_DELTA, 'role': '描述性近最优集合，不是实用效果门槛。'},
              'tie_break': 'min LPIPS, then nearest 250, then smaller timestep',
              'weighting': 'variant mean within physical exposure; exposure mean within scene; scene equal',
              'rules': {k: {'label_zh': v[0], 'regex': v[1]} for k, v in RULES.items()},
              'category_notes': ['Labels are overlapping official-description proxies, not exhaustive frame labels.',
                                 'Optional regional curves average only available regions; their scene/exposure support counts are exported. They do not determine tau.',
                                 'Missing keyword is unannotated rather than a negative class.',
                                 'rain_without_night_mention is not a confirmed-daytime category.'],
              'sources': {'table': {'path': str(args.table.resolve()), 'sha256': sha(args.table)},
                          'official_scenes': {'path': str(args.official_scenes.resolve()), 'sha256': sha(args.official_scenes)},
                          'script_sha256': sha(__file__)}, 'coverage': counts, **build_results(scenes)}
    result['sensitivity_pools'] = {name: {'status': 'complete', 'analysis_role': ROLE, 'grid': GRID, 'sources': result['sources'], 'selection_metric': 'lpips', 'role': '独立分层敏感性，不改主池，不与主池混加；若同曝光存在不同编辑变体，edited 两层可包含同一曝光。', **build_results(pool)} for name, pool in sensitivity_pools.items()}
    result['interpretation_notes'] = [
        'Next50 的内部留一 log 交叉验证不是大规模独立外部验证；数据与 Main34 有采集 log 重叠。',
        'A、B 总体输入曝光构成不同，不能把总体差直接归因于编辑；A_on_B_visible 为附加同曝光范围分析。',
        'Next50 edited true/false 只作同规则的分层敏感性。',
        'Next50_main_log_independent 从官方 log 与 A/B 支持集合验证后筛出；仅 1 个独立 log 时只有描述曲线，内部 CV 不可估计。',
        '类型 donor 至少 2 个其他 log 为预先锁定门槛；unsupported/fallback 不视为类型规则验证。']
    export(args.out, result)
    for name, data in result['sensitivity_pools'].items():
        export(args.out / 'sensitivity' / name, data)
    print(json.dumps({'status': 'complete', 'output': str(args.out), **counts,
                      'n_summaries': len(result['summaries'])}, ensure_ascii=False))


if __name__ == '__main__':
    main()
