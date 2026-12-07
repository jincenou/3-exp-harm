#!/usr/bin/env python3
"""CPU-only, standard-library analysis of immutable paired manifests and scan records.

Develop: python code/analyze_shift.py --experiment A --phase develop --manifest manifests/A_all.jsonl
Lock:    python code/analyze_shift.py --experiment A --phase lock --grid fine --manifest manifests/A_all.jsonl
Report:  python code/analyze_shift.py --experiment A --phase report --grid fine --manifest manifests/A_all.jsonl
Next50:  python code/analyze_shift.py --experiment next50 --phase next50 --manifest manifests/next50_all.jsonl

--rows-dir is the experiment directory containing <split>/rows/*.json. A/B use
exact matched manifest keys. Development and confirmation are never pooled for
selection. Coarse and refined results have separate filenames.
"""
from __future__ import annotations
import argparse
import collections
import csv
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import fmean
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
COARSE = [50, 100, 175, 250, 350, 500, 750]
EPS = [0.0005, 0.001, 0.002, 0.005]
METRICS = ['lpips', 'psnr', 'ssim', 'background_lpips', 'background_psnr', 'background_ssim', 'asset_lpips', 'asset_psnr', 'asset_ssim']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def write_json(path, value, exclusive=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    if exclusive:
        with path.open('x') as f:
            f.write(text)
    else:
        tmp = path.with_suffix(path.suffix + '.tmp')
        tmp.write_text(text)
        tmp.replace(path)


def save_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def best(curve):
    minimum = min(curve.values())
    ties = sorted(t for t, value in curve.items() if value == minimum)
    return min(ties, key=lambda t: (abs(t - 250), t)), ties


def selection(curves):
    if set(curves) != {'production', '5k'}:
        raise ValueError(f'Expected production/5k pair, got {sorted(curves)}')
    if set(curves['production']) != set(curves['5k']):
        raise ValueError('Candidate grids differ between versions')
    joint = {t: (curves['production'][t] + curves['5k'][t]) / 2 for t in curves['production']}
    a, at = best(curves['production'])
    b, bt = best(curves['5k'])
    c, ct = best(joint)
    grid = sorted(joint)
    return {'a': a, 'b': b, 'c': c, 'ties': {'a': at, 'b': bt, 'c': ct},
            'signed_tau_shift': b-a, 'absolute_tau_shift': abs(b-a),
            'signed_grid_displacement': grid.index(b)-grid.index(a),
            'absolute_grid_displacement': abs(grid.index(b)-grid.index(a)),
            'grid': grid, 'signed_effective_u_shift': b/(1000+b)-a/(1000+a)}


def refinement(curves):
    """One-round development-only deterministic refinement on the original grid."""
    if any(sorted(c) != COARSE for c in curves.values()):
        raise ValueError('Refinement must use original seven-point curves')
    s = selection(curves)
    intervals = {}
    a, b = s['a'], s['b']
    if abs(COARSE.index(a)-COARSE.index(b)) == 1:
        intervals.setdefault(tuple(sorted((a,b))), []).append('adjacent_version_minima')
    for q, curve in curves.items():
        low, ties = best(curve)
        # All exact minima are equally entitled to a neighborhood, not just the policy tie-break.
        for center in ties:
            i = COARSE.index(center)
            for j in [i-1, i+1]:
                if 0 <= j < len(COARSE):
                    neighbor = COARSE[j]
                    if curve[neighbor] - curve[center] <= 0.001:
                        intervals.setdefault(tuple(sorted((center,neighbor))), []).append(f'{q}_adjacent_gap_le_0.001')
    inserted = sorted({round(lo + f*(hi-lo)) for lo,hi in intervals for f in [0.25,0.5,0.75]}-set(COARSE))
    return {'coarse_selection': s, 'triggered': bool(inserted),
            'intervals': [{'bounds':list(k),'reasons':v} for k,v in sorted(intervals.items())],
            'additional_candidates': inserted, 'combined_grid': sorted(set(COARSE+inserted)),
            'rounds': 1, 'source': 'development_only'}


def read_manifest(path):
    result = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    keys = [r['key'] for r in result]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate manifest keys')
    return result


def eligible_entries(manifest, experiment, split, exclude_semantic=False, exposure_subset=None):
    rows = []
    for r in manifest:
        if split != 'all' and r['split'] != split:
            continue
        if experiment == 'B' and (not r.get('edited', False) or r.get('visibility_class', 'both_visible') != 'both_visible'):
            continue
        if exclude_semantic and (r.get('known_semantic_issue') or r.get('prior_semantic_exclusion')):
            continue
        if exposure_subset is not None and r['exposure_token'] not in exposure_subset:
            continue
        rows.append(r)
    if not rows:
        raise ValueError(f'No eligible entries for experiment={experiment}, split={split}')
    return rows


def load_records(entries, rows_dir, grid, manifest_sha=None):
    predictions, baselines, receipts = [], [], []
    missing = []
    for r in entries:
        key = r['key']
        stem = hashlib.sha256(key.encode()).hexdigest()[:24]
        paired_regions = None
        for version, source in r['versions'].items():
            path = Path(rows_dir) / r['split'] / 'rows' / f'{stem}_{version}.json'
            if not path.is_file():
                missing.append(str(path)); continue
            job = json.loads(path.read_text())
            for field in ['key','experiment','scene','split','exposure_token','log_token']:
                if job[field] != r[field]:
                    raise ValueError(f'{path}: mismatched {field}')
            if job['version'] != version:
                raise ValueError(f'{path}: mismatched version')
            if manifest_sha and job['manifest_sha256'] != manifest_sha:
                raise ValueError(f'{path}: stale manifest identity')
            for field in ['input_sha256','gt_sha256']:
                if job['source'][field] != source[field]:
                    raise ValueError(f'{path}: mismatched source {field}')
            crop_boxes = {name:job['regions'].get(name+'_box') for name in ['background','asset']}
            if paired_regions is not None and crop_boxes != paired_regions:
                raise ValueError(f'{path}: paired versions use different crop boxes')
            paired_regions = crop_boxes
            common = {k:job[k] for k in ['key','experiment','scene','log_token','split','exposure_token','version']}
            common['edited'] = bool(r.get('edited', False))
            common['known_semantic_issue'] = bool(r.get('known_semantic_issue') or r.get('prior_semantic_exclusion'))
            candidate_map = {c['tau']:c for c in job['candidates']}
            if len(candidate_map) != len(job['candidates']):
                raise ValueError(f'{path}: duplicate candidate')
            absent = set(grid)-set(candidate_map)
            if absent:
                missing.append(f'{path}: missing taus {sorted(absent)}'); continue
            for values in [job['input_metrics']]+[candidate_map[t] for t in grid]:
                for region in ['background','asset']:
                    present = bool(crop_boxes[region])
                    for metric in ['lpips','psnr','ssim']:
                        value = values.get(region+'_'+metric)
                        if (value is not None) != present:
                            raise ValueError(f'{path}: crop availability differs from {region}_{metric}')
                        if value is not None and not math.isfinite(value):
                            raise ValueError(f'{path}: nonfinite regional metric')
            used = []
            for tau in grid:
                c = candidate_map[tau]
                if c['dit_calls'] != 1:
                    raise ValueError(f'{path}: expected exactly one DiT call')
                for metric in ['lpips','psnr','ssim']:
                    if not isinstance(c[metric], (int,float)) or not math.isfinite(c[metric]):
                        raise ValueError(f'{path}: nonfinite {metric}')
                row = dict(common, tau=tau)
                row.update({m:c.get(m) for m in METRICS})
                predictions.append(row)
                used.append({m:c.get(m) for m in ['tau']+METRICS})
            baseline = dict(common, tau='input')
            baseline.update({m:job['input_metrics'].get(m) for m in METRICS})
            baselines.append(baseline)
            receipts.append({'key':key,'version':version,'identity_sha256':job['identity_sha256'],
                             'input_metrics':job['input_metrics'],'candidates':used})
    if missing:
        raise ValueError(f'Incomplete coverage: {len(missing)} missing jobs/candidate sets; first 8: {missing[:8]}')
    return predictions, baselines, canonical_sha(receipts)


def aggregate(rows):
    """First variant mean per physical exposure, then exposure mean per scene."""
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r['split'],r['scene'],r['log_token'],r['exposure_token'],r['version'],r['tau'])].append(r)
    exposure = []
    for key, variants in sorted(groups.items(), key=lambda kv:str(kv[0])):
        split,scene,log,token,version,tau = key
        item = dict(split=split,scene=scene,log_token=log,exposure_token=token,version=version,tau=tau,variant_count=len(variants))
        for metric in METRICS:
            values = [r[metric] for r in variants if r.get(metric) is not None]
            item[metric] = fmean(values) if values else None
            item[metric+'_variant_count'] = len(values)
        exposure.append(item)
    scenes = collections.defaultdict(list)
    for r in exposure:
        scenes[(r['split'],r['scene'],r['log_token'],r['version'],r['tau'])].append(r)
    scene_rows = []
    for key, values in sorted(scenes.items(), key=lambda kv:str(kv[0])):
        split,scene,log,version,tau = key
        item = dict(split=split,scene=scene,log_token=log,version=version,tau=tau,n_exposures=len(values))
        for metric in METRICS:
            v = [r[metric] for r in values if r.get(metric) is not None]
            item[metric] = fmean(v) if v else None
            item[metric+'_n_exposures'] = len(v)
            item[metric+'_n_variants'] = sum(r[metric+'_variant_count'] for r in values)
        scene_rows.append(item)
    return exposure, scene_rows


def global_rows(scene_rows):
    groups = collections.defaultdict(list)
    for r in scene_rows:
        groups[(r['version'],r['tau'])].append(r)
    output = []
    for (version,tau), rows in sorted(groups.items(), key=lambda kv:str(kv[0])):
        item = dict(version=version,tau=tau,n_scenes=len(rows),n_logs=len({r['log_token'] for r in rows}),n_exposures=sum(r['n_exposures'] for r in rows))
        for metric in METRICS:
            values = [r[metric] for r in rows if r.get(metric) is not None]
            item[metric] = fmean(values) if values else None
            item[metric+'_n_scenes'] = len(values)
            item[metric+'_n_exposures'] = sum(r[metric+'_n_exposures'] for r in rows)
            item[metric+'_n_variants'] = sum(r[metric+'_n_variants'] for r in rows)
            item[metric+'_n_logs'] = len({r['log_token'] for r in rows if r.get(metric) is not None})
        output.append(item)
    return output


def metric_coverage(rows):
    groups=collections.defaultdict(list)
    for r in rows:groups[(r['version'],r['tau'])].append(r)
    result=[];reference={}
    for (version,tau),values in sorted(groups.items(),key=lambda item:str(item[0])):
        for region,prefix in [('full',''),('background','background_'),('asset','asset_')]:
            valid=[r for r in values if r.get(prefix+'lpips') is not None]
            support={r['key'] for r in valid}
            if region in reference and support!=reference[region]:
                raise ValueError(f'{region}: candidates/versions/baseline use different valid variant support')
            reference[region]=support
            result.append({'region':region,'version':version,'tau':tau,'n_variants':len(valid),
                           'n_exposures':len({r['exposure_token'] for r in valid}),
                           'n_scenes':len({r['scene'] for r in valid}),'n_logs':len({r['log_token'] for r in valid}),
                           'valid_scenes':sorted({r['scene'] for r in valid}),
                           'variant_support_sha256':canonical_sha(sorted(support)),
                           'exposure_support_sha256':canonical_sha(sorted({r['exposure_token'] for r in valid}))})
    return result


def curves_from_scene_rows(rows, metric='lpips'):
    curves = collections.defaultdict(dict)
    for r in global_rows(rows):
        if r[metric] is not None:
            curves[r['version']][r['tau']] = r[metric]
    return dict(curves)


def near_optimal(curves):
    return {q:{str(e):[t for t,value in sorted(c.items()) if value-min(c.values()) <= e] for e in EPS} for q,c in curves.items()}


def policy_effects(curves, s):
    a,b,c = s['a'],s['b'],s['c']
    p,k = curves['production'],curves['5k']
    dedicated = (p[a]+k[b])/2
    joint = (p[c]+k[c])/2
    official = (p[250]+k[250])/2
    return {'E_prod':p[b]-p[a], 'E_5k':k[a]-k[b], 'dedicated_lpips':dedicated,
            'joint_fixed_lpips':joint,'official250_lpips':official,
            'gain_vs_joint':joint-dedicated,'relative_gain_vs_joint':(joint-dedicated)/joint if joint else None,
            'gain_vs_250':official-dedicated,'relative_gain_vs_250':(official-dedicated)/official if official else None,
            'production_gain_vs_joint':p[c]-p[a], '5k_gain_vs_joint':k[c]-k[b],
            'production_gain_vs_250':p[250]-p[a], '5k_gain_vs_250':k[250]-k[b]}


def quantile(values, q):
    values = sorted(values)
    x = q*(len(values)-1)
    i = int(x)
    if i+1 == len(values):
        return values[i]
    return values[i]+(x-i)*(values[i+1]-values[i])


def bootstrap(scene_rows, locked=None, replicates=2000, seed=20261202):
    by_log = collections.defaultdict(list)
    for r in scene_rows:
        by_log[r['log_token']].append(r)
    logs = sorted(by_log)
    result = {'unit':'whole_log','n_logs':len(logs),'replicates':replicates,'seed':seed,
              'interpretation':'descriptive sensitivity; few-log intervals do not establish robust statistical significance'}
    if len(logs)<2:
        result['status'] = 'insufficient_logs_for_interval'
        return result
    rng = random.Random(seed)
    selections = collections.defaultdict(collections.Counter)
    effects = collections.defaultdict(list)
    shifts = []
    for _ in range(replicates):
        sampled = [r for log in rng.choices(logs,k=len(logs)) for r in by_log[log]]
        curves = curves_from_scene_rows(sampled)
        current = locked if locked is not None else selection(curves)
        if locked is None:
            for k in ['a','b','c']:
                selections[k][current[k]] += 1
            shifts.append(current['signed_tau_shift'])
        for k,v in policy_effects(curves,current).items():
            if v is not None:
                effects[k].append(v)
    result['percentile_95_intervals'] = {k:[quantile(v,.025),quantile(v,.975)] for k,v in effects.items()}
    if locked is None:
        result['selection_frequencies'] = {k:{str(t):n/replicates for t,n in sorted(v.items())} for k,v in selections.items()}
        result['shift_distribution'] = {str(t):n/replicates for t,n in sorted(collections.Counter(shifts).items())}
        result['shift_percentile_95'] = [quantile(shifts,.025),quantile(shifts,.975)]
        result['note'] = 'Selections and effects are recalculated inside development resamples; effects are descriptive development quantities.'
    return result


def leave_one_out(scene_rows, locked=None):
    output = []
    for field in ['scene','log_token']:
        for value in sorted({r[field] for r in scene_rows}):
            remainder = [r for r in scene_rows if r[field] != value]
            if not remainder:
                continue
            curves = curves_from_scene_rows(remainder)
            s = locked if locked is not None else selection(curves)
            output.append({'omitted_unit':field,'omitted':value,'a':s['a'],'b':s['b'],'c':s['c'],**policy_effects(curves,s)})
    return output


def per_scene_effects(scene_rows, locked):
    output=[]
    for scene in sorted({r['scene'] for r in scene_rows}):
        rows=[r for r in scene_rows if r['scene']==scene]
        curves=curves_from_scene_rows(rows)
        output.append({'scene':scene,'log_token':rows[0]['log_token'],**policy_effects(curves,locked)})
    return output


def oracle_report(exposure_rows, locked):
    by_exp=collections.defaultdict(dict)
    for r in exposure_rows:
        by_exp[(r['scene'],r['log_token'],r['exposure_token'],r['version'])][r['tau']]=r['lpips']
    result=[]
    for version in ['production','5k']:
        scene_values=collections.defaultdict(list)
        counts=collections.Counter()
        for (scene,log,token,q),curve in by_exp.items():
            if q!=version: continue
            if not set(COARSE).issubset(curve): raise ValueError('Incomplete seven-grid oracle coverage')
            coarse={t:curve[t] for t in COARSE}
            t,ties=best(coarse);counts[t]+=1
            reference=locked['a'] if q=='production' else locked['b']
            scene_values[scene].append({'coarse_oracle':min(coarse.values()),'evaluated_grid_oracle':min(curve.values()),
                                       'official250':curve[250],'locked_version_policy':curve[reference]})
        means={k:fmean(fmean(v[k] for v in values) for values in scene_values.values())
               for k in ['coarse_oracle','evaluated_grid_oracle','official250','locked_version_policy']}
        result.append({'version':version,'coarse_per_exposure_oracle_lpips':means['coarse_oracle'],
                       'evaluated_grid_per_exposure_oracle_lpips':means['evaluated_grid_oracle'],
                       'official250_lpips':means['official250'],'locked_version_policy_lpips':means['locked_version_policy'],
                       'coarse_oracle_gain_vs_250':means['official250']-means['coarse_oracle'],
                       'evaluated_grid_oracle_gain_vs_locked_version_policy':means['locked_version_policy']-means['evaluated_grid_oracle'],
                       'relative_evaluated_grid_oracle_gain_vs_locked_version_policy':(means['locked_version_policy']-means['evaluated_grid_oracle'])/means['locked_version_policy'] if means['locked_version_policy'] else None,
                       'coarse_winner_counts':dict(counts),'n_exposures':sum(counts.values()),
                       'scope':'GT-selected physical-exposure oracle; edit variants averaged before selection; coarse and evaluated grids reported separately'})
    return result


def input_quality_pairs(exposure_rows):
    """Matched per-exposure raw-quality differences and scene-weighted summaries."""
    grouped=collections.defaultdict(dict)
    for r in exposure_rows:
        grouped[(r['scene'],r['log_token'],r['exposure_token'])][r['version']]=r
    pairs=[]
    for (scene,log,token),versions in sorted(grouped.items()):
        if set(versions)!={'production','5k'}:raise ValueError('Input quality support is not paired')
        p,k=versions['production'],versions['5k']
        pairs.append({'scene':scene,'log_token':log,'exposure_token':token,
                      'production_lpips':p['lpips'],'5k_lpips':k['lpips'],'lpips_5k_minus_production':k['lpips']-p['lpips'],
                      'production_psnr':p['psnr'],'5k_psnr':k['psnr'],'psnr_production_minus_5k':p['psnr']-k['psnr'],
                      'production_ssim':p['ssim'],'5k_ssim':k['ssim'],'ssim_production_minus_5k':p['ssim']-k['ssim']})
    scenes=[]
    for scene in sorted({r['scene'] for r in pairs}):
        subset=[r for r in pairs if r['scene']==scene]
        scenes.append({'scene':scene,'log_token':subset[0]['log_token'],'n_exposures':len(subset),
                       'production_psnr_better_count':sum(r['psnr_production_minus_5k']>0 for r in subset),
                       'production_psnr_equal_count':sum(r['psnr_production_minus_5k']==0 for r in subset),
                       'production_psnr_worse_count':sum(r['psnr_production_minus_5k']<0 for r in subset),
                       **{m:fmean(r[m] for r in subset) for m in ['lpips_5k_minus_production','psnr_production_minus_5k','ssim_production_minus_5k']}})
    return pairs,scenes


def next50_summary(scene_rows, baseline_scene_rows):
    by_scene=collections.defaultdict(dict)
    base={r['scene']:r for r in baseline_scene_rows}
    for r in scene_rows:
        by_scene[r['scene']][r['tau']]=r
    output=[]
    for scene,curve in sorted(by_scene.items()):
        lpips={t:r['lpips'] for t,r in curve.items()}
        t,ties=best(lpips)
        loss=lpips[250]-lpips[t]
        output.append({'scene':scene,'log_token':curve[250]['log_token'],'n_exposures':curve[250]['n_exposures'],
                       'best_tau_posthoc':t,'exact_best_taus':','.join(map(str,ties)),'D_s':loss,
                       'relative_D_s':loss/lpips[250],'lpips_250':lpips[250],'input_lpips':base[scene]['lpips'],
                       'input_psnr':base[scene]['psnr'],'input_ssim':base[scene]['ssim'],
                       'psnr_250':curve[250]['psnr'],'ssim_250':curve[250]['ssim'],
                       '250_exact_optimal':250 in ties,**{f'250_within_{e}':loss<=e for e in EPS}})
    result={'interpretation':'single-version whole-scene GT posthoc opportunity loss, not deployed policy gain',
            'n_scenes':len(output),'n_logs':len({r['log_token'] for r in output}),
            '250_exact_optimal_count':sum(r['250_exact_optimal'] for r in output),
            '250_within_epsilon_counts':{str(e):sum(r[f'250_within_{e}'] for r in output) for e in EPS},'scenes':output}
    seen_path=ROOT/'audit/external_scene_seen.json'
    if seen_path.is_file():
        seen={r['scene']:r for r in json.loads(seen_path.read_text())['scenes'] if r['dataset']=='next50'}
        for r in output:
            audit=seen[r['scene']]
            r['log_independent_of_main34']=audit['log_independent_of_main34']
            r['observed_status']=audit['observed_status']
            r['description']=audit['description']
        result['log_overlap_groups']={}
        for flag,name in [(False,'log_shared_with_main34'),(True,'log_independent_of_main34')]:
            group=[r for r in output if r['log_independent_of_main34']==flag]
            result['log_overlap_groups'][name]={'n_scenes':len(group),'n_logs':len({r['log_token'] for r in group}),
                'n_exposures':sum(r['n_exposures'] for r in group),'scene_equal_D_s':fmean(r['D_s'] for r in group) if group else None,
                '250_exact_optimal_count':sum(r['250_exact_optimal'] for r in group),
                '250_within_epsilon_counts':{str(e):sum(r[f'250_within_{e}'] for r in group) for e in EPS}}
        result['log_audit_sha256']=sha(seen_path)
    return result


def resolve_grid(value, experiment):
    if value=='coarse':return COARSE
    if value=='fine':
        p=ROOT/'audit'/f'refinement_{experiment}.json'
        return json.loads(p.read_text())['combined_grid']
    return sorted({int(v) for v in value.split(',')})


def reporting_selection(experiment, grid, selection_path=None):
    """Keep seven-point descriptive reports tied to seven-point development choices."""
    final_path=Path(selection_path) if selection_path else ROOT/'audit'/f'selection_{experiment}.json'
    final=json.loads(final_path.read_text())
    if grid==COARSE:
        path=ROOT/'audit'/f'refinement_{experiment}.json'
        record=json.loads(path.read_text())
        chosen=dict(record['coarse_selection'])
        chosen.update(experiment=experiment,selection_split='val',grid=COARSE,
                      manifest_sha256=record['manifest_sha256'],
                      development_metrics_receipt_sha256=record['development_metrics_receipt_sha256'],
                      preregistered_plan_sha256=record['preregistered_plan_sha256'],
                      locked_utc=record['created_utc'],selection_stage='coarse_development')
        source={'path':str(path),'sha256':sha(path),'field':'coarse_selection','stage':'coarse_development'}
    else:
        chosen=final
        source={'path':str(final_path),'sha256':sha(final_path),'field':'a/b/c','stage':'final_development'}
    if not {chosen[k] for k in ['a','b','c']}.issubset(grid):
        raise ValueError('Selected development policies are absent from requested reporting grid')
    return chosen,source,final


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--experiment',choices=['A','B','next50'],required=True)
    parser.add_argument('--phase',choices=['develop','lock','report','next50'],required=True)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--rows-dir',type=Path)
    parser.add_argument('--grid',default='coarse')
    parser.add_argument('--selection',type=Path)
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--split')
    parser.add_argument('--cohort',type=Path,help='restrict A to visible-edit physical exposures in B manifest')
    parser.add_argument('--exclude-semantic',action='store_true')
    args=parser.parse_args()
    grid=resolve_grid(args.grid,args.experiment)
    if not set(COARSE).issubset(grid):raise ValueError('Grid must preserve all original candidates')
    split=args.split or ('all' if args.phase=='next50' else 'test' if args.phase=='report' else 'val')
    if args.phase in ['develop','lock'] and split!='val':raise ValueError('Only val may select/refine policies')
    rows_dir=args.rows_dir or ROOT/'runs'/args.experiment
    out=args.output_dir or ROOT/'reports'/args.experiment
    out.mkdir(parents=True,exist_ok=True)
    manifest=read_manifest(args.manifest)
    cohort=None
    if args.cohort:
        cohort={r['exposure_token'] for r in read_manifest(args.cohort) if r.get('edited') and r.get('visibility_class', 'both_visible') == 'both_visible'}
    entries=eligible_entries(manifest,args.experiment,split,args.exclude_semantic,cohort)
    rows,baseline,receipt=load_records(entries,rows_dir,grid,sha(args.manifest))
    exposure,scenes=aggregate(rows)
    baseline_exposure,baseline_scenes=aggregate(baseline)
    label=f'{split}_{args.grid}' + ('_semantic_clean' if args.exclude_semantic else '') + ('_B_support' if args.cohort else '')
    save_csv(out/f'{label}_scene_curves.csv',scenes)
    save_csv(out/f'{label}_global_curves.csv',global_rows(scenes))
    save_csv(out/f'{label}_input_scene_metrics.csv',baseline_scenes)
    save_csv(out/f'{label}_input_global_metrics.csv',global_rows(baseline_scenes))
    coverage=metric_coverage(rows+baseline)
    save_csv(out/f'{label}_metric_coverage.csv',coverage)
    curves=curves_from_scene_rows(scenes)
    if args.experiment in ['A','B']:
        quality_pairs,quality_scenes=input_quality_pairs(baseline_exposure)
        save_csv(out/f'{label}_input_paired_exposures.csv',quality_pairs)
        save_csv(out/f'{label}_input_paired_scenes.csv',quality_scenes)
    summary={'experiment':args.experiment,'split':split,'grid':grid,'manifest_sha256':sha(args.manifest),
             'manifest_path':str(args.manifest.resolve()),'rows_dir':str(rows_dir.resolve()),
             'cohort_manifest_path':str(args.cohort.resolve()) if args.cohort else None,
             'cohort_manifest_sha256':sha(args.cohort) if args.cohort else None,
             'exclude_semantic':args.exclude_semantic,'analysis_code_sha256':sha(__file__),
             'phase':args.phase,'evaluation_role':{'val':'development_description','test':'historical_test_confirmation','train':'training_description','all':'pooled_description'}.get(split,'external_scene_diagnostic'),
             'metrics_receipt_sha256':receipt,'n_manifest_rows':len(entries),'n_exposure_versions':len({(r['exposure_token'],r['version']) for r in rows}),
             'n_scenes':len({r['scene'] for r in rows}),'n_logs':len({r['log_token'] for r in rows}),
             'created_utc':datetime.now(timezone.utc).isoformat(),'curves':curves,'near_optimal_sets':near_optimal(curves),
             'metric_coverage':coverage,'paired_region_support_verified':True,
             'regional_aggregation':'Missing crops remain null. Local means use available variants within exposure, available exposures within scene, then equal available scenes. Full-image LPIPS always selects policies.',
             'preregistered_plan_sha256':sha(ROOT/'audit/statistical_plan.json')}
    selection_path=args.selection or ROOT/'audit'/f'selection_{args.experiment}.json'
    if args.phase=='next50':
        summary['diagnostic']=next50_summary(scenes,baseline_scenes)
        save_csv(out/f'{label}_250_opportunity.csv',summary['diagnostic']['scenes'])
    elif args.phase in ['develop','lock']:
        summary['development_selection']=selection(curves)
        summary['development_resampling']=bootstrap(scenes)
        summary['leave_one_out']=leave_one_out(scenes)
        if grid==COARSE:
            proposed=refinement(curves)
            proposed.update(manifest_sha256=sha(args.manifest),development_metrics_receipt_sha256=receipt,
                            created_utc=summary['created_utc'],preregistered_plan_sha256=summary['preregistered_plan_sha256'])
            refinement_path=ROOT/'audit'/f'refinement_{args.experiment}.json'
            if refinement_path.exists():
                existing=json.loads(refinement_path.read_text())
                for k in ['combined_grid','development_metrics_receipt_sha256','preregistered_plan_sha256']:
                    if existing[k]!=proposed[k]:raise ValueError('Existing refinement record differs; preserve and audit before amendment')
            else:write_json(refinement_path,proposed,exclusive=True)
            summary['refinement']=proposed
            if args.phase=='lock' and proposed['triggered']:
                raise ValueError('Predeclared refinement is triggered; complete fine development grid before locking')
        if args.phase=='lock':
            lock={'experiment':args.experiment,'selection_split':'val','grid':grid,
                  **summary['development_selection'],'manifest_sha256':summary['manifest_sha256'],
                  'development_metrics_receipt_sha256':receipt,'preregistered_plan_sha256':summary['preregistered_plan_sha256'],
                  'locked_utc':summary['created_utc'],'n_development_logs':summary['n_logs'],
                  'confirmation_status':'historical test scenes previously observed; new paired-version responses not yet analyzed by this command'}
            if selection_path.exists():
                prior=json.loads(selection_path.read_text())
                for k in ['a','b','c','grid','manifest_sha256','development_metrics_receipt_sha256','preregistered_plan_sha256']:
                    if prior[k]!=lock[k]:raise ValueError('Locked selection differs; cannot silently overwrite')
            else:write_json(selection_path,lock,exclusive=True)
            summary['locked_selection']=json.loads(selection_path.read_text())
    else:
        locked,selection_source,final_selection=reporting_selection(args.experiment,grid,selection_path)
        summary['selection_source']=selection_source
        summary['final_development_selection']=final_selection
        if locked['preregistered_plan_sha256']!=summary['preregistered_plan_sha256']:raise ValueError('Statistical plan changed after selection lock')
        if locked['manifest_sha256']!=summary['manifest_sha256']:raise ValueError('Manifest changed after selection lock')
        if not set([locked['a'],locked['b'],locked['c'],250]).issubset(grid):raise ValueError('Locked strategy absent from report grid')
        summary['locked_selection']=locked
        summary['posthoc_evaluation_selection']=selection(curves)
        if split=='test':summary['posthoc_test_selection']=summary['posthoc_evaluation_selection']
        summary['cross_table']=[{'version':q,'tau_a':locked['a'],'lpips_at_a':curves[q][locked['a']],
                                 'tau_b':locked['b'],'lpips_at_b':curves[q][locked['b']]} for q in ['production','5k']]
        summary['fixed_strategy_effects']=policy_effects(curves,locked)
        summary['fixed_strategy_resampling']=bootstrap(scenes,locked)
        summary['leave_one_out']=leave_one_out(scenes,locked)
        summary['per_scene_effects']=per_scene_effects(scenes,locked)
        summary['coarse_gt_exposure_oracle']=oracle_report(exposure,locked)
        save_csv(out/f'{label}_cross_table.csv',summary['cross_table'])
        save_csv(out/f'{label}_scene_effects.csv',summary['per_scene_effects'])
    write_json(out/f'{label}_{args.phase}.json',summary)
    print(json.dumps({'status':'complete','experiment':args.experiment,'phase':args.phase,'split':split,'grid':grid,
                      'n_rows':len(rows),'n_scenes':summary['n_scenes'],'n_logs':summary['n_logs'],
                      'output':str(out/f'{label}_{args.phase}.json')},ensure_ascii=False))


if __name__=='__main__':
    main()
