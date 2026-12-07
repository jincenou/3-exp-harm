#!/usr/bin/env python3
"""Independent CPU arithmetic and provenance verification; does not import analyzer.

Run after analysis: python code/verify_analysis.py --require-final
Optional --summary reports/A/test_fine_report.json checks one completed report.
It rereads raw worker records, reconstructs exposure/scene means and development
selections, validates coarse/fine provenance and existing CSV/JSON arithmetic.
Source hashes are matched to the manifest; --source-bytes additionally rehashes
original input/GT images. Retained output PNG hashes are always verified.
It does not rerun LPIPS, inspect visual quality, or certify a new unseen test set.
"""
from __future__ import annotations
import argparse
import ast
import collections
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import sys

ROOT=Path(__file__).resolve().parents[1]
COARSE=[50,100,175,250,350,500,750]
EPS=[0.0005,0.001,0.002,0.005]
METRICS=['lpips','psnr','ssim','background_lpips','background_psnr','background_ssim','asset_lpips','asset_psnr','asset_ssim']
BYTE_CACHE={}
DATA_CACHE={}
CHECKS=collections.Counter()


def sha(path):
    p=Path(path)
    return hashlib.sha256(p.read_bytes()).hexdigest()


def digest(value,compact=False):
    kwargs={'sort_keys':True,'allow_nan':False}
    if compact:kwargs['separators']=(',',':')
    return hashlib.sha256(json.dumps(value,**kwargs).encode()).hexdigest()


def close(a,b,label):
    if a is None or b is None:
        assert a is b,f'{label}: {a} != {b}'
    elif isinstance(a,bool) or isinstance(b,bool):
        assert a==b,f'{label}: {a} != {b}'
    elif isinstance(a,(int,float)) and isinstance(b,(int,float)):
        assert math.isfinite(a) and math.isfinite(b),f'{label}: nonfinite'
        assert math.isclose(a,b,rel_tol=1e-11,abs_tol=1e-12),f'{label}: {a} != {b}'
    else:
        assert a==b,f'{label}: {a} != {b}'
    CHECKS['scalar_checks']+=1


def tree(expected,actual,label):
    if isinstance(expected,dict):
        assert isinstance(actual,dict),label
        for k,v in expected.items():
            assert k in actual,f'{label}: missing {k}'
            tree(v,actual[k],label+'.'+str(k))
    elif isinstance(expected,list):
        assert isinstance(actual,list) and len(expected)==len(actual),label
        for i,(a,b) in enumerate(zip(expected,actual)):tree(a,b,f'{label}[{i}]')
    else:close(expected,actual,label)


def read_jsonl(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def mean(values):
    values=list(values)
    return math.fsum(values)/len(values) if values else None


def min_tau(curve):
    minimum=min(curve.values())
    tied=sorted(t for t,v in curve.items() if v==minimum)
    return sorted(tied,key=lambda t:(abs(t-250),t))[0],tied


def choose(curves):
    assert set(curves)=={'production','5k'}
    p,k=curves['production'],curves['5k']
    assert set(p)==set(k)
    a,at=min_tau(p);b,bt=min_tau(k)
    c,ct=min_tau({t:(p[t]+k[t])/2 for t in p})
    grid=sorted(p)
    return {'a':a,'b':b,'c':c,'ties':{'a':at,'b':bt,'c':ct},'grid':grid,
            'signed_tau_shift':b-a,'absolute_tau_shift':abs(b-a),
            'signed_grid_displacement':grid.index(b)-grid.index(a),
            'absolute_grid_displacement':abs(grid.index(b)-grid.index(a)),
            'signed_effective_u_shift':b/(1000+b)-a/(1000+a)}


def effect(curves,s):
    p,k=curves['production'],curves['5k'];a,b,c=(s[t] for t in ['a','b','c'])
    routed=(p[a]+k[b])/2;fixed=(p[c]+k[c])/2;official=(p[250]+k[250])/2
    return {'E_prod':p[b]-p[a],'E_5k':k[a]-k[b],'dedicated_lpips':routed,'joint_fixed_lpips':fixed,
            'official250_lpips':official,'gain_vs_joint':fixed-routed,
            'relative_gain_vs_joint':(fixed-routed)/fixed if fixed else None,
            'gain_vs_250':official-routed,'relative_gain_vs_250':(official-routed)/official if official else None,
            'production_gain_vs_joint':p[c]-p[a],'5k_gain_vs_joint':k[c]-k[b],
            'production_gain_vs_250':p[250]-p[a],'5k_gain_vs_250':k[250]-k[b]}


def reduce_records(records):
    # Separate implementation: sufficient statistics, not analyzer's lists-of-rows means.
    bins={}
    for r in records:
        key=tuple(r[k] for k in ['split','scene','log_token','exposure_token','version','tau'])
        bucket=bins.setdefault(key,{'n':0,**{m:[] for m in METRICS}});bucket['n']+=1
        for m in METRICS:
            if r.get(m) is not None:bucket[m].append(r[m])
    exposures=[]
    for key,bucket in bins.items():
        entry=dict(zip(['split','scene','log_token','exposure_token','version','tau'],key))
        entry['variant_count']=bucket['n']
        entry.update({m:mean(bucket[m]) for m in METRICS})
        entry.update({m+'_variant_count':len(bucket[m]) for m in METRICS});exposures.append(entry)
    scene_bins=collections.defaultdict(list)
    for r in exposures:scene_bins[tuple(r[k] for k in ['split','scene','log_token','version','tau'])].append(r)
    scenes=[]
    for key,items in scene_bins.items():
        row=dict(zip(['split','scene','log_token','version','tau'],key));row['n_exposures']=len(items)
        for m in METRICS:
            values=[r[m] for r in items if r[m] is not None]
            row[m]=mean(values);row[m+'_n_exposures']=len(values)
            row[m+'_n_variants']=sum(r[m+'_variant_count'] for r in items)
        scenes.append(row)
    return exposures,scenes


def reduce_scenes(scenes):
    bins=collections.defaultdict(list)
    for r in scenes:bins[(r['version'],r['tau'])].append(r)
    globals=[]
    for (q,t),items in bins.items():
        row={'version':q,'tau':t,'n_scenes':len(items),'n_logs':len({r['log_token'] for r in items}),
             'n_exposures':sum(r['n_exposures'] for r in items)}
        for m in METRICS:
            values=[r[m] for r in items if r[m] is not None]
            row[m]=mean(values);row[m+'_n_scenes']=len(values)
            row[m+'_n_exposures']=sum(r[m+'_n_exposures'] for r in items)
            row[m+'_n_variants']=sum(r[m+'_n_variants'] for r in items)
            row[m+'_n_logs']=len({r['log_token'] for r in items if r[m] is not None})
        globals.append(row)
    return globals


def curves(scenes):
    result=collections.defaultdict(dict)
    for r in reduce_scenes(scenes):result[r['version']][r['tau']]=r['lpips']
    return dict(result)


def load_dataset(summary,source_bytes=False):
    manifest=Path(summary['manifest_path']);rows_dir=Path(summary['rows_dir']);grid=summary['grid']
    cache_key=(str(manifest),str(rows_dir),tuple(grid),summary['split'],summary['manifest_sha256'],summary.get('cohort_manifest_path'),summary.get('cohort_manifest_sha256'),summary.get('exclude_semantic',False),source_bytes)
    if cache_key in DATA_CACHE:return DATA_CACHE[cache_key]
    manifest_sha=sha(manifest);close(manifest_sha,summary['manifest_sha256'],'manifest SHA')
    cohort=None
    if summary.get('cohort_manifest_path'):
        path=Path(summary['cohort_manifest_path']);close(sha(path),summary['cohort_manifest_sha256'],'cohort SHA')
        cohort={r['exposure_token'] for r in read_jsonl(path) if r.get('edited') and r.get('visibility_class','both_visible')=='both_visible'}
    manifest_rows=read_jsonl(manifest)
    assert len({r['key'] for r in manifest_rows})==len(manifest_rows),'duplicate manifest keys'
    entries=[]
    for r in manifest_rows:
        if summary['split']!='all' and r['split']!=summary['split']:continue
        if summary['experiment']=='B' and (not r.get('edited') or r.get('visibility_class','both_visible')!='both_visible'):continue
        if summary.get('exclude_semantic') and (r.get('prior_semantic_exclusion') or r.get('known_semantic_issue')):continue
        if cohort is not None and r['exposure_token'] not in cohort:continue
        entries.append(r)
    assert entries,'empty verification cohort'
    identity=json.loads((ROOT/'audit/smoke.json').read_text())['numerical_identity']
    close(sha(ROOT/'audit/statistical_plan.json'),identity['statistical_plan_sha256'],'smoke plan identity')
    for name in ['engine','worker']:close(sha(ROOT/'code'/f'{name}.py'),identity[f'{name}_sha256'],f'{name} identity')
    raw=[];base=[];receipts=[];jobs=0;retained=0
    for r in entries:
        common_boxes=None
        for version,source in r['versions'].items():
            path=rows_dir/r['split']/'rows'/f"{hashlib.sha256(r['key'].encode()).hexdigest()[:24]}_{version}.json"
            assert path.is_file(),f'missing worker record {path}'
            job=json.loads(path.read_text());jobs+=1
            for key in ['key','experiment','scene','log_token','split','exposure_token']:
                close(job[key],r[key],f'{path.name}:{key}')
            close(job['version'],version,'version');close(job['manifest_sha256'],manifest_sha,'job manifest')
            close(job['identity_sha256'],digest(identity),'job numerical identity')
            tree(identity,job['identity'],'job identity payload')
            for role in ['input','gt']:
                close(job['source'][role+'_sha256'],source[role+'_sha256'],'source metadata SHA')
                if source_bytes:
                    p=source[role]
                    if p not in BYTE_CACHE:BYTE_CACHE[p]=sha(p)
                    close(BYTE_CACHE[p],source[role+'_sha256'],'source byte SHA')
            cand={c['tau']:c for c in job['candidates']}
            assert len(cand)==len(job['candidates']),'duplicate candidate'
            assert set(grid).issubset(cand),f'incomplete candidate coverage {path}'
            boxes={k:job['regions'].get(k+'_box') for k in ['background','asset']}
            if common_boxes is not None:tree(common_boxes,boxes,'paired shared crop boxes')
            common_boxes=boxes
            for metric_values in [job['input_metrics']]+[cand[t] for t in grid]:
                for region in ['background','asset']:
                    for metric in ['lpips','psnr','ssim']:
                        value=metric_values.get(region+'_'+metric)
                        assert (value is not None)==bool(boxes[region]),'region missingness does not match common crop'
                        if value is not None:assert math.isfinite(value),'nonfinite local metric'
            common={k:job[k] for k in ['key','experiment','scene','log_token','split','exposure_token','version']}
            used=[]
            for t in grid:
                c=cand[t];close(c['dit_calls'],1,'DiT calls')
                for m in ['lpips','psnr','ssim']:assert isinstance(c[m],(float,int)) and math.isfinite(c[m]),f'nonfinite {m}'
                assert c.get('actual_sigma') and c.get('actual_dit_time'),'missing actual time evidence'
                if c.get('image_path'):
                    image=c['image_path']
                    if image not in BYTE_CACHE:BYTE_CACHE[image]=sha(image)
                    close(BYTE_CACHE[image],c['image_sha256'],'retained PNG');retained+=1
                raw.append({**common,'tau':t,**{m:c.get(m) for m in METRICS}})
                used.append({m:c.get(m) for m in ['tau']+METRICS})
            base.append({**common,'tau':'input',**{m:job['input_metrics'].get(m) for m in METRICS}})
            receipts.append({'key':r['key'],'version':version,'identity_sha256':job['identity_sha256'],
                             'input_metrics':job['input_metrics'],'candidates':used})
    exposure,scene=reduce_records(raw);base_exposure,base_scene=reduce_records(base)
    result={'entries':entries,'exposure':exposure,'scene':scene,'base_exposure':base_exposure,'base_scene':base_scene,
            'receipt':digest(receipts,compact=True),'metric_coverage':coverage_from_records(raw+base),'n_jobs':jobs,'n_candidate_rows':len(raw),'retained_png_checks':retained}
    CHECKS['worker_records_checked']+=jobs;CHECKS['candidate_rows_checked']+=len(raw)
    DATA_CACHE[cache_key]=result
    return result


def coverage_from_records(records):
    by_condition=collections.defaultdict(list)
    for r in records:by_condition[(r['version'],r['tau'])].append(r)
    output=[];region_reference={}
    for (version,tau),items in sorted(by_condition.items(),key=lambda item:str(item[0])):
        for region,metric in [('full','lpips'),('background','background_lpips'),('asset','asset_lpips')]:
            valid=[r for r in items if r.get(metric) is not None]
            keys=sorted({r['key'] for r in valid});tokens=sorted({r['exposure_token'] for r in valid})
            if region in region_reference:assert keys==region_reference[region],'nonidentical region support across version/candidate/baseline'
            region_reference[region]=keys
            output.append({'region':region,'version':version,'tau':tau,'n_variants':len(valid),'n_exposures':len(tokens),
                           'n_scenes':len({r['scene'] for r in valid}),'n_logs':len({r['log_token'] for r in valid}),
                           'valid_scenes':sorted({r['scene'] for r in valid}),
                           'variant_support_sha256':digest(keys,compact=True),'exposure_support_sha256':digest(tokens,compact=True)})
    return output


def check_csv(path,expected,keys):
    path=Path(path);assert path.is_file(),f'missing CSV {path}'
    with path.open(newline='') as f:actual=list(csv.DictReader(f))
    index={tuple(str(r[k]) for k in keys):r for r in actual}
    assert len(index)==len(actual)==len(expected),f'CSV cardinality {path}'
    for r in expected:
        key=tuple(str(r[k]) for k in keys);assert key in index,f'CSV missing key {key}'
        for k,value in r.items():
            assert k in index[key],f'{path.name}: missing required column {k}'
            text=index[key][k]
            if value is None:parsed=None if text=='' else text
            elif isinstance(value,bool):parsed=text=='True'
            elif isinstance(value,(int,float)):parsed=float(text)
            elif isinstance(value,(list,dict)):parsed=ast.literal_eval(text)
            else:parsed=text
            close(parsed,value,f'{path.name}:{key}:{k}')
    CHECKS['csv_checked']+=1


def verify_input_pair_csv(prefix,baseline_exposures):
    indexed=collections.defaultdict(dict)
    for r in baseline_exposures:indexed[(r['scene'],r['log_token'],r['exposure_token'])][r['version']]=r
    paired=[]
    for (scene,log,token),versions in sorted(indexed.items()):
        assert set(versions)=={'production','5k'},'unpaired input baseline support'
        prod,five=versions['production'],versions['5k']
        paired.append({'scene':scene,'log_token':log,'exposure_token':token,
                       'production_lpips':prod['lpips'],'5k_lpips':five['lpips'],'lpips_5k_minus_production':five['lpips']-prod['lpips'],
                       'production_psnr':prod['psnr'],'5k_psnr':five['psnr'],'psnr_production_minus_5k':prod['psnr']-five['psnr'],
                       'production_ssim':prod['ssim'],'5k_ssim':five['ssim'],'ssim_production_minus_5k':prod['ssim']-five['ssim']})
    scene_rows=[]
    for scene in sorted({r['scene'] for r in paired}):
        values=[r for r in paired if r['scene']==scene]
        scene_rows.append({'scene':scene,'log_token':values[0]['log_token'],'n_exposures':len(values),
                           'production_psnr_better_count':sum(r['psnr_production_minus_5k']>0 for r in values),
                           'production_psnr_equal_count':sum(r['psnr_production_minus_5k']==0 for r in values),
                           'production_psnr_worse_count':sum(r['psnr_production_minus_5k']<0 for r in values),
                           **{m:mean(r[m] for r in values) for m in ['lpips_5k_minus_production','psnr_production_minus_5k','ssim_production_minus_5k']}})
    check_csv(str(prefix)+'_input_paired_exposures.csv',paired,['scene','exposure_token'])
    check_csv(str(prefix)+'_input_paired_scenes.csv',scene_rows,['scene'])


def refinement_from_curves(c):
    s=choose(c);intervals=set();a,b=s['a'],s['b']
    if abs(COARSE.index(a)-COARSE.index(b))==1:intervals.add(tuple(sorted((a,b))))
    for version,curve in c.items():
        _,ties=min_tau(curve)
        for t in ties:
            idx=COARSE.index(t)
            for neighbor in [idx-1,idx+1]:
                if 0<=neighbor<len(COARSE) and curve[COARSE[neighbor]]-curve[t]<=.001:
                    intervals.add(tuple(sorted((t,COARSE[neighbor]))))
    extra=sorted({round(low+fraction*(high-low)) for low,high in intervals for fraction in [.25,.5,.75]}-set(COARSE))
    return s,extra,sorted(set(COARSE+extra))


def verify_selection_source(summary,source_bytes=False):
    experiment=summary['experiment'];root=ROOT/'audit'
    refinement_path=root/f'refinement_{experiment}.json';selection_path=root/f'selection_{experiment}.json'
    refinement=json.loads(refinement_path.read_text())
    expected_grid=refinement['combined_grid']
    # Reconstruct development curves from full canonical manifest, irrespective of report cohort.
    dev=dict(summary,split='val',grid=COARSE,cohort_manifest_path=None,cohort_manifest_sha256=None,exclude_semantic=False)
    data=load_dataset(dev,source_bytes);coarse_curves=curves(data['scene'])
    s,extra,combined=refinement_from_curves(coarse_curves)
    tree(s,refinement['coarse_selection'],'coarse selected policy')
    tree(extra,refinement['additional_candidates'],'fine additional grid')
    tree(combined,expected_grid,'fine combined grid')
    close(refinement['development_metrics_receipt_sha256'],data['receipt'],'coarse dev receipt')
    close(refinement['preregistered_plan_sha256'],sha(root/'statistical_plan.json'),'coarse plan')
    close(refinement['manifest_sha256'],summary['manifest_sha256'],'coarse manifest')
    if selection_path.is_file():
        locked=json.loads(selection_path.read_text());tree(combined,locked['grid'],'final grid lock')
        fine=dict(dev,grid=locked['grid']);fine_data=load_dataset(fine,source_bytes)
        tree(choose(curves(fine_data['scene'])),locked,'final development selection')
        close(locked['development_metrics_receipt_sha256'],fine_data['receipt'],'fine dev receipt')
        close(locked['preregistered_plan_sha256'],sha(root/'statistical_plan.json'),'fine plan')
        close(locked['manifest_sha256'],summary['manifest_sha256'],'fine manifest')
        assert locked['selection_split']=='val','selected outside validation'
        assert locked['locked_utc']>=refinement['created_utc'],'refinement lock chronology'
    else:
        locked=None
        assert summary['phase']=='develop','missing final selection lock'
    if summary['phase']=='report':
        expected=s if summary['grid']==COARSE else locked
        assert expected is not None
        tree({k:expected[k] for k in ['a','b','c','grid']},summary['locked_selection'],'report selection grid compatibility')
        source=summary['selection_source'];path=Path(source['path'])
        close(source['sha256'],sha(path),'report selection-source hash')
        close(path,refinement_path if summary['grid']==COARSE else selection_path,'report selection-source path')
        assert summary['locked_selection']['locked_utc']<=summary['created_utc'],'selection after report'
        return summary['locked_selection']
    return locked


def qtile(values,q):
    values=sorted(values);pos=(len(values)-1)*q;i=int(pos)
    return values[i] if i==len(values)-1 else values[i]+(values[i+1]-values[i])*(pos-i)


def check_resampling(scenes,stored,locked=None):
    by_log=collections.defaultdict(list)
    for row in scenes:by_log[row['log_token']].append(row)
    logs=sorted(by_log);close(stored['n_logs'],len(logs),'resample nlogs')
    if len(logs)<2:
        close(stored['status'],'insufficient_logs_for_interval','insufficient logs');return
    assert stored['replicates']==2000 and stored['seed']==20261202
    rng=random.Random(20261202);effects=collections.defaultdict(list);counts=collections.defaultdict(collections.Counter);shifts=[]
    for _ in range(2000):
        drawn=rng.choices(logs,k=len(logs));sample=[r for log in drawn for r in by_log[log]]
        c=curves(sample);s=locked if locked is not None else choose(c)
        for k,value in effect(c,s).items():
            if value is not None:effects[k].append(value)
        if locked is None:
            for key in ['a','b','c']:counts[key][s[key]]+=1
            shifts.append(s['signed_tau_shift'])
    intervals={key:[qtile(values,.025),qtile(values,.975)] for key,values in effects.items()}
    tree(intervals,stored['percentile_95_intervals'],'whole-log percentile intervals')
    if locked is None:
        tree({key:{str(t):n/2000 for t,n in values.items()} for key,values in counts.items()},stored['selection_frequencies'],'dev reselection')
        tree({str(t):n/2000 for t,n in collections.Counter(shifts).items()},stored['shift_distribution'],'dev shift distribution')
        tree([qtile(shifts,.025),qtile(shifts,.975)],stored['shift_percentile_95'],'dev shift interval')


def check_leave_one_out(scenes,stored,locked=None):
    expected=[]
    for field in ['scene','log_token']:
        for value in sorted({r[field] for r in scenes}):
            subset=[r for r in scenes if r[field]!=value]
            if not subset:continue
            c=curves(subset);s=locked if locked is not None else choose(c)
            expected.append({'omitted_unit':field,'omitted':value,'a':s['a'],'b':s['b'],'c':s['c'],**effect(c,s)})
    tree(expected,stored,'leave-one-scene/log-out')


def check_oracles(exposure,stored,locked):
    groups=collections.defaultdict(dict)
    for r in exposure:groups[(r['scene'],r['exposure_token'],r['version'])][r['tau']]=r['lpips']
    for q,actual in zip(['production','5k'],stored):
        by_scene=collections.defaultdict(list);counts=collections.Counter()
        for (scene,token,version),c in groups.items():
            if version!=q:continue
            coarse={t:c[t] for t in COARSE};winner,_=min_tau(coarse);counts[str(winner)]+=1
            reference=locked['a'] if q=='production' else locked['b']
            by_scene[scene].append([min(coarse.values()),min(c.values()),c[250],c[reference]])
        means=[mean(mean(v[i] for v in values) for values in by_scene.values()) for i in range(4)]
        expected={'version':q,'coarse_per_exposure_oracle_lpips':means[0],'evaluated_grid_per_exposure_oracle_lpips':means[1],
                  'official250_lpips':means[2],'locked_version_policy_lpips':means[3],
                  'coarse_oracle_gain_vs_250':means[2]-means[0],
                  'evaluated_grid_oracle_gain_vs_locked_version_policy':means[3]-means[1],
                  'relative_evaluated_grid_oracle_gain_vs_locked_version_policy':(means[3]-means[1])/means[3] if means[3] else None,
                  'coarse_winner_counts':dict(counts),'n_exposures':sum(counts.values())}
        tree(expected,actual,'GT oracle')


def verify_summary(path,source_bytes=False):
    summary=json.loads(path.read_text())
    phase=summary['phase'];experiment=summary['experiment'];grid=summary['grid'];split=summary['split']
    assert phase in ['develop','lock','report','next50']
    assert set(COARSE).issubset(grid) and len(set(grid))==len(grid)
    close(summary['preregistered_plan_sha256'],sha(ROOT/'audit/statistical_plan.json'),'summary plan')
    data=load_dataset(summary,source_bytes)
    close(data['receipt'],summary['metrics_receipt_sha256'],'metrics receipt')
    close(len(data['entries']),summary['n_manifest_rows'],'eligible manifest rows')
    close(len({(r['exposure_token'],r['version']) for r in data['exposure']}),summary['n_exposure_versions'],'exposure versions')
    close(len({r['scene'] for r in data['scene']}),summary['n_scenes'],'scene count')
    close(len({r['log_token'] for r in data['scene']}),summary['n_logs'],'log count')
    c=curves(data['scene'])
    tree({q:{str(t):v for t,v in curve.items()} for q,curve in c.items()},summary['curves'],'summary curves')
    expected_near={q:{str(e):[t for t,value in sorted(curve.items()) if value-min(curve.values())<=e] for e in EPS} for q,curve in c.items()}
    tree(expected_near,summary['near_optimal_sets'],'near-optimal sensitivity')
    prefix=path.with_name(path.name[:-len('_'+phase+'.json')])
    tree(data['metric_coverage'],summary['metric_coverage'],'regional paired support coverage')
    close(summary['paired_region_support_verified'],True,'shared region support verified')
    check_csv(str(prefix)+'_metric_coverage.csv',data['metric_coverage'],['region','version','tau'])
    check_csv(str(prefix)+'_scene_curves.csv',data['scene'],['split','scene','version','tau'])
    check_csv(str(prefix)+'_global_curves.csv',reduce_scenes(data['scene']),['version','tau'])
    check_csv(str(prefix)+'_input_scene_metrics.csv',data['base_scene'],['split','scene','version','tau'])
    check_csv(str(prefix)+'_input_global_metrics.csv',reduce_scenes(data['base_scene']),['version','tau'])
    if experiment in ['A','B']:
        verify_input_pair_csv(prefix,data['base_exposure'])
        locked=verify_selection_source(summary,source_bytes)
        if phase in ['develop','lock']:
            assert split=='val','development selection on non-val data'
            tree(choose(c),summary['development_selection'],'development selection')
            check_resampling(data['scene'],summary['development_resampling'])
            check_leave_one_out(data['scene'],summary['leave_one_out'])
        elif phase=='report':
            expected=effect(c,locked);tree(expected,summary['fixed_strategy_effects'],'fixed policy effects')
            tree(choose(c),summary['posthoc_evaluation_selection'],'posthoc selection')
            cross=[{'version':q,'tau_a':locked['a'],'lpips_at_a':c[q][locked['a']],
                    'tau_b':locked['b'],'lpips_at_b':c[q][locked['b']]} for q in ['production','5k']]
            tree(cross,summary['cross_table'],'exchange table')
            check_csv(str(prefix)+'_cross_table.csv',cross,['version'])
            scene_effects=[]
            for scene in sorted({r['scene'] for r in data['scene']}):
                subset=[r for r in data['scene'] if r['scene']==scene]
                scene_effects.append({'scene':scene,'log_token':subset[0]['log_token'],**effect(curves(subset),locked)})
            tree(scene_effects,summary['per_scene_effects'],'per scene effects')
            check_csv(str(prefix)+'_scene_effects.csv',scene_effects,['scene'])
            check_resampling(data['scene'],summary['fixed_strategy_resampling'],locked)
            check_leave_one_out(data['scene'],summary['leave_one_out'],locked)
            check_oracles(data['exposure'],summary['coarse_gt_exposure_oracle'],locked)
    else:
        assert phase=='next50' and experiment=='next50'
        diagnostic=summary['diagnostic'];rows=[]
        close(diagnostic['n_scenes'],len({r['scene'] for r in data['scene']}),'next50 scene count')
        close(diagnostic['n_logs'],len({r['log_token'] for r in data['scene']}),'next50 log count')
        base={r['scene']:r for r in data['base_scene']}
        for scene in sorted({r['scene'] for r in data['scene']}):
            subset=[r for r in data['scene'] if r['scene']==scene];curve={r['tau']:r['lpips'] for r in subset};winner,ties=min_tau(curve)
            loss=curve[250]-curve[winner]
            r250=next(r for r in subset if r['tau']==250)
            rows.append({'scene':scene,'log_token':r250['log_token'],'n_exposures':r250['n_exposures'],'best_tau_posthoc':winner,'exact_best_taus':','.join(map(str,ties)),'D_s':loss,
                         'relative_D_s':loss/curve[250],'lpips_250':curve[250],'input_lpips':base[scene]['lpips'],
                         'input_psnr':base[scene]['psnr'],'input_ssim':base[scene]['ssim'],'psnr_250':r250['psnr'],'ssim_250':r250['ssim'],
                         '250_exact_optimal':250 in ties,**{f'250_within_{e}':loss<=e for e in EPS}})
        tree(rows,diagnostic['scenes'],'next50 scene opportunities')
        close(sum(r['250_exact_optimal'] for r in rows),diagnostic['250_exact_optimal_count'],'next50 exact count')
        tree({str(e):sum(r[f'250_within_{e}'] for r in rows) for e in EPS},diagnostic['250_within_epsilon_counts'],'next50 near counts')
        check_csv(str(prefix)+'_250_opportunity.csv',rows,['scene'])
        external=json.loads((ROOT/'audit/external_scene_seen.json').read_text())
        close(diagnostic['log_audit_sha256'],sha(ROOT/'audit/external_scene_seen.json'),'next50 log audit')
        info={r['scene']:r for r in external['scenes'] if r['dataset']=='next50'}
        for flag,label in [(False,'log_shared_with_main34'),(True,'log_independent_of_main34')]:
            group=[r for r in diagnostic['scenes'] if info[r['scene']]['log_independent_of_main34']==flag]
            tree({'n_scenes':len(group),'n_logs':len({r['log_token'] for r in group}),
                  'n_exposures':sum(r['n_exposures'] for r in group),'scene_equal_D_s':mean(r['D_s'] for r in group),
                  '250_exact_optimal_count':sum(r['250_exact_optimal'] for r in group),
                  '250_within_epsilon_counts':{str(e):sum(r[f'250_within_{e}'] for r in group) for e in EPS}},diagnostic['log_overlap_groups'][label],'next50 log grouping')
    CHECKS['summaries_checked']+=1
    return {'path':str(path),'sha256':sha(path),'phase':phase,'experiment':experiment,'split':split,'grid':grid,
            'worker_records':data['n_jobs'],'candidate_rows':data['n_candidate_rows'],'status':'passed'}


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--summary',type=Path,action='append')
    p.add_argument('--require-final',action='store_true')
    p.add_argument('--source-bytes',action='store_true')
    p.add_argument('--output',type=Path,default=ROOT/'audit/analysis_verification.json')
    a=p.parse_args()
    paths=a.summary or sorted(path for path in (ROOT/'reports').glob('*/*.json') if path.name.endswith(('_develop.json','_lock.json','_report.json','_next50.json')))
    report={'created_utc':datetime.now(timezone.utc).isoformat(),'verifier_sha256':sha(__file__),
            'status':'running','scope':'Independent CPU reconstruction of saved metrics, aggregation, selections, refinement, effects, sensitivity, intervals and identity; no GPU metric recomputation.',
            'source_byte_hashing':a.source_bytes,'summaries':[],'errors':[]}
    if a.require_final:
        required=[ROOT/'reports'/e/name for e in ['A','B'] for name in ['test_coarse_report.json','test_fine_report.json','train_coarse_report.json']]
        required.append(ROOT/'reports/next50/all_coarse_next50.json')
        missing=[str(p) for p in required if not p.is_file()]
        if missing:report['errors'].append({'missing_required_final_reports':missing})
    if not paths:report['errors'].append({'error':'no completed analysis summaries found'})
    for path in paths:
        try:report['summaries'].append(verify_summary(path,a.source_bytes))
        except Exception as exc:report['errors'].append({'path':str(path),'error':str(exc),'type':type(exc).__name__})
    report['checks']=dict(CHECKS);report['status']='passed' if not report['errors'] else 'failed_or_incomplete'
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'status':report['status'],'summaries':len(report['summaries']),'errors':report['errors'],'output':str(a.output)},ensure_ascii=False))
    return 0 if report['status']=='passed' else 1


if __name__=='__main__':raise SystemExit(main())
