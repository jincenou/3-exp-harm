"""Read-only inventory of frozen predecessor manifests and cached metric rows."""
from pathlib import Path
from collections import Counter, defaultdict
import csv, hashlib, importlib.util, json, math, re

OLD=Path('/mnt/ojc/workplace2/dh_quality_shift')
OUT=Path('/mnt/ojc/workplace2/dh_scene_tau/audit')
SCENES=Path('/mnt/public_data/nuScenes/v1.0-trainval/scene.json')
SPEC=importlib.util.spec_from_file_location('old_type_rules',OLD/'code/analyze_scene_types.py')
MOD=importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(MOD)
RULES=MOD.RULES
GRID=[100,175,250,350]

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def inventory(rows):
    return dict(records=len(rows),physical_exposures=len({r['exposure_token'] for r in rows}),
                scenes=len({r['scene'] for r in rows}),logs=len({r['log_token'] for r in rows}),
                version_records=sum(len(r['versions']) for r in rows),
                versions=dict(Counter(v for r in rows for v in r['versions'])),
                edited_records=sum(bool(r['edited']) for r in rows),
                splits=dict(Counter(r['split'] for r in rows)),
                variants_per_exposure_histogram=dict(Counter(Counter(r['exposure_token'] for r in rows).values())))

def main():
    official={r['name']:r for r in json.loads(SCENES.read_text())}
    protocol=json.loads(Path('/mnt/ojc/workplace2/dh_tau/audit/protocol.json').read_text())
    errors=[]; allrows={}; groups={}; scenes_out=[]; source_hashes={}; cached_examples=[]
    for exp,filename in [('A','A_all'),('B','B_visible'),('next50','next50_all')]:
        path=OLD/'manifests'/f'{filename}.jsonl'
        rows=[json.loads(x) for x in path.read_text().splitlines() if x.strip()]
        source_hashes[exp]={'path':str(path),'sha256':sha(path)}
        allrows[exp]=rows
        if len({r['key'] for r in rows})!=len(rows):errors.append([exp,'duplicate manifest keys'])
        cached=Counter(); missing=[]; identity_hashes=Counter(); source_checks=0; candidate_count=0
        for row in rows:
            meta=official[row['scene']]
            if row['log_token']!=meta['log_token']:errors.append([exp,row['key'],'official log mismatch'])
            if len({s['gt_sha256'] for s in row['versions'].values()})>1:errors.append([exp,row['key'],'GT differs across versions'])
            for version,source in row['versions'].items():
                token=hashlib.sha256(row['key'].encode()).hexdigest()[:24]
                rp=OLD/'runs'/exp/row['split']/'rows'/f'{token}_{version}.json'
                if not rp.exists():missing.append(str(rp));continue
                result=json.loads(rp.read_text())
                for k in ['key','scene','log_token','split','exposure_token','camera']:
                    if result[k]!=row[k]:errors.append([str(rp),'metadata mismatch',k])
                if result['version']!=version:errors.append([str(rp),'version mismatch'])
                for k in ['input','gt','input_sha256','gt_sha256']:
                    if result['source'][k]!=source[k]:errors.append([str(rp),'source mismatch',k])
                source_checks+=1
                ident=result['identity'];identity_hashes[result['identity_sha256']]+=1
                for k,val in [('weights_sha256',protocol['weights_sha256']),('core_sha256',protocol['metric_source_sha256']),('wrapper_sha256',protocol['wrapper_sha256']),('history',0),('batch',1),('preprocessing',protocol['preprocessing']),('metric',protocol['metric'])]:
                    if ident[k]!=val:errors.append([str(rp),'numerical identity mismatch',k])
                candidates={c['tau']:c for c in result['candidates']}
                if len(candidates)!=len(result['candidates']):errors.append([str(rp),'duplicate tau'])
                for tau in GRID:
                    if tau not in candidates:missing.append(str(rp)+f' tau={tau}');continue
                    c=candidates[tau]
                    if c['dit_calls']!=1:errors.append([str(rp),'DiT count',tau])
                    if not all(math.isfinite(c[m]) for m in ['lpips','psnr','ssim']):errors.append([str(rp),'nonfinite',tau])
                    if abs(c['actual_sigma'][0]-tau/1000)>0.002:errors.append([str(rp),'sigma mismatch',tau])
                    if abs(c['actual_dit_time'][0][0]-(tau/1000)/(1+tau/1000))>0.002:errors.append([str(rp),'DiT time mismatch',tau])
                    cached[f'{version}:{tau}']+=1;candidate_count+=1
                if len(cached_examples)<3:cached_examples.append(str(rp))
        group=inventory(rows)
        group.update(cache_available=dict(cached),cache_missing=missing,cache_identity_hashes=dict(identity_hashes),
                     cached_source_records_checked=source_checks,cached_metric_candidates_checked=candidate_count)
        tags_summary={}
        for tag,(zh,regex) in RULES.items():
            selected=[r for r in rows if re.search(regex,official[r['scene']]['description'],re.I)]
            tags_summary[tag]={**inventory(selected),'scene_ids':sorted({r['scene'] for r in selected}),
                               'log_ids':sorted({r['log_token'] for r in selected})}
        group['by_tag']=tags_summary
        groups[exp]=group
        for scene in sorted({r['scene'] for r in rows}):
            selected=[r for r in rows if r['scene']==scene];meta=official[scene]
            tags=[t for t,(_,pattern) in RULES.items() if re.search(pattern,meta['description'],re.I)]
            scenes_out.append(dict(experiment=exp,scene=scene,log_token=meta['log_token'],
                                   description=meta['description'],tags=tags,**inventory(selected)))
    mainlogs={r['log_token'] for exp in ['A','B'] for r in allrows[exp]}
    independent=[r for r in allrows['next50'] if r['log_token'] not in mainlogs]
    dependent=[r for r in allrows['next50'] if r['log_token'] in mainlogs]
    for r in allrows['next50']:
        if r['log_independent_of_main34']!=(r['log_token'] not in mainlogs):errors.append(['next50',r['key'],'log independence flag mismatch'])
    all_scene_names={r['scene'] for rows in allrows.values() for r in rows}
    unique_meta={name:dict(scene=name,log_token=official[name]['log_token'],description=official[name]['description'],
                         tags=[tag for tag,(_,pattern) in RULES.items() if re.search(pattern,official[name]['description'],re.I)]) for name in all_scene_names}
    result=dict(status='passed' if not errors else 'failed',sources=source_hashes,
                official_scene_source={'path':str(SCENES),'sha256':sha(SCENES)},
                label_rule_source={'path':str(OLD/'code/analyze_scene_types.py'),'sha256':sha(OLD/'code/analyze_scene_types.py')},
                rules={tag:dict(label_zh=v[0],regex=v[1]) for tag,v in RULES.items()},groups=groups,
                next50_main_log_independent=inventory(independent),next50_main_log_overlap=inventory(dependent),
                unique_scenes=len(unique_meta),unique_logs=len({r['log_token'] for r in unique_meta.values()}),
                total_version_records=sum(v['version_records'] for v in groups.values()),
                cached_metric_candidates_checked=sum(v['cached_metric_candidates_checked'] for v in groups.values()),
                metadata_validation_errors=errors,source_validation_scope='Every cached result compared with its frozen manifest source path/hash and protocol. Image bytes not rehashed here; scheduled worker must verify actual source hashes before any new inference.',
                untagged_scenes=sorted(s for s,r in unique_meta.items() if not r['tags']),
                scene_tag_count_histogram=dict(Counter(len(r['tags']) for r in unique_meta.values())))
    (OUT/'data_design_review.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    (OUT/'per_scene_metadata.json').write_text(json.dumps(scenes_out,ensure_ascii=False,indent=2)+'\n')
    (OUT/'unique_scene_metadata.json').write_text(json.dumps(sorted(unique_meta.values(),key=lambda x:x['scene']),ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['status','unique_scenes','unique_logs','total_version_records','cached_metric_candidates_checked','metadata_validation_errors']}))
    for exp,info in groups.items():print(exp,json.dumps({k:v for k,v in info.items() if k not in ['by_tag','cache_identity_hashes']},ensure_ascii=False))
    print('TAGS',json.dumps({exp:{tag:{k:info[k] for k in ['records','physical_exposures','scenes','logs']} for tag,info in g['by_tag'].items()} for exp,g in groups.items()}))
    print('NEXT50_LOGS',json.dumps({k:result[k] for k in ['next50_main_log_independent','next50_main_log_overlap','untagged_scenes','scene_tag_count_histogram']}))

if __name__=='__main__':main()
