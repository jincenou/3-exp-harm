"""Freeze three broad visually reviewed environment classes and whole-log roles."""
from collections import Counter,defaultdict
from datetime import datetime,timezone
import hashlib
from .common import ROOT,RUN,lines,read_json,save_json,sha
from .merge_data import write_rows

BRANCH=ROOT/'runs/scene_type_512x288_20261205'
VERSION=BRANCH/'versions/environment_conditions_v1'
CLASSES=('day_ordinary','day_rain_wet','night')
ORDINARY='0002 0003 0004 0005 0006 0009 0011 0013 0018 0019 0023 0029 0030 0031 0041 0043 0045 0046 0047 0048 0052 0060 0061 0062 0064 0065 0066 0067 0068 0070 0073 0103 0133 0159 0220 0225 0238 0246 0345 0356 0395 0398 0504 0710 0741'.split()
RAIN={'scene-0450':'四视图可见湿路面与镜头/挡风玻璃水滴，文字明确 Rain。',
      'scene-0465':'日间阴暗天空，湿地面与灯光反射，文字明确 Rain/wet ground。',
      'scene-0592':'日间路面水膜反射及明显水滴，文字明确 Rain。',
      'scene-0637':'日间雨湿、路面强反射及水滴，文字明确 Rain/water reflections/umbrella。',
      'scene-0816':'日间阴云、湿路面、水滴，文字明确 Rain。'}


def summary(rs):
    return {'records':len(rs),'exposures':len({r['exposure_token'] for r in rs}),
            'scenes':len({r['scene'] for r in rs}),'logs':len({r['log_token'] for r in rs})}


def main():
    target=VERSION/'protocol.json'
    if target.exists():
        cfg=read_json(target)
        for name,h in cfg['artifact_sha256'].items():assert sha(VERSION/name)==h
        for name,h in cfg['source_sha256'].items():assert sha(name)==h
        for name,h in cfg['code_sha256'].items():assert sha(ROOT/name)==h
        print('ENVIRONMENT_PROTOCOL_EXISTING_PRESERVED',sha(target),flush=True);return
    VERSION.mkdir(parents=True,exist_ok=True)
    evidence=read_json(BRANCH/'review_selection.json');contexts=lines(BRANCH/'research/exposure_context.jsonl')
    by_scene=defaultdict(list)
    for r in contexts:by_scene[r['scene']].append(r)
    expected={'scene-'+s for s in ORDINARY}|set(RAIN)|{'scene-1081'}
    assert len(expected)==51 and expected=={s['scene'] for s in evidence['scenes']}==set(by_scene)
    labels=[]
    for scene in evidence['scenes']:
        name=scene['scene'];night=name=='scene-1081';rain=name in RAIN or night
        cls='night' if night else 'day_rain_wet' if rain else 'day_ordinary'
        assert len(scene['examples'])==4
        for ex in scene['examples']:assert sha(ex['path'])==ex['sha256']
        note=('四视图显示暗夜、人工照明和湿路面，文字明确 Night/rain。夜雨优先归入夜间。' if night else
              RAIN[name] if rain else '重新检查四个固定实拍视图：日间光照；未见明显雨滴或大范围雨湿反射。晴、多云、阴天合并，不声称气象上绝对无雨。')
        labels.append({'scene':name,'log_token':scene['log_token'],'class_id':cls,'light':'night' if night else 'day',
            'rain_wet_evidence':rain,'description':scene['description'],'evidence_note':note,
            'evidence_examples':scene['examples'],'label_scope':'scene-level environment context inherited by cameras/quality/edit variants; not per-frame weather-sensor truth'})
    label_by_scene={r['scene']:r for r in labels};log_classes=defaultdict(set);locations={}
    for r in contexts:log_classes[r['log_token']].add(label_by_scene[r['scene']]['class_id']);locations[r['log_token']]=r['location']
    assert all(len(v)==1 for v in log_classes.values()) and len(log_classes)==25
    rank=lambda t:hashlib.sha256(('environment-conditions-v1|'+t).encode()).hexdigest()
    roles={}
    rainy=sorted([log for log,c in log_classes.items() if c=={'day_rain_wet'}],key=rank)
    assert len(rainy)==5
    for log,role in zip(rainy,('development','val','val','test','test')):roles[log]=role
    for location in sorted(set(locations.values())):
        ordinary=sorted([log for log,c in log_classes.items() if c=={'day_ordinary'} and locations[log]==location],key=rank)
        for i,log in enumerate(ordinary):roles[log]=('test','val','development')[i%3]
    for log,c in log_classes.items():
        if c=={'night'}:roles[log]='descriptive'
    assert set(roles)==set(log_classes)
    membership=[{'exposure_token':r['sample_data_token'],'scene':r['scene'],'log_token':r['log_token'],
        'camera':r['camera'],'timestamp_us':r['timestamp_us'],'location':r['location'],
        'split':roles[r['log_token']],'class_id':label_by_scene[r['scene']]['class_id']} for r in contexts]
    members={r['exposure_token']:r for r in membership};assert len(members)==len(membership)==19752
    main=lines(RUN/'manifests/records.jsonl');assert sha(RUN/'manifests/records.jsonl')==read_json(RUN/'protocol.json')['records_sha256']
    bindings=[]
    for r in main:
        m=members[r['exposure_token']];assert r['scene']==m['scene'] and r['log_token']==m['log_token']
        bindings.append({'main_index':r['index'],'id':r['id'],'key':r['key'],'experiment':r['experiment'],
            'quality':r['quality'],**m,'original_main_split':r['split'],'asset_pair_valid':r['asset_pair_valid']})
    pairs=defaultdict(list)
    for r in bindings:
        if r['experiment'] in ('A','B'):pairs[(r['experiment'],r['key'])].append(r)
    for rs in pairs.values():
        assert len(rs)==2 and {r['quality'] for r in rs}=={'production','5k'}
        assert len({(r['exposure_token'],r['split'],r['class_id']) for r in rs})==1
    coverage={};eligible={}
    for ex in ('A','B','next50'):
        coverage[ex]={};eligible[ex]={}
        for role in ('development','val','test','descriptive'):
            rs=[r for r in bindings if r['experiment']==ex and r['quality']=='production' and r['split']==role]
            coverage[ex][role]={cls:summary([r for r in rs if r['class_id']==cls]) for cls in CLASSES}
            coverage[ex][role]['all']=summary(rs)
        for cls in CLASSES:
            eligible[ex][cls]=all(coverage[ex][role][cls]['logs']>=n and coverage[ex][role][cls]['records']>=100
                for role,n in [('development',1),('val',2),('test',2)])
    assert all(eligible[ex][cls] for ex in ('A','B') for cls in ('day_ordinary','day_rain_wet'))
    assert all(not eligible[ex]['night'] for ex in eligible)
    save_json(VERSION/'labels.json',{'status':'reviewed_and_frozen','reviewed_utc':datetime.now(timezone.utc).isoformat(),
        'reviewer':'assistant visual review; no independent human inter-rater claim','images_reviewed':204,'scenes':labels,
        'evidence_selection_sha256':sha(BRANCH/'review_selection.json'),
        'evidence_sheets_sha256':{p.name:sha(p) for p in sorted(BRANCH.glob('scene_evidence_*.jpg'))}})
    write_rows(VERSION/'memberships.jsonl',membership);write_rows(VERSION/'main_feature_bindings.jsonl',bindings)
    save_json(VERSION/'log_splits.json',[{'log_token':log,'split':role,'class_id':next(iter(log_classes[log])),'location':locations[log]} for log,role in sorted(roles.items())])
    save_json(VERSION/'coverage.json',{'groups':coverage,'class_selection_eligible':eligible,
        'dataset_classes':{cls:summary([r for r in membership if r['class_id']==cls]) for cls in CLASSES},
        'split_counts':dict(Counter(roles.values())),'geography_caution':'All five day rain/wet logs are Boston; night is the only Holland Village log. Report environment associations, not isolated causal weather effects.'})
    protocol={'schema':1,'status':'environment_taxonomy_and_split_frozen_before_selection','version':'environment_conditions_v1',
        'created_utc':datetime.now(timezone.utc).isoformat(),'semantic_class_count':3,
        'class_dictionary':{'day_ordinary':'日间常规：代表实拍中无明显雨湿证据，晴/多云/阴天合并。','day_rain_wet':'日间雨湿：实拍雨滴/雨湿反射与描述证据支持，不细分雨强或雨后。','night':'夜间：暗夜与人工照明；夜雨优先归入此类，雨湿另存属性。'},
        'exclusive_rule':'night first, otherwise reviewed day rain/wet, otherwise reviewed ordinary day; unresolved new data unknown, never infer clear weather from absent caption keywords',
        'unit':'sample_data_token, quality and edit variants inherit the parent scene context; one class and one whole-log role',
        'no_cross_product':True,'no_new_model_training':True,
        'split_rule':'Fixed SHA256(environment-conditions-v1|log) ordering; 5 rain logs -> dev1,val2,test2; ordinary logs stratified by location cycle test,val,development; single night log descriptive only. No score-based reseeding.',
        'support_rule':{'development_min_logs':1,'val_min_logs':2,'test_min_logs':2,'each_role_min_records_per_quality':100,
            'interpretation':'Minimum operational gate, not sufficient broad statistical power. Night has no independently learned/tested category policy; retain its descriptive six-step curves.'},
        'policies':['global','quality','class','quality_class'],
        'selection':{'split':'val','experiments':['A','B'],'grid':[150,200,250,300,350,400],
            'objective':'whole-frame set FID; equal quality mean if sharing a timestep; class-local minima for class policies',
            'tie':'atol1e-10, nearest250 then lower','unsupported_class_policy':'global validation timestep; quality-only policy remains quality-only',
            'test':'actual selected feature mixture, never mean class FIDs','night':'descriptive source only, never used for validation selection'},
        'statistics':{'repeats':1000,'seed':20261203,'scene_primary':True,'log_sensitivity':True,'paired':True},
        'auxiliary':'Road topology/traffic/motion remain optional attributes, not formal categories. Daytime Boston-only fixed-policy sensitivity audits geography without adding classes.',
        'historical_exposure':'Exploratory follow-up; main per-scene results and an abandoned road grouping were inspected. Different role names do not restore a pristine blind test.',
        'source_sha256':{str(p):sha(p) for p in [BRANCH/'review_selection.json',BRANCH/'research/exposure_context.jsonl',RUN/'protocol.json',RUN/'manifests/records.jsonl']},
        'code_sha256':{'harmonizer_eval/environment_prepare.py':sha(__file__)},
        'artifact_sha256':{n:sha(VERSION/n) for n in ['labels.json','memberships.jsonl','main_feature_bindings.jsonl','log_splits.json','coverage.json']}}
    save_json(target,protocol)
    save_json(VERSION/'integrity.json',{'status':'passed','protocol_sha256':sha(target),'physical_exposures':19752,'bound_main_records':len(bindings),
        'logs':25,'duplicate_exposures':0,'cross_split_logs':0,'semantic_classes':3,'classification_metric_access':False})
    print('ENVIRONMENT_PROTOCOL_FROZEN',dict(Counter(roles.values())),eligible,sha(target),flush=True)


if __name__=='__main__':main()
