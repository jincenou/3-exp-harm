"""Independent data/media acceptance for this compact review package (CPU only)."""
import csv
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import statistics
from PIL import Image, ImageChops

HERE = Path(__file__).resolve().parent
ROOT = Path('/mnt/ojc/workplace2/dh_tau')
WORKSPACE = ROOT.parent
GRID = [50, 100, 175, 250, 350, 500, 750]
KEYS = ('lpips', 'psnr', 'ssim')

def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def read(p): return json.loads(Path(p).read_text())
def rows(p): return [json.loads(s) for s in Path(p).read_text().splitlines() if s.strip()]
def near(a,b): assert math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12),(a,b)
def metrics_equal(a,b,prefix=''):
    for key in KEYS: assert a[key] == b[prefix+key],(key,a[key],b[prefix+key])

receipt=read(HERE/'receipt.json')
text=(HERE/'page/data_index.js').read_text().strip()
assert text.startswith('window.__VIZ_DATA__=') and text.endswith(';')
data=json.loads(text[len('window.__VIZ_DATA__='):-1])
assert '/mnt/' not in text and 'file://' not in text
assert sha(HERE/'page/data_index.js')==receipt['index_sha256']
assert sha(HERE/'media_manifest.jsonl')==receipt['media_manifest_sha256']
assert sha(HERE/'summary_stats.json')==receipt['summary_stats_sha256']
assert sha(HERE/'data_contract.md')==receipt['data_contract_sha256']
assert sha(HERE/'build_review_bundle.py')==receipt['generator_sha256']
spec=importlib.util.spec_from_file_location('bundle',HERE/'build_review_bundle.py')
bundle=importlib.util.module_from_spec(spec);spec.loader.exec_module(bundle)
assert bundle.main_fingerprint(data)==receipt['main_bundle_sha256']
assert bundle.numeric_fingerprint(data)==receipt['main_numeric_sha256']
for name,expected in receipt['upstream_sha256'].items(): assert sha(WORKSPACE/name)==expected,name
metadata={r['exposure_id']:r for r in rows(ROOT/'audit/test.jsonl')}
records={r['id']:r for r in data['records']}
assert len(records)==1635 and set(records)==set(metadata)
assert len(data['temporal']['sequences'])==48 and len(data['controlled']['records'])==24
assert all(data[k]['status']=='complete' for k in ('temporal','controlled','region'))
selection=read(ROOT/'audit/selection.json')
assert data['meta']['globalTau']==selection['global_tau']
assert data['grid']==GRID
with (ROOT/'reports/test_frame_choices_and_regret.csv').open() as f: choices={r['id']:r for r in csv.DictReader(f)}
selected_main=set(data['examples']['singleIds']); selected_temporal=set(data['examples']['temporalIds']); selected_controlled=set(data['examples']['controlledIds'])
assert (len(selected_main),len(selected_temporal),len(selected_controlled))==(6,4,3)
refs=set(); detail_keys={'input','gt',*map(str,GRID)}
def images(value,selected,thumbnail=None):
    assert set(value)==(detail_keys if selected else set())
    for path in [*value.values(), *([thumbnail] if thumbnail else [])]:
        assert path.startswith('media/') and not Path(path).is_absolute() and '..' not in Path(path).parts
        assert (HERE/'page'/path).is_file(),path
        refs.add(path)
main_metric_rows=0
for sid,r in records.items():
    selected=sid in selected_main
    assert r['selectedExample']==selected
    images(r['images'],selected,r.get('thumbnail'))
    assert bool(r.get('thumbnail'))==selected
    assert (r['scene'],r['camera'],r['edited'])==(metadata[sid]['scene'],metadata[sid]['camera'],metadata[sid]['edited'])
    c=choices[sid]
    assert r['oracleTau']==int(c['oracle_tau'])
    assert r['delta']==float(c['oracle_gain_vs_global']) and r['margin']==float(c['winner_margin'])
    assert r['qualityGroup']==c['offline_gt_quality_group']
    for tau in GRID:
        original=read(ROOT/f'runs/single/test/tau_{tau}/rows/{sid}.json')
        metrics_equal(r['metrics'][str(tau)],original)
        if selected: assert Path(r['images'][str(tau)]).stem==original['image_sha256']
        if tau==250:
            metrics_equal(r['inputMetrics'],original,'input_')
            assert r['crops']['asset']==original['roi']
        main_metric_rows+=1
    region=read(ROOT/f'runs/region_diagnostics/rows/{sid}.json')
    assert r['crops']=={'asset':region['asset_box'],'background':region['background_box']}
assert data['summary']['winnerCounts']=={str(t):sum(r['oracleTau']==t for r in records.values()) for t in GRID}
policies={r['key']:r for r in data['summary']['policies']}
for policy in ('default_250','global_fixed','gt_group_fixed','frame_oracle','input'):
    groups={}
    for r in records.values():
        tau=250 if policy=='default_250' else selection['global_tau'] if policy=='global_fixed' else selection['gt_quality_diagnostic']['tau_by_group'][r['qualityGroup']] if policy=='gt_group_fixed' else r['oracleTau']
        item=r['inputMetrics'] if policy=='input' else r['metrics'][str(tau)]
        groups.setdefault(r['scene'],[]).append(item)
    for key in KEYS:
        value=statistics.fmean(statistics.fmean(item[key] for item in part) for part in groups.values())
        near(policies[policy][key],value)
near(data['summary']['groupGain'],policies['global_fixed']['lpips']-policies['gt_group_fixed']['lpips'])
near(data['summary']['oracleGain'],policies['global_fixed']['lpips']-policies['frame_oracle']['lpips'])
sequences=read(ROOT/'audit/sequences.json')
seqmap={s['sequence_id']:s for s in sequences['splits']['test']}
temporal_metric_rows=0
for s in data['temporal']['sequences']:
    selected=s['id'] in selected_temporal
    assert s['selectedExample']==selected
    original=seqmap[s['id']]
    assert s['timestampsUs']==original['timestamp_us'] and [f['id'] for f in s['frames']]==original['frames']
    for index,frame in enumerate(s['frames']):
        images(frame['images'],selected)
        assert frame['historyFrames']==(4 if index>=4 else 0)
        for tau in GRID:
            row=read(ROOT/'runs/temporal/test/B'/f'tau_{tau}'/s['scene']/s['camera']/sequences['dataset_version']/s['id']/'rows'/f'{frame["id"]}.json')
            metrics_equal(frame['metrics'][str(tau)],row)
            if selected: assert Path(frame['images'][str(tau)]).stem==row['image_sha256']
            temporal_metric_rows+=1
assert len(data['temporal']['curves'])==28
controlled_metric_rows=0
for r in data['controlled']['records']:
    selected=r['id'] in selected_controlled
    assert r['selectedExample']==selected
    for version in ('production','step5000'):
        images(r['images'][version],selected)
        for tau in GRID:
            path=ROOT/f'runs/single/test/tau_{tau}/rows/{r["id"]}.json' if version=='production' else ROOT/f'runs/controlled/step5000/test/tau_{tau}/rows/{r["id"]}.json'
            row=read(path);metrics_equal(r['metrics'][version][str(tau)],row)
            if tau==250:metrics_equal(r['inputMetrics'][version],row,'input_')
            if selected:assert Path(r['images'][version][str(tau)]).stem==row['image_sha256']
            controlled_metric_rows+=1
entries=rows(HERE/'media_manifest.jsonl')
assert len(entries)==len(refs)==receipt['media_count']==318
assert {r['path'] for r in entries}==refs
assert {str(p.relative_to(HERE/'page')) for p in (HERE/'page/media').rglob('*.png')}==refs
copied=normalized=0
for entry in entries:
    target=HERE/'page'/entry['path'];source=WORKSPACE/entry['source']
    assert sha(target)==entry['sha256'] and target.stat().st_size==entry['bytes']
    assert sha(source)==entry['source_sha256']
    assert (source.stat().st_dev,source.stat().st_ino)!=(target.stat().st_dev,target.stat().st_ino)
    with Image.open(target) as saved:
        assert saved.mode=='RGB'
        expected_size=(256,144) if '/thumbnail/' in entry['path'] else (1024,576)
        assert saved.size==expected_size
        if '/output/' in entry['path']:
            assert entry['sha256']==entry['source_sha256'];copied+=1
        else:
            with Image.open(source) as original:
                expected=original.convert('RGB').resize((1024,576),Image.Resampling.LANCZOS)
                if '/thumbnail/' in entry['path']:expected=expected.resize((256,144),Image.Resampling.LANCZOS)
                assert ImageChops.difference(expected,saved).getbbox() is None
                normalized+=1
assert sum(e['bytes'] for e in entries)==receipt['media_bytes']
result={'status':'passed','checked_at':datetime.now(timezone.utc).isoformat(),'verification_code_sha256':sha(__file__),
        'receipt_sha256':sha(HERE/'receipt.json'),'index_sha256':receipt['index_sha256'],'main_numeric_sha256':receipt['main_numeric_sha256'],
        'metadata_counts':{'main':1635,'temporal_clips':48,'controlled':24},'selected_media_cases':{'main':6,'temporal':4,'controlled':3},
        'source_metric_rows_compared':{'main':main_metric_rows,'temporal':temporal_metric_rows,'controlled':controlled_metric_rows},
        'media_files_verified':len(entries),'exact_copied_output_pngs':copied,'source_normalizations_pixel_equal':normalized,
        'pillow_version':Image.__version__,'media_bytes':receipt['media_bytes'],'dangling_references':0,'unreferenced_pngs':0,
        'source_hardlinks':0,'main_aggregate_policies_independently_recomputed':True,'region_crop_coordinates_verified':1635,
        'upstream_sha_checks':len(receipt['upstream_sha256']),'upstream_files_modified':False}
(HERE/'data_checks.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(result,ensure_ascii=False))
