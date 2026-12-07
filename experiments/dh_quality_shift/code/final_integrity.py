"""Whole-scope completeness and provenance checks after statistical verification."""
import hashlib
import json
import math
from pathlib import Path
from datetime import datetime,timezone
from collections import Counter
import time

ROOT=Path(__file__).resolve().parents[1]
GRID=[50,100,175,250,350,500,750]


def read(p):return json.loads(Path(p).read_text())


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    started=time.time();checked={};counts=Counter();summaries=[]
    def check_file(path,expected):
        if path not in checked:checked[path]=sha(path)
        assert checked[path]==expected,(path,'file identity')
    smoke=read(ROOT/'audit/smoke.json');assert smoke['status']=='passed'
    identity=smoke['numerical_identity']
    for name,key in [('engine.py','engine_sha256'),('worker.py','worker_sha256')]:
        check_file(str(ROOT/'code'/name),identity[key])
    check_file(str(ROOT/'audit/statistical_plan.json'),identity['statistical_plan_sha256'])
    weights=read(ROOT.parent/'dh_tau/audit/protocol.json')['model_weights']
    check_file(weights,identity['weights_sha256'])
    identity_sha=hashlib.sha256(json.dumps(identity,sort_keys=True,allow_nan=False).encode()).hexdigest()
    selections={e:read(ROOT/'audit'/f'selection_{e}.json') for e in ['A','B']}
    long_lock=read(ROOT/'audit/longseq_selection.json')
    specs=[('A_all.jsonl','A'),('B_visible.jsonl','B'),('next50_all.jsonl','next50'),
           ('longseq_all.jsonl','longseq'),('B_zero_nonidentical.jsonl','B'),('B_one_sided.jsonl','B')]
    for name,experiment in specs:
        manifest=ROOT/'manifests'/name;manifest_sha=sha(manifest)
        entries=[json.loads(s) for s in manifest.read_text().splitlines()]
        local=Counter()
        for row in entries:
            assert row['experiment']==experiment
            if experiment=='A' or name=='B_visible.jsonl':
                taus=selections[experiment]['grid'] if row['split'] in ('val','test') else GRID
            elif experiment=='longseq':taus=long_lock['taus']
            else:taus=GRID
            gt_ids={v['gt_sha256'] for v in row['versions'].values()};assert len(gt_ids)==1
            stem=hashlib.sha256(row['key'].encode()).hexdigest()[:24]
            for version,source in row['versions'].items():
                path=ROOT/'runs'/experiment/row['split']/'rows'/f'{stem}_{version}.json'
                saved=read(path)
                assert saved['key']==row['key'] and saved['version']==version
                assert saved['manifest_sha256']==manifest_sha
                assert saved['identity_sha256']==identity_sha and saved['identity']==identity
                for role in ('input','gt'):
                    assert saved['source'][role+'_sha256']==source[role+'_sha256']
                    check_file(source[role],source[role+'_sha256'])
                if experiment=='A':assert source['input_role']=='target'
                candidates={c['tau']:c for c in saved['candidates']}
                assert len(candidates)==len(saved['candidates']) and set(taus)<=set(candidates)
                for metric in ('lpips','psnr','ssim'):assert math.isfinite(saved['input_metrics'][metric])
                for tau in taus:
                    c=candidates[tau];assert c['dit_calls']==1
                    for metric in ('lpips','psnr','ssim'):assert math.isfinite(c[metric])
                    sigma=c['actual_sigma'][0];u=c['actual_dit_time'][0][0]
                    assert abs(sigma-tau/1000)<0.008
                    assert abs(u-sigma/(1+sigma))<0.006
                    assert len(c['prediction_rgb_sha256'])==64
                    if c.get('image_path'):check_file(c['image_path'],c['image_sha256'])
                    local['candidate_records']+=1
                local['version_records']+=1
            local['manifest_rows']+=1
        summaries.append(dict(manifest=name,manifest_sha256=manifest_sha,**local));counts.update(local)
    # Confirm that actual main test jobs started after immutable development locks,
    # and each was checked against the same lock by the host preflight.
    receipts=[read(p) for p in (ROOT/'logs/preflight').glob('*.json')]
    by_args={json.dumps(r['args']):r for r in receipts}
    jobs=[]
    for path in (ROOT/'runs/jobs').glob('*.json'):
        job=read(path);assert job['status']=='complete',(path,job['status'])
        args=job['identity']['args']
        if '--require-selection' in args:
            receipt=by_args[json.dumps(args)]
            locked=receipt['selection'];assert locked is not None
            check_file(locked['path'],locked['sha256'])
            assert locked['content']==read(locked['path'])
        jobs.append(job)
    events=[json.loads(s) for s in (ROOT/'logs/events.jsonl').read_text().splitlines()]
    for experiment in ('A','B'):
        selected=datetime.fromisoformat(selections[experiment]['locked_utc']).timestamp()
        starts=[r['time'] for r in events if r['event']=='stage_start' and r['stage']==f'{experiment}_test_locked']
        assert starts and min(starts)>selected
    for p in ['reports/longseq/summary.json','reports/zero_edit_supplement/summary.json',
              'reports/visual_cases/receipt.json','reports/artifact_manifest.json','实验结果报告.md']:
        assert (ROOT/p).is_file() and (ROOT/p).stat().st_size>0,p
    assert read(ROOT/'reports/visual_cases/receipt.json')['status']=='passed'
    statistics=read(ROOT/'audit/analysis_verification.json')
    assert statistics['status']=='passed',statistics.get('errors')
    artifacts=read(ROOT/'reports/artifact_manifest.json')
    assert artifacts['status']=='complete'
    for section in ('sources','outputs'):
        for path,record in artifacts[section].items():check_file(path,record['sha256'])
    visual=read(ROOT/'reports/visual_cases/receipt.json')
    check_file(str(ROOT/'audit/visual_cases.json'),visual['plan_sha256'])
    assert len(visual['cases'])==4 and visual['exact_recorded_rgb_match']
    for case in visual['cases']:
        check_file(case['panel'],case['panel_sha256'])
        if case['experiment']=='B':check_file(case['asset_panel'],case['asset_panel_sha256'])
        for item in case['images']:check_file(item['image_path'],item['image_sha256'])
    launch_start={r['job']:r['time'] for r in events if r['event']=='job_start'}
    launch_end={r['job']:r['time'] for r in events if r['event']=='job_complete'}
    worker_seconds=sum(t-launch_start[name] for name,t in launch_end.items())
    result=dict(status='passed',created_utc=datetime.now(timezone.utc).isoformat(),
                seconds=time.time()-started,scope='All canonical A/B/Next50/longseq plus nonidentical zero and one-sided scans; source bytes, numerical identity, candidate coverage, live time hooks, image hashes and selection chronology.',
                manifests=summaries,totals=dict(counts),source_and_saved_files_rehashed=len(checked),
                completed_jobs=len(jobs),allocated_worker_wall_seconds=worker_seconds,
                allocated_worker_wall_hours=worker_seconds/3600,
                cost_note='Shared-GPU worker wall allocation, including host work/model load; not exclusive GPU compute time. Reused zero-edit records are separately audited.',
                numerical_identity=identity,script_sha256=sha(__file__))
    (ROOT/'audit/final_integrity.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'status':'passed','candidate_records':counts['candidate_records'],'checked_files':len(checked)}))


if __name__=='__main__':main()
