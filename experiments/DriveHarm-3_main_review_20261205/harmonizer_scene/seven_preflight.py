"""Exercise all new path adapters on the standard A0 pixels, in a separate run."""
import argparse
import asyncio
import json
import os
import sys
from .prepare import BASE, RUN

def paths():
    from . import seven
    seven.SEVEN=RUN/'seven_preflight'
    seven.OUT=seven.SEVEN/'evaluation'
    seven.METHODS=('A0',)
    return seven

def prepare():
    s=paths();s.reuse_a0()
    from harmonizer_eval.common import lines,read_json,save_json,sha
    rows=lines(BASE/'runs/shared_moe_512x288_20261205/records.jsonl');scored=[]
    out=RUN/'shared/A0'
    for r in rows:
        if not r['score']:continue
        note=read_json(out/'records'/f"{r['id']}.json")
        record={k:r[k] for k in ('id','scene','log_token','split','cohort','quality','asset_valid','box','common_box','source_sequence','frame_index','timestamp_us','camera','sample_data_token')}
        record.update(paths=dict(r['paths'],prediction=note['prediction_path']),sha256=dict(r['sha256'],prediction=note['prediction_sha256']),selected_method='A0')
        scored.append(record)
    target=out/'scoring_manifest.jsonl'
    data=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in scored)
    if target.exists() and target.read_text()!=data:raise RuntimeError('A0 manifest identity changed')
    target.write_text(data)
    save_json(out/'inference_complete.json',{'status':'complete','records':len(rows),'scored_records':len(scored),'manifest_sha256':sha(target)})
    s.register()

async def run():
    for action in ['prepare','core','extensions','features','asset-fid','check']:
        args=([str(BASE/'.venv-score/bin/python')] if action=='prepare' else ['bash','run_eval.sh','--score'])
        with (RUN/'logs'/f'seven_preflight_{action}.log').open('a') as log:
            p=await asyncio.create_subprocess_exec(*args,'-m','harmonizer_scene.seven_preflight',action,
                cwd=BASE,env=dict(os.environ,DH_EVAL_GPU='0'),stdout=log,stderr=asyncio.subprocess.STDOUT)
            code=await p.wait()
        if code:raise RuntimeError('A0 preflight failed: '+action)
    print('ALL_SEVEN_PREFLIGHT_PASSED',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['run','prepare','core','extensions','features','asset-fid','check']);a=p.parse_args()
    if a.action=='run':asyncio.run(run());return
    if a.action=='prepare':prepare();return
    s=paths()
    if a.action=='core':
        from . import seven_core
        seven_core.SEVEN=s.SEVEN;seven_core.OUT=s.OUT
        sys.argv=['seven_core','--method','A0'];seven_core.main()
    elif a.action=='check':
        from . import reference_check
        reference_check.SEVEN=s.SEVEN;reference_check.OUT=s.OUT;reference_check.main()
    else:
        sys.argv=['seven',a.action,'--method','A0'];s.main()

if __name__=='__main__':main()
