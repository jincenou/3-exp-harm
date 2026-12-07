"""Run all three frozen multi-expert variants through the common metrics."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import fcntl
import os
import subprocess
import threading
import time
from .common import ROOT, read_json, save_json, sha

OUT=ROOT/'runs/shared_moe_512x288_20261205'


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--gpus',nargs='+',type=int,default=[0,1]);a=parser.parse_args()
    assert len(a.gpus)==len(set(a.gpus))
    handle=(OUT/'queue.lock').open('w');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    protocol=read_json(OUT/'protocol.json')
    for n,h in protocol['source_sha256'].items():assert sha(ROOT/n)==h
    status={'stage':'running','protocol_sha256':sha(OUT/'protocol.json'),'launcher_sha256':sha(__file__),
        'gpus':a.gpus,'methods':{m:{'stage':'pending'} for m in ('B1','B2','B3')}}
    mutex=threading.Lock()
    def update(method,stage,**extra):
        with mutex:
            status['methods'][method]=dict(stage=stage,**extra);status['updated_utc']=datetime.now(timezone.utc).isoformat()
            save_json(OUT/'queue.json',status);print('MOE_QUEUE',method,stage,flush=True)
    def lane(gpu,methods):
        for method in methods:
            dest=OUT/'methods'/('moe_'+method);dest.mkdir(parents=True,exist_ok=True)
            env=dict(os.environ,DH_EVAL_GPU=str(gpu),PYTHONDONTWRITEBYTECODE='1')
            steps=[('inference',dest/'inference_complete.json',['bash','run_eval.sh','-m','harmonizer_eval.moe_worker','--method',method]),
                ('core_scoring',dest/'scores/summary.json',['bash','run_eval.sh','--score','-m','harmonizer_eval.score_predictions',
                    '--manifest',str(dest/'scoring_manifest.jsonl'),'--model-card',str(dest/'model_card.json'),'--output',str(dest/'scores'),'--scene-bootstrap']),
                ('extensions',dest/'extensions/summary.json',['bash','run_eval.sh','--score','-m','harmonizer_eval.score_extensions',
                    '--manifest',str(dest/'scoring_manifest.jsonl'),'--core-scores',str(dest/'scores'),'--output',str(dest/'extensions')])]
            try:
                for stage,receipt,command in steps:
                    if receipt.exists():
                        note=read_json(receipt);assert note['status']=='complete' and note['model_id']=='moe_'+method
                        if stage=='inference':
                            assert note['protocol_sha256']==status['protocol_sha256']
                            assert sha(dest/'predictions.jsonl')==note['predictions_manifest_sha256']
                            assert sha(dest/'scoring_manifest.jsonl')==note['scoring_manifest_sha256']
                        elif stage=='core_scoring':
                            assert sha(dest/'scores/features.npz')==note['features_sha256']
                            assert sha(dest/'scores/protocol.json')==note['protocol_sha256']
                        else:
                            assert note['identity']['manifest_sha256']==sha(dest/'scoring_manifest.jsonl')
                            for n,h in note['artifact_sha256'].items():assert sha(dest/'extensions'/n)==h
                        continue
                    while True:
                        free=int(subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
                        if free>=24000:break
                        update(method,'waiting_for_gpu_memory',gpu=gpu,next_stage=stage,
                               free_mib=free,required_mib=24000)
                        time.sleep(15)
                    update(method,stage,gpu=gpu,log=str(dest/(stage+'.log')))
                    with (dest/(stage+'.log')).open('a') as stream:
                        subprocess.run(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
                    assert receipt.exists() and read_json(receipt)['status']=='complete'
                update(method,'all_scores_complete',gpu=gpu)
            except Exception as e:
                update(method,'failed',gpu=gpu,error=str(e));raise
    errors=[]
    methods=['B1','B2','B3']
    with ThreadPoolExecutor(max_workers=len(a.gpus)) as pool:
        futures=[pool.submit(lane,gpu,methods[i::len(a.gpus)]) for i,gpu in enumerate(a.gpus)]
        for f in futures:
            try:f.result()
            except Exception as e:errors.append(str(e))
    status['stage']='failed' if errors else 'scores_complete_comparison_audit_pending'
    status['errors']=errors;status['updated_utc']=datetime.now(timezone.utc).isoformat();save_json(OUT/'queue.json',status)
    if errors:raise RuntimeError(errors)


if __name__=='__main__':main()
