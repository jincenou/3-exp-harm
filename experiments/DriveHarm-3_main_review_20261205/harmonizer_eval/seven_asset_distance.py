"""Globally pooled asset FID, independently parallelized by method, not by shard."""
import argparse
from pathlib import Path
from .common import ROOT, sha, read_json, save_json, lines

RUN=ROOT/'runs/seven_metrics_512x288_20261206'
OUT=RUN/'evaluation'


def compute(method):
    import numpy as np
    from .seven_metrics import configure
    from .seven_worker import verify_protocol
    from .statistics import fid
    configure();token=verify_protocol();assets=lines(OUT/'assets.jsonl')
    paths={m:RUN/'methods'/m/'features.npz' for m in (method,'GT')}
    for m,p in paths.items():
        receipt=read_json(p.parent/'complete.json')
        assert receipt['protocol_sha256']==token and sha(p)==receipt['artifacts']['features.npz']
    contract={'protocol_sha256':token,'aggregation_source_sha256':sha(Path(__file__)),
        'statistics_source_sha256':sha(ROOT/'harmonizer_eval/statistics.py'),
        'candidate_features_sha256':sha(paths[method]),'reference_features_sha256':sha(paths['GT'])}
    target=RUN/'methods'/method/'asset_fid.json'
    if target.exists():assert read_json(target)['identity']==contract;return
    c=np.load(paths[method],allow_pickle=False);g=np.load(paths['GT'],allow_pickle=False)
    assert c['asset_ids'].tolist()==g['asset_ids'].tolist()==[a['id'] for a in assets]
    values={}
    for quality in ('30k','5k'):
        idx=[i for i,a in enumerate(assets) if a['quality']==quality]
        values[quality]={'n':len(idx),'FID-A*':float(fid(g['asset_features'][idx],[c['asset_features'][idx]])[0])}
        print(method,quality,values[quality],flush=True)
    save_json(target,{'status':'complete','identity':contract,'values':values})


def launch():
    import os
    import subprocess
    import time
    from concurrent.futures import ThreadPoolExecutor
    import fcntl
    lock=(RUN/'asset_distance_launcher.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    methods=['Input']+[r['model_id'] for r in read_json(OUT/'methods.json')]
    def gpu_jobs(gpu):
        for method in methods[gpu::8]:
            while not (RUN/'methods'/method/'complete.json').exists():
                queue=read_json(RUN/'queue.json')
                running=[v for v in queue['active'].values() if v['method']==method]
                if running:
                    os.kill(running[0]['pid'],0) # A live feature worker, not a stale queue alone.
                elif method not in queue['pending']:
                    raise RuntimeError(('Feature receipt missing without a live or pending worker',method))
                time.sleep(2)
            with (RUN/'logs'/f'{method}_asset_fid.log').open('a') as log:
                code=subprocess.call(['bash',str(ROOT/'run_eval.sh'),'--score','-m','harmonizer_eval.seven_asset_distance','--method',method],
                    cwd=ROOT,env=dict(os.environ,DH_EVAL_GPU=str(gpu)),stdout=log,stderr=subprocess.STDOUT)
            if code:raise RuntimeError((method,code))
            print('ASSET_DISTANCE_COMPLETE',gpu,method,flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(gpu_jobs,range(8)))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--method');args=parser.parse_args()
    compute(args.method) if args.method else launch()
