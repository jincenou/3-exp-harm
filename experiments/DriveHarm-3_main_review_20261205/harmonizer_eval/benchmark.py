import time
import numpy as np
import torch
from .common import *
from .runtime import SingleStepHarmonizer
from .metrics import Metrics
from .worker import MetricClient


def main():
    torch.set_num_threads(2);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    runner=SingleStepHarmonizer();client=MetricClient();old_metrics=Metrics()
    rows=lines(RUN/'manifests/records.jsonl')
    chosen=[]
    for ex in ['A','B','next50']:
        eligible=[r for r in rows if r['experiment']==ex and (ex=='A' or r['asset_pair_valid'])]
        chosen+=eligible[:2]
    outputs=[]
    with torch.inference_mode():
        for row in chosen:
            start=time.monotonic()
            src=image(row['paths']['input'],row['sha256']['input']);gt=image(row['paths']['gt'],row['sha256']['gt'])
            pred,events=runner.predict(src)
            infer_done=time.monotonic()
            pictures=[gt,src,*pred]
            result=client.score(pictures,row,parity=row['asset_pair_valid'])
            end=time.monotonic()
            old_fid=old_metrics.features(pictures)
            np.testing.assert_allclose(result['features'],old_fid,atol=2e-5,rtol=2e-5)
            old_dino=None
            if row['asset_pair_valid']:
                old_dino=old_metrics.distances(pictures,row['box'])
                np.testing.assert_allclose(result['dino'],old_dino,atol=2.5e-5,rtol=2.5e-5)
            outputs.append({'id':row['id'],'experiment':row['experiment'],'six_inference_seconds':infer_done-start,
                            'metrics_seconds':end-infer_done,'total_seconds':end-start,
                            'fid_environment_max_abs':float(np.abs(result['features']-old_fid).max()),
                            'dino_environment_max_abs':float(np.abs(result['dino']-old_dino).max()) if old_dino is not None else None})
            print('BENCHMARK',json.dumps(outputs[-1]),flush=True)
    client.close()
    save_json(RUN/'audit/benchmark.json',{'status':'passed','scoring_environment':client.ready,'samples':outputs,
        'scope':'exact-version score child against pinned-container reference; includes paired common ROI and t350 region features'})


if __name__=='__main__':main()
