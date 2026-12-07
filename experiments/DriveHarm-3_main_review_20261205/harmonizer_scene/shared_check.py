"""Verify the common pixel path and copied scene experts using engineering weights."""
import gc
import json
import numpy as np
import torch
from PIL import Image
from .prepare import RUN,CODE,sha
from .model import save_json
from .shared_runtime import SharedScene
from .adapters import set_route

def main():
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    rows=list(map(json.loads,(RUN/'data/train.jsonl').open()));chosen=[next(r for r in rows if r['environment_index']==i) for i in (0,1)]
    images=[Image.open(r['input']).convert('RGB').resize((512,288),Image.Resampling.LANCZOS) for r in chosen];results={};events={}
    for method in ['A0','common','uniform16','E0']:
        runner=SharedScene(method,engineering=True);pictures=[];ev=[]
        for image in images:
            p,e=runner.predict_frame(image);pictures.append(np.asarray(p));ev.append(e)
        results[method]=pictures;events[method]=ev
        if method=='common':
            for m in runner.adapters.values():m.enabled=False
            results['disabled']=[np.asarray(runner.predict_frame(im)[0]) for im in images]
        if method=='uniform16':
            for m in runner.adapters.values():m.enabled=False
            results['disabled16']=[np.asarray(runner.predict_frame(im)[0]) for im in images]
        if method=='E0':
            set_route(runner.model,1);results['E1']=[np.asarray(runner.predict_frame(im)[0]) for im in images]
        del runner;gc.collect();torch.cuda.empty_cache()
    errors={name:max(int(np.abs(a.astype(int)-b.astype(int)).max()) for a,b in zip(results[reference],results[name]))
            for name,reference in [('disabled','A0'),('disabled16','A0'),('uniform16','common'),('E0','common'),('E1','common')]}
    if any(errors[k]!=0 for k in ('disabled','disabled16','E0','E1')):raise RuntimeError('Shared baseline/bank equivalence failed: '+str(errors))
    # Expanding a BF16 GEMM changes its kernel shape, even with a mathematically
    # zero extra update. Preserve the observed discrepancy as a capacity-control
    # qualification; do not claim pixel equality for the rank16 comparison.
    from .adapters import common_state
    initial=torch.load(RUN/'training/engineering_common/latest.pt',map_location='cpu',weights_only=False)['adapter']
    expanded=common_state(initial,'static',16,8,16,42)
    matrix_errors={k[:-2]:float((initial[k[:-2]+'.b']@v-expanded[k[:-2]+'.b']@expanded[k]).abs().max())
                   for k,v in initial.items() if k.endswith('.a')}
    if max(matrix_errors.values())>1e-6:raise RuntimeError('Rank16 FP32 update matrix differs')
    capacity={'pixel_exact':errors['uniform16']==0,'fp32_update_matrix_max_abs':matrix_errors,
              'mean_absolute_uint8_difference':[float(np.abs(a.astype(float)-b.astype(float)).mean()) for a,b in zip(results['uniform16'],results['common'])],
              'qualification':'Same underlying update matrices; changed BF16 GEMM shape can alter saved pixels. Main bank versus uniform8 initialization is pixel exact.'}
    save_json(RUN/'audit/shared_preflight.json',{'status':'passed','max_pixel_errors':errors,'records':[r['pair_id'] for r in chosen],
              'rank16_capacity_control':capacity,
              'events':events,'engineering_checkpoint_sha256':sha(RUN/'training/engineering_common/latest.pt'),
              'sources':{name:sha(CODE/name) for name in ['shared_runtime.py','adapters.py','shared_check.py']}})
    print('SHARED_SCENE_EQUIVALENCE_PASSED',errors,flush=True)

if __name__=='__main__':main()
