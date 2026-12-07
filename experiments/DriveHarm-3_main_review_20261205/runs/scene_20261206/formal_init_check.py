"""Check actual common checkpoint cloning/expansion, without changing saved weights."""
import gc
import numpy as np
import torch
from harmonizer_scene.prepare import RUN,CODE
from harmonizer_scene.adapters import common_state,load_adapter,set_route
from harmonizer_scene.shared_runtime import SharedScene
from harmonizer_scene.final_audit import state_sha
from harmonizer_eval.common import lines,read_json,save_json,sha,image

def main():
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    state=torch.load(RUN/'training/common/final.pt',map_location='cpu',weights_only=False)['adapter']
    expanded=common_state(state,'static',16,8,16,42);cloned=common_state(state,'bank',8,8,8,42)
    for mode,expected in [('uniform8',state),('uniform16',expanded),('bank',cloned)]:
        for rank in range(8):
            note=read_json(RUN/f'training/{mode}/rank{rank}.json')
            if note['initial_adapter_sha256']!=state_sha(expected):raise RuntimeError('Formal initialization hash differs: '+mode)
    matrix={}
    for key in sorted(k for k in state if k.endswith('.a')):
        b=key[:-1]+'b'
        matrix[key]=float((state[b]@state[key]-expanded[b]@expanded[key]).abs().max())
    if max(matrix.values())!=0:raise RuntimeError('Initial FP32 updates differ')
    rows=lines(RUN/'data/val.jsonl');selected=[]
    for env in (0,1):
        group=[r for r in rows if r['environment_index']==env]
        selected.extend(group[i] for i in (len(group)//3,2*len(group)//3))
    inputs=[image(r['input'],r['files']['input']['sha256']) for r in selected]
    reference=[];results={};events={}
    for method,adapter in [('common',state),('uniform16',expanded),('E0',cloned),('E1',cloned)]:
        runner=SharedScene(method);load_adapter(runner.model,adapter)
        if method.startswith('E'):set_route(runner.model,int(method[-1]))
        errors=[];event_list=[]
        for i,pic in enumerate(inputs):
            output,event=runner.predict_frame(pic);pixels=np.asarray(output).astype(np.int16);event_list.append(event)
            if event['denoise_calls']!=1 or event['dit_calls']!=1:raise RuntimeError('Extra denoising call')
            if method=='common':reference.append(pixels)
            else:
                delta=np.abs(pixels-reference[i]);errors.append({'id':selected[i]['pair_id'],'max_uint8':int(delta.max()),'mean_uint8':float(delta.mean()),'changed_fraction':float((delta!=0).mean())})
        results[method]=errors;events[method]=event_list
        if method in ('E0','E1') and any(x['max_uint8'] for x in errors):raise RuntimeError('Formal cloned expert differs from common')
        del runner;gc.collect();torch.cuda.empty_cache()
    save_json(RUN/'audit/formal_initialization.json',{'status':'passed','formal_initial_states_match_all_eight_rank_witnesses':True,
        'common_checkpoint_sha256':sha(RUN/'training/common/final.pt'),'fp32_update_matrix_errors':matrix,'shared_512_errors':results,
        'events':events,'source_sha256':sha(__file__),
        'qualification':'Expert cloning must be pixel exact. rank-16 has equal FP32 updates; measured BF16 kernel-shape differences are reported, not silently treated as zero.'})
    print('FORMAL_INITIALIZATION_CHECKED',results,flush=True)

if __name__=='__main__':main()
