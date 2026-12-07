"""Check frozen adapter loading, no-adapter baseline and native-forward parity."""
import gc
import numpy as np
import torch
from .common import ROOT, WORK, RUN, image, lines, read_json, sha, save_json
from .moe_runtime import ExistingMoE, REGISTRY

OUT=ROOT/'runs/shared_moe_512x288_20261205'


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    rows=lines(RUN/'manifests/records.jsonl')
    fixed=next(r for r in rows if (RUN/'visuals'/r['id']/'t250.png').exists())
    frame=image(fixed['paths']['input'],fixed['sha256']['input'])
    reference=np.asarray(image(RUN/'visuals'/fixed['id']/'t250.png',resize=False))
    source=WORK/'dh_history_rollout/audit/data_long_v1_frames.jsonl'
    training=next(r for r in lines(source) if r['scene']=='scene-1081' and r['reconstruction_step']==30000 and r['edit_mode']=='multi')
    current=image(training['paths']['input'],training['file_sha256']['input'])
    results=[]
    for method in ('B1','B2','B3'):
        runner=ExistingMoE(method)
        runner.enable_adapters(False)
        actual,event=runner.predict_frame(frame)
        np.testing.assert_array_equal(np.asarray(actual),reference)
        runner.enable_adapters(True)
        before={n:p._version for n,p in runner.model.named_parameters()}
        picture,event=runner.predict_frame(current)
        repeat,_=runner.predict_frame(current)
        np.testing.assert_array_equal(np.asarray(picture),np.asarray(repeat))
        with torch.inference_mode():
            expected=runner.model(runner.tensor(current))[0,:,0]
            expected=expected.float().mul(.5).add(.5).clamp(0,1).mul(255).to(torch.uint8).permute(1,2,0).cpu().numpy()
        np.testing.assert_array_equal(np.asarray(picture),expected)
        assert all(p._version==before[n] for n,p in runner.model.named_parameters())
        assert not any(p.requires_grad for p in runner.model.parameters())
        picture.save(OUT/f'engineering_{method}.png')
        results.append({'method':method,'disabled_vs_official_max_pixel_error':0,'repeat_max_pixel_error':0,
            'native_forward_max_pixel_error':0,'training_scene':'scene-1081','event':event,
            'adapter_sha256':sha(runner.registration['checkpoints'][0]),'parameters_unchanged':True})
        print('MOE_PREFLIGHT_METHOD_PASSED',method,flush=True)
        del runner;gc.collect();torch.cuda.empty_cache()
    sources=['harmonizer_eval/moe_runtime.py','harmonizer_eval/moe_preflight.py','harmonizer_eval/runtime.py',
        'harmonizer_eval/sequence_runtime.py','vendor/existing_moe/experts.py','vendor/existing_moe/adapter_autocast.py','vendor/existing_moe/PROVENANCE.json']
    save_json(OUT/'preflight.json',{'status':'passed','source_sha256':{p:sha(ROOT/p) for p in sources},
        'registry_sha256':sha(REGISTRY),'results':results,'official_witness_id':fixed['id'],
        'scope':'Engineering equivalence only; no adapter training or selection from test scores.'})
    print('MOE_PREFLIGHT_COMPLETE',flush=True)


if __name__=='__main__':main()
