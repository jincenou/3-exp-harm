"""Real 512x288 history/no-history checks before a separate checkpoint benchmark."""
import gc
import numpy as np
import torch
from .common import ROOT, WORK, RUN, Path, image, lines, sha, read_json, save_json
from .sequence_runtime import SequenceHarmonizer


def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    out=ROOT/'runs/shared_long_512x288_20261205';out.mkdir(parents=True,exist_ok=True)
    formal=lines(RUN/'manifests/records.jsonl')
    fixed=next(r for r in formal if (RUN/'visuals'/r['id']/'t250.png').exists())
    frame=image(fixed['paths']['input'],fixed['sha256']['input'])
    expected=image(RUN/'visuals'/fixed['id']/'t250.png',resize=False)
    source=WORK/'dh_history_rollout/audit/data_long_v1_frames.jsonl'
    training=[r for r in lines(source) if r['scene']=='scene-1081' and r['reconstruction_step']==30000 and r['edit_mode']=='multi']
    training.sort(key=lambda r:r['frame_index']);assert len(training)>5
    selected=training[:5]
    for a,b in zip(selected,selected[1:]):
        assert a['timestamp_us']<b['timestamp_us'] and a['camera']==b['camera']
    pictures=[image(r['paths']['input'],r['file_sha256']['input']) for r in selected]
    results=[]
    for checkpoint in ('official','trained3000'):
        runner=SequenceHarmonizer(checkpoint)
        if checkpoint=='official':
            actual,event=runner.predict_frame(frame)
            np.testing.assert_array_equal(np.asarray(actual),np.asarray(expected))
            results.append({'check':'formal_no_history_rgb_parity','id':fixed['id'],'max_pixel_error':0,'event':event})
        before={n:p._version for n,p in runner.model.named_parameters()}
        for count in (0,4):
            history=list(reversed(pictures[:4])) if count else []
            actual,event=runner.predict_frame(pictures[4],history)
            state=torch.cat([runner.tensor(p) for p in [pictures[4],*history]],dim=2)
            with torch.inference_mode():
                output=runner.model(state)
            expected_pixels=output[0,:,0].float().mul(.5).add(.5).clamp(0,1).mul(255).to(torch.uint8).permute(1,2,0).cpu().numpy()
            np.testing.assert_array_equal(np.asarray(actual),expected_pixels)
            actual.save(out/f'engineering_{checkpoint}_history{count}.png')
            results.append({'check':'native_forward_parity','checkpoint':checkpoint,'history':count,'max_pixel_error':0,'event':event})
        assert all(p._version==before[n] for n,p in runner.model.named_parameters())
        assert not any(p.requires_grad for p in runner.model.parameters())
        del runner;gc.collect();torch.cuda.empty_cache()
    result={'status':'passed','scope':'engineering parity only; no test policy selection',
        'training_scene':'scene-1081','source_manifest_sha256':sha(source),
        'sequence_runtime_sha256':sha(ROOT/'harmonizer_eval/sequence_runtime.py'),
        'preflight_sha256':sha(Path(__file__)),'results':results,
        'formal_reference_protocol_sha256':sha(RUN/'protocol.json')}
    save_json(out/'preflight.json',result);print('SEQUENCE_PREFLIGHT_PASSED',result,flush=True)


if __name__=='__main__':main()
