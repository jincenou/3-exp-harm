import json
import time
import numpy as np
import torch
from .common import *
from .runtime import SingleStepHarmonizer
from .metrics import Metrics, import_file


def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    identity={}
    for p,h in EXPECTED.items():
        actual=sha(p);assert actual==h,(str(p),actual)
        identity[str(p)]={'sha256':actual,'bytes':p.stat().st_size}
    save_json(RUN/'audit/weights.json',identity)
    runner=SingleStepHarmonizer()
    metrics=Metrics()
    rows=lines(RUN/'manifests/records.jsonl')
    # Test narrow/edge asset, regular paired input and no-asset input without using test outcomes for selection.
    selected=[next(r for r in rows if r['experiment']=='A' and r['split']=='val')]
    assets=[r for r in rows if r['experiment']=='B' and r['split']=='val' and r['asset_pair_valid']]
    selected += [assets[0], min(assets,key=lambda r:(r['box'][2]-r['box'][0])*(r['box'][3]-r['box'][1]))]
    old=import_file(ROOT/'vendor/pytorch-fid/src/pytorch_fid/inception.py','reference_pytorch_fid')
    old.load_state_dict_from_url=lambda *a,**k:torch.load(FID_WEIGHTS,map_location='cpu',weights_only=True)
    reference=old.InceptionV3().cuda().eval().requires_grad_(False)
    results=[]
    with torch.inference_mode():
        for row in selected:
            src=image(row['paths']['input'],row['sha256']['input'])
            gt=image(row['paths']['gt'],row['sha256']['gt'])
            started=time.monotonic();pred,events=runner.predict(src)
            torch.cuda.synchronize();infer_seconds=time.monotonic()-started
            pics=[gt,src,*pred]
            features=metrics.features(pics)
            pixels=metrics.rgb(np.stack([np.asarray(p) for p in pics]))
            direct=reference(pixels)[0].flatten(1).cpu().numpy()
            np.testing.assert_allclose(features,direct,atol=2e-5,rtol=2e-5)
            singles=np.concatenate([metrics.features([p]) for p in pics])
            np.testing.assert_allclose(features,singles,atol=2e-5,rtol=2e-5)
            dino_seconds=0;distance=None
            if row['box']:
                started=time.monotonic()
                distance=metrics.distances(pics,row['box'],parity=True)
                dino_seconds=time.monotonic()-started
                crops=[p.crop(row['box']) for p in pics]
                cropfeat=metrics.features(crops)
                directcrop=np.concatenate([metrics.fid(metrics.rgb(np.asarray(p)[None])).cpu().numpy() for p in crops])
                np.testing.assert_allclose(cropfeat,directcrop,atol=3e-5,rtol=3e-5)
            # Adapter against actual wrapper forward, for all six conditions (same model/weights/source).
            pixel_max=[]
            for t,p in zip(GRID,pred):
                runner.model.timesteps.fill_(t)
                raw=runner.model(runner.tensor(src))[0,:,0].float().mul(.5).add(.5).clamp(0,1)
                rgb=raw.mul(255).to(torch.uint8).permute(1,2,0).cpu().numpy()
                delta=np.abs(rgb.astype(int)-np.asarray(p).astype(int)).max()
                assert delta==0,(t,delta)
                pixel_max.append(int(delta))
            results.append({'id':row['id'],'events':events,'infer_six_seconds':infer_seconds,
                            'dino_seconds':dino_seconds,'fid_reference_max_abs':float(np.abs(features-direct).max()),
                            'fid_batch_max_abs':float(np.abs(features-singles).max()),
                            'wrapper_pixel_max_abs':pixel_max,'dino':distance.tolist() if distance is not None else None})
            print('PREFLIGHT_SAMPLE',json.dumps(results[-1]),flush=True)
    save_json(RUN/'audit/parity_report.json',{'status':'passed_local_reference_checks',
        'results':results,'source_identity':source_identity(),
        'peer_fixture_parity':'unavailable: no peer PNG/features delivered; do not claim reproduction of their absolute scores',
        'fid_original_source_sha256':sha(ROOT/'harmonizer_eval/fid_inception.py'),
        'dino_original_structure_sha256':sha(ROOT/'src/utils/dino_struct.py')})
    print('PREFLIGHT_COMPLETE',flush=True)


if __name__=='__main__':main()
