"""LPIPS official-forward/manual-backbone and I3D preprocessing parity gates."""
import hashlib
import importlib.util
import numpy as np
import torch
from torch.nn import functional as F
from torchvision.models import vgg16
from .common import ROOT, WORK, read_json, sha, save_json, image, lines
from .extension_metrics import VGG, CALIBRATION, I3D, EXT_WEIGHTS, LPIPSVGG, AuthorI3D, source_identity, verify_weights
from .statistics import fid

OUT=ROOT/'runs/shared_extensions_512x288_20261205'


@torch.inference_mode()
def manual_lpips(a,b,backbone,calibration,device):
    shift=torch.tensor([-.030,-.088,-.188],device=device)[None,:,None,None]
    scale=torch.tensor([.458,.448,.450],device=device)[None,:,None,None]
    def features(picture):
        x=torch.from_numpy(picture.copy()).permute(2,0,1)[None].to(device).float()/127.5-1
        x=(x-shift)/scale;out=[]
        for i,layer in enumerate(backbone):
            x=layer(x)
            if i in (3,8,15,22,29):out.append(x)
            if i==29:break
        return out
    left,right=features(a),features(b);total=torch.zeros((),device=device)
    for i,(x,y) in enumerate(zip(left,right)):
        x=x/(x.square().sum(1,keepdim=True).sqrt()+1e-10)
        y=y/(y.square().sum(1,keepdim=True).sqrt()+1e-10)
        weight=calibration[f'lin{i}.model.1.weight'].to(device)
        total += F.conv2d((x-y).square(),weight).mean()
    return float(total)


def main():
    OUT.mkdir(parents=True,exist_ok=True);verify_weights()
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    device='cuda';rng=np.random.default_rng(20261205)
    metric=LPIPSVGG(device)
    weights=torch.load(VGG,map_location='cpu',weights_only=True)
    backbone=vgg16(weights=None).features
    backbone.load_state_dict({k.removeprefix('features.'):v for k,v in weights.items() if k.startswith('features.')},strict=True)
    backbone.to(device).eval().requires_grad_(False);del weights
    calibration=torch.load(CALIBRATION,map_location='cpu',weights_only=True)
    samples=[(rng.integers(0,256,(48,64,3),dtype=np.uint8),rng.integers(0,256,(48,64,3),dtype=np.uint8),'synthetic')]
    manifest=ROOT/'runs/shared_long_512x288_20261205/methods/official_A0/scoring_manifest.jsonl'
    # Fixed engineering witnesses only; these pairs do not choose any method setting.
    witnesses=[]
    for row in lines(manifest)[:2]:
        a=np.asarray(image(row['paths']['input'],row['sha256']['input']));b=np.asarray(image(row['paths']['gt'],row['sha256']['gt']))
        samples.append((a,b,row['id']));witnesses.append({'id':row['id'],'input_sha256':row['sha256']['input'],'gt_sha256':row['sha256']['gt']})
    checks=[]
    for a,b,label in samples:
        actual=metric(a,b);manual=manual_lpips(a,b,backbone,calibration,device)
        repeated=metric(a,b);reverse=metric(b,a);self_value=metric(a,a)
        assert abs(actual-manual)<=5e-6 and abs(actual-repeated)<=1e-7 and abs(actual-reverse)<=1e-7 and abs(self_value)<=1e-8
        checks.append({'pair':label,'size_wh':[a.shape[1],a.shape[0]],'value':actual,'manual_max_abs':abs(actual-manual),'repeat_abs':abs(actual-repeated),'symmetry_abs':abs(actual-reverse),'identity_value':self_value})
    del metric,backbone;torch.cuda.empty_cache()
    model=AuthorI3D(device);frames=rng.integers(0,256,(16,32,48,3),dtype=np.uint8)
    actual=model(frames);repeat=model(frames)
    x=torch.from_numpy(frames.copy()).permute(3,0,1,2)[None].contiguous().to(device).float()
    normalized=(x/255*2-1).reshape(1,48,32,48)
    resized=F.interpolate(normalized,size=(224,224),mode='bilinear',align_corners=False).reshape(1,3,16,224,224)
    with torch.inference_mode(),torch.jit.optimized_execution(False):manual=model.model(resized,rescale=False,resize=False,return_features=True)[0].cpu().numpy()
    resize_error=float(np.max(np.abs(actual-manual)));repeat_error=float(np.max(np.abs(actual-repeat)))
    print('I3D_PREPROCESSING_WITNESS',resize_error,repeat_error,actual.shape,flush=True)
    assert resize_error<=1e-5 and repeat_error<=1e-6 and actual.shape==(400,)
    assert not (np.all(actual>=0) and abs(float(actual.sum())-1)<1e-5)
    legacy=WORK/'dh_scene/code/fvd_metrics.py'
    assert sha(legacy)=='0106b3729da94a8157eeb5fb5e81e74a49b1dab38ba59647f0ab15763f916b0d'
    spec=importlib.util.spec_from_file_location('legacy_fvd_numeric_reference',legacy);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    x=rng.normal(size=(12,400));y=rng.normal(size=(12,400))
    expected=module.frechet(x,y);value=float(fid(x,y[None],device='cpu')[0]);assert abs(value-expected)<=2e-5
    result={'status':'passed','scope':'Metric engineering parity only; no method choice. Official LPIPS forward reused; author TorchScript preprocessing checked, no independent TensorFlow runtime comparison.',
        'source_sha256':source_identity(),'preflight_code_sha256':sha(__file__),
        'weights':{str(p):h for p,h in EXT_WEIGHTS.items()},'torch':torch.__version__,'numpy':np.__version__,
        'lpips':{'package':'0.1.4','variant':'VGG v0.1 calibrated, nonspatial','checks':checks,'real_witnesses':witnesses,'manifest_sha256':sha(manifest)},
        'fvd':{'dimension':400,'frames':16,'pre_softmax':True,'manual_resize_max_abs':resize_error,'repeat_max_abs':repeat_error,
               'frechet_vs_legacy_svd_abs':abs(value-expected),'legacy_source_sha256':sha(legacy),'forward_code_sha256':model.forward_code_sha256,
               'script_optimized_execution':False,'reason':'Pin deterministic first/repeated numerical path; default-JIT engineering discrepancy retained separately.'}}
    save_json(OUT/'preflight.json',result);print('EXTENSION_METRICS_PARITY_PASSED',result['fvd'],flush=True)


if __name__=='__main__':main()
