"""Original SHA-pinned FID and local DINO ViT-B/8 key self-similarity."""
import importlib.util
import sys
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from torch.nn import functional as F
from .common import ROOT, FID_WEIGHTS, DINO_WEIGHTS, WH
from .fid_inception import FIDPool3


def import_file(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Metrics:
    def __init__(self, dino=True, device='cuda'):
        self.device = device
        self.fid = FIDPool3(torch.load(FID_WEIGHTS, map_location='cpu', weights_only=True)).to(device).eval()
        if dino:
            displaced = {n:sys.modules.pop(n,None) for n in ('utils','vision_transformer')}
            try:
                self.backbone = torch.hub.load(str(ROOT/'vendor/dino'), 'dino_vitb8', source='local', pretrained=False)
            finally:
                for name, previous in displaced.items():
                    sys.modules.pop(name,None)
                    if previous is not None:
                        sys.modules[name] = previous
            self.backbone.load_state_dict(torch.load(DINO_WEIGHTS,map_location='cpu',weights_only=True),strict=True)
            self.backbone.to(device).eval().requires_grad_(False)
            self.transform = transforms.Compose([
                transforms.Resize(224,max_size=640), transforms.ToTensor(),
                transforms.Normalize((.485,.456,.406),(.229,.224,.225))])
            self.qkv = []
            self.hook = self.backbone.blocks[-1].attn.qkv.register_forward_hook(lambda m,a,o:self.qkv.append(o))

    def rgb(self, array):
        return torch.from_numpy(array.copy()).to(self.device).permute(0,3,1,2).float().div_(255)

    @torch.inference_mode()
    def features(self, pictures):
        # Identical image resize before stacking: no crop padding or TF resize substitution.
        frames = torch.cat([F.interpolate(self.rgb(np.asarray(p)[None]),size=(299,299),
                         mode='bilinear',align_corners=False) for p in pictures])
        return self.fid(frames).float().cpu().numpy()

    def maps(self, batch):
        self.qkv.clear()
        self.backbone(batch)
        (qkv,) = self.qkv
        n,t,f = qkv.shape
        assert f == 2304
        keys = qkv.reshape(n,t,3,768)[:,:,1].contiguous()
        norms = keys.norm(dim=2,keepdim=True)
        result = (keys @ keys.transpose(1,2)) / (norms @ norms.transpose(1,2)).clamp_min(1e-8)
        self.qkv.clear()
        return result

    @torch.inference_mode()
    def distances(self, pictures, box, parity=False):
        batch = torch.stack([self.transform(p.crop(box)) for p in pictures]).to(self.device)
        maps = self.maps(batch)
        if parity:
            original = import_file(ROOT/'src/utils/dino_struct.py','original_dino_structure')
            ex = original.VitExtractor.__new__(original.VitExtractor)
            ex.model,ex.model_name=self.backbone,'dino_vitb8'
            ex.hook_handlers,ex.layers_dict,ex.outputs_dict=[],{},{}
            ex._init_hooks_data()
            for i in (0,2):
                ref=ex.get_keys_self_sim_from_input(batch[i:i+1],layer_num=11)[0]
                torch.testing.assert_close(maps[i],ref,atol=2.5e-5,rtol=2.5e-5)
            self.qkv.clear()
        camera=(maps[1:]-maps[0]).square().mean((1,2))
        source=(maps[2:]-maps[1]).square().mean((1,2))
        # Rows input,t150,...,t400; columns camera_gt, composite_input.
        scores=torch.stack((camera,torch.cat((source.new_zeros(1),source))),dim=1)
        return scores.cpu().numpy()


def box_alpha(box):
    x0,y0,x1,y1=box
    x=np.arange(WH[0],dtype=np.float32)+.5
    y=np.arange(WH[1],dtype=np.float32)+.5
    dx=np.minimum(np.where(x0>0,x-x0,np.inf),np.where(x1<WH[0],x1-x,np.inf))
    dy=np.minimum(np.where(y0>0,y-y0,np.inf),np.where(y1<WH[1],y1-y,np.inf))
    width=min(4,max(1,min(x1-x0,y1-y0)/4))
    a=np.clip(np.minimum(dx[None,:],dy[:,None])/width,0,1)
    return Image.fromarray(np.rint(255*a*a*(3-2*a)).astype(np.uint8))
