"""Frozen, input-only condition representations with resumable sharded extraction."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader

ROOT = Path('/mnt/ojc/workplace2/dh_scene')
AUTHOR = ROOT/'vendor/daclip_source/universal-image-restoration'
WEIGHT_SHA = 'ea948854d4293f2d222ead043fd5b4090fba984c8e2db8656934d768dc4f8230'

def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()

def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    tmp.replace(path)

def rows_from(paths):
    rows = sum((list(map(json.loads, Path(path).read_text().splitlines())) for path in paths), [])
    assert len({r['id'] for r in rows}) == len(rows)
    return rows

def daclip_views(image):
    """One full-field square resize and five native-resolution 224-pixel crops."""
    image = image.convert('RGB')
    width, height = image.size
    if width < 224 or height < 224:
        raise ValueError(f'Native crop needs at least 224 pixels: {image.size}')
    boxes = [(0,0), (width-224,0), (0,height-224), (width-224,height-224), ((width-224)//2,(height-224)//2)]
    views = [image.resize((224,224), Image.Resampling.BICUBIC)] + [image.crop((x,y,x+224,y+224)) for x,y in boxes]
    data = np.stack([np.asarray(view, dtype=np.float32)/255.0 for view in views])
    tensor = torch.from_numpy(data).permute(0,3,1,2)
    mean = tensor.new_tensor((0.48145466,0.4578275,0.40821073))[None,:,None,None]
    std = tensor.new_tensor((0.26862954,0.26130258,0.27577711))[None,:,None,None]
    return (tensor-mean)/std

def harmonizer_image(image):
    data = np.asarray(image.convert('RGB').resize((1024,576),Image.Resampling.LANCZOS), dtype=np.float32).copy()
    return torch.from_numpy(data).permute(2,0,1).unsqueeze(1)/127.5-1

class Inputs(Dataset):
    def __init__(self, rows, backend):
        self.rows, self.backend = rows, backend
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(row['input']) as image:
            tensor = daclip_views(image) if self.backend == 'daclip' else harmonizer_image(image)
        return row['id'], tensor

class DAClipFeatures:
    def __init__(self, checkpoint, device):
        if sha(checkpoint) != WEIGHT_SHA:
            raise ValueError('DA-CLIP checkpoint does not match author LFS SHA256')
        sys.path.insert(0, str(AUTHOR))
        import open_clip
        if Path(open_clip.__file__).resolve().parent != (AUTHOR/'open_clip').resolve():
            raise RuntimeError('Expected the author DA-CLIP implementation')
        self.model = open_clip.create_model('daclip_ViT-B-32', device=device)
        # This author training checkpoint contains NumPy scalars. Its complete bytes
        # were checked against the official LFS SHA256 above before explicit loading.
        checkpoint_data = torch.load(checkpoint, map_location='cpu', weights_only=False)
        state = checkpoint_data['state_dict']
        if next(iter(state)).startswith('module.'):
            state = {name[7:]: value for name,value in state.items()}
        self.model.load_state_dict(state, strict=True)
        del checkpoint_data, state
        self.model.eval().requires_grad_(False)
        self.device = device
        self.verified = False
        self.equivalence = None
    @torch.inference_mode()
    def __call__(self, images):
        b, views = images.shape[:2]
        images = images.flatten(0,1).contiguous().to(self.device, non_blocking=True)
        # The author explicitly returns this controller output as degradation features.
        with torch.autocast('cuda',dtype=torch.float16):
            degradation, _ = self.model.visual_control(images, output_hiddens=True)
            if not self.verified:
                _, official = self.model.encode_image(images[:1], control=True)
                direct, _ = self.model.visual_control(images[:1], output_hiddens=True)
                error = float((official.float()-direct.float()).abs().max())
                if error != 0:
                    raise RuntimeError(f'Degradation branch equivalence failed: {error}')
                self.equivalence = {'official_vs_controller_max_abs':error, 'precision':'FP16 autocast / FP32 parameters', 'input_shape':list(images[:1].shape)}
                self.verified = True
        degradation = torch.nn.functional.normalize(degradation.float(), dim=-1).reshape(b,views,-1)
        local = degradation[:,1:]
        vector = torch.cat((degradation[:,0],local.mean(1),local.std(1,unbiased=False)),dim=-1)
        return vector

class FeatureReady(Exception):
    """Stop offline extraction immediately after obtaining the frozen prefix."""

class HarmonizerFeatures:
    def __init__(self, device):
        source = Path('/mnt/ojc/workplace2/dh_moe/code/pix2pix_turbo_harmonizer.py')
        spec = importlib.util.spec_from_file_location('scene_official_harmonizer',source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        torch.manual_seed(42)
        self.model = module.Pix2Pix_Turbo(pretrained_path='/mnt/ojc/workplace2/diffusion_harmonizer/models/diffusion_harmonizer.pkl',timestep=250,use_sched=True,freeze_vae=True,batch_size=1,dtype=torch.bfloat16)
        self.model.set_eval()
        self.model.requires_grad_(False)
        self.value = None
        self.stop = True
        self.count = 0
        self.device = device
        self.equivalence = None
        self.layer = self.model.unet.dit.blocks[4].mlp.layer2
        if self.layer.weight.shape != (1280,5120):
            raise RuntimeError('First adapter location has unexpected dimensions')
        self.handle = self.layer.register_forward_pre_hook(self.capture)
    def capture(self, module, arguments):
        h = arguments[0].detach().float().flatten(1,-2)
        self.value = torch.cat((h.mean(1),h.std(1,unbiased=False)),dim=-1)
        self.count += 1
        if self.stop:
            raise FeatureReady()
    @torch.inference_mode()
    def __call__(self, images):
        source = images.to(self.device, dtype=torch.bfloat16, non_blocking=True)
        self.value = None
        self.count = 0
        with torch.autocast('cuda',dtype=torch.bfloat16):
            try:
                self.model(source)
            except FeatureReady:
                pass
            if self.value is None or self.count != 1:
                raise RuntimeError('Missing or repeated frozen prefix feature capture')
            value = self.value.clone()
            if self.equivalence is None:
                self.stop = False
                self.count = 0
                self.model(source)
                self.stop = True
                error = float((self.value-value).abs().max())
                if error != 0 or self.count != 1:
                    raise RuntimeError('Full-forward and prefix extraction differ')
                self.equivalence = {'prefix_vs_full_forward_max_abs':error,'feature_location':'blocks.4.mlp.layer2 input','precision':'BF16 autocast','feature_dimensions':int(value.shape[-1])}
        return value

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend',choices=['daclip','harmonizer'],required=True)
    parser.add_argument('--manifests',nargs='+',required=True)
    parser.add_argument('--out',required=True)
    parser.add_argument('--checkpoint',default=str(ROOT/'models/daclip_ViT-B-32.pt'))
    parser.add_argument('--shard',type=int,default=0)
    parser.add_argument('--shards',type=int,default=1)
    parser.add_argument('--batch',type=int,default=8)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--limit',type=int,default=0)
    parser.add_argument('--allow-test',action='store_true')
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        raise ValueError('Invalid shard index')
    if not args.allow_test and any('test' in Path(p).stem for p in args.manifests):
        raise ValueError('Test extraction requires explicitly frozen routing selection')
    torch.set_num_threads(4)
    rows = rows_from(args.manifests)[args.shard::args.shards]
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        raise ValueError('Empty extraction shard')
    directory = Path(args.out)/f'shard_{args.shard:02d}'
    directory.mkdir(parents=True,exist_ok=True)
    identity = {'backend':args.backend,'manifests':{str(p):sha(p) for p in args.manifests},'shard':args.shard,'shards':args.shards,'limit':args.limit,'image_batch':args.batch,'canonical_view_layout':'contiguous NCHW','weight_dtype':'float32','encoder_autocast':'float16' if args.backend=='daclip' else 'bfloat16','code_sha256':sha(__file__),'ids_sha256':hashlib.sha256('\n'.join(r['id'] for r in rows).encode()).hexdigest()}
    lock = directory/'identity.json'
    if lock.exists() and json.loads(lock.read_text()) != identity:
        raise RuntimeError('Feature shard identity changed; use a new output directory')
    save_json(lock,identity)
    done = set()
    for file in sorted(directory.glob('chunk_*.npz')):
        with np.load(file,allow_pickle=False) as saved:
            if not np.isfinite(saved['features']).all():
                raise RuntimeError(f'Non-finite persisted features: {file}')
            done.update(saved['ids'].tolist())
    remaining = [r for r in rows if r['id'] not in done]
    if not remaining:
        print(json.dumps({'status':'already_complete','rows':len(rows)}),flush=True)
        return
    device = torch.device('cuda:0')
    encoder = DAClipFeatures(args.checkpoint,device) if args.backend == 'daclip' else HarmonizerFeatures(device)
    loader = DataLoader(Inputs(remaining,args.backend),batch_size=args.batch,num_workers=args.workers,pin_memory=True,shuffle=False,persistent_workers=args.workers>0)
    started = time.monotonic()
    count = len(done)
    chunk = len(list(directory.glob('chunk_*.npz')))
    torch.cuda.reset_peak_memory_stats()
    for ids, images in loader:
        features = encoder(images).float().cpu().numpy()
        if not np.isfinite(features).all():
            raise RuntimeError('Non-finite input features')
        path = directory/f'chunk_{chunk:06d}.npz'
        temporary = path.with_suffix('.part')
        with temporary.open('wb') as handle:
            np.savez(handle,ids=np.asarray(ids),features=features)
        temporary.replace(path)
        count += len(ids)
        chunk += 1
        if chunk % 20 == 0 or count == len(rows):
            status = {'status':'complete' if count==len(rows) else 'running','rows':count,'total':len(rows),'seconds':time.monotonic()-started,'feature_dimensions':int(features.shape[-1]),'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'equivalence':encoder.equivalence}
            save_json(directory/'status.json',status)
            print(json.dumps(status),flush=True)
    receipt = dict(identity,status='passed',rows=count,dimensions=int(features.shape[-1]),seconds=time.monotonic()-started,peak_allocated_bytes=torch.cuda.max_memory_allocated(),equivalence=encoder.equivalence,weight_sha256=WEIGHT_SHA if args.backend=='daclip' else sha('/mnt/ojc/workplace2/diffusion_harmonizer/models/diffusion_harmonizer.pkl'))
    save_json(directory/'receipt.json',receipt)

if __name__ == '__main__':
    main()
