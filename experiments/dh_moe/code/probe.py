import inspect
import json
from pathlib import Path
import torch
from pix2pix_turbo_harmonizer import Pix2Pix_Turbo

root=Path('/mnt/ojc/workplace2/dh_moe')
torch.set_num_threads(4)
model=Pix2Pix_Turbo(pretrained_path='/mnt/ojc/workplace2/diffusion_harmonizer/models/diffusion_harmonizer.pkl',
                    timestep=250,use_sched=True,freeze_vae=True,dtype=torch.bfloat16)
model.set_eval()
rows=[dict(name=n,type=type(m).__name__,shape=list(m.weight.shape)) for n,m in model.unet.dit.named_modules() if hasattr(m,'weight') and m.weight is not None and m.weight.ndim==2]
(root/'audit/modules.json').write_text(json.dumps(rows,indent=2))
print(rows[:24],flush=True)
print(inspect.getsource(type(model.unet.dit.blocks[4].mlp)),flush=True)
shapes={}
def capture(name,module,args,output):
    shapes[name]=dict(input=list(args[0].shape),output=list(output.shape))
from functools import partial
hooks=[m.register_forward_hook(partial(capture,n)) for n,m in model.unet.dit.named_modules() if 'blocks.4.' in n and hasattr(m,'weight') and m.weight is not None and m.weight.ndim==2]
with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
    output=model(torch.zeros(1,3,1,576,1024,device='cuda',dtype=torch.bfloat16))
print(shapes,flush=True)
(root/'audit/shapes.json').write_text(json.dumps(dict(shapes=shapes,output=list(output.shape),peak=torch.cuda.max_memory_allocated()),indent=2))
