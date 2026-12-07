"""CPU-only inspection of training entry points and pretrained foundation assets."""
import hashlib
import inspect
import json
from pathlib import Path
import torch
from cosmos_predict2.pipelines.text2image import Text2ImagePipeline
from cosmos_predict2.tokenizers import tokenizer
from cosmos_predict2.configs.base.config_text2image import get_cosmos_predict2_text2image_pipeline

root=Path(__file__).resolve().parents[1]/'b_experiment'
root.joinpath('audit').mkdir(parents=True,exist_ok=True)
foundation=Path('/mnt/hlk/workspace/harmonizer_official_recipe_20261012/weights/cosmos/model.pt')
state=torch.load(foundation,map_location='cpu',weights_only=False,mmap=True)
cfg=get_cosmos_predict2_text2image_pipeline(model_size='0.6B',fast_tokenizer=False)
data={'torch':torch.__version__,'foundation_path':str(foundation),'foundation_bytes':foundation.stat().st_size,'foundation_sha256':hashlib.file_digest(foundation.open('rb'),'sha256').hexdigest(),'foundation_top_keys':list(state)[:30],'pipeline_config':str(cfg),'pipeline_source':inspect.getsourcefile(Text2ImagePipeline),'tokenizer_source':inspect.getsourcefile(tokenizer),'pipeline_methods':{name:inspect.getsource(getattr(Text2ImagePipeline,name)) for name in ['denoise','from_config']}}
path=root/'audit/runtime_training_inspection.json'
path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in data.items() if k not in ['pipeline_config','pipeline_methods']},indent=2))
print('pipeline methods saved',path)
for line in Path(inspect.getsourcefile(tokenizer)).read_text().splitlines():
    if any(x in line for x in ['@torch.no_grad','def encode(','def decode(','def train(']):print(line)
