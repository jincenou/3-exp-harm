"""The existing verified Harmonizer wrapper, explicit identity and single-frame IO."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from .vendor.pix2pix_turbo_harmonizer import Pix2Pix_Turbo
from .adapters import insert_adapters, LowRank

ROOT = Path(__file__).resolve().parent.parent / 'runs/scene_20261206'
CODE = Path(__file__).resolve().parent


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
    temporary.replace(path)


def sha(path):
    with Path(path).open('rb') as stream:
        digest = hashlib.sha256()
        while chunk := stream.read(8 << 20):
            digest.update(chunk)
        return digest.hexdigest()


def build(config=None, rank=None, seed=None, with_adapter=True):
    cfg = json.loads((CODE / 'configs/common.json').read_text()) if config is None else config
    if cfg['history_frames'] != 0 or cfg['diffusion_forward_calls'] != 1 or cfg['timestep'] != 250:
        raise ValueError('This experiment requires fixed-timestep single-frame single-step operation')
    if cfg['resolution'] != [576, 1024]:
        raise ValueError('Native training resolution is fixed at 1024x576')
    chosen_seed = cfg['seed'] if seed is None else seed
    torch.manual_seed(chosen_seed)
    if sha(cfg['checkpoint']) != cfg['checkpoint_sha256']:
        raise ValueError('Official checkpoint SHA256 changed')
    model = Pix2Pix_Turbo(pretrained_path=cfg['checkpoint'], timestep=cfg['timestep'],
                         use_sched=True, freeze_vae=True, batch_size=1, dtype=torch.bfloat16)
    model.set_eval()
    chosen_rank = cfg['rank'] if rank is None else rank
    modules = insert_adapters(model, chosen_rank, cfg['lora_alpha'], chosen_seed, cfg['layers'], cfg['routing_mode']) if with_adapter else {}
    allowed = {id(p) for module in modules.values() for key, p in module.named_parameters() if not key.startswith('base.')}
    if {id(p) for p in model.parameters() if p.requires_grad} != allowed:
        raise RuntimeError('Trainable parameters extend beyond adapters')
    return model, modules


def frozen_hash(model):
    digest = hashlib.sha256()
    adapter_ids = {id(p) for m in model.modules() if isinstance(m, LowRank) for key, p in m.named_parameters() if not key.startswith('base.')}
    for name, p in model.named_parameters():
        if id(p) not in adapter_ids:
            if p.requires_grad:
                raise RuntimeError(f'Unfrozen backbone parameter: {name}')
            # Remove wrapper nesting so identity also matches the unwrapped model.
            digest.update(name.replace('.layer2.base.', '.layer2.').encode())
            digest.update(p.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return digest.hexdigest()


def read_rows(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError(f'Empty manifest: {path}')
    ids = [row['pair_id'] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate manifest pair_id')
    return rows


class Pairs(torch.utils.data.Dataset):
    def __init__(self, manifest):
        self.rows = read_rows(manifest) if isinstance(manifest, (str, Path)) else manifest

    def __len__(self):
        return len(self.rows)

    @staticmethod
    def image(path):
        with Image.open(path) as im:
            rgb = im.convert('RGB').resize((1024, 576), Image.Resampling.LANCZOS)
            return torch.from_numpy(np.asarray(rgb, dtype=np.float32).copy()).permute(2, 0, 1) / 127.5 - 1

    def __getitem__(self, index):
        row = self.rows[index]
        source = row['input']
        target = row['gt']
        return {'source': self.image(source).unsqueeze(1), 'target': self.image(target),
                'pair_id': row['pair_id'], 'scene': row['scene'], 'log': row['log'],
                'camera': row['camera'], 'environment_index': row['environment_index']}
