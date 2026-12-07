"""Input-only centroid choice shared by all four adapter layers in one DiT."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from adapters import LowRank, set_route
from features import DAClipFeatures, daclip_views, sha


class ImageRouter:
    def __init__(self, metadata_path, model, num_experts, permuted=False):
        metadata_path = Path(metadata_path)
        self.metadata = json.loads(metadata_path.read_text())
        self.model = model
        self.permuted = bool(permuted)
        self.last_index = None
        self.last_condition = None
        self.last_features = None
        arrays_path = metadata_path.with_suffix('.npz')
        if 'router_sha256' in self.metadata and sha(arrays_path) != self.metadata['router_sha256']:
            raise ValueError('Centroid/transform identity differs from frozen router')
        with np.load(arrays_path, allow_pickle=False) as arrays:
            required = {'mean', 'scale', 'components', 'centers'}
            if not required.issubset(arrays.files):
                raise ValueError('Frozen routing transform is incomplete')
            self.mean, self.scale, self.components, self.centers = (
                torch.from_numpy(arrays[key].astype(np.float32)).cuda() for key in ('mean', 'scale', 'components', 'centers'))
        if self.centers.shape[0] != num_experts or self.components.shape != (self.centers.shape[1], self.mean.numel()):
            raise ValueError('Router and expert bank dimensions differ')
        if self.scale.shape != self.mean.shape or (self.scale <= 0).any():
            raise ValueError('Invalid feature normalization')
        if not all(torch.isfinite(tensor).all() for tensor in (self.mean, self.scale, self.components, self.centers)):
            raise ValueError('Nonfinite routing parameters')
        self.backend = self.metadata['backend']
        self.extractor = None
        self.handle = None
        if self.backend == 'daclip':
            self.extractor = DAClipFeatures(Path('/mnt/ojc/workplace2/dh_scene/models/daclip_ViT-B-32.pt'), torch.device('cuda'))
        elif self.backend == 'harmonizer':
            first = model.unet.dit.blocks[4].mlp.layer2
            if not isinstance(first, LowRank):
                raise ValueError('Live routing requires the real first LoRA location')
            self.handle = first.register_forward_pre_hook(self._capture)
        else:
            raise ValueError(f'Unsupported audited representation: {self.backend}')

    def _choose(self, features):
        if features.shape != (1, self.mean.numel()):
            raise ValueError('Live image routing uses batch one and the frozen feature dimension')
        with torch.autocast('cuda', enabled=False):
            features = features.float()
            projected = ((features - self.mean) / self.scale) @ self.components.T
            distance = (projected[:, None] - self.centers[None]).square().sum(-1)
            group = int(distance.argmin(-1).item())
        self.last_condition = group
        self.last_index = (group + 1) % len(self.centers) if self.permuted else group
        self.last_features = features.detach()
        set_route(self.model, index=self.last_index)

    def _capture(self, module, arguments):
        if self.last_index is not None:
            raise RuntimeError('Expected exactly one pre-adapter selection per input')
        feature = arguments[0].detach().float().flatten(1, -2)
        pooled = torch.cat((feature.mean(1), feature.std(1, unbiased=False)), dim=-1)
        self._choose(pooled)

    def prepare(self, input_path):
        self.last_index = None
        self.last_condition = None
        self.last_features = None
        if self.backend == 'daclip':
            with Image.open(input_path) as image:
                views = daclip_views(image)[None]
            self._choose(self.extractor(views))

    def close(self):
        if self.handle is not None:
            self.handle.remove()
