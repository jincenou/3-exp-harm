"""Existing frozen B1/B2/B3 adapters on the exact official 512x288 backbone."""
import torch
from .common import ROOT, WORK, read_json, sha
from .sequence_runtime import SequenceHarmonizer
from vendor.existing_moe.experts import insert_experts, load_adapter
from vendor.existing_moe.adapter_autocast import scope_adapter_autocast

REGISTRY = WORK / 'dh_unified_eval/configs/existing_adapters_v2.json'


class ExistingMoE(SequenceHarmonizer):
    def __init__(self, method):
        assert method in ('B1','B2','B3')
        self.method = method
        registration = read_json(REGISTRY)['methods']['moe_'+method]
        assert registration['base'] == 'official_temporal_checkpoint' and registration['history_frames'] == 0
        for path, expected in registration['source_hashes'].items():
            assert sha(path) == expected, path
        for name, entry in read_json(ROOT/'vendor/existing_moe/PROVENANCE.json').items():
            assert sha(ROOT/'vendor/existing_moe'/name) == entry['sha256']
            assert sha(entry['source']) == entry['sha256']
        super().__init__('official')
        path = registration['checkpoints'][0]
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        assert checkpoint['method'] == method and checkpoint['step'] == 1500
        self.adapters = insert_experts(self.model, method)
        assert all(torch.isfinite(value).all() for value in checkpoint['adapter'].values())
        load_adapter(self.model, checkpoint['adapter'])
        self.adapter_parameters = list(checkpoint['adapter'])
        actual = dict(self.model.named_parameters())
        for name,value in checkpoint['adapter'].items():
            assert actual[name].dtype == torch.float32
            torch.testing.assert_close(actual[name].detach().cpu(),value,atol=0,rtol=0)
        scope_adapter_autocast(self.adapters)
        self.model.eval().requires_grad_(False)
        assert not any(p.requires_grad for p in self.model.parameters())
        self.registration = registration

    def enable_adapters(self, enabled):
        for adapter in self.adapters.values():
            adapter.enabled = bool(enabled)

    def predict_frame(self, current, history=(), timestep=250):
        assert not history and timestep == 250
        picture,event = super().predict_frame(current, (), timestep)
        event.update(adapter_method=self.method, adapter_autocast='BF16 scoped to original adapter forwards',
                     adapter_master_parameters='FP32', mean_gate=False)
        return picture,event
