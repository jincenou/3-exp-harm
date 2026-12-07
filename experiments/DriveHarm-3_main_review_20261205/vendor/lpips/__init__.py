"""Inference-only entry for LPIPS 0.1.4; see LICENSE and PROVENANCE.json.

The upstream normalize_tensor function is unchanged. The Trainer import is
omitted because evaluation does not use training or SciPy image utilities.
"""
import torch


def normalize_tensor(in_feat, eps=1e-10):
    norm_factor = torch.sqrt(torch.sum(in_feat**2, dim=1, keepdim=True))
    return in_feat / (norm_factor + eps)


from .lpips import LPIPS
