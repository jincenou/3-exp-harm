"""FID InceptionV3 pool3 features using the 2015 TensorFlow-port weights.

The patched pooling matches the widely used pytorch-fid Inception variant.
The caller supplies a local, SHA-pinned state dict; no downloads occur.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import inception_v3
from torchvision.models.inception import InceptionA, InceptionC, InceptionE


class _FIDInceptionA(InceptionA):
    def forward(self, x):
        pool = self.branch_pool(F.avg_pool2d(x, 3, stride=1, padding=1, count_include_pad=False))
        branch5 = self.branch5x5_2(self.branch5x5_1(x))
        branch3 = self.branch3x3dbl_3(self.branch3x3dbl_2(self.branch3x3dbl_1(x)))
        return torch.cat((self.branch1x1(x), branch5, branch3, pool), dim=1)


class _FIDInceptionC(InceptionC):
    def forward(self, x):
        pool = self.branch_pool(F.avg_pool2d(x, 3, stride=1, padding=1, count_include_pad=False))
        branch7 = self.branch7x7_3(self.branch7x7_2(self.branch7x7_1(x)))
        branch7dbl = self.branch7x7dbl_5(self.branch7x7dbl_4(self.branch7x7dbl_3(
            self.branch7x7dbl_2(self.branch7x7dbl_1(x)))))
        return torch.cat((self.branch1x1(x), branch7, branch7dbl, pool), dim=1)


class _FIDInceptionE1(InceptionE):
    def forward(self, x):
        branch3 = self.branch3x3_1(x)
        branch3 = torch.cat((self.branch3x3_2a(branch3), self.branch3x3_2b(branch3)), 1)
        branch3dbl = self.branch3x3dbl_2(self.branch3x3dbl_1(x))
        branch3dbl = torch.cat((self.branch3x3dbl_3a(branch3dbl),
                                self.branch3x3dbl_3b(branch3dbl)), 1)
        pool = self.branch_pool(F.avg_pool2d(x, 3, stride=1, padding=1, count_include_pad=False))
        return torch.cat((self.branch1x1(x), branch3, branch3dbl, pool), 1)


class _FIDInceptionE2(_FIDInceptionE1):
    def forward(self, x):
        branch3 = self.branch3x3_1(x)
        branch3 = torch.cat((self.branch3x3_2a(branch3), self.branch3x3_2b(branch3)), 1)
        branch3dbl = self.branch3x3dbl_2(self.branch3x3dbl_1(x))
        branch3dbl = torch.cat((self.branch3x3dbl_3a(branch3dbl),
                                self.branch3x3dbl_3b(branch3dbl)), 1)
        pool = self.branch_pool(F.max_pool2d(x, 3, stride=1, padding=1))
        return torch.cat((self.branch1x1(x), branch3, branch3dbl, pool), 1)


class FIDPool3(nn.Module):
    def __init__(self, weights: dict[str, torch.Tensor]):
        super().__init__()
        net = inception_v3(weights=None, num_classes=1008, aux_logits=False, init_weights=False)
        net.Mixed_5b = _FIDInceptionA(192, pool_features=32)
        net.Mixed_5c = _FIDInceptionA(256, pool_features=64)
        net.Mixed_5d = _FIDInceptionA(288, pool_features=64)
        net.Mixed_6b = _FIDInceptionC(768, channels_7x7=128)
        net.Mixed_6c = _FIDInceptionC(768, channels_7x7=160)
        net.Mixed_6d = _FIDInceptionC(768, channels_7x7=160)
        net.Mixed_6e = _FIDInceptionC(768, channels_7x7=192)
        net.Mixed_7b = _FIDInceptionE1(1280)
        net.Mixed_7c = _FIDInceptionE2(2048)
        net.load_state_dict(weights, strict=True)
        self.blocks = nn.Sequential(
            nn.Sequential(net.Conv2d_1a_3x3, net.Conv2d_2a_3x3,
                          net.Conv2d_2b_3x3, nn.MaxPool2d(3, stride=2)),
            nn.Sequential(net.Conv2d_3b_1x1, net.Conv2d_4a_3x3,
                          nn.MaxPool2d(3, stride=2)),
            nn.Sequential(net.Mixed_5b, net.Mixed_5c, net.Mixed_5d,
                          net.Mixed_6a, net.Mixed_6b, net.Mixed_6c,
                          net.Mixed_6d, net.Mixed_6e),
            nn.Sequential(net.Mixed_7a, net.Mixed_7b, net.Mixed_7c,
                          nn.AdaptiveAvgPool2d((1, 1))),
        )
        self.eval().requires_grad_(False)

    def forward(self, rgb_0_1: torch.Tensor) -> torch.Tensor:
        if rgb_0_1.ndim != 4 or rgb_0_1.shape[1] != 3:
            raise ValueError("FID input must be [N,3,H,W]")
        x = F.interpolate(rgb_0_1, size=(299, 299), mode="bilinear", align_corners=False)
        x = 2 * x - 1
        return self.blocks(x).flatten(1)
