"""G: one joint characteristic function per independent group, not per map."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from cf_random_sum_cnn import Generator as Prototype, RandomSumBlock, cis
from .model import product


class GroupBlock(nn.Module):
    first = False

    def __init__(self, inputs, outputs, groups, drop, extra):
        super().__init__()
        self.drop = drop
        self.conv = nn.Conv2d(inputs, outputs, 3, padding=1, groups=groups)
        with torch.no_grad():
            w = self.conv.weight
            w.copy_(.85 * F.normalize(w.flatten(1), dim=1).reshape_as(w))
            self.conv.bias.normal_(0, .025)
        self.logit = (nn.Parameter(torch.full((groups,), math.log(extra / (1-extra))))
                      if extra else None)

    def probability(self):
        if self.logit is None:
            return self.conv.bias.new_zeros(self.conv.groups)
        return self.logit.sigmoid()

    def affine(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))

    def adjoint(self, t):
        # Exactly sum_pool_2(conv_transpose(t)). For each axis and kernel
        # index k, input j receives t[2j+1-k] + t[2j+2-k] (zero extension).
        # Form overlapping sums first, then use the flipped, group-transposed
        # kernel at stride 2. This avoids materializing [M,896,32,32].
        g = self.conv.groups
        w = self.conv.weight.unflatten(0, (g, -1)).transpose(1, 2).flatten(0, 1)
        sums = F.avg_pool2d(t, 2, stride=1, padding=1, divisor_override=1)
        return F.conv2d(sums, w.flip(-1, -2), stride=2, groups=g)

    @torch.no_grad()
    def sample_pairs(self, x):
        y = self.affine(x).unflatten(1, (self.conv.groups, -1))
        a, b = y[::2], y[1::2]
        shape = (*a.shape[:2], 1, 1, 1)
        two = torch.rand(shape, device=x.device) < self.probability()[None, :, None, None, None]
        h = a + two * b
        if self.drop:
            h = h * (torch.rand(shape, device=x.device) >= self.drop)
        return h.flatten(1, 2)

    def activate_cf(self, z):
        p = self.probability()[None, :]
        return self.drop + (1-self.drop) * z * (1-p + p*z)


class Generator(Prototype):
    # Inherit the original 16n iid Gaussian sampler; only sample_pairs changes.
    def __init__(self, drop=.05, extra=.25):
        nn.Module.__init__(self)
        if not (0 <= drop < 1 and 0 <= extra < 1):
            raise ValueError("drop and extra must be in [0,1)")
        self.mu = nn.Parameter(torch.randn(256, 4, 4) * .18)
        self.log_sd = nn.Parameter(torch.full_like(self.mu, math.log(.12)))
        self.layers = nn.ModuleList([
            RandomSumBlock(128, True, drop, extra),
            GroupBlock(128, 896, 16, drop, extra),
            GroupBlock(896, 896, 8, drop, extra),
            GroupBlock(896, 96, 4, drop, extra),
        ])
        self.rgb = nn.Conv2d(96, 3, 3, padding=1)
        nn.init.normal_(self.rgb.weight, std=1/math.sqrt(96*9))
        nn.init.zeros_(self.rgb.bias)

    def first_cf(self, u):
        # Collapse only the two independent Gaussians before the first site gate.
        first = self.layers[0]
        mean = first.conv(self.mu[None])
        var = F.conv2d((2*self.log_sd).exp()[None], first.conv.weight.square(), groups=128)
        return cis(u * mean) * torch.exp(-.5 * u.square() * var)

    def cf(self, t):
        t = t.reshape(-1, 3, 32, 32)
        u = F.conv_transpose2d(t, self.rgb.weight, padding=1)
        first, *blocks = self.layers
        phases = []
        for block in reversed(blocks):
            conv = block.conv
            phase = (u.sum((2, 3)) * conv.bias).reshape(len(t), conv.groups, -1).sum(-1)
            phases.append(phase)
            u = block.adjoint(u)

        z = self.first_cf(u)
        h = product(first.activate_cf(z).flatten(2))
        # A factor now represents a whole child. Merge 8, then 2, then 2.
        for block, phase in zip(blocks, reversed(phases)):
            children = h.reshape(len(t), block.conv.groups, -1)
            h = block.activate_cf(product(children) * cis(phase))
        return product(h) * cis((t.sum((2, 3)) * self.rgb.bias).sum(1))

    @torch.no_grad()
    def readout(self):
        matrices = self.rgb.weight.detach().cpu().double().permute(0, 2, 3, 1).reshape(27, 96)
        return [dict(rank=int(torch.linalg.matrix_rank(m)), singular=torch.linalg.svdvals(m).tolist())
                for m in matrices.split(24, dim=1)]


def inventory(model):
    gaussian = model.mu.numel() + model.log_sd.numel()
    rows = []
    for level, block in zip(('4', '8', '16', '32', 'rgb'), [*model.layers, model.rgb]):
        conv = block if block is model.rgb else block.conv
        logits = 0 if block is model.rgb else block.logit.numel()
        weights = conv.weight.numel()
        bias = conv.bias.numel()
        rows.append(dict(layer=level, shape=list(conv.weight.shape), groups=conv.groups,
                         filters=conv.out_channels, kernels=conv.weight.size(0)*conv.weight.size(1),
                         fan_in_channels=conv.in_channels//conv.groups,
                         fan_out_channels=conv.out_channels//conv.groups, weights=weights,
                         bias=bias, logits=logits, total=weights+bias+logits))
    assert [r['weights'] for r in rows] == [256, 64512, 903168, 193536, 2592]
    assert [r['logits'] for r in rows] == [128, 16, 8, 4, 0]
    assert sum(r['bias'] for r in rows) == 2019 and gaussian == 8192
    spatial = sum(r['weights'] for r in rows if r['shape'][2:] == [3, 3])
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert spatial == 1163808 > 100*11379
    assert total == gaussian + sum(r['total'] for r in rows) == 1174431
    return dict(layers=rows, gaussian=gaussian, spatial=spatial, total=total, ratio=total/11379)
