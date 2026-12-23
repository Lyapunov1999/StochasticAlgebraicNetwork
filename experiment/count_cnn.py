"""Exact random sums for K (normal) and J (standardized Gamma)."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from cf_random_sum_cnn import cis
from .grouped_cnn import Generator as G, GroupBlock

FLOOR = 1e-6
PI = (.8525, .1175, .0200, .0100)
SHAPE = 2.


class ShiftedNB(nn.Module):
    first = True

    def __init__(self, conv):
        super().__init__()
        self.conv = conv

        def positive(value):
            return nn.Parameter(torch.full((conv.out_channels,), math.log(math.expm1(value-FLOOR))))

        self.raw_lambda = positive(3/16)
        self.raw_r = positive(45/83)

    def rates(self):
        return F.softplus(self.raw_lambda) + FLOOR, F.softplus(self.raw_r) + FLOOR

    def affine(self, x):
        return self.conv(x)

    def adjoint(self, u):
        return F.conv_transpose2d(u, self.conv.weight, groups=self.conv.groups)

    def activate_cf(self, z):
        lam, r = (p[None, :, None, None] for p in self.rates())
        return z * torch.exp(-r * torch.log1p((lam/r) * (1-z)))

    def counts(self, n):
        lam, r = self.rates()
        shape = r[None, :, None, None].expand(n, -1, 4, 4)
        intensity = torch._standard_gamma(shape) * (lam/r)[None, :, None, None]
        return 1 + torch.poisson(intensity)


class FourCounts(GroupBlock):
    def __init__(self, conv):
        nn.Module.__init__(self)
        self.conv = conv
        free = torch.tensor([math.log(p/PI[0]) for p in PI[1:]])
        self.logits = nn.Parameter(free.repeat(conv.groups, 1))

    def probability(self):
        return F.pad(self.logits, (1, 0)).softmax(-1)

    def activate_cf(self, z):
        a, b, c, d = self.probability().unbind(1)
        return z*(a + z*(b + z*(c + z*d)))

    @torch.no_grad()
    def sample_four(self, x):
        # Affine first: every selected independent row includes its own bias.
        y = self.affine(x)
        b, g = len(x)//4, self.conv.groups
        y = y.reshape(b, 4, g, -1, *y.shape[-2:])
        cdf = self.probability().cumsum(-1)[:, :3]
        u = torch.rand((b, g), device=x.device)
        extra = (u[..., None] >= cdf).sum(-1)
        h = y[:, 0]
        for i in (1, 2, 3):
            h = h + y[:, i] * (extra >= i)[..., None, None, None]
        return h.flatten(1, 2)


class Generator(G):
    sample_batch = 16

    def __init__(self, variant):
        if variant not in ("K", "J"):
            raise ValueError(variant)
        super().__init__(drop=0, extra=0)
        self.variant = variant
        # Reuse exactly G's initialized linear operators, without its gates.
        self.layers = nn.ModuleList([ShiftedNB(self.layers[0].conv),
                                     *(FourCounts(layer.conv) for layer in self.layers[1:])])

    def first_cf(self, u):
        if self.variant == "K":
            return super().first_cf(u)
        conv = self.layers[0].conv
        # x = u w s / sqrt(a). The log of the centered Gamma factor is
        # -a/2 log1p(x²) + i a (atan(x)-x); add both independent log factors.
        ws = conv.weight * self.log_sd.exp().reshape(128, 2, 4, 4)
        x = u[:, :, None] * (ws / math.sqrt(SHAPE))
        log_amp = (-SHAPE/2) * torch.log1p(x.square()).sum(2)
        phase = u * conv(self.mu[None]) + SHAPE * (x.atan()-x).sum(2)
        return cis(phase) * log_amp.exp()

    @torch.no_grad()
    def first_given(self, counts):
        conv = self.layers[0].conv
        sd = self.log_sd.exp()
        if self.variant == "K":
            mean = conv(self.mu[None])
            var = F.conv2d(sd.square()[None], conv.weight.square(), groups=conv.groups)
            return counts * mean + (counts * var).sqrt() * torch.randn_like(counts)
        # Shared N, fresh independent Gamma draws for both primitive channels.
        n = counts.repeat_interleave(2, dim=1)
        a = n * SHAPE
        v = n*self.mu + sd * (torch._standard_gamma(a)-a)/math.sqrt(SHAPE)
        return F.conv2d(v, conv.weight, groups=conv.groups) + counts*conv.bias[None, :, None, None]

    @torch.no_grad()
    def first_sample(self, n):
        return self.first_given(self.layers[0].counts(n))

    @torch.no_grad()
    def sample(self, n):
        parts = []
        for i in range(0, n, self.sample_batch):
            h = self.first_sample(64*min(self.sample_batch, n-i))
            for block in self.layers[1:]:
                h = block.sample_four(h)
            parts.append(self.rgb(h))
        return torch.cat(parts)
