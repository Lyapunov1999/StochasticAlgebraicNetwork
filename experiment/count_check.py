"""Independent count-law, raw sampler and derivative checks.

python -m experiment.count_check [--variant K]
python -m experiment.count_check path/to/last.pt [another.pt ...]
"""
import argparse
import json
from pathlib import Path

import torch

from cf_random_sum_cnn import cis, ecf
from .grouped_check import adjoints, derivatives, directions, identities
from .grouped_cnn import Generator as Original
from .sample import read_model
from .train import setup


@torch.no_grad()
def initialized(variant):
    torch.manual_seed(17)
    g = Original()
    if variant == "G":
        model = g
    else:
        from .count_cnn import Generator
        torch.manual_seed(17)
        model = Generator(variant)
    rgb = json.loads(Path("runs/G/config.json").read_text())["rgb_init"]
    for m in (g, model):
        m.rgb.bias.copy_(torch.tensor(rgb))
    shared = [k for k in g.state_dict() if not k.endswith(".logit")]
    for key in shared:
        assert torch.equal(g.state_dict()[key], model.state_dict()[key]), key
    assert sum(p.numel() for p in model.parameters() if p.shape[-2:] == (3, 3)) == 1_163_808
    expected = 1_174_431 if variant == "G" else 1_174_431 - 156 + 256 + 28*3
    assert sum(p.numel() for p in model.parameters()) == expected
    if variant != "G":
        first, *upper = model.layers
        lam, r = first.rates()
        torch.testing.assert_close(lam, torch.full_like(lam, 3/16))
        torch.testing.assert_close(r, torch.full_like(r, 45/83))
        torch.testing.assert_close((1+lam).square()+lam+lam.square()/r, torch.full_like(lam, 1.6625))
        for block in upper:
            p = block.probability()
            torch.testing.assert_close(p, p.new_tensor([.8525, .1175, .02, .01]).expand_as(p))
            n = p.new_tensor([1, 2, 3, 4])
            torch.testing.assert_close(p@n, torch.full_like(p[:, 0], 1.1875))
            torch.testing.assert_close(p@n.square(), torch.full_like(p[:, 0], 1.6625))
    return model.cuda().eval(), dict(params=expected, identical_to_G=shared)


@torch.no_grad()
def heterogeneous(m):
    first, *upper = m.layers
    first.raw_lambda.uniform_(-2.2, -.2)
    first.raw_r.uniform_(-1.2, 1.)
    for block in upper:
        block.logits.uniform_(-1.8, .2)
    for block in m.layers:
        b = block.conv.bias
        b.copy_(torch.linspace(-.047, .047, len(b), device=b.device))
        assert b.count_nonzero() == len(b)
    m.rgb.bias.copy_(m.mu.new_tensor([.08, -.12, -.27]))
    m.log_sd.uniform_(-2.5, -1.3)


@torch.no_grad()
def count_laws(m):
    # A long finite reference is used *only in this test*. Its omitted probability
    # is checked explicitly; the analytic model never truncates the NB law.
    first, *upper = m.layers
    lam, r = [v.flatten() for v in first.rates()]
    assert lam.shape == r.shape == (128,) and (lam > 0).all() and (r > 0).all()
    n = torch.arange(256, device=lam.device, dtype=lam.dtype)[:, None]
    mass = ((n+r).lgamma() - (n+1).lgamma() - r.lgamma()
            + r*(r/(r+lam)).log() + n*(lam/(r+lam)).log()).exp()
    norm_error = float((mass.sum(0)-1).abs().max())
    assert norm_error < 1e-12
    z = cis(torch.linspace(-3, 3, 9, device=lam.device, dtype=lam.dtype))[:, None]
    ref = (z**(n.T+1)) @ mass.to(z.dtype)
    out = first.activate_cf(z[:, :, None, None].expand(-1, 128, 1, 1))[:, :, 0, 0]
    torch.testing.assert_close(out, ref, atol=2e-12, rtol=2e-12)
    errors = [float((out-ref).abs().max())]
    for block, groups in zip(upper, (16, 8, 4)):
        p = block.probability()
        assert p.shape == (groups, 4) and (p > 0).all()
        torch.testing.assert_close(p.sum(-1), torch.ones_like(p[:, 0]))
        ref = (z**(n[:4].T+1)) @ p.T.to(z.dtype)
        out = block.activate_cf(z.expand(-1, groups))
        torch.testing.assert_close(out, ref, atol=2e-12, rtol=2e-12)
        errors.append(float((out-ref).abs().max()))
    return dict(nb_normalization_error=norm_error, pgf_errors=errors)


@torch.no_grad()
def mask_replay(m):
    """Independently form each masked sum from a stack of four complete copies."""
    counts = []
    batch = 16
    for side, block in zip((4, 8, 16), list(m.layers)[1:]):
        groups = block.conv.groups
        x = torch.randn(4*batch, block.conv.in_channels, side, side, device="cuda")
        y = block.affine(x).unflatten(0, (batch, 4)).unflatten(2, (groups, -1))
        with torch.random.fork_rng(devices=[0]):
            u = torch.rand(batch, groups, device=x.device)
            n = 1 + (u[..., None] >= block.probability().cumsum(-1)[:, :3]).sum(-1)
        assert n.min() < n.max()
        expected = sum(y[:, j] * (n > j)[..., None, None, None] for j in range(4))
        torch.testing.assert_close(block.sample_four(x), expected.flatten(1, 2), atol=3e-6, rtol=1e-5)
        counts.append(n.flatten().bincount(minlength=5)[1:].tolist())
    return counts


@torch.no_grad()
def site_counts(m):
    # With all weights zero and bias one the first output is exactly N.
    first = m.layers[0]
    w, b = first.conv.weight, first.conv.bias
    saved = w.clone(), b.clone()
    w.zero_()
    b.fill_(1.)
    n = m.first_sample(4096)
    w.copy_(saved[0])
    b.copy_(saved[1])
    assert n.shape == (4096, 128, 4, 4) and n.min() >= 1 and torch.equal(n, n.round())
    lam, r = [v.flatten() for v in first.rates()]
    variance = lam + lam.square()/r
    z = (n.mean((0, 2, 3)) - 1 - lam) / (variance/(len(n)*16)).sqrt()
    assert z.abs().max() < 6
    centered = (n-1-lam[None, :, None, None])/variance.sqrt()[None, :, None, None]
    # Adjacent samples, channels and spatial locations should not share N.
    cors = [float((centered*centered.roll(1, dim)).mean()) for dim in range(4)]
    assert max(map(abs, cors)) < .01
    return dict(max_mean_z=float(z.abs().max()), adjacent_correlations=cors)


@torch.no_grad()
def closed_sums(m, variant):
    """Compare two independent samplers to the exact conditional CF at each site."""
    rows = 2048
    first = m.layers[0].conv
    n = m.mu.new_tensor([1., 2., 3., 6.]).expand(128, 4, 4)
    direct = m.first_given(n.expand(rows, -1, -1, -1).contiguous())
    explicit = torch.zeros_like(direct)
    for copy in range(6):
        z = m.mu.new_empty((rows, *m.mu.shape))
        if variant == "K":
            z.normal_()
        else:
            # Independent Gamma(2,1) from two exponentials, no Gamma sampler.
            z.exponential_().add_(torch.empty_like(z).exponential_()).sub_(2).div_(2**.5)
        explicit.add_(first(m.mu + m.log_sd.exp()*z) * (n > copy))
    u = 8/n.sqrt()
    v = u.repeat_interleave(2, 0) * first.weight.reshape(-1, 1, 1)
    a = v*m.log_sd.exp()
    if variant == "K":
        base = cis(v*m.mu)*(-.5*a.square()).exp()
    else:
        base = cis(v*m.mu-a*2**.5)/(1-1j*a/2**.5).square()
    single = base[::2]*base[1::2]*cis(u*first.bias[:, None, None])
    torch.testing.assert_close(m.first_cf(u[None])[0], single, atol=3e-6, rtol=3e-6)
    expected = single**n
    theory = float(((1-expected.abs().square()).mean()/rows).sqrt())
    x, y = (cis(h*u).mean(0) for h in (direct, explicit))
    def rmse(a, b):
        return float((a-b).abs().square().mean().sqrt())
    errors = [rmse(x, expected), rmse(y, expected), rmse(x, y)]
    assert max(errors[:2]) < 1.5*theory and errors[2] < 1.5*2**.5*theory, errors
    return dict(rows=rows, counts=[1, 2, 3, 6], closed_rmse=errors[0], explicit_rmse=errors[1],
                pair_rmse=errors[2], single_noise=theory, pair_noise=2**.5*theory)


@torch.no_grad()
def sampling(m, variant):
    probes = directions()
    t = torch.cat(list(probes.values())).cuda()
    phi = torch.cat([m.cf(part) for part in t.split(64)])
    assert phi.abs().max() <= 1.0001
    n, batch = 8192, 64 if variant == "G" else 16
    empirical = torch.zeros_like(phi, dtype=torch.complex128)
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(817)
        for _ in range(n//batch):
            raw = m.sample(batch)
            assert raw.shape == (batch, 3, 32, 32)
            empirical += ecf(raw, t)*(batch/n)
    errors = {}
    for name, analytic, observed in zip(probes, phi.chunk(4), empirical.chunk(4)):
        error = float((analytic-observed).abs().square().mean().sqrt())
        theory = float(((1-analytic.abs().square()).clamp_min(0).mean()/n).sqrt())
        errors[name] = dict(rmse=error, expected_rms=theory, ratio=error/theory)
        assert error < 3*theory, (name, errors[name])
    return dict(n=n, batch=batch, seed=817, frequencies_per_family=len(t)//4, errors=errors)


def checks(variant):
    m, result = initialized(variant)
    result["initial_raw"] = sampling(m, variant)
    if variant != "G":
        heterogeneous(m)
        result.update(mask_histograms=mask_replay(m), counts=site_counts(m),
                      conditional=closed_sums(m, variant))
        m.double()
        result.update(count_laws=count_laws(m), adjoints=adjoints(m), identities=identities(m),
                      derivatives=derivatives(m))
    return result


def checkpoint(path):
    model, state = read_model(path)
    variant = state["config"]["variant"]
    assert variant in ("G", "K", "J")
    return dict(variant=variant, step=state["step"], raw=sampling(model, variant))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("G", "K", "J"))
    parser.add_argument("checkpoints", nargs="*", type=Path)
    args = parser.parse_args()
    setup()
    if args.checkpoints:
        results = {str(p): checkpoint(p) for p in args.checkpoints}
    else:
        results = {v: checks(v) for v in ([args.variant] if args.variant else ("G", "K", "J"))}
    print(json.dumps(results, indent=2, allow_nan=False), flush=True)
