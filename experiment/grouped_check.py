"""G: independent algebra and raw sampling checks, before and after training.

python -m experiment.grouped_check
python -m experiment.grouped_check runs/G/best.pt runs/G/last.pt
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from cf_random_sum_cnn import Generator as Original, cis, ecf, generator
from .grouped_cnn import Generator
from .model import product
from .train import Step, load, norm, setup


def zero_products():
    # Derivatives of Re(prod z) are conjugated leave-one-out products,
    # including the nonzero derivative at a single zero and none at two.
    for n in (2, 4, 8, 16):
        z = torch.randn(3, n, device="cuda", dtype=torch.complex128)
        z[1, n // 2] = 0
        z[2, [0, -1]] = 0
        z.requires_grad_()
        result = product(z)
        grad, = torch.autograd.grad(result.real.sum(), z)
        ref = torch.stack([torch.cat((z[:, :j], z[:, j+1:]), 1).prod(1)
                           for j in range(n)], 1)
        torch.testing.assert_close(result, z.prod(1))
        torch.testing.assert_close(grad, ref.conj())


@torch.no_grad()
def initialize():
    torch.manual_seed(17)
    model = Generator()
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 1_174_431
    torch.manual_seed(17)
    a = Original()
    for u, v in zip((model.mu, model.log_sd, *model.layers[0].parameters()),
                    (a.mu, a.log_sd, *a.layers[0].parameters()), strict=True):
        assert torch.equal(u, v)
    # Avoid exchangeable channels, identical probabilities and zero phases.
    for layer, g in zip(model.layers, (128, 16, 8, 4), strict=True):
        w = layer.conv.weight
        torch.testing.assert_close(w.flatten(1).norm(dim=1), torch.full((len(w),), .85))
        assert layer.logit.shape == (g,) and layer.drop == .05
        torch.testing.assert_close(layer.probability(), torch.full((g,), .25))
        layer.logit.copy_(torch.linspace(-2.5, .6, g))
        layer.conv.bias.copy_(torch.linspace(-.047, .047, len(w)))
        assert layer.conv.bias.count_nonzero() == len(w)
    model.rgb.bias.copy_(torch.tensor([.11, -.15, -.28]))
    return model.cuda().eval()


@torch.no_grad()
def masks(model):
    # Draw the two masks independently of the implementation, then replay
    # exactly the same RNG stream. Distinct rows test both summands and biases.
    counts = []
    n = 32
    for j, (block, g) in enumerate(zip(model.layers, (128, 16, 8, 4))):
        side = (4, 4, 8, 16)[j]
        x = torch.randn(2*n, block.conv.in_channels, side, side, device="cuda")
        y = block.affine(x)
        shape = (n, g, 4, 4) if not j else (n, g, 1, 1)
        with torch.random.fork_rng(devices=[0]):
            p = block.logit.sigmoid()[None, :, None, None]
            two = torch.rand(shape, device="cuda") < p
            keep = torch.rand(shape, device="cuda") >= .05
        repeat = y.shape[1] // g
        expected = (y[::2] + two.repeat_interleave(repeat, 1)*y[1::2])
        expected *= keep.repeat_interleave(repeat, 1)
        actual = block.sample_pairs(x)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        assert two.any() and not two.all()
        counts.append(dict(mask_shape=list(shape) if not j else [n, g, 1, 1, 1],
                           two=int(two.sum()), dropped=int((~keep).sum())))
    return counts


@torch.no_grad()
def adjoints(model):
    x = torch.randn(2, 256, 4, 4, dtype=torch.double, device="cuda")
    errors = []
    # Compare to separate ordinary convolutions over each complete contiguous
    # child group range. This does not use the model's grouped linear operator.
    for j, block in enumerate([*model.layers, model.rgb]):
        rgb = block is model.rgb
        conv = block if rgb else block.conv
        groups = (128, 16, 8, 4, 1)[j]
        pad = int(j > 0)
        assert conv.groups == groups and conv.padding == (pad, pad)
        u = x if j in (0, 4) else x.repeat_interleave(2, 2).repeat_interleave(2, 3)
        y = torch.cat([F.conv2d(part, w, padding=pad) for part, w in
                       zip(u.chunk(groups, 1), conv.weight.chunk(groups, 0))], 1)
        c, side = [(128, 4), (896, 8), (896, 16), (96, 32), (3, 32)][j]
        assert y.shape == (2, c, side, side)
        actual = block(x) if rgb else block.affine(x)
        torch.testing.assert_close(actual, y + conv.bias[None, :, None, None],
                                   rtol=1e-11, atol=1e-11)
        t = torch.randn_like(y)
        back = F.conv_transpose2d(t, conv.weight, padding=1) if rgb else block.adjoint(t)
        if j in (1, 2, 3):
            literal = F.conv_transpose2d(t, conv.weight, padding=1, groups=groups)
            torch.testing.assert_close(back, F.avg_pool2d(literal, 2, divisor_override=1),
                                       atol=1e-11, rtol=1e-11)
        errors.append(float(((y*t).sum() - (x*back).sum()).abs()))
        x = actual
    assert max(errors) < 1e-9, errors
    return errors


def affine_limit():
    # Differentiate the actual forward image with respect to standard noise;
    # neither the hand-coded adjoints nor the CF recursion enter this oracle.
    m = Generator(drop=0, extra=0).cuda().double()
    with torch.no_grad():
        m.rgb.bias.copy_(torch.tensor([.08, -.19, -.27]))
    noise = torch.zeros(5, 256, 4, 4, device="cuda", dtype=torch.double, requires_grad=True)
    y = m.mu + noise*m.log_sd.exp()
    for layer in m.layers:
        y = layer.affine(y)
    y = m.rgb(y)
    t = torch.randn_like(y)*.09
    phase = (y*t).flatten(1).sum(1)
    jac, = torch.autograd.grad(phase.sum(), noise)
    with torch.no_grad():
        ref = cis(phase)*torch.exp(-.5*jac.square().flatten(1).sum(1))
        val = m.cf(t)
        torch.testing.assert_close(val, ref, atol=1e-10, rtol=1e-10)
        return float((val-ref).abs().max())


def derivatives(m):
    t = torch.randn(8, 3072, device="cuda", dtype=torch.double)*.075
    target = ecf(torch.randn(128, 3072, device="cuda", dtype=torch.double)*.2, t)

    def loss():
        return (m.cf(t) - target).abs().square().mean()

    loss().backward()
    rows = {}
    with torch.no_grad():
        for name, p in m.named_parameters():
            assert p.grad is not None and p.grad.isfinite().all() and p.grad.norm() > 0, name
            direction = torch.randn_like(p)
            direction /= direction.norm()
            analytic = (p.grad*direction).sum()
            saved = p.clone()
            h = 2e-5
            p.copy_(saved + h*direction)
            up = loss()
            p.copy_(saved - h*direction)
            down = loss()
            p.copy_(saved)
            fd = (up-down)/(2*h)
            torch.testing.assert_close(analytic, fd, atol=1e-8, rtol=2e-5)
            rows[name] = dict(analytic=float(analytic), central=float(fd))
    m.zero_grad(set_to_none=True)
    return rows


def directions(k=64):
    rng = generator("cpu", 717)
    full = torch.randn(k, 3, 32, 32, generator=rng)*torch.linspace(.02, .12, k)[:, None, None, None]
    patch = torch.zeros_like(full)
    for i, (y, x) in enumerate(torch.randint(25, (k, 2), generator=rng).tolist()):
        patch[i, :, y:y+8, x:x+8] = 4*full[i, :, y:y+8, x:x+8]
    edge, rg = torch.zeros_like(full), torch.zeros_like(full)
    i = torch.arange(k)
    index = torch.randperm(32*31, generator=rng)[:k]
    y, x = index//31, index%31
    edge[i, 1, y, x], edge[i, 1, y, x+1] = 4., -4.
    rg[i, 0, y, x], rg[i, 1, y, x] = 4., -4.
    return dict(global_gaussian=full, patch8=patch, green_edge=edge, red_green=rg)


@torch.no_grad()
def identities(m):
    t = torch.cat(list(directions(8).values())).cuda().double()
    zero = m.cf(torch.zeros_like(t[:1]))
    phi = m.cf(t)
    conjugate = m.cf(-t)
    torch.testing.assert_close(zero, torch.ones_like(zero), atol=1e-11, rtol=0)
    torch.testing.assert_close(phi.conj(), conjugate, atol=1e-11, rtol=0)
    assert phi.abs().max() <= 1 + 1e-11
    return dict(zero_error=float((zero-1).abs().max()),
                conjugate_error=float((phi.conj()-conjugate).abs().max()),
                max_modulus=float(phi.abs().max()))


@torch.no_grad()
def sampling(m):
    probes = directions()
    t = torch.cat(list(probes.values())).cuda()
    phi = torch.cat([m.cf(part) for part in t.split(64)])
    assert phi.abs().max() <= 1.0001
    n, batch = 8192, 64
    empirical = torch.zeros_like(phi, dtype=torch.complex128)
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(817)
        for _ in range(n//batch):
            raw = m.sample(batch)
            assert raw.shape == (batch, 3, 32, 32)
            empirical += ecf(raw, t)*(batch/n)
    result = {}
    for name, analytic, observed in zip(probes, phi.chunk(4), empirical.chunk(4)):
        error = float((analytic-observed).abs().square().mean().sqrt())
        theory = float(((1-analytic.abs().square()).clamp_min(0).mean()/n).sqrt())
        result[name] = dict(rmse=error, expected_rms=theory, ratio=error/theory)
        assert error < 3*theory, (name, result[name])
    return dict(n=n, batch=batch, seed=817, frequencies_per_family=len(t)//4, errors=result)


def training_check():
    """Compare our actual captured objective with eager full and accumulated gradients."""
    setup()
    x = load("train")
    m = Generator().cuda()
    with torch.no_grad():
        m.rgb.bias.copy_(x.sum((0,2,3), dtype=torch.float64)/(len(x)*1024*127.5)-1)
    engine = Step(m, x)
    idx = torch.randint(len(x), (128,), device="cuda", generator=generator("cuda", 19))
    engine.batch.copy_(norm(x[idx]).flatten(1))
    engine.t.normal_(generator=generator("cuda", 20)).div_(2**.5 * 18)
    reference = Generator().cuda()
    reference.load_state_dict(m.state_dict())
    results = {}
    for scale in (1., 1.25):
        engine.t.mul_(scale)
        engine.graph.replay()
        for chunk in (256, 64):
            reference.zero_grad(set_to_none=True)
            loss = 0.
            for t in engine.t.split(chunk):
                part = (reference.cf(t)-ecf(engine.batch, t)).abs().square().sum()/256
                part.backward()
                loss += part.detach()
            torch.testing.assert_close(engine.loss, loss, atol=1e-6, rtol=1e-5)
            errors = {}
            for (name, p), q in zip(m.named_parameters(), reference.parameters(), strict=True):
                torch.testing.assert_close(p.grad, q.grad, atol=2e-6, rtol=1e-4)
                errors[name] = float((p.grad-q.grad).abs().max())
            results[f"{scale}_{chunk}"] = dict(loss=loss.item(), captured=engine.loss.item(),
                                                max_grad_error=max(errors.values()))
    return results


def checks():
    m = initialize()
    zero_products()
    result = dict(params=sum(p.numel() for p in m.parameters()), zero_products=True,
                  first_matches_A=True, masks=masks(m))
    m.double()
    result.update(adjoint_errors=adjoints(m), identities=identities(m),
                  affine_max_error=affine_limit(), derivatives=derivatives(m))
    result["heterogeneous_raw"] = sampling(m.float())
    result["training"] = training_check()
    return result


def checkpoint(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    assert state["config"]["variant"] == "G"
    m = Generator()
    m.load_state_dict(state["model"])
    return dict(step=state["step"], raw=sampling(m.cuda().eval()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="*", type=Path)
    args = parser.parse_args()
    setup()
    results = {str(p): checkpoint(p) for p in args.checkpoints} if args.checkpoints else checks()
    print(json.dumps(results, indent=2, allow_nan=False), flush=True)
