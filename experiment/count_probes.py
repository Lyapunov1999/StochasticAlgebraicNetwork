"""Post-training diagnostics for scale/count endpoints. No optimizer or model selection.

python -u -m experiment.count_probes --root runs/scale_counts
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from cf_random_sum_cnn import ecf, generator
from .diagnostics import dump, stats
from .sample import read_model
from .train import load, norm, setup


LUMA = (.299, .587, .114)
HALF = 65536
SEED = 1017
CHUNK = 128
MC = 1024


def probes(cal):
    rng = generator("cpu", SEED)
    full = torch.randn(256, 3, 32, 32, generator=rng)
    patch = torch.zeros_like(full)
    for i, (y, x) in enumerate(torch.randint(25, (256, 2), generator=rng).tolist()):
        patch[i, :, y:y+8, x:x+8] = 4*full[i, :, y:y+8, x:x+8]
    bank = {}
    for name, sigma in (("mid", math.sqrt(cal["hi"]*cal["lo"])),
                        ("old", cal["lo"]), ("new", cal["new"])):
        for family, z in (("global", full), ("patch8", patch)):
            bank[f"{family}_{name}"] = (z/(math.sqrt(2)*sigma)).cuda()
    for name, c, width, shift in (("green_edge", 1, 31, 1), ("red_green", 0, 32, 0)):
        i = torch.arange(32*width)
        y, x = i//width, i%width
        t = torch.zeros(len(i), 3, 32, 32)
        t[i, c, y, x], t[i, 1, y, x+shift] = 1., -1.
        for scale in (3, 4, 6):
            bank[f"{name}_{scale}"] = (scale*t).cuda()
    return bank


def real_halves():
    # Split by byte-identical image, not merely by row; keep the training set intact.
    data = np.load("data/train.npy", mmap_mode="r")
    seen, indices = set(), []
    for i in np.random.default_rng(SEED+1).permutation(len(data)):
        key = hashlib.sha256(data[i]).digest()
        if key not in seen:
            indices.append(i)
            seen.add(key)
            if len(indices) == 2*HALF:
                break
    assert len(indices) == 2*HALF
    return np.array(indices).reshape(2, HALF)


def evaluate_bank(cf, bank):
    # Only the CF calculation itself is float32. Keep complex phases when
    # subtracting residuals; subtracting RMS magnitudes would lose information.
    def at(t):
        return torch.cat([cf(part) for part in t.split(CHUNK)]).cpu().to(torch.complex128)
    return {name: (at(t), at(2*t)) for name, t in bank.items()}


def residual(pair):
    a, b = pair
    return b - a.square()*a.abs().square()


def rms(z):
    return z.abs().square().mean().sqrt().item()


def compare(label, bank, real, half_a, half_b):
    for name, pair in bank.items():
        r, ref = residual(pair), residual(real[name])
        assert torch.isfinite(r).all() and max(v.abs().max() for v in pair) < 1.0005
        row = dict(model=label, probe=name, n_freq=len(r), r_rms=rms(r), real_rms=rms(ref),
                   gap=rms(r-ref), real_half_gap=rms(residual(half_a[name])-residual(half_b[name])),
                   cf_rmse=rms(pair[0]-real[name][0]), cf2_rmse=rms(pair[1]-real[name][1]),
                   real_half_cf_rmse=rms(half_a[name][0]-half_b[name][0]))
        for key, value in zip(("abs_t", "abs_2t"), pair):
            for q in (5, 25, 50, 75, 95):
                row[f"{key}_q{q}"] = float(np.percentile(value.abs().numpy(), q))
        yield row


def image_stats(u):
    assert u.dtype == torch.uint8 and u.shape == (10000, 3, 32, 32)
    x = norm(u)
    gray = (x*x.new_tensor(LUMA)[None, :, None, None]).sum(1)
    green_edge = x[:, 1].diff(dim=-1)
    gray_edge = gray.diff(dim=-1)
    rg = x[:, 0]-x[:, 1]
    contrast = gray.std((1, 2), correction=0)
    result = stats(u)
    result.update(edge_var=green_edge.var().item(), strong_edge=(green_edge.abs() >= .3).float().mean().item(),
                  gray_edge_var=gray_edge.var().item(), strong_gray_edge=(gray_edge.abs() >= .3).float().mean().item(),
                  rg_mean=rg.mean().item(), rg_mad=rg.abs().mean().item(), rg_std=rg.std().item(),
                  low_contrast=(contrast < .1).float().mean().item(),
                  contrast_median=contrast.median().item())
    result.update({f"mean_{c}": m for c, m in zip("rgb", x.mean((0, 2, 3)).tolist())})
    return result


def count_law(block, is_g, first):
    """Rows are local laws, not products of counts from different levels."""
    if is_g:
        p = block.probability().double().cpu().flatten()
        d = block.drop
        prob = torch.stack([torch.full_like(p, d), (1-d)*(1-p), (1-d)*p], 1)
    elif first:
        lam, r = [v.double().cpu().flatten() for v in block.rates()]
        # P(N=1+k) recurrence. Only entropy needs numerical summation; the
        # mean/variance used in raw projections are exact, and so is the PGF.
        q = lam/(lam+r)
        terms = [torch.zeros_like(lam), (-r*torch.log1p(lam/r)).exp()]
        for k in range(10000):
            terms.append(terms[-1]*q*(k+r)/(k+1))
            # Bound all subsequent terms geometrically using the supremum
            # of their ratios, which approach q monotonically.
            bound = q*torch.maximum(torch.ones_like(r), (k+1+r)/(k+2))
            if len(terms) >= 5 and (bound < 1).all() and (terms[-1]/(1-bound) < 1e-15).all():
                break
        else:
            raise ValueError("Negative-binomial entropy tail did not converge")
        prob = torch.stack(terms, 1)
        return prob, 1+lam, lam+lam.square()/r, dict(lam=lam, r=r)
    else:
        prob = F.pad(block.probability().double().cpu().reshape(-1, 4), (1, 0))
        torch.testing.assert_close(prob.sum(1), torch.ones_like(prob[:, 0]), atol=2e-7, rtol=0)
        prob = prob/prob.sum(1, keepdim=True)
    n = torch.arange(prob.size(1))
    mean = (prob*n).sum(1)
    return prob, mean, (prob*(n-mean[:, None]).square()).sum(1), {}


def count_stats(label, model, is_g):
    groups, layers, moments = [], [], []
    for i, block in enumerate(model.layers):
        prob, mean, var, extra = count_law(block, is_g, i == 0)
        torch.testing.assert_close(prob.sum(1), torch.ones_like(mean), atol=1e-12, rtol=0)
        assert len(mean) == block.conv.groups and (prob >= 0).all()
        moments.append((mean.to(model.mu), var.to(model.mu)))
        modal = prob.amax(1)
        values = dict(mean=mean, var=var, entropy_nats=-torch.special.xlogy(prob, prob).sum(1),
                      modal=modal, p_ge2=prob[:, 2:].sum(1), p_ge3=prob[:, 3:].sum(1),
                      p_ge5=prob[:, 5:].sum(1), **extra)
        first_five = F.pad(prob[:, :5], (0, max(0, 5-prob.size(1))))
        values.update({f"p{j}": v for j, v in enumerate(first_five.T)})
        key = dict(model=label, scale=4 << i)
        groups.extend(dict(**key, group=j+1, **{k: float(v[j]) for k, v in values.items()})
                      for j in range(len(mean)))
        layers.append(dict(**key, groups=len(mean), max_modal=float(modal.max()),
                           near_constant=int((modal >= .99).sum()),
                           **{k: float(v.mean()) for k, v in values.items()}))
    return groups, layers, moments


def projected_variance(model, t, moments):
    """Exact scalar-projection variance from each of the four independent roots.

    Compute the same pullback as the joint CF. Before a gate, add each child
    mean/variance once and add the affine phase only to the mean. For a fresh
    random sum the new variance is E[N] Var[Y] + Var[N] E[Y]^2. The RGB bias
    is constant and contributes no variance.
    """
    u = F.conv_transpose2d(t, model.rgb.weight, padding=1)
    phases = []
    first, *blocks = model.layers
    for block in reversed(blocks):
        c = block.conv
        phases.append((u.sum((2, 3))*c.bias).reshape(len(t), c.groups, -1).sum(-1))
        u = block.adjoint(u)
    c = first.conv
    mu = c(model.mu[None])
    var = F.conv2d((2*model.log_sd).exp()[None], c.weight.square(), groups=c.groups)
    en, vn = moments[0]
    m = (u*mu).sum((2, 3))*en
    v = (u.square()*(en[:, None, None]*var + vn[:, None, None]*mu.square())).sum((2, 3))
    for (en, vn), phase in zip(moments[1:], reversed(phases)):
        m = m.reshape(len(t), len(en), -1).sum(-1)+phase
        v = v.reshape(len(t), len(en), -1).sum(-1)*en + vn*m.square()
        m = m*en
    return v


def sample_variance(model):
    """Independent numerical check via a pre-hook on the actual readout."""
    weight = model.rgb.weight.reshape(3, 4, 24, 3, 3).transpose(0, 1).reshape(12, 24, 3, 3)
    sums = model.mu.new_zeros((4, 4, 32, 32), dtype=torch.double)
    squares = torch.zeros_like(sums)
    parts = []

    def hook(module, args):
        y = F.conv2d(args[0], weight, padding=1, groups=4).unflatten(1, (4, 3))
        parts.append(y)

    handle = model.rgb.register_forward_pre_hook(hook)
    try:
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(SEED+2)
            for _ in range(MC//16):
                x = model.sample(16)
                y = torch.cat(parts)
                parts.clear()
                reconstructed = y.sum(1) + model.rgb.bias[None, :, None, None]
                torch.testing.assert_close(x, reconstructed, atol=5e-5, rtol=1e-4)
                gray = (y*y.new_tensor(LUMA)[None, None, :, None, None]).sum(2, keepdim=True)
                z = torch.cat([y, gray], 2).double()
                sums.add_(z.sum(0))
                squares.add_(z.square().sum(0))
    finally:
        handle.remove()
    return ((squares-sums.square()/MC)/(MC-1)).mean((2, 3)).T


def contributions(label, model, moments):
    # Project every pixel, not an uncentered norm over different spatial sites.
    basis = torch.eye(1024, device=model.mu.device).view(1024, 1, 32, 32)
    colors = torch.eye(3, device=model.mu.device).tolist() + [LUMA]
    exact = []
    for coeff in colors:
        t = basis*basis.new_tensor(coeff)[None, :, None, None]
        v = torch.cat([projected_variance(model, part, moments) for part in t.split(CHUNK)])
        exact.append(v.double().mean(0))
    exact, empirical = torch.stack(exact), sample_variance(model)
    assert exact.shape == empirical.shape == (4, 4) and torch.isfinite(exact).all()
    for key, a, b in zip(("r", "g", "b", "gray", "rgb"),
                         [*exact, exact[:3].mean(0)], [*empirical, empirical[:3].mean(0)]):
        shares = a/a.sum()
        yield dict(model=label, channel=key, total_var=float(a.sum()),
                   largest_share=float(shares.max()), top2_share=float(shares.topk(2).values.sum()),
                   **{f"share{i+1}": float(v) for i, v in enumerate(shares)},
                   **{f"var{i+1}": float(v) for i, v in enumerate(a)},
                   **{f"mc_var{i+1}": float(v) for i, v in enumerate(b)})


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/scale_counts"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    root = args.root
    out = args.out or root/"probes"
    setup()
    folders = {"G128": Path("runs/G")}
    folders.update({f"{v}_{s}": root/f"{v}_{s}" for v in "GKJ" for s in ("old", "new")})
    cal = json.loads((root/"G_new/config.json").read_text())["calibration"]
    bank = probes(cal)
    out.mkdir(exist_ok=False, parents=True)
    meta = dict(real="training, seeded permutation, remove byte-identical duplicates only for diagnostic split",
                half=HALF, split_seed=SEED+1, probe_seed=SEED, calibration=cal,
                probes="256 N(0,I)/(sqrt(2)*sigma) full; 256 matched 8x8 x4; G[x]-G[x+1] and R-G, all sites",
                residual="R = phi(2t)-phi(t)^2*abs(phi(t))^2; pooled real CF before R; gap = complex RMS difference",
                counts="per channel/group, entropy nats, NB recurrence remainder <1e-15; layer rows average local laws, near_constant iff modal>=0.99",
                quantized="uint8 rescaled to [-1,1]; horizontal green edge; strong iff abs(diff)>=0.30; low contrast iff population spatial std(gray)<0.10",
                gray=LUMA, contribution="raw group variance by per-pixel adjoint, E[N] Var[Y]+Var[N] E[Y]^2; RGB averages channels; shares normalize by sum of group variances",
                contribution_mc=MC, mc_seed=SEED+2)
    (out/"protocol.json").write_text(json.dumps(meta, indent=2))
    indices = real_halves()
    np.save(out/"train_indices.npy", indices)
    train = np.load("data/train.npy", mmap_mode="r")
    halves = []
    for ix in indices:
        x = norm(torch.from_numpy(train[ix]).cuda())
        halves.append(evaluate_bank(lambda t: ecf(x, t), bank))
        del x
    real = {k: tuple((a+b)/2 for a, b in zip(halves[0][k], halves[1][k])) for k in bank}
    errors, images, counts, layers, shares = [], [], [], [], []
    for label, values in zip(("train_a", "train_b", "train_pooled"), [*halves, real]):
        errors.extend(compare(label, values, real, *halves))
    for split in ("reference", "test"):
        images.append(dict(model=split, **image_stats(load(split))))
    for label, folder in folders.items():
        model, state = read_model(folder/"last.pt")
        assert state["step"] == 10000 and state["config"]["variant"] == label[0]
        model_bank = evaluate_bank(model.cf, bank)
        errors.extend(compare(label, model_bank, real, *halves))
        u = torch.from_numpy(np.load(folder/"last/images.npy")).cuda()
        images.append(dict(model=label, **image_stats(u)))
        g, l, moments = count_stats(label, model, label[0] == "G")
        counts.extend(g)
        layers.extend(l)
        shares.extend(contributions(label, model, moments))
        print(label, "RGB shares", [round(shares[-1][f"share{i}"], 4) for i in range(1, 5)],
              "raw RGB variance", round(shares[-1]["total_var"], 5), flush=True)
        for name, rows in (("residuals", errors), ("quantized", images), ("counts", layers),
                           ("count_groups", counts), ("contributions", shares)):
            dump(rows, out/f"{name}.csv")


if __name__ == "__main__":
    main()
