"""Random-sum convolutional generator. Standalone, Python >=3.10, torch 2.x, numpy, Pillow.

python cf_random_sum_cnn.py check
python cf_random_sum_cnn.py train --toy --train-size 2048 --val-size 512 --steps 300 --eval-every 100 --out toy_sum
python cf_random_sum_cnn.py train --root D:/data/celeba --out face_sum
python cf_random_sum_cnn.py sample --checkpoint face_sum/best.pt --out images

See --help for ablations. --drop 0 disables structural Bernoulli gates.
--extra 0 fixes each count at 1. Both flags together give an affine Gaussian
generator, a useful analytic check. Default --extra .25 initializes a separate
learnable probability per output channel. No auxiliary network or codebook.
Data: aligned CelebA, list_eval_partition.txt and img_align_celeba/ or its zip
in --root. See https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html for terms.
Only visualization is clipped. No data downloaded automatically.

Layer law, as random vectors: Y=A H+b, S=sum_(j=1)^N Y_j, H'=D S,
with iid copies Y_j (weights shared, fresh draws), N=1+Bernoulli(p),
D=Bernoulli(1-drop). D is a part of the model in BOTH sampling and training.
The RGB bias starts at the training-set channel averages unless --zero-bias is
set. The first 1x1 layer has independent spatial sites. Later layers have an entire
feature map as each random vector, so no factorization across correlated sites.
Grouped convolutions take disjoint pairs of independent input maps. Only the
final affine RGB head mixes all maps. cf() implements their exact JOINT CF.
"""
import argparse
import csv
import io
import json
import math
import random
from pathlib import Path
import time
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F


def cis(t):
    return torch.complex(t.cos(), t.sin())


class RandomSumBlock(nn.Module):
    """Conv+bias -> independent random sum -> optional structural dropout."""
    def __init__(self, c, first, drop, extra):
        super().__init__()
        self.c, self.first, self.drop = c, first, drop
        k = 1 if first else 3
        self.conv = nn.Conv2d(2*c, c, k, padding=k//2, groups=c, bias=True)
        # Match initialization across ablations, even the affine model.
        with torch.no_grad():
            w = self.conv.weight
            w.copy_(0.85 * F.normalize(w.flatten(1), dim=1).reshape_as(w))
            self.conv.bias.normal_(0., .025)
        if extra == 0:
            self.register_parameter("logit", None)
        else:
            self.logit = nn.Parameter(torch.full((c,), math.log(extra / (1-extra))))

    def probability(self):
        if self.logit is None:
            return self.conv.bias.new_zeros(self.c)
        return self.logit.sigmoid()

    def affine(self, h):
        if not self.first:
            h = F.interpolate(h, scale_factor=2, mode="nearest")
        return self.conv(h)

    def adjoint(self, t):
        # A^T, excluding bias. The adjoint of replicate-by-two is SUM pooling.
        x = F.conv_transpose2d(t, self.conv.weight,
                               padding=self.conv.padding, groups=self.c)
        if not self.first:
            x = F.avg_pool2d(x, 2, divisor_override=1)
        return x

    @torch.no_grad()
    def sample_pairs(self, h):
        # Adjacent rows are independent copies of the complete incoming graph.
        # Bias must occur once per summand. A row is never added to itself.
        y = self.affine(h)
        a, b = y[0::2], y[1::2]
        shape = a.shape if self.first else (len(a), self.c, 1, 1)
        p = self.probability().view(1, self.c, 1, 1)
        take_two = torch.rand(shape, device=a.device) < p
        summed = a + take_two * b
        if self.drop:
            summed = summed * (torch.rand(shape, device=a.device) >= self.drop)
        return summed

    def activate_cf(self, z):
        """G_N(z)=(1-p)*z+p*z^2, then G_D(w)=drop+(1-drop)*w."""
        p = self.probability().reshape(1, self.c, *([1]*(z.ndim-2)))
        return self.drop + (1-self.drop) * z * (1-p + p*z)

    def propagate_cf(self, t, child_cf):
        m = len(t)
        if self.first:
            # The initial site variables and all their 1x1 output sites are independent.
            z = child_cf.reshape(m, self.c, 2, *t.shape[-2:]).prod(2)
            z = z * cis(t * self.conv.bias[None, :, None, None])
            # Only here is a product over spatial sites justified.
            return self.activate_cf(z).flatten(2).prod(2)
        # child_cf stores one JOINT spatial CF per independent channel.
        z = child_cf.reshape(m, self.c, 2).prod(2)
        z = z * cis(t.sum((2, 3)) * self.conv.bias)
        return self.activate_cf(z)


class Generator(nn.Module):
    """Hidden widths 128,64,32,16. Scales 4,8,16,32. No conditional CNN."""
    def __init__(self, drop=.05, extra=.25):
        super().__init__()
        if not (0 <= drop < 1 and 0 <= extra < 1):
            raise ValueError("drop and extra must be in [0,1).")
        self.mu = nn.Parameter(torch.randn(256,4,4) * .18)
        self.log_sd = nn.Parameter(torch.full_like(self.mu, math.log(.12)))
        self.layers = nn.ModuleList(RandomSumBlock(c, j == 0, drop, extra)
                                    for j,c in enumerate((128,64,32,16)))
        self.rgb = nn.Conv2d(16, 3, 3, padding=1, bias=True)
        nn.init.normal_(self.rgb.weight, std=1/math.sqrt(16*9))
        nn.init.zeros_(self.rgb.bias)

    @torch.no_grad()
    def sample(self, n):
        # A bounded binary tree evaluated in parallel. No iteration over pixels.
        # Four levels require at most 16 iid input tensors per image.
        z = torch.randn((n * 2**len(self.layers), *self.mu.shape),
                        device=self.mu.device, dtype=self.mu.dtype)
        h = self.mu + self.log_sd.exp() * z
        for layer in self.layers:
            h = layer.sample_pairs(h)
        return self.rgb(h)

    def cf(self, t):
        t = t.reshape(-1,3,32,32)
        # First pull frequencies back through linear operators. There is no
        # branch expansion on the CF side because iid summands share a law.
        u = F.conv_transpose2d(t, self.rgb.weight, padding=1)
        stack = []
        for block in reversed(self.layers):
            stack.append(u)
            u = block.adjoint(u)
        h = cis(u * self.mu) * torch.exp(-.5 * (u * self.log_sd.exp()).square())
        for layer, v in zip(self.layers, reversed(stack)):
            h = layer.propagate_cf(v, h)
        phase = (t.sum((2,3)) * self.rgb.bias).sum(1)
        return cis(phase) * h.prod(1)


def ecf(x, t):
    angles = t.flatten(1) @ x.flatten(1).T
    return torch.complex(angles.cos().mean(1), angles.sin().mean(1))


def calibration(x, batch, rng, pairs=8192):
    """Estimate E_T |phi_train(T)|^2 from independent draws with replacement.
    Use a fixed set of pairs across the bisections. SNR = B * power / (1-power)
    refers to the target ECF, not the stochastic gradient.
    """
    ix = torch.randint(len(x), (2, pairs), generator=rng)
    d2 = torch.cat([(x[a] - x[b]).flatten(1).square().sum(1)
                    for a, b in zip(ix[0].split(512), ix[1].split(512))]).double()
    def solve(target):
        if (d2 == 0).double().mean() >= target:
            raise ValueError("Too few distinct images for target CF power.")
        left, right = 0., float(d2.max().sqrt()) * 4
        for _ in range(45):
            mid = (left + right) / 2
            if float(torch.exp(-d2 / (4 * mid**2)).mean()) < target:
                left = mid
            else:
                right = mid
        return right
    return solve(.80), solve(10 / (batch + 10))


def schedule(name, steps, hi, lo, seed):
    """shuffle reorders exactly the same log scales, including the terminal hold."""
    m = min(steps, max(2, round(steps * .8)))
    sig = np.exp(np.linspace(np.log(hi), np.log(lo), m))
    sig = np.concatenate((sig, np.full(steps - m, lo)))
    if name == "shuffle_head":
        np.random.default_rng(seed + 731).shuffle(sig[:m])
    elif name == "shuffle":
        np.random.default_rng(seed + 731).shuffle(sig)
    elif name == "fixed":
        sig[:] = lo
    elif name == "middle":
        sig[:] = math.sqrt(hi * lo)
    elif name == "stages":
        sig = np.geomspace(hi, lo, 5)[np.minimum(4, 5 * np.arange(steps) // steps)]
    elif name == "mix":
        sig = np.geomspace(hi, lo, 5)
    elif name != "anneal":
        raise ValueError(name)
    return sig


def frequencies(base, scales, step, name):
    if name == "mix":
        # balanced over 5 levels when M is a multiple of 5, rotated otherwise
        m = len(base)
        idx = (torch.arange(m, device=base.device) + step) % 5
        s = base.new_tensor(scales)[idx].reshape(-1, 1, 1, 1)
    else:
        s = float(scales[step])
    return base / (math.sqrt(2) * s)


def generator(device, seed):
    return torch.Generator(device=device).manual_seed(seed)


def check(device, seed):
    """Checks include sublayer algebra, full sampling and differentiation."""
    model = Generator().to(device)
    # Independently validate the linear limit via the Jacobian of the forward map.
    base = Generator(drop=0,extra=0).to(device)
    noise = torch.zeros((6,256,4,4), device=device, requires_grad=True)
    x = base.mu + base.log_sd.exp() * noise
    for block in base.layers:
        x = block.affine(x)
    x = base.rgb(x)
    t = torch.randn_like(x) * .09
    phase = (t*x).flatten(1).sum(1)
    jac = torch.autograd.grad(phase.sum(), noise)[0]
    expected = cis(phase) * torch.exp(-.5 * jac.square().flatten(1).sum(1))
    with torch.no_grad():
        actual = base.cf(t)
        err_lin = (actual-expected).abs().max().item()
        torch.testing.assert_close(actual, expected, atol=3e-4, rtol=3e-4)
        # An independent two-point check using Y in {-1,+1}, phi_Y=cos(t).
        v = torch.linspace(.1,2.,16,device=device)[None,:]
        z = v.cos()
        pgf = model.layers[-1].activate_cf(z)
        exact = .05 + .95*(.75*z + .25*(.5 + .5*(2*v).cos()))
        torch.testing.assert_close(pgf,exact)
        # Heterogeneous gates and localized queries exercise the channel ordering.
        for layer in model.layers:
            layer.logit.uniform_(-2.3,.3)
        t = torch.randn(48,3,32,32,device=device) * .1
        t[:16,:,:,8:] = 0
        t[:16] *= 2
        t[16:32] *= 1.6
        truth = model.cf(t)
        torch.testing.assert_close(model.cf(t[:1]*0), torch.ones_like(truth[:1]),atol=3e-4,rtol=0)
        torch.testing.assert_close(model.cf(-t), truth.conj(),atol=3e-5,rtol=3e-5)
        assert truth.abs().max() <= 1.0001
        n = 8192
        est = sum(ecf(model.sample(64),t) for _ in range(n//64)) / (n//64)
        err = (truth-est).abs().square().mean().sqrt().item()
        rms = ((1-truth.abs().square()).clamp_min(0).mean()/n).sqrt().item()
        assert err < 3*rms+1e-4, (err,rms)
    opt = torch.optim.Adam(model.parameters(),lr=2e-4,betas=(.9,.99))
    target = ecf(torch.randn(128,3,32,32,device=device)*.16,t)
    loss = (model.cf(t)-target).abs().square().mean()
    loss.backward()
    failed = [name for name,p in model.named_parameters() if p.grad is None
              or not torch.isfinite(p.grad).all() or p.grad.abs().max() == 0]
    assert not failed, failed
    norm = [float(block.logit.grad.norm()) for block in model.layers]
    opt.step()
    print(json.dumps(dict(seed=seed,parameters=sum(p.numel() for p in model.parameters()),
                          affine_max_error=err_lin, samples=n, frequencies=len(t),
                          cf_rmse=err,expected_rms=rms, count_logit_grad_norms=norm,
                          checks="affine, PGF, phi(0), conjugacy, sampling, gradient, Adam passed"),indent=2))


def read_celeba(root, ntrain, nval, seed):
    """Random subsets of the official partitions. Decode once for fast sampling."""
    root = Path(root)
    partition = root / "list_eval_partition.txt"
    folder, archive = root / "img_align_celeba", root / "img_align_celeba.zip"
    if not partition.exists() or not (folder.is_dir() or archive.is_file()):
        raise FileNotFoundError("Expected list_eval_partition.txt and img_align_celeba/ or img_align_celeba.zip under --root")
    rows = [line.split() for line in partition.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    train = [name for name, s in rows if s == "0"]
    valid = [name for name, s in rows if s == "1"]
    rng = random.Random(seed)
    chosen = rng.sample(train, ntrain) + rng.sample(valid, nval)
    data = np.empty((len(chosen), 32, 32, 3), dtype=np.uint8)
    z = None if folder.is_dir() else ZipFile(archive)
    try:
        for i, name in enumerate(chosen):
            source = folder / name if z is None else io.BytesIO(z.read("img_align_celeba/" + name))
            with Image.open(source) as im:
                left, top = (im.width - 140)//2, (im.height - 140)//2
                crop = im.convert("RGB").crop((left, top, left+140, top+140))
                data[i] = np.asarray(crop.resize((32,32), Image.Resampling.LANCZOS))
    finally:
        if z is not None:
            z.close()
    x = torch.from_numpy(data).permute(0,3,1,2).contiguous().float().div_(127.5).sub_(1)
    return x[:ntrain], x[ntrain:]


def toy_data(ntrain, nval, seed):
    """Small synthetic distribution of shifted, colored Gaussian blobs for debugging."""
    rng = generator("cpu", seed + 10)
    axis = torch.linspace(-1, 1, 32)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    colors = torch.tensor([[.9,.4,.1],[.2,.8,.5],[.5,.4,.95],[.8,.7,.2]])
    parts = []
    for start in range(0, ntrain + nval, 512):
        n = min(512, ntrain + nval - start)
        i = torch.randint(4,(n,),generator=rng)
        centers = torch.tensor([[-.4,-.4],[-.4,.4],[.4,-.4],[.4,.4]])[i]
        u,v = (centers + .08*torch.randn(n,2,generator=rng)).T[...,None,None]
        blob = torch.exp(-((x-u)**2 + (y-v)**2)/.16)
        parts.append(1.5 * colors[i,:,None,None] * blob[:,None] - .5)
    data = torch.cat(parts)
    return data[:ntrain], data[ntrain:]


@torch.no_grad()
def grid(images, file):
    x = images[:64].reshape(8,8,3,32,32).permute(0,3,1,4,2).reshape(256,256,3)
    pixels = ((x.clamp(-1,1)+1)*127.5).round().byte().cpu().numpy()
    Image.fromarray(pixels).resize((512,512),Image.Resampling.NEAREST).save(file)


@torch.no_grad()
def validation_bank(x, hi, lo, device, seed):
    # Held-out images, fixed directions across checkpoints and across schedules.
    z = torch.randn((512,3,32,32),generator=generator(device, seed+50),device=device)
    ret = []
    for sigma in (hi, math.sqrt(lo*hi), lo):
        t = z / (math.sqrt(2)*sigma)
        ret.append((t,ecf(x,t)))
    return ret


@torch.no_grad()
def evaluate(model, bank):
    val = [(model.cf(t)-target).abs().square().mean().item() for t,target in bank]
    probs = [layer.probability().mean().item() for layer in model.layers]
    ims = model.sample(128)
    overflow = (ims.abs()>1).float().mean().item()
    total = ims.var(dim=0,unbiased=True).mean().item()
    return val, probs, overflow, total, ims


def train(args, device):
    out = Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    if (out/"metrics.csv").exists() or (out/"best.pt").exists():
        raise FileExistsError("Choose a new --out directory for each training run.")
    if args.toy:
        x, valid = toy_data(args.train_size, args.val_size, args.seed)
    else:
        x, valid = read_celeba(args.root, args.train_size, args.val_size, args.seed)
    hi, lo = calibration(x,args.batch,generator("cpu",args.seed+1))
    sig = schedule(args.schedule,args.steps,hi,lo,args.seed)
    x = x.to(device)
    bank = validation_bank(valid.to(device),hi,lo,device,args.seed)
    rng_x, rng_t = (generator(device,args.seed+offset) for offset in (2,3))
    model = Generator(args.drop, args.extra).to(device)
    if not args.zero_bias:
        with torch.no_grad():
            model.rgb.bias.copy_(x.mean(dim=(0,2,3)))
    opt = torch.optim.Adam(model.parameters(),lr=args.lr,betas=(.9,.99),weight_decay=0)
    meta = dict(vars(args),sigma_high=hi,sigma_low=lo,device=str(device),
                parameters=sum(p.numel() for p in model.parameters()),torch=str(torch.__version__))
    print(json.dumps(meta,indent=2),flush=True)
    (out/"configuration.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    best = math.inf
    start = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    names = ["step","sigma","batch_loss","grad_norm","val_coarse","val_mid","val_fine","val_mean",
             "p4","p8","p16","p32","outside_fraction","total_variance","elapsed_sec"]
    with (out/"metrics.csv").open("w",newline="",encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(names)
        loss = grad = torch.tensor(float("nan"))
        for step in range(args.steps+1):
            if step > 0:
                # Standardized draws are identical across schedules for the same seed.
                ix = torch.randint(len(x),(args.batch,),device=device,generator=rng_x)
                z = torch.randn((args.freq,3,32,32),device=device,generator=rng_t)
                t = frequencies(z,sig,step-1,args.schedule)
                opt.zero_grad(set_to_none=True)
                loss = (model.cf(t) - ecf(x[ix],t)).abs().square().mean()
                loss.backward()
                grad = nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            if step % args.eval_every == 0 or step == args.steps:
                val, probs, overflow, total, ims = evaluate(model,bank)
                score = sum(val)/len(val)
                scale = "" if not step or args.schedule=="mix" else float(sig[step-1])
                writer.writerow([step,scale,loss.item(),grad.item(),*val,score,*probs,overflow,
                                 total,time.perf_counter()-start])
                file.flush()
                print(f"{step:6d}  val={score:.6f}  coarse/mid/fine={np.round(val,6)}  "
                      f"p={np.round(probs,3)}  outside={overflow:.3%}  var={total:.4g}",flush=True)
                grid(ims,out/f"grid_{step:06d}.png")
                payload = dict(model=model.state_dict(),config=meta,step=step,validation=val)
                if score < best:
                    best = score
                    torch.save(payload,out/"best.pt")
                if step == args.steps:
                    torch.save(payload,out/"last.pt")
    if device.type == "cuda":
        print(f"Peak PyTorch allocated {torch.cuda.max_memory_allocated(device)/2**20:.1f} MiB")


def main():
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command",choices=("check","train","sample"))
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed",type=int,default=17)
    p.add_argument("--out",default="random_sum_run")
    p.add_argument("--checkpoint")
    p.add_argument("--root",default="celeba")
    p.add_argument("--toy",action="store_true",help="train on synthetic color blobs")
    p.add_argument("--schedule",choices=("anneal","shuffle_head","shuffle","fixed","middle","stages","mix"),default="anneal")
    p.add_argument("--train-size",type=int,default=20000)
    p.add_argument("--val-size",type=int,default=2000)
    p.add_argument("--drop",type=float,default=.05,help="structural drop probability, 0 disables")
    p.add_argument("--extra",type=float,default=.25,help="initial P(N=2), 0 permanently disables random sums")
    p.add_argument("--zero-bias",action="store_true",help="start the three RGB output biases at zero instead of training color means")
    p.add_argument("--batch",type=int,default=128)
    p.add_argument("--freq",type=int,default=256)
    p.add_argument("--steps",type=int,default=10000)
    p.add_argument("--lr",type=float,default=2e-4)
    p.add_argument("--eval-every",type=int,default=500)
    a = p.parse_args()
    if a.command=="train" and (a.steps<2 or a.batch<8 or a.train_size<64 or a.lr<=0 or
                               min(a.val_size,a.freq,a.eval_every)<1):
        p.error("Need steps >= 2, batch >= 8, train-size >= 64 and all other counts and lr positive.")
    device = torch.device(a.device)
    torch.manual_seed(a.seed)
    torch.set_num_threads(min(6,torch.get_num_threads()))
    if device.type=="cuda":
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    if a.command=="check":
        check(device,a.seed)
    elif a.command=="train":
        train(a,device)
    else:
        if not a.checkpoint:
            p.error("--checkpoint is required for sample")
        payload = torch.load(a.checkpoint,map_location=device,weights_only=True)
        model = Generator(payload["config"]["drop"],payload["config"]["extra"]).to(device)
        model.load_state_dict(payload["model"])
        model.eval()
        out = Path(a.out)
        out.mkdir(parents=True,exist_ok=True)
        path = out/f"samples_{a.seed}.png"
        if path.exists():
            raise FileExistsError("Choose another output directory or seed.")
        x = model.sample(64)
        grid(x,path)
        print(path, "fraction outside [-1,1] before display", (x.abs()>1).float().mean().item())


if __name__ == "__main__":
    main()
