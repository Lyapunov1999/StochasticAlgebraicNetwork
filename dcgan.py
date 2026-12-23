"""Separate, locally trained CelebA32 DCGAN baseline C. No analytic CF."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F


class Generator(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.ConvTranspose2d(100, 256, 4, 1, 0, bias=False),
            nn.BatchNorm2d(256), nn.ReLU(True),
            nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(True),
            nn.ConvTranspose2d(64, 3, 4, 2, 1, bias=False), nn.Tanh(),
        )

    @torch.no_grad()
    def sample(self, n):
        w = self[0].weight
        return self(torch.randn(n, 100, 1, 1, device=w.device, dtype=w.dtype))


class Discriminator(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Conv2d(3, 64, 4, 2, 1, bias=False), nn.LeakyReLU(0.2, True),
            nn.Conv2d(64, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128), nn.LeakyReLU(0.2, True),
            nn.Conv2d(128, 256, 4, 2, 1, bias=False),
            nn.BatchNorm2d(256), nn.LeakyReLU(0.2, True),
            nn.Conv2d(256, 1, 4, 1, 0, bias=False), nn.Flatten(),
        )


def init(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(m.weight, 0, 0.02)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.normal_(m.weight, 1, 0.02)
        nn.init.zeros_(m.bias)


class Trainer:
    def __init__(self, seed):
        torch.manual_seed(seed)
        self.g = Generator().apply(init).cuda()
        self.d = Discriminator().apply(init).cuda()
        self.g_opt, self.d_opt = [
            torch.optim.Adam(net.parameters(), lr=2e-4, betas=(0.5, 0.999), fused=True)
            for net in (self.g, self.d)
        ]
        self.images = torch.Generator(device="cuda").manual_seed(seed + 2)
        self.noise = torch.Generator(device="cuda").manual_seed(seed + 3)

    def update(self, train):
        ix = torch.randint(len(train), (128,), device="cuda", generator=self.images)
        real = train[ix].float().div_(127.5).sub_(1)
        z = torch.randn(128, 100, 1, 1, device="cuda", generator=self.noise)
        self.g_opt.zero_grad(set_to_none=True)
        fake = self.g(z)
        self.d_opt.zero_grad(set_to_none=True)
        logits_r, logits_f = self.d(real), self.d(fake.detach())
        d_loss = (F.binary_cross_entropy_with_logits(logits_r, torch.ones_like(logits_r))
                  + F.binary_cross_entropy_with_logits(logits_f, torch.zeros_like(logits_f)))
        d_loss.backward()
        self.d_opt.step()
        # Re-score the same fake batch with the updated D, with BN in train mode.
        self.d.requires_grad_(False)
        logits = self.d(fake)
        g_loss = F.binary_cross_entropy_with_logits(logits, torch.ones_like(logits))
        g_loss.backward()
        self.g_opt.step()
        self.d.requires_grad_(True)
        return torch.stack((g_loss.detach(), d_loss.detach()))

    def state(self):
        return dict(model=self.g.state_dict(), discriminator=self.d.state_dict(),
                    g_opt=self.g_opt.state_dict(), d_opt=self.d_opt.state_dict(),
                    cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(),
                    rng_x=self.images.get_state(), rng_z=self.noise.get_state())

    def restore(self, ckpt):
        self.g.load_state_dict(ckpt["model"])
        self.d.load_state_dict(ckpt["discriminator"])
        self.g_opt.load_state_dict(ckpt["g_opt"])
        self.d_opt.load_state_dict(ckpt["d_opt"])
        torch.set_rng_state(ckpt["cpu"])
        torch.cuda.set_rng_state(ckpt["cuda"])
        self.images.set_state(ckpt["rng_x"])
        self.noise.set_state(ckpt["rng_z"])

    @torch.no_grad()
    def preview(self, seed):
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.cuda.manual_seed(seed)
            batch = self.g.eval().sample(64)
            self.g.train()
        pixels = ((batch.clamp(-1, 1) + 1) * 127.5).round().byte()
        grid = pixels.reshape(8, 8, 3, 32, 32).permute(0, 3, 1, 4, 2)
        return grid.reshape(256, 256, 3).cpu().numpy()


def check():
    """Small synthetic test, including an uninterrupted vs reloaded Adam update."""
    trainer = Trainer(17)
    data = torch.randint(256, (257, 3, 32, 32), device="cuda", dtype=torch.uint8)
    assert trainer.d(trainer.g.sample(64)).shape == (64, 1)
    assert trainer.update(data).isfinite().all()
    buf = io.BytesIO()
    torch.save(trainer.state(), buf)
    expected = trainer.update(data)
    preview = trainer.preview(117)
    buf.seek(0)
    replay = Trainer(42)
    replay.restore(torch.load(buf, weights_only=True, map_location="cpu"))
    torch.testing.assert_close(replay.update(data), expected, rtol=0, atol=0)
    np.testing.assert_array_equal(replay.preview(117), preview)
    for net, clone in ((trainer.g, replay.g), (trainer.d, replay.d)):
        torch.testing.assert_close(net.state_dict(), clone.state_dict(), rtol=0, atol=0)
    print("C synthetic update, preview, and exact checkpoint replay passed.",
          "G and D parameters:", *[sum(p.numel() for p in net.parameters())
                                  for net in (trainer.g, trainer.d)])


def train(args):
    stats = json.loads((args.data / "audit.json").read_text(encoding="utf8"))["files"]["train"]
    path = args.data / "train.npy"
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != stats["npy_sha256"]:
            raise ValueError("Training array does not match the audited cache")
    data = torch.from_numpy(np.load(path)).cuda()
    if data.dtype != torch.uint8 or list(data.shape) != stats["shape"]:
        raise ValueError("Unexpected train.npy dtype or shape")
    trainer = Trainer(args.seed)
    start_step, previous = 0, 0.
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=True)
        if ckpt["config"]["train"] != stats or ckpt["config"]["seed"] != args.seed:
            raise ValueError("Resume requires the original training data and random seed")
        trainer.restore(ckpt)
        start_step, previous = ckpt["step"], ckpt["elapsed_sec"]
    if start_step >= args.steps:
        raise ValueError("--steps is the total target count, not the number of extra steps")
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.data / "train.txt", out / "train.txt")
    config = dict(command=[sys.executable, *sys.argv], train=stats, seed=args.seed,
                  images_seed=args.seed+2, latent_seed=args.seed+3, preview_seed=args.seed+100,
                  model="DCGAN32 local adaptation", latent_dim=100, steps=args.steps,
                  batch=128, lr=2e-4, betas=[0.5, 0.999], optim="fused Adam",
                  init="conv N(0,.02²), BN N(1,.02²) + 0", bias=False,
                  loss="BCEWithLogits (D real+fake, G non-saturating)", selection="last",
                  torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                  cuda=torch.version.cuda, tf32=False, amp=False,
                  g_params=sum(p.numel() for p in trainer.g.parameters()),
                  d_params=sum(p.numel() for p in trainer.d.parameters()))
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf8")
    print(config, flush=True)
    Image.fromarray(trainer.preview(config["preview_seed"])).save(out / f"grid_{start_step:06d}.png")
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    warm = min(10, args.steps - start_step - 1)
    timed_steps = 0
    timed_sec = 0.
    loss_sum = torch.zeros(2, device="cuda")
    interval = 0
    with (out / "metrics.csv").open("w", newline="", encoding="utf8") as stream:
        log = csv.writer(stream)
        log.writerow(["step", "g_loss", "d_loss", "elapsed_sec", "steps_per_sec", "peak_MiB"])
        for step in range(start_step + 1, args.steps + 1):
            if step > start_step + warm and not timed_steps:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
            loss_sum.add_(trainer.update(data))
            interval += 1
            if step > start_step + warm:
                timed_steps += 1
            if step % 100 and step != args.steps:
                continue
            torch.cuda.synchronize()
            if timed_steps:
                timed_sec += time.perf_counter() - t0
                timed_steps = 0
            losses = (loss_sum / interval).cpu().numpy()
            elapsed = time.perf_counter() - start + previous
            rate = max(0, step-start_step-warm) / timed_sec if timed_sec else 0.
            peak = torch.cuda.max_memory_allocated() / 2**20
            log.writerow([step, *losses, elapsed, rate, peak])
            stream.flush()
            if not np.isfinite(losses).all():
                raise FloatingPointError(f"Non-finite training loss by step {step}")
            loss_sum.zero_()
            interval = 0
            if step == 100 or not step % 500 or step == args.steps:
                grid = trainer.preview(config["preview_seed"])
                Image.fromarray(grid).save(out / f"grid_{step:06d}.png")
                print(f"C {step} G={losses[0]:.5f} D={losses[1]:.5f} "
                      f"{elapsed:.2f}s {rate:.2f} step/s", flush=True)
                tmp = out / "last.tmp"
                torch.save(dict(**trainer.state(), config=config, step=step,
                                elapsed_sec=elapsed), tmp)
                tmp.replace(out / "last.pt")
    torch.cuda.synchronize()
    summary = dict(step=step, elapsed_sec=time.perf_counter()-start+previous,
                   steps_per_sec=rate, timed_steps=step-start_step-warm,
                   train_sec=timed_sec, peak_MiB=peak,
                   g_params=config["g_params"], d_params=config["d_params"])
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("runs/C"))
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(4)
    if options.check:
        check()
    else:
        train(options)
