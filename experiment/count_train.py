"""Paired 1024-image experiment. One common 8000-step trunk per architecture."""
import argparse
import csv
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np
from PIL import Image, ImageDraw
import torch

from cf_random_sum_cnn import ecf, generator, validation_bank
from prepare import sha256file
from .count_cnn import Generator, G
from .train import Step, calibrate, grid, load, norm, pixels, preview, save, setup

HISTORY = Path("runs/G")
BATCH = 1024
ROOT = Path("runs/scale_counts")


def calibration(root, x, base):
    for split, n in (("train", 162770), ("val", 2000), ("reference", 10000), ("test", 10000)):
        spec = base["manifests"][split]
        assert spec["shape"] == [n, 3, 32, 32]
        for ext, key in (("npy", "npy_sha256"), ("txt", "manifest_sha256")):
            assert sha256file(Path(f"data/{split}.{ext}")) == spec[key]
    if not (root/"pairs.npz").exists():
        assert calibrate(x, root) == base["calibration"]
    cal = base["calibration"].copy()
    with np.load(HISTORY/"pairs.npz") as old, np.load(root/"pairs.npz") as current:
        for key in ("indices", "d2"):
            np.testing.assert_array_equal(current[key], old[key])
        d2 = current["d2"]
    assert d2.shape == (8192,)

    def power(s):
        return float(np.exp(-d2/(4*s*s)).mean())

    l, r = 0., cal["lo"]
    for _ in range(54):
        mid = (l+r)/2
        if power(mid) < 10/(BATCH+10):
            l = mid
        else:
            r = mid
    cal["new"] = r
    levels = {}
    for key, target in (("hi", .8), ("lo", 10/138), ("new", 10/1034)):
        p = power(cal[key])
        assert abs(p-target) < 1e-12
        levels[key] = dict(sigma=cal[key], power=p, snr128=128*p/(1-p), snr1024=BATCH*p/(1-p))
    print("Target ECF power and SNR:", levels, flush=True)
    cal["levels"] = levels
    return cal


def sigma(k, branch, cal):
    hi, old, new = (cal[key] for key in ("hi", "lo", "new"))
    if k < 8000:
        return hi*(old/hi)**(max(k-1, 0)/7999)
    if branch == "new" and k > 8000:
        return old*(new/old)**((k-8000)/1000) if k < 9000 else new
    return old


@torch.no_grad()
def initialize(v, rgb):
    torch.manual_seed(17)
    model = G() if v == "G" else Generator(v)
    model.rgb.bias.copy_(rgb.cpu())
    return model


def make_bank(valid, cal):
    bank = validation_bank(valid, cal["hi"], cal["lo"], "cuda", 17)
    z = torch.randn(512, 3, 32, 32, generator=generator("cuda", 67), device="cuda")
    t = z/(math.sqrt(2)*cal["new"])
    bank.append((t, ecf(valid, t)))
    return bank


@torch.no_grad()
def log(engine, k, scale):
    m = engine.model
    row = dict(step=k, sigma=scale)
    if k:
        row.update(loss=engine.loss.item(), grad_norm=engine.grad.item(),
                   pred_abs=engine.pred.abs().mean().item(), data_abs=engine.target.abs().mean().item(),
                   pred_power=engine.pred.abs().square().mean().item(),
                   data_power=engine.target.abs().square().mean().item(),
                   below_1e_4=(engine.pred.abs()<1e-4).float().mean().item())
        for name, p in m.named_parameters():
            row["grad_"+name] = p.grad.norm().item()*max(1., row["grad_norm"]+1e-6)
    for j, layer in enumerate(m.layers, 1):
        if hasattr(layer, "rates"):
            lam, r = layer.rates()
            row.update(lambda_mean=lam.mean().item(), r_mean=r.mean().item())
            mean = 1 + lam
        elif hasattr(layer, "logits"):
            p = layer.probability()
            for i in range(4):
                row[f"L{j}_p{i+1}"] = p[:, i].mean().item()
            mean = p @ p.new_tensor([1, 2, 3, 4])
        else:
            p = layer.probability()
            row[f"L{j}_p2"] = (1-layer.drop)*p.mean().item()
            mean = (1-layer.drop)*(1+p)
        row[f"L{j}_EN"] = mean.mean().item()
    assert all(math.isfinite(v) for v in row.values()), row
    return row


def snapshot(rows, path):
    im = Image.new("RGB", (720, 260), "white")
    draw = ImageDraw.Draw(im)
    for j, (field, color) in enumerate((("loss", "#16708c"), ("mean", "#ce5223"), ("val_new", "#6f53aa"))):
        draw.text((50+j*205, 5), field, fill=color)
        series = [(50+int(r["step"])*.064, 32-50*math.log10(max(float(r[field]), 1e-5)))
                  for r in rows if r.get(field)]
        if len(series) > 1:
            draw.line(series, fill=color, width=2)
    for i in range(5):
        draw.text((7, 26+50*i), f"1e-{i}", fill="black")
    for i in range(6):
        draw.text((42+128*i, 240), str(2000*i), fill="black")
    im.save(path)


def read_state(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def restore(engine, path, cfg):
    state = read_state(path)
    assert state["config"] == cfg
    engine.restore(state)
    for key, value in engine.state().items():
        torch.testing.assert_close(value, state[key], rtol=0, atol=0, check_device=False)
    assert all(int(v["step"]) == state["step"] for v in state["adam"]["state"].values())
    return state


def write_rows(folder, rows):
    path = folder/"metrics.csv"
    with path.with_suffix(".tmp").open("w", newline="") as f:
        writer = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix(".tmp").replace(path)


def stage(root, engine, cfg, bank, resume):
    v, branch = cfg["variant"], cfg["branch"]
    folder = root/f"{v}_{branch}"
    stop = {"smoke": 100, "trunk": 8000, "old": 10000, "new": 10000}[branch]
    parent = root/f"{v}_trunk"
    origin = folder/"last.pt"
    restarting = resume and origin.exists()
    if not restarting:
        folder.mkdir(exist_ok=False)
    if branch in ("old", "new"):
        cfg = dict(cfg, parent_sha256=sha256file(parent/"last.pt"))
    if restarting:
        state = restore(engine, origin, cfg)
    elif branch in ("old", "new"):
        # Re-read the checkpoint even for the first branch, never reuse the previous tail.
        state = restore(engine, parent/"last.pt", dict_without_parent(cfg))
        assert state["step"] == 8000
        shutil.copyfile(parent/"best.pt", folder/"best.pt")
        print(v, branch, "exact model/Adam/RNG restore", cfg["parent_sha256"], flush=True)
    else:
        state = None
    if state is not None:
        start, best, selected, offset = (state[key] for key in ("step", "best", "best_step", "elapsed_sec"))
        rows = state["history"]
        if start == stop:
            return
    else:
        start, best, selected, offset = 0, math.inf, None, 0.
        rows = []
    (folder/"config.json").write_text(json.dumps(cfg, indent=2))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    begin = time.perf_counter()
    for k in range(start+1 if state is not None else 0, stop+1):
        scale = sigma(k, branch, cfg["calibration"])
        if k:
            engine.update(scale)
            assert engine.indices.shape == (BATCH,) and engine.batch.shape == (BATCH, 3072)
            assert engine.t.shape == (256, 3072)
        if k%100 and k != 8001:
            continue
        row = log(engine, k, scale)
        if k == 8001:
            # Verify both the exact indices and standard normal direction at the fork.
            rx = generator("cuda", 19).set_state(state["x_rng"])
            rt = generator("cuda", 20).set_state(state["t_rng"])
            ix = torch.randint(len(engine.x), (BATCH,), device="cuda", generator=rx)
            z = torch.empty_like(engine.t).normal_(generator=rt)
            assert torch.equal(engine.indices, ix) and torch.equal(engine.batch, norm(engine.x[ix]).flatten(1))
            assert torch.equal(engine.t, z.div_(math.sqrt(2)*scale))
        checkpoint = k%500 == 0 or k == stop
        if checkpoint:
            ims = preview(engine.model)
            grid(pixels(ims), folder/f"grid_{k:06d}.png")
            with torch.no_grad():
                val = [(engine.model.cf(t)-target).abs().square().mean().item() for t,target in bank]
            assert all(map(math.isfinite, val)) and ims.isfinite().all()
            score = sum(val[:3])/3
            row.update(coarse=val[0], mid=val[1], fine=val[2], mean=score, val_new=val[3],
                       outside=(ims.abs()>1).float().mean().item())
            if k and not k%500 and score < best:
                best, selected = score, k
        row.update(elapsed_sec=offset+time.perf_counter()-begin, peak_MiB=torch.cuda.max_memory_allocated()/2**20)
        rows.append(row)
        write_rows(folder, rows)
        if checkpoint:
            print(v, branch, k, "val", round(score, 7), "new", round(val[3], 7),
                  "best", selected, "sec", round(row["elapsed_sec"], 2), flush=True)
            snapshot(rows, folder/f"curve_{k:06d}.png")
            payload = dict(**engine.state(), config=cfg, step=k, best=best, best_step=selected,
                           elapsed_sec=row["elapsed_sec"], validation=val[:3], val_new=val[3], history=rows)
            if selected == k:
                save(payload, folder/"best.pt")
            save(payload, origin)


def dict_without_parent(cfg):
    return dict({k: v for k, v in cfg.items() if k != "parent_sha256"}, branch="trunk")


def run(root, smoke, resume, variants):
    setup()
    root.mkdir(exist_ok=True, parents=True)
    base = json.loads((HISTORY/"config.json").read_text())
    x, valid = load("train"), norm(load("val"))
    rgb = (x.sum((0,2,3), dtype=torch.float64)/(len(x)*1024*127.5)-1).float()
    assert rgb.tolist() == base["rgb_init"]
    cal = calibration(root, x, base)
    bank = make_bank(valid, cal)
    reference = initialize("G", rgb).state_dict()
    shared = {k: v for k,v in reference.items() if not k.endswith(".logit")}
    for v in variants:
        model = initialize(v, rgb)
        for key, tensor in shared.items():
            assert torch.equal(model.state_dict()[key], tensor), key
        params = sum(p.numel() for p in model.parameters())
        assert params == (1174431 if v == "G" else 1174615)
        assert sum(p.numel() for p in model.parameters() if p.shape[-2:] == (3,3)) == 1163808
        cfg = {key: base[key] for key in ("lr", "betas", "eps", "steps", "anneal", "seeds", "manifests", "rgb_init")}
        cfg.update(variant=v, batch=BATCH, freq=256, params=params, calibration=cal, clip=1.,
                   shared_init_equal=list(shared), sample_seed=217, capture=True, tf32=False,
                   torch=str(torch.__version__), gpu=torch.cuda.get_device_name(), loss="global_joint_cf_mse")
        if v == "G":
            cfg.update(drop=.05, extra=.25)
        else:
            cfg.update(lambda_init=3/16, r_init=45/83, pi_init=[.8525,.1175,.02,.01],
                       gamma_shape=2 if v == "J" else None)
        engine = Step(model.cuda(), x, batch_size=BATCH)
        if smoke:
            graph_test(engine)
        for branch in (("smoke",) if smoke else ("trunk", "old", "new")):
            stage(root, engine, dict(cfg, branch=branch), bank, resume)
        if not smoke:
            a, b = [read_state(root/f"{v}_{branch}"/"last.pt") for branch in ("old", "new")]
            assert a["config"]["parent_sha256"] == b["config"]["parent_sha256"]
            for key in ("x_rng", "t_rng", "cpu_rng", "cuda_rng"):
                assert torch.equal(a[key], b[key]), key
            print(v, "paired streams at step 10000 identical", flush=True)
        del engine, model
        torch.cuda.empty_cache()


def graph_test(engine):
    """Compare the captured 256-frequency graph to four eager blocks on the same batch."""
    from copy import deepcopy
    ref = deepcopy(engine.model)
    ix = torch.randint(len(engine.x), (BATCH,), device="cuda", generator=generator("cuda", 19))
    engine.batch.copy_(norm(engine.x[ix]).flatten(1))
    engine.t.normal_(generator=generator("cuda", 20)).div_(math.sqrt(2)*10.56)
    engine.graph.replay()
    loss = 0.
    for t in engine.t.split(64):
        part = (ref.cf(t)-ecf(engine.batch, t)).abs().square().sum()/256
        part.backward()
        loss += part.detach()
    torch.testing.assert_close(engine.loss, loss, atol=2e-6, rtol=1e-5)
    largest = 0.
    for p, q in zip(engine.model.parameters(), ref.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad, atol=5e-6, rtol=2e-4)
        largest = max(largest, float((p.grad-q.grad).abs().max()))
    print("Graph vs chunked:", engine.batch.shape, engine.t.shape, engine.loss.item(), loss.item(), largest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--variants", nargs="+", choices=list("GKJ"), default=list("GKJ"))
    args = parser.parse_args()
    run(args.root, args.smoke, args.resume, args.variants)
