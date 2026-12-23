"""Score the six fixed 10k endpoints and historical G, validation reference first.

python -u -m experiment.count_eval --root runs/scale_counts
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch

import evaluate
from cf_random_sum_cnn import ecf, generator
from .diagnostics import dump
from .sample import read_model
from .train import load, norm, pixels, setup


HISTORY = Path("runs/G")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def table(path, key="model"):
    with path.open(newline="", encoding="utf8") as f:
        return {r[key]: r for r in csv.DictReader(f)}


def inspect(name, folder, baseline):
    """Check the recorded selection, but score only last, never the selected best."""
    path = folder / "last.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    best = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    cfg = state["config"]
    historical = name == "G128"
    assert cfg["variant"] == name[0] and cfg["batch"] == (128 if historical else 1024)
    assert cfg["freq"] == 256 and state["step"] == cfg["steps"] == 10000
    for key in ("manifests", "lr", "betas", "eps", "anneal", "rgb_init"):
        assert cfg[key] == baseline[key], (name, key)
    for key, seed in baseline["seeds"].items():
        assert cfg["seeds"][key] == seed, (name, key)
    for key in ("hi", "lo"):
        assert cfg["calibration"][key] == baseline["calibration"][key]
    if not historical:
        assert cfg["branch"] == name.split("_")[1]
    assert 0 < best["step"] == state["best_step"] <= 10000 and best["step"] % 500 == 0
    assert math.isclose(sum(best["validation"])/3, state["best"], abs_tol=1e-10)
    assert best["config"]["variant"] == cfg["variant"]
    assert len(state["validation"]) == 3
    assert all(int(v["step"]) == 10000 for v in state["adam"]["state"].values())

    samples = folder / "last"
    info = read(samples / "samples.json")
    assert info["sha256"] == evaluate.digest(path)
    assert info["step"] == state["step"] and info["validation"] == state["validation"]
    assert info["n"] == evaluate.N and info["seed"] == 217 and info["fixed_seed"] == 117
    assert info["preview_match"]
    with Image.open(samples / "fixed.png") as fixed, Image.open(folder / "grid_010000.png") as grid:
        np.testing.assert_array_equal(np.asarray(fixed), np.asarray(grid))
    imgs = np.load(samples / "images.npy", mmap_mode="r")
    assert imgs.shape == (10000, 3, 32, 32) and imgs.dtype == np.uint8
    raw = np.load(samples / "raw.npy")
    np.testing.assert_array_equal(pixels(torch.from_numpy(raw)), imgs[:len(raw)])
    log = table(folder / "metrics.csv", "step")
    val = state["validation"]
    row = dict(model=name, step=state["step"], batch=cfg["batch"], freq=cfg["freq"],
               params=cfg["params"], best_step=state["best_step"], best=state["best"],
               val_hi=val[0], val_mid=val[1], val_lo=val[2], val_mean=sum(val)/3,
               val_new=None if historical else state["val_new"],
               outside=info["outside"], raw_var=info["raw_var"], sample_batch=info["batch"],
               seconds=info["seconds"], images_sec=info["images_sec"],
               elapsed_sec=float(log["10000"]["elapsed_sec"]),
               peak_MiB=max(float(r["peak_MiB"]) for r in log.values() if r["peak_MiB"]),
               checkpoint_sha256=info["sha256"], images_sha256=evaluate.digest(samples / "images.npy"),
               best_sha256=evaluate.digest(folder / "best.pt"))
    if historical:
        prior = read(HISTORY / "eval/locked.json")["G/last"]
        assert cfg == baseline and val == prior["validation"]
        for key in ("images_sha256", "checkpoint_sha256"):
            assert row[key] == prior[key]
    return row, cfg["calibration"].get("new")


def score(split, folders, rows, out, baseline):
    """Use one shared, content-addressed feature store, but split-specific KID draws."""
    labels = {k: (p / "last").relative_to("runs").as_posix() for k, p in folders.items()}
    print("Real population:", split, flush=True)
    evaluate.main(list(labels.values()), output=out / split, real_split=split,
                  feature_cache=out / "features", read_caches=(HISTORY / "eval/features",))
    assert read(out / split / "external.json") == read(HISTORY / "eval/external.json")
    metrics = table(out / split / "external.csv")
    prefix = "ref_" if split == "reference" else ""
    for name, row in rows.items():
        item = metrics[labels[name]]
        if "protocol" in row:
            assert row["protocol"] == item["protocol"]
        assert item["images_sha256"] == row["images_sha256"]
        assert item[split+"_sha256"] == baseline["manifests"][split]["npy_sha256"]
        row["protocol"] = item["protocol"]
        for key in ("fid", "kid", "kid_std"):
            row[prefix+key] = float(item[key])
        if split == "test" and name == "G128":
            old = table(HISTORY / "eval/external.csv")["G/last"]
            for key in ("test_sha256", "images_sha256", "protocol"):
                assert item[key] == old[key]
            for key in ("fid", "kid", "kid_std"):
                assert math.isclose(row[key], float(old[key]), rel_tol=1e-6, abs_tol=1e-8)


@torch.no_grad()
def raw_scores(folders, rows, hi, lo, new):
    """No clipping or sampling. Keep the fourth bandwidth out of both three-scale means."""
    setup()
    val = norm(load("val"))
    t_new = torch.randn(512, 3, 32, 32, device="cuda", generator=generator("cuda", 67))
    t_new = t_new / (math.sqrt(2)*new)
    val_target = ecf(val, t_new)
    test = norm(load("test"))
    z = torch.randn(1024, 3072, device="cuda", generator=generator("cuda", 417))
    bank = []
    for sigma in (hi, math.sqrt(hi*lo), lo, new):
        t = z / (math.sqrt(2)*sigma)
        bank.append((t, ecf(test, t)))

    for name, folder in folders.items():
        row = rows[name]
        path = folder / "last.pt"
        assert evaluate.digest(path) == row["checkpoint_sha256"]
        model, _ = read_model(path)
        assert sum(p.numel() for p in model.parameters() if p.requires_grad) == row["params"]

        def mse(t, target):
            prediction = torch.cat([model.cf(chunk) for chunk in t.split(128)])
            result = (prediction-target).abs().square().mean().item()
            assert math.isfinite(result)
            return result

        val_new = mse(t_new, val_target)
        if name == "G128":
            row["val_new"] = val_new
        else:
            np.testing.assert_allclose(val_new, row["val_new"], rtol=2e-4, atol=2e-7)
        scores = [mse(t, target) for t, target in bank]
        row.update(zip(("test_hi", "test_mid", "test_lo", "test_new"), scores))
        row["test_mean"] = sum(scores[:3])/3
        print(name, "test CF", scores, "three-scale mean", row["test_mean"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/scale_counts"))
    args = parser.parse_args()
    root = Path("runs") / args.root.resolve().relative_to(Path("runs").resolve())
    out = root / "eval"
    baseline = read(HISTORY / "config.json")
    cal = baseline["calibration"]
    folders = {"G128": HISTORY}
    for variant in "GKJ":
        for branch in ("old", "new"):
            name = f"{variant}_{branch}"
            folders[name] = root / name
    rows, scales = {}, set()
    for name, folder in folders.items():
        rows[name], new = inspect(name, folder, baseline)
        if name != "G128":
            scales.add(new)
    new, = scales
    assert 0 < new < cal["lo"]
    with np.load(HISTORY / "pairs.npz") as pairs:
        assert abs(np.exp(-pairs["d2"]/(4*new**2)).mean() - 10/1034) < 1e-12

    def check_split(split):
        meta = baseline["manifests"][split]
        for ext, key in (("txt", "manifest_sha256"), ("npy", "npy_sha256")):
            assert evaluate.digest(Path(f"data/{split}.{ext}")) == meta[key]

    for split in ("train", "val", "reference"):
        check_split(split)
    # Bind checkpoints and generated bytes to the validation-reference comparison.
    # Only the predeclared 10k endpoint is eligible for either comparison.
    score("reference", folders, rows, out, baseline)
    lock = dict(selection="all last.pt at 10000; no ranking or exclusion", seed=217,
                sigma_hi=cal["hi"], sigma_old=cal["lo"], sigma_new=new,
                manifests=baseline["manifests"], records=rows)
    path = out / "locked.json"
    if path.exists():
        assert read(path) == lock, "Inputs or protocol changed since validation"
    else:
        path.write_text(json.dumps(lock, indent=2, allow_nan=False), encoding="utf8")
    print("Locked all endpoints:", evaluate.digest(path), flush=True)
    check_split("test")
    score("test", folders, rows, out, baseline)
    torch.cuda.empty_cache()
    raw_scores(folders, rows, cal["hi"], cal["lo"], new)
    dump(list(rows.values()), out / "results.csv")


if __name__ == "__main__":
    main()
