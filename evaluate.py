"""Evaluate lossless CelebA32 arrays with Clean-FID features (not training code).

python evaluate.py --check                     # only synthetic inputs
python evaluate.py reference A/last A/best     # may add other runs later
python evaluate.py B/last C/last D/last E/last
"""
import argparse
import csv
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(Path(__file__).resolve().parent / ".deps"))
import numpy as np
import PIL
from PIL import Image
import scipy
from scipy.linalg import sqrtm
import torch
from cleanfid import fid
from cleanfid.downloads_helper import inception_url
from cleanfid.inception_torchscript import InceptionV3W
from cleanfid.resize import build_resizer


WEIGHTS = Path("inception-2015-12-05.pt")
WEIGHT_HASH = "f58cb9b6ec323ed63459aa4fb441fe750cfe39fafad6da5cb504a16f19e958f4"
OUT = Path("runs")
CACHE = OUT / "features"
DEVICE = torch.device("cuda:0")
N = 10000
SEED = 17031
SUBSETS = 100
SUBSIZE = 1000


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_model(batch, n):
    if not WEIGHTS.exists():
        temp = WEIGHTS.with_suffix(".partial")
        torch.hub.download_url_to_file(inception_url, str(temp), hash_prefix=WEIGHT_HASH)
        temp.replace(WEIGHTS)
    if digest(WEIGHTS) != WEIGHT_HASH:
        raise ValueError("Inception weights do not match the verified NVIDIA download.")
    # Exactly the 'clean' factory, without DataParallel or implicit downloading.
    model = InceptionV3W(str(WEIGHTS.parent), download=False, resize_inside=False).eval().to(DEVICE)
    # JIT profiles the first call of each shape before optimizing. Warm both
    # full and partial batches, so no measured sample uses the cold execution.
    for count in sorted({min(batch, n), n % batch} - {0}):
        x = torch.zeros((count, 3, 299, 299), device=DEVICE)
        for _ in range(2):
            model(x)
    torch.cuda.synchronize()
    return model


def extract(images, model, batch, workers):
    """Use the actual clean-fid PIL resizer, overlapping CPU work with the GPU.

    A copy event prevents writers from reusing a pinned buffer while queued.
    Two buffers bound memory even when the accelerator is busy.
    """
    resize = build_resizer("clean")
    cpu = [torch.empty((batch, 3, 299, 299), pin_memory=True) for _ in range(2)]
    copies = [torch.cuda.Event() for _ in cpu]
    result = []

    def prepare(dst, src):
        dst[:] = resize(src.transpose(1, 2, 0)).transpose(2, 0, 1)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, start in enumerate(range(0, len(images), batch)):
            b = i % 2
            if i >= 2:
                copies[b].synchronize()
            chunk = images[start:start + batch]
            buf = cpu[b][:len(chunk)]
            list(pool.map(prepare, buf.numpy(), chunk))
            inputs = buf.to(DEVICE, non_blocking=True)
            copies[b].record()
            result.append(model(inputs))
    return torch.cat(result).cpu().numpy()


def moments(features):
    x = features.double()
    mean = x.mean(0)
    x = x - mean
    return mean, x.T @ x / (len(x) - 1)


def psd_root(values):
    if values.min().item() < -1e-10 * max(1., values.max().item()):
        raise ValueError("Non-PSD covariance product beyond round-off.")
    return values.clamp_min(0).sqrt()


def reference_stats(features):
    mu, cov = moments(features)
    w, q = torch.linalg.eigh(cov)
    # S S^T = cov even if cov is singular.
    return mu, cov.trace(), q * psd_root(w)


def frechet(ref, features):
    # scipy >=1.18 dropped sqrtm(...,disp=False) used by clean-fid 0.1.35.
    # tr sqrt(C1 C2) = sum sqrt(eigenvalues(S^T C2 S)), C1 = S S^T.
    mu1, trace1, s = ref
    mu2, cov = moments(features)
    cross = s.T @ cov @ s
    ev = torch.linalg.eigvalsh((cross + cross.T) * .5)
    return ((mu1 - mu2).square().sum() + trace1 + cov.trace() - 2 * psd_root(ev).sum()).item()


def kid(real, fake, times=SUBSETS, size=SUBSIZE):
    # Match cleanfid.fid.kernel_distance, keeping every signed estimate.
    rng = np.random.RandomState(SEED)
    draws = np.array([(rng.choice(len(fake), size, replace=False),
                       rng.choice(len(real), size, replace=False)) for _ in range(times)])
    indices = torch.as_tensor(draws, dtype=torch.long, device=real.device)
    estimates = []
    for a, b in indices.unbind(0):
        x, y = fake[a], real[b]
        within = (1 + x @ x.T / x.shape[1]) ** 3 + (1 + y @ y.T / y.shape[1]) ** 3
        between = (1 + x @ y.T / x.shape[1]) ** 3
        within.fill_diagonal_(0)
        estimates.append(within.sum(dtype=torch.float64) / (size * (size - 1))
                         - 2 * between.sum(dtype=torch.float64) / size**2)
    return torch.stack(estimates).cpu().numpy()


def check(model, workers, cache=CACHE):
    # Exercise both buffers, a short last batch and the official PNG path.
    rng = np.random.default_rng(123)
    images = rng.integers(0, 256, (21, 3, 32, 32), dtype=np.uint8)
    feats = extract(images, model, 8, workers)
    with tempfile.TemporaryDirectory(dir=cache) as folder:
        paths = [Path(folder) / f"{i}.png" for i in range(len(images))]
        for path, x in zip(paths, images):
            Image.fromarray(x.transpose(1, 2, 0)).save(path)
        expected = fid.get_files_features([str(p) for p in paths], model=model, num_workers=0,
                                          batch_size=8, device=DEVICE, mode="clean", verbose=False)
    assert feats.shape == (len(images), 2048) and np.isfinite(feats).all()
    np.testing.assert_allclose(feats, expected, rtol=1e-5, atol=2e-5)
    x, y = rng.normal(size=(2, 512, 64))
    a, b = (torch.as_tensor(z, device=DEVICE) for z in (x, y))
    distance = frechet(reference_stats(a), b)
    c1, c2 = (np.cov(z, rowvar=False) for z in (x, y))
    direct = np.sum((x.mean(0) - y.mean(0))**2) + np.trace(c1 + c2 - 2*sqrtm(c1 @ c2)).real
    np.testing.assert_allclose(distance, direct, atol=1e-10, rtol=0)
    np.random.seed(SEED)
    native = fid.kernel_distance(x, y, num_subsets=20, max_subset_size=64)
    ours = kid(a, b, times=20, size=64).mean()
    np.testing.assert_allclose(ours, native, atol=1e-12, rtol=0)
    print(json.dumps(dict(check="synthetic only", features=list(feats.shape),
                          png_max_abs_error=float(np.max(np.abs(feats - expected))),
                          fid_abs_error=abs(distance - direct), kid_abs_error=abs(ours - native),
                          weights_sha256=WEIGHT_HASH), indent=2))


def get_features(path, config, model, args, cache=CACHE, read_caches=()):
    key = digest(path)
    filename = f"{config}_{key}.npy"
    # Shared content-addressed features may be read by an isolated comparison.
    # All new features and KID draws go only to the designated output tree.
    cache_file = next((d / filename for d in (CACHE, *read_caches) if (d / filename).exists()),
                      cache / filename)
    if not cache_file.exists():
        images = np.load(path, allow_pickle=False, mmap_mode="r")
        if images.shape != (N, 3, 32, 32) or images.dtype != np.uint8:
            raise ValueError(f"{path}: expected [{N},3,32,32] uint8 RGB")
        t = time.perf_counter()
        feats = extract(images, model, args.batch, args.workers)
        print(f"{path}: {len(feats)} features in {time.perf_counter() - t:.2f} s", flush=True)
        temp = cache_file.with_suffix(".tmp.npy")
        np.save(temp, feats)
        temp.replace(cache_file)
    feats = np.load(cache_file, allow_pickle=False)
    if feats.shape != (N, 2048) or feats.dtype != np.float32 or not np.isfinite(feats).all():
        raise ValueError(f"Invalid features in {cache_file}")
    return torch.from_numpy(feats).to(DEVICE), key


def source(token):
    if token == "reference":
        return "reference", Path("data/reference.npy")
    p = Path(token)
    if p.name == "images.npy":
        p = p.parent
    if p.parts and p.parts[0] == "runs":
        p = p.relative_to(OUT)
    path = OUT / p / "images.npy"
    label = path.parent.resolve().relative_to(OUT.resolve()).as_posix()
    return label, path


@torch.no_grad()
def main(argv=None, *, output=OUT, real_split="test", feature_cache=None, read_caches=()):
    if real_split not in ("test", "reference"):
        raise ValueError("Expected the official test or disjoint validation reference")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", help="reference, A/last, A/best, runs/B/last/images.npy, ...")
    parser.add_argument("--check", action="store_true", help="check on synthetic data only")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--batch", type=int, default=80)
    args = parser.parse_args(argv)
    if not args.runs and not args.check:
        parser.error("Specify run names or --check.")
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    # Features can be shared between comparisons. KID draws depend on both
    # populations and must stay separate for each choice of real split.
    draws = output / "features"
    draws.mkdir(parents=True, exist_ok=True)
    cache = feature_cache or draws
    cache.mkdir(parents=True, exist_ok=True)
    if args.check:
        return check(load_model(8, 21), args.workers, cache)
    model = load_model(args.batch, N)
    protocol = dict(clean_fid=version("clean-fid"), torch=str(torch.__version__),
                    torchvision=version("torchvision"), pillow=PIL.__version__, numpy=np.__version__,
                    scipy=scipy.__version__, gpu=torch.cuda.get_device_name(0), tf32=False,
                    weights_url=inception_url, weights_sha256=WEIGHT_HASH, dimensions=2048,
                    n=N, split="CelebA official test; reference = disjoint validation",
                    data="uint8 RGB NCHW 32x32; fake round(127.5*(clip(x,-1,1)+1))",
                    mode="clean", resize="cleanfid.build_resizer: PIL float F bicubic 299x299 per channel; clip 0..255, no requantization",
                    batch=args.batch, fid="float64 mean and sample covariance, symmetric PSD eigenvalue trace",
                    kid="unbiased (1+x.y/2048)^3, float32 products, float64 sums, std ddof=1",
                    kid_seed=SEED, kid_subsets=SUBSETS, kid_n=SUBSIZE, replace=False)
    config = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()[:16]
    table = output / "external.csv"
    with (output / "evaluate_commands.txt").open("a", encoding="utf-8") as log:
        print(subprocess.list2cmdline([sys.executable, *sys.argv]), file=log)
    rows = {}
    if table.exists():
        with table.open(encoding="utf-8", newline="") as file:
            rows = {row["model"]: row for row in csv.DictReader(file)}
    real_key = real_split + "_sha256"
    real, real_hash = get_features(Path(f"data/{real_split}.npy"), config, model, args, cache, read_caches)
    if any(row["protocol"] != config or row.get(real_key) != real_hash for row in rows.values()):
        raise ValueError("Existing results use a different protocol or real split; do not merge.")
    (output / "external.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    ref = reference_stats(real)
    for token in args.runs:
        name, path = source(token)
        fake, key = get_features(path, config, model, args, cache, read_caches)
        if name in rows and rows[name]["images_sha256"] != key:
            raise ValueError(f"{name} changed: use a new run directory.")
        distance = frechet(ref, fake)
        estimates = kid(real, fake)
        if not np.isfinite(distance) or not np.isfinite(estimates).all():
            raise ValueError(f"Non-finite metrics for {name}")
        row = dict(model=name, n=N, fid=distance, kid=float(estimates.mean()),
                   kid_std=float(estimates.std(ddof=1)), protocol=config,
                   **{real_key: real_hash}, images_sha256=key)
        print(json.dumps(row), flush=True)
        rows[name] = row
        np.savetxt(draws / f"kid_{config}_{key}.csv", estimates, header="kid", comments="")
        temp = table.with_suffix(".tmp")
        with temp.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(rows.values())
        temp.replace(table)


if __name__ == "__main__":
    main()
