"""Local CelebA cache. Accept the original image zip/directory or the Kaggle mirror."""
import argparse
import hashlib
import io
import itertools
import json
import multiprocessing as mp
import os
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, __version__ as pillow_version

COUNTS = (162770, 19867, 19962)
CROP = (19, 39, 159, 179)


def sha256file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(4 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def partitions(raw):
    mapping = {}
    for row in raw.decode("utf-8-sig").splitlines():
        if not row.strip():
            continue
        name, category = row.replace(",", " ").split()
        if category.lower() == "partition":
            continue
        if name in mapping or category not in ("0", "1", "2"):
            raise ValueError(f"Duplicate filename or bad split: {row}")
        mapping[name] = int(category)
    # Also check official ordering, not just counts.
    index = 1
    for split, size in enumerate(COUNTS):
        for i in range(index, index + size):
            if mapping.get(f"{i:06}.jpg") != split:
                raise ValueError(f"Missing or unexpected partition for {i:06}.jpg")
        index += size
    if len(mapping) != sum(COUNTS):
        raise ValueError(f"Unexpected count: {len(mapping)}")
    return mapping


def decode(item):
    name, encoded = item
    try:
        with Image.open(io.BytesIO(encoded)) as im:
            if im.size != (178, 218) or im.mode != "RGB":
                raise ValueError(f"{name}: {im.size}, {im.mode}")
            rgb = im.convert("RGB")
            full_hash = hashlib.sha256(rgb.tobytes()).digest()
            small = rgb.crop(CROP).resize((32, 32), Image.Resampling.LANCZOS)
            pixels = small.tobytes()
            return name, pixels, full_hash, hashlib.sha256(pixels).digest()
    except Exception as err:
        raise ValueError(f"Failed to decode {name}") from err


def check_preview(items, out):
    preview = Image.new("RGB", (4 * (140 + 128), 140 * 2))
    batch = []
    for i, item in enumerate(items):
        _, pixels, _, _ = decode(item)
        with Image.open(io.BytesIO(item[1])) as im:
            # Independently reconstruct the central RGB crop by array slicing.
            arr = np.asarray(im.convert("RGB"))
            y, x = (np.array(arr.shape[:2]) - 140) // 2
            crop = Image.fromarray(arr[y:y+140, x:x+140])
            expected = crop.resize((32, 32), Image.Resampling.LANCZOS)
            if expected.tobytes() != pixels:
                raise ValueError("Unexpected crop or channel ordering")
            batch.append(np.asarray(expected).transpose(2, 0, 1))
            origin = (i % 4 * 268, i // 4 * 140)
            preview.paste(crop, origin)
            preview.paste(expected.resize((128, 128), Image.Resampling.NEAREST),
                          (origin[0] + 140, origin[1] + 6))
    preview.save(out / "local_crop_check.png")
    x = np.stack(batch)
    return dict(shape=list(x.shape), dtype=str(x.dtype), rgb_min=x.min((0,2,3)).tolist(),
                rgb_max=x.max((0,2,3)).tolist(), names=[n for n, _ in items])


def verify(out):
    """Independent cache integrity and cross-split content check (no model access)."""
    report = json.loads((out / "audit.json").read_text(encoding="utf8"))
    sets = {}
    result = {"within_split_extra_copies": {}, "cross_split_matches": {}}
    for key, info in report["files"].items():
        path = out / f"{key}.npy"
        manifest = out / f"{key}.txt"
        if sha256file(path) != info["npy_sha256"] or sha256file(manifest) != info["manifest_sha256"]:
            raise ValueError(f"Cache checksum failed: {key}")
        images = np.load(path, mmap_mode="r")
        if list(images.shape) != info["shape"] or images.dtype != np.uint8:
            raise ValueError(f"Unexpected shape or dtype: {key}")
        sets[key] = {hashlib.sha256(x).digest() for x in images}
        result["within_split_extra_copies"][key] = len(images) - len(sets[key])
    for a, b in itertools.combinations(sets, 2):
        result["cross_split_matches"][f"{a}/{b}"] = len(sets[a] & sets[b])
    if any(result["cross_split_matches"].values()):
        raise ValueError(result)
    print(result)
    (out / "verify.json").write_text(json.dumps(result, indent=2), encoding="utf8")


def prepare(args):
    start = time.monotonic()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if (out / "audit.json").exists():
        raise FileExistsError("Completed cache exists: use another --out")
    if args.source.is_dir():
        members = sorted(args.source.rglob("*.jpg"))
        names = [p.name for p in members]
        read = Path.read_bytes
    else:
        archive = zipfile.ZipFile(args.source)
        members = [p for p in archive.namelist() if p.lower().endswith(".jpg")]
        names = [p.rsplit("/", 1)[-1] for p in members]
        read = archive.read
        if args.partition is None:
            table, = [p for p in archive.namelist()
                      if p.endswith(("list_eval_partition.csv", "list_eval_partition.txt"))]
            raw = read(table)
    if args.partition:
        raw = args.partition.read_bytes()
    elif args.source.is_dir():
        raise ValueError("Image directory requires --partition")
    split = partitions(raw)
    sources = dict(zip(names, members))
    missing = split.keys() - sources.keys()
    extra = sources.keys() - split.keys()
    if missing or extra or len(sources) != len(members):
        raise ValueError(f"{len(missing)} missing, {len(extra)} extra, "
                         f"{len(members)-len(sources)} duplicate image names")
    normalized = "".join(f"{n} {split[n]}\n" for n in sorted(split))
    (out / "partition.normalized.txt").write_bytes(normalized.encode())
    preview = check_preview([(n, read(sources[n])) for n in sorted(split)[:8]], out)
    print("Preview:", preview, flush=True)
    # Process all official images, including those not selected for this experiment.
    converted = np.empty((sum(COUNTS), 3, 32, 32), np.uint8)
    seen = {"decoded_rgb": {}, "resized_rgb": {}}
    duplicates = {k: [] for k in seen}
    tasks = ((n, read(sources[n])) for n in sorted(sources))
    with mp.Pool(args.workers) as pool:
        for count, (n, pixels, rgb, small) in enumerate(
                pool.imap(decode, tasks, chunksize=64), 1):
            converted[int(n[:6])-1] = np.frombuffer(pixels, np.uint8).reshape(32,32,3).transpose(2,0,1)
            for key, digest in (("decoded_rgb", rgb), ("resized_rgb", small)):
                other = seen[key].setdefault(digest, n)
                if other != n:
                    duplicates[key].append(sorted([other, n]))
            if count % 20000 == 0:
                print(f"{count}/{len(split)} decoded in {time.monotonic()-start:.1f}s", flush=True)
    if not args.source.is_dir():
        archive.close()
    # Never drop training images. For exact cross-split collisions, exclude the
    # later copy from held-out candidates before the seeded draws and log it.
    excluded = set()
    for key in duplicates:
        for a, b in duplicates[key]:
            excluded.add(b)
    pools = [[n for n in sorted(split) if split[n] == k and (k == 0 or n not in excluded)]
             for k in range(3)]
    rng = np.random.default_rng(17)
    train = pools[0] if not args.subset else rng.choice(pools[0], 20000, replace=False).tolist()
    valid = rng.choice(pools[1], 12000, replace=False).tolist()
    test = rng.choice(pools[2], 10000, replace=False).tolist()
    selections = dict(train=train, val=valid[:2000], reference=valid[2000:], test=test)
    used = set()
    records = {}
    for key, selected in selections.items():
        if used.intersection(selected) or len(selected) != len(set(selected)):
            raise ValueError("Overlap or duplicate in selected filenames")
        used.update(selected)
        path = out / f"{key}.npy"
        manifest = out / f"{key}.txt"
        manifest.write_bytes(("\n".join(selected)+"\n").encode())
        arr = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8,
                                       shape=(len(selected), 3, 32, 32))
        for i in range(0, len(selected), 4096):
            arr[i:i+4096] = converted[[int(n[:6])-1 for n in selected[i:i+4096]]]
        arr.flush()
        records[key] = dict(shape=list(arr.shape), manifest_sha256=sha256file(manifest),
                            npy_sha256=sha256file(path))
        del arr
    report = dict(command=sys.argv, source=str(args.source), origin=args.origin,
                  source_sha256=None if args.source.is_dir() else sha256file(args.source),
                  partition_sha256=hashlib.sha256(raw).hexdigest(), split_counts=COUNTS,
                  crop_xyxy_exclusive=CROP, resize="Pillow LANCZOS", pillow=pillow_version,
                  numpy=np.__version__, preview=preview, seed=17, subset=args.subset,
                  duplicate_filenames=0, missing=0, decode_failures=0, selected_overlap=0,
                  duplicate_pairs=duplicates, cross_split_duplicates={
                      k: [p for p in pairs if split[p[0]] != split[p[1]]]
                      for k, pairs in duplicates.items()},
                  excluded_from_heldout=sorted(n for n in excluded if split[n] != 0),
                  files=records, elapsed_s=time.monotonic()-start)
    (out / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"Done {report['elapsed_s']:.1f}s", {k:len(v) for k,v in duplicates.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=Path("data/celeba.zip"))
    ap.add_argument("--partition", type=Path, help="Official TXT, or CSV with identical assignments")
    ap.add_argument("--origin", help="Download URL for provenance")
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    ap.add_argument("--subset", action="store_true", help="Use 20k training images only")
    ap.add_argument("--verify", action="store_true", help="Only recheck the existing cache")
    args = ap.parse_args()
    if not args.verify:
        prepare(args)
    verify(args.out)
