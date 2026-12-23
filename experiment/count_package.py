"""Local, non-overwriting replay bundle. Never archive real images or Inception features."""
import hashlib
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path("runs/scale_counts")


def members():
    for name in ("COUNTS_REPORT.md", "requirements.txt", "cf_random_sum_cnn.py", "evaluate.py", "prepare.py",
                 "experiment/model.py", "experiment/grouped_cnn.py", "experiment/grouped_check.py",
                 "experiment/train.py", "experiment/sample.py", "experiment/diagnostics.py"):
        yield Path(name)
    yield from sorted(Path("experiment").glob("count_*.py"))
    history = Path("runs/G")
    for name in ("config.json", "pairs.npz", "best.pt", "last.pt", "metrics.csv", "grid_010000.png",
                 "eval/external.csv", "eval/external.json", "eval/locked.json"):
        yield history/name
    for folder in (history/"last", ROOT):
        for p in sorted(folder.rglob("*")):
            if not p.is_file() or p.suffix not in (".json", ".npz", ".csv", ".txt", ".pt", ".npy", ".png"):
                continue
            if "features" in p.parts and p.suffix != ".csv":
                continue
            if p.suffix == ".npy" and p.name not in ("images.npy", "raw.npy", "train_indices.npy"):
                continue
            yield p


def main():
    dest = Path("CelebA32_scale_counts.zip")
    with ZipFile(dest, "x", compression=ZIP_DEFLATED, compresslevel=2) as z:
        for p in members():
            z.write(p, p.as_posix())
    with ZipFile(dest) as z:
        assert z.testzip() is None
        assert len(z.namelist()) == len(set(z.namelist()))
        assert sum(n.endswith("/last/images.npy") for n in z.namelist()) == 7
        print(len(z.namelist()), "files;", dest.stat().st_size, "bytes")
    with dest.open("rb") as stream:
        print(hashlib.file_digest(stream, "sha256").hexdigest(), dest)


if __name__ == "__main__":
    main()
