"""Create a non-overwriting local A/G archive; exclude real images and features."""
import hashlib
from pathlib import Path
import zipfile


def collect():
    for name in ("G_REPORT.md", "cf_random_sum_cnn.py", "prepare.py", "evaluate.py",
                 "requirements.txt", "experiment/model.py", "experiment/train.py",
                 "experiment/check.py", "experiment/sample.py", "experiment/diagnostics.py"):
        yield Path(name)
    yield from sorted(Path("experiment").glob("grouped_*.py"))
    for folder in ("runs/A", "runs/G", "runs/G_checks"):
        for p in sorted(Path(folder).rglob("*")):
            if not p.is_file() or "nearest_local" in p.parts:
                continue
            if "features" in p.parts and p.suffix != ".csv":
                continue
            if p.suffix in (".json", ".pt", ".csv", ".png", ".npy", ".npz", ".txt"):
                yield p


if __name__ == "__main__":
    path = Path("CelebA32_AG.zip")
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=2) as dest:
        for item in collect():
            dest.write(item, item.as_posix())
    with zipfile.ZipFile(path) as archive:
        assert archive.testzip() is None
        assert "runs/G/comparison/results.csv" in archive.namelist()
        print(len(archive.namelist()), "files,", path.stat().st_size, "bytes")
    with path.open("rb") as stream:
        print(hashlib.file_digest(stream, "sha256").hexdigest(), path)
