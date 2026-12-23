"""Evaluate locked A/G best and last checkpoints without modifying prior runs.

    python -u -m experiment.grouped_eval --run runs/G
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import evaluate
from . import diagnostics


ROOT = Path("runs")


def lock(run):
    """Verify both selections and sample provenance before using the test set."""
    a = json.loads((ROOT / "A/config.json").read_text())
    records = {}
    for variant, folder in (("A", ROOT / "A"), ("G", run)):
        selected = {}
        for which in ("best", "last"):
            sample_dir = folder / which
            label = sample_dir.relative_to(ROOT).as_posix()
            path = sample_dir.with_suffix(".pt")
            state = torch.load(path, map_location="cpu", weights_only=True)
            cfg = state["config"]
            assert cfg["variant"] == variant and cfg["params"] == (11379 if variant == "A" else 1174431)
            for key in ("manifests", "calibration", "steps", "anneal", "lr", "batch",
                        "freq", "betas", "eps", "drop", "extra", "train_lo", "rgb_init"):
                assert cfg[key] == a[key], (label, key)
            for key, value in a["seeds"].items():
                assert cfg["seeds"][key] == value, (label, key)
            info = json.loads((sample_dir / "samples.json").read_text())
            assert info["sha256"] == evaluate.digest(path)
            assert info["step"] == state["step"] and info["validation"] == state["validation"]
            assert info["seed"] == 217 and info["fixed_seed"] == 117 and info["n"] == evaluate.N
            assert info["preview_match"]
            with Image.open(sample_dir / "fixed.png") as fixed, \
                    Image.open(folder / f"grid_{state['step']:06d}.png") as grid:
                np.testing.assert_array_equal(np.asarray(fixed), np.asarray(grid))
            records[label] = dict(step=state["step"], validation=state["validation"],
                                  checkpoint_sha256=info["sha256"],
                                  images_sha256=evaluate.digest(sample_dir / "images.npy"))
            selected[which] = state
        best, last = selected["best"], selected["last"]
        assert last["step"] == 10000 and last["best_step"] == best["step"]
        assert 0 < best["step"] <= last["step"] and best["step"] % 500 == 0
        assert math.isclose(last["best"], sum(best["validation"]) / 3, abs_tol=1e-12)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "G")
    parser.add_argument("--out", type=Path, help="New directory; default: RUN/eval")
    args = parser.parse_args()
    run = ROOT / args.run.resolve().relative_to(ROOT.resolve())
    out = args.out or run / "eval"
    records = lock(run)
    out.mkdir(parents=True, exist_ok=False)
    (out / "locked.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    manifests = json.loads((ROOT / "A/config.json").read_text())["manifests"]
    for split, meta in manifests.items():
        assert evaluate.digest(Path(f"data/{split}.npy")) == meta["npy_sha256"]
        assert evaluate.digest(Path(f"data/{split}.txt")) == meta["manifest_sha256"]
    # Reuse content-addressed test, reference and A features where available.
    # Recompute all distances in the same process; never merge unrelated runs.
    evaluate.main(["reference", *records], output=out)
    torch.cuda.empty_cache()
    diagnostics.main(list(records), output=out, cf_chunk=128, color_stats=True)


if __name__ == "__main__":
    main()
