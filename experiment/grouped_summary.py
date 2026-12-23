"""Rebuild A/G comparison from the locked evaluation, with no data or GPU access."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from .diagnostics import dump
from .grouped_cnn import Generator as G
from .model import Generator as A

sys.path.insert(0, str(Path(".report").resolve()))
os.environ.setdefault("MPLCONFIGDIR", str(Path("tmp/matplotlib").resolve()))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def table(path, key):
    with path.open(newline="", encoding="utf8") as f:
        return {r[key]: r for r in csv.DictReader(f)}


def weights(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def parameters(model):
    convs = [layer.conv for layer in model.layers] + [model.rgb]
    fields = dict(gaussian=model.mu.numel() + model.log_sd.numel(),
                  weights_1x1=convs[0].weight.numel(),
                  weights_3x3=sum(c.weight.numel() for c in convs[1:]),
                  biases=sum(c.bias.numel() for c in convs),
                  logits=sum(layer.logit.numel() for layer in model.layers))
    assert sum(fields.values()) == sum(p.numel() for p in model.parameters())
    return dict(params=sum(fields.values()), **fields)


def audit(folders, histories, lock):
    """Cross-check timeseries, validation-only selection, RNG state and readouts."""
    last = {}
    spectra = []
    for name, folder in folders.items():
        rows = histories[name]
        assert list(map(int, rows)) == list(range(0, 10001, 100))
        assert all(np.isfinite(float(v)) for row in rows.values() for v in row.values() if v)
        candidates = [k for k in rows if int(k) and int(k) % 500 == 0]
        best = min(candidates, key=lambda k: float(rows[k]["mean"]))
        for which, step in (("best", best), ("last", "10000")):
            state = weights(folder / (which + ".pt"))
            label = (folder / which).relative_to("runs").as_posix()
            assert state["step"] == int(step) == lock[label]["step"]
            assert state["best_step"] == int(best)
            assert state["validation"] == [float(rows[step][c]) for c in ("coarse", "mid", "fine")]
            if name == "G":
                model = G()
                model.load_state_dict(state["model"])
                readout = model.readout()
                for ix, r in enumerate(readout):
                    np.testing.assert_allclose(r["singular"], state["readout"][ix]["singular"])
                readings = {which: readout}
                if which == "best":
                    readings["init"] = state["config"]["readout_init"]
                for stage, groups in readings.items():
                    for i, group in enumerate(groups, 1):
                        spectra.append(dict(stage=stage, group=i, rank=group["rank"],
                                            **{f"s{j}": s for j, s in enumerate(group["singular"], 1)}))
        last[name] = state
    a, g = histories["A"], histories["G"]
    for k in a:
        for key in ("sigma", "lr", "data_power"):
            assert a[k][key] == g[k][key], (k, key)
    for key in ("x_rng", "t_rng"):
        assert torch.equal(last["A"][key], last["G"][key])
    with np.load(folders["A"]/"pairs.npz") as x, np.load(folders["G"]/"pairs.npz") as y:
        for key in ("indices", "d2"):
            np.testing.assert_array_equal(x[key], y[key])
    print("Verified 10000 steps, calibration pairs, data power, final RNG streams and best selection.")
    return spectra


def samples(folders, lock, path):
    # 32x32 images displayed with exact 2x replication, no interpolation.
    sheet = Image.new("RGB", (1084, 1162), "#f3f5f5")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=21)
    for col, (name, folder) in enumerate(folders.items()):
        for row, which in enumerate(("best", "last")):
            x, y = 20 + 532*col, 16 + 574*row
            label = (folder / which).relative_to("runs").as_posix()
            step = lock[label]["step"]
            draw.text((x, y), f"{name}   /   {which}     ·     step {step:,}", font=font, fill="#162f46")
            draw.text((x+512, y+1), "seed 117", anchor="ra", font=ImageFont.load_default(size=18),
                      fill="#536571")
            with Image.open(folder/which/"fixed.png") as im:
                assert im.size == (256, 256)
                sheet.paste(im.resize((512, 512), Image.Resampling.NEAREST), (x, y+36))
    sheet.save(path)


def curves(histories, path):
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), layout="constrained")
    panels = [("loss", "Batch CF loss", True), ("mean", "Validation CF  /  mean of three scales", True),
              ("grad_norm", "Gradient norm before clipping", True),
              ("pred_power", "Mean squared CF magnitude", False)]
    for ax, (key, title, log) in zip(axes.flat, panels):
        for (name, data), color in zip(histories.items(), ("#176087", "#c55424")):
            xy = [(int(k), float(row[key])) for k, row in data.items() if row[key] and int(k)]
            x, y = np.array(xy).T
            ax.plot(x, y, lw=1.6, label=name, color=color)
            if key == "mean":
                i = np.argmin(y)
                ax.scatter(x[i], y[i], s=62, color=color, edgecolor="white", zorder=5)
        if key == "pred_power":
            real = [(int(k), float(r["data_power"])) for k, r in histories["A"].items() if r["data_power"]]
            ax.plot(*zip(*real), ls="--", color="#283137", label="Real batch", lw=1.2)
        if log:
            ax.set_yscale("log")
        ax.set_title(title, loc="left", fontweight="bold", color="#162f46")
        ax.set_xlabel("Update")
        ax.set_xlim(0, 10200)
        ax.axvspan(8000, 10200, color="#637884", alpha=.075)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.18)
        ax.legend(frameon=False, ncol=3)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/G"))
    parser.add_argument("--eval", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    run = Path("runs") / args.run.resolve().relative_to(Path("runs").resolve())
    src = args.eval or run/"eval"
    out = args.out or run/"comparison"
    folders = dict(A=Path("runs/A"), G=run)
    histories = {k: table(v/"metrics.csv", "step") for k, v in folders.items()}
    lock = json.loads((src/"locked.json").read_text())
    spectra = audit(folders, histories, lock)
    external = table(src/"external.csv", "model")
    diag = table(src/"diagnostics.csv", "model")
    rows = []
    for name, folder in folders.items():
        history = histories[name]
        counts = parameters(A() if name == "A" else G())
        for which in ("best", "last"):
            label = (folder / which).relative_to("runs").as_posix()
            row, ext = diag[label], external[label]
            assert lock[label]["images_sha256"] == ext["images_sha256"]
            step = row["step"]
            row.update({k: ext[k] for k in ("n", "fid", "kid", "kid_std", "protocol")})
            row.update(**counts, train_run_seconds=history["10000"]["elapsed_sec"],
                       peak_MiB=max(float(r["peak_MiB"]) for r in history.values()),
                       train_loss=history[step]["loss"], grad_norm=history[step]["grad_norm"],
                       **{k: history[step][k] for k in ("p1", "p2", "p3", "p4")})
            rows.append(row)
            print(label, {k: row[k] for k in ("step", "val_mean", "test_mean", "fid", "kid")})
    assert len({r["protocol"] for r in rows}) == 1
    out.mkdir(parents=True, exist_ok=False)
    dump(rows, out/"results.csv")
    dump(spectra, out/"readout.csv")
    dump(json.loads((run/"config.json").read_text())["inventory"]["layers"], out/"layers.csv")
    samples(folders, lock, out/"samples.png")
    curves(histories, out/"training.png")


if __name__ == "__main__":
    main()
