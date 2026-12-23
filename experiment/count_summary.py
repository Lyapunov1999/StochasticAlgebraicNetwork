"""CPU-only audit and visual comparison of the paired 10,000-step endpoints."""
import argparse
import csv
import math
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from .count_train import read_state, sigma, ROOT
from .diagnostics import dump
from prepare import sha256file

sys.path.insert(0, str(Path(".report").resolve()))
os.environ.setdefault("MPLCONFIGDIR", str(Path("tmp/matplotlib").resolve()))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BRANCHES = ("old", "new")
LABELS = [v+"_"+b for v in "GKJ" for b in BRANCHES]
COLORS = ("#1f6683", "#c64e20")
INK = "#183247"


def rows(path):
    with path.open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def index(path):
    return {r["model"]: r for r in rows(path)}


def audit(root, out):
    streams, shared, records = {}, {}, []
    seconds = 0.
    for v in "GKJ":
        trunk = root/(v+"_trunk")
        fork = read_state(trunk/"last.pt")
        digest = sha256file(trunk/"last.pt")
        assert fork["step"] == 8000 and fork["config"]["branch"] == "trunk"
        seconds += fork["elapsed_sec"]
        smoke = read_state(root/(v+"_smoke")/"last.pt")
        step100 = fork["history"][1]
        assert step100["step"] == smoke["step"] == 100
        for key in ("loss", "grad_norm", "data_power", "pred_power", "pred_abs"):
            assert step100[key] == smoke["history"][-1][key]
        for branch in BRANCHES:
            name = v+"_"+branch
            folder = root/name
            last = read_state(folder/"last.pt")
            cfg = last["config"]
            assert cfg["branch"] == branch and cfg["parent_sha256"] == digest
            assert last["history"][:len(fork["history"])] == fork["history"]
            assert last["step"] == 10000
            seconds += last["elapsed_sec"]-fork["elapsed_sec"]
            for key in ("x_rng", "t_rng", "cpu_rng", "cuda_rng"):
                assert torch.equal(streams.setdefault(key, last[key]), last[key])
            assert all(p.isfinite().all() for p in last["model"].values())
            assert all(int(s["step"]) == 10000 and s["exp_avg"].isfinite().all()
                       and s["exp_avg_sq"].isfinite().all() for s in last["adam"]["state"].values())
            history = last["history"]
            assert [r["step"] for r in history if "mean" in r] == list(range(0, 10001, 500))
            for r in history:
                k = r["step"]
                assert all(math.isfinite(value) for value in r.values())
                assert r["sigma"] == sigma(k, branch, cfg["calibration"])
                if k:
                    key = (k, r["sigma"])
                    assert shared.setdefault(key, r["data_power"]) == r["data_power"]
                if k%500 == 0:
                    source = trunk if k <= 8000 else folder
                    assert (source/f"grid_{k:06d}.png").exists()
                    assert (source/f"curve_{k:06d}.png").exists()
            best = min((r for r in history if r["step"] and "mean" in r), key=lambda r: r["mean"])
            assert best["step"] == last["best_step"] and best["mean"] == last["best"]
            if best["step"] <= 8000:
                assert sha256file(folder/"best.pt") == sha256file(trunk/"best.pt")
            tail = [r for r in history if r["step"] > 9000]
            records.append(dict(model=name, parent_sha256=digest, shared_best=best["step"] <= 8000,
                                best_step=best["step"], last_loss=history[-1]["loss"],
                                loss_tail=np.mean([r["loss"] for r in tail]),
                                grad_tail=np.mean([r["grad_norm"] for r in tail]),
                                max_logged_grad=max(r.get("grad_norm", 0) for r in history),
                                pred_abs_tail=np.mean([r["pred_abs"] for r in tail]),
                                data_abs_tail=np.mean([r["data_abs"] for r in tail]),
                                near_zero_tail=np.mean([r["below_1e_4"] for r in tail]),
                                trunk_seconds=fork["elapsed_sec"],
                                tail_seconds=last["elapsed_sec"]-fork["elapsed_sec"]))
    dump(records, out/"audit.csv")
    print("Paired histories, scales, fixed previews, smoke replay, best selection, Adam and RNG passed.")
    print("Total training seconds, shared trunks counted once:", seconds)


def samples(root, metrics, out, kind):
    # Every tile is an entire in-order 8x8 grid, exclusively nearest-neighbor display.
    panel = Image.new("RGB", (1096, 1796), "#f4f6f6")
    draw = ImageDraw.Draw(panel)
    def label(x, y, text, size=20, color=INK, anchor="la"):
        draw.text((x, y), text, font=ImageFont.load_default(size=size), fill=color, anchor=anchor)
    label(24, 16, "CelebA32   /   10,000 updates", 25)
    seed = 117 if kind == "fixed" else 217
    label(1072, 19, f"B 1024     M 256     seed {seed}", 19, anchor="ra")
    for col, header in enumerate(("Original   /   sigma 10.5602", "Smaller   /   sigma 7.2630")):
        x = 24+536*col
        label(x, 62, header, 22, COLORS[col])
        draw.line((x, 94, x+512, 94), fill=COLORS[col], width=3)
        for row, detail in enumerate(("Gaussian + G counts", "Gaussian + new counts", "Gamma + new counts")):
            name = "GKJ"[row]+"_"+BRANCHES[col]
            r = metrics[name]
            y = 108 + row*560
            label(x, y, name[0]+"    "+detail, 19)
            label(x+512, y+1, f"FID  {float(r['fid']):.2f}", 18, COLORS[col], "ra")
            folder = root/name/"last"
            with Image.open(folder/(kind+".png")) as im:
                assert im.size == (256, 256)
                if kind == "first":
                    a = np.load(folder/"images.npy", mmap_mode="r")[:64]
                    expected = a.reshape(8,8,3,32,32).transpose(0,3,1,4,2).reshape(256,256,3)
                    np.testing.assert_array_equal(np.asarray(im), expected)
                panel.paste(im.resize((512,512), Image.Resampling.NEAREST), (x, y+29))
    panel.save(out/("samples.png" if kind=="fixed" else "first64.png"))


def curves(root, out):
    fig, axes = plt.subplots(3, 3, figsize=(13, 8), layout="constrained", sharex=True, sharey="col")
    for row, v in enumerate("GKJ"):
        for col, (key, title) in enumerate((("loss", "Training loss"), ("mean", "Original validation mean"),
                                            ("val_new", "Validation at smaller sigma"))):
            ax = axes[row, col]
            for i, branch in enumerate(BRANCHES):
                series = rows(root/(v+"_"+branch)/"metrics.csv")
                xy = np.array([(int(r["step"]),float(r[key])) for r in series if r[key] and int(r["step"])])
                before = xy[:, 0] <= 8000
                if i == 0:
                    ax.plot(*xy[before].T, color="#546572", label="Shared", lw=1.4)
                ax.plot(*xy[xy[:,0]>=8000].T, color=COLORS[i], lw=1.5, label=branch)
                if key == "mean":
                    x, y = xy[xy[:,1].argmin()]
                    ax.scatter(x, y, color=COLORS[i] if x>8000 else INK, zorder=4, s=35)
            ax.axvspan(8000, 10000, color="#335570", alpha=.07)
            ax.set(xlim=(0,10100), yscale="log")
            ax.grid(alpha=.16)
            ax.spines[["right", "top"]].set_visible(False)
            if row == 0:
                ax.set_title(title, color=INK, fontweight="bold", loc="left")
            if col == 0:
                ax.set_ylabel(v, fontsize=15, fontweight="bold", rotation=0, labelpad=16)
            if row == 2:
                ax.set_xlabel("Update")
    axes[0, 1].legend(frameon=False, ncol=3, fontsize=9)
    fig.savefig(out/"training.png", dpi=145)
    plt.close(fig)


def residual_plot(residual, out):
    """Compare complex gaps, not the difference between two scalar RMS values."""
    lookup = {(r["model"], r["probe"]): r for r in residual}
    probes = [r["probe"] for r in residual if r["model"] == "train_pooled"]
    names = ["G128", *LABELS]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5), layout="constrained", sharey=True)
    for ax, (family, title, ticks) in zip(axes, (
            (("global", "patch8"), "Full / patch", ["Full M", "Patch M", "Full O", "Patch O", "Full S", "Patch S"]),
            (("green_edge",), "Horizontal green difference", ["3", "4", "6"]),
            (("red_green",), "Red minus green", ["3", "4", "6"]))):
        cols = [p for p in probes if p.startswith(family)]
        data = [[float(lookup[n,p]["gap"]) for p in cols] for n in names]
        data.append([float(lookup["train_pooled", p]["real_half_gap"]) for p in cols])
        array = np.array(data)
        ax.imshow(array, aspect="auto", cmap="Blues", vmin=0, vmax=array.max()*1.15)
        ax.set_xticks(range(len(cols)), ticks, fontsize=9)
        ax.set_yticks(range(len(names)+1), ["G 128", *[n.replace("_"," ") for n in LABELS], "Real A vs B"])
        for (y,x), value in np.ndenumerate(array):
            ax.text(x, y, f"{value:.4f}", ha="center", va="center", fontsize=9,
                    color="white" if value > .72*array.max() else INK)
        ax.set_title(title, loc="left", fontweight="bold", color=INK)
        ax.axhline(6.5, color="white", lw=3)
        ax.spines[:].set_visible(False)
    fig.suptitle("RMS complex residual gap   /   lower is closer     ·     M mid, O old, S smaller     ·     color scale per panel",
                 fontsize=12, color=INK)
    fig.savefig(out/"residuals.png", dpi=150)
    plt.close(fig)


def comparison(root, out):
    metrics = index(root/"eval/results.csv")
    q = index(root/"probes/quantized.csv")
    c = rows(root/"probes/contributions.csv")
    count = rows(root/"probes/counts.csv")
    residual = rows(root/"probes/residuals.csv")
    audit_rows = index(out/"audit.csv")
    result = []
    for name in ["G128", *LABELS]:
        data = dict(metrics[name], **{k:v for k,v in q[name].items() if k != "model"})
        data.update(audit_rows.get(name, {}))
        for r in c:
            if r["model"] == name and r["channel"] in ("gray","rgb"):
                data[r["channel"]+"_top2"] = r["top2_share"]
                if r["channel"] == "rgb":
                    assert abs(float(r["total_var"])/float(data["raw_var"])-1) < .1
        for r in count:
            if r["model"] == name:
                for field in ("mean", "var", "entropy_nats", "p_ge3", "near_constant"):
                    data["N"+r["scale"]+"_"+field] = r[field]
        for r in residual:
            if r["model"] == name:
                data["gap_"+r["probe"]] = r["gap"]
        result.append(data)
    dump(result, out/"results.csv")
    samples(root, metrics, out, "fixed")
    samples(root, metrics, out, "first")
    curves(root, out)
    residual_plot(residual, out)
    fields = ("fid", "kid", "test_mean", "test_new", "edge_var", "strong_edge", "rg_std",
              "low_contrast", "effective_rank", "outside", "gap_green_edge_4", "gap_red_green_4")
    records = {r["model"]:r for r in result}
    comparisons = [("G128", "G_old")] + [(v+"_old", v+"_new") for v in "GKJ"]
    comparisons += [(a+"_"+b, z+"_"+b) for a,z in ("GK","KJ") for b in BRANCHES]
    deltas = []
    for a, b in comparisons:
        diff = {field: float(records[b][field])-float(records[a][field]) for field in fields}
        deltas.append(dict(before=a, after=b, **diff))
        print(a, "->", b, "FID/KID change:", round(diff["fid"],3),round(diff["kid"],6))
    dump(deltas, out/"deltas.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or args.root/"comparison"
    out.mkdir(parents=True, exist_ok=False)
    audit(args.root, out)
    comparison(args.root, out)
