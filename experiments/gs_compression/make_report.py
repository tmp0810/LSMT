"""Collect results of reproduce.sh into a Markdown + LaTeX table and a figure of rendered test views.

    python -m experiments.gs_compression.make_report --results results/gs_compression
"""
import argparse
import json
import os

METHODS = [("ghap", "GHAP (2k blocks)"), ("exact", "exact MW2 k-means (2k blocks)"),
           ("lsmt_Mix", "ours, LSMT G"), ("lsmt_SMix", "ours, LSMT G1D"),
           ("lsmt_B", "ours, LSMT B"), ("lsmt_B1D", "ours, LSMT B1D")]
SCENES = ["truck", "train", "playroom", "drjohnson"]
TITLES = {"truck": "Truck", "train": "Train", "playroom": "Playroom", "drjohnson": "DrJohnson"}


def load(root, scene, method):
    c = os.path.join(root, f"{scene}_{method}.json")
    r = os.path.join(root, f"{scene}_{method}_ft", "result.json")
    if not (os.path.exists(c) and os.path.exists(r)):
        return None
    comp, res = json.load(open(c)), json.load(open(r))
    curve = res["curve"]
    last = curve[max(curve, key=int)]
    return dict(n=comp["n_out"], t=comp["compression_seconds"], before=curve["0"], after=last)


def table(root):
    md = ["| Scene | Method | Gaussians | Before fine-tuning PSNR / SSIM / LPIPS | After PSNR / SSIM / LPIPS |",
          "|---|---|---:|---|---|"]
    f = lambda x: f"{x['PSNR']:.2f} / {x['SSIM']:.3f} / {x['LPIPS']:.3f}"
    acc = {}
    for s in SCENES:
        for m, name in METHODS:
            r = load(root, s, m)
            if r is None:
                continue
            md.append(f"| {s} | {name} | {r['n']:,} | {f(r['before'])} | {f(r['after'])} |")
            acc.setdefault(name, []).append(r)
    for name, rs in acc.items():
        if len(rs) == len(SCENES):
            mean = lambda st, k: sum(r[st][k] for r in rs) / len(rs)
            md.append(f"| mean | {name} | | "
                      f"{mean('before', 'PSNR'):.2f} / {mean('before', 'SSIM'):.3f} / {mean('before', 'LPIPS'):.3f} | "
                      f"{mean('after', 'PSNR'):.2f} / {mean('after', 'SSIM'):.3f} / {mean('after', 'LPIPS'):.3f} |")
    return "\n".join(md)


def figure(root, stage, view, methods=(("ghap", "GHAP"), ("exact", r"$\mathrm{MW}_2$"),
                                         ("lsmt_B1D", r"$\mathrm{LSMT}_{1,\mathrm{B1D}}$"))):
    """Rendered test view per scene: ground truth and each method, with per-image PSNR."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image
    rows = []
    for s in SCENES:
        gt = os.path.join(root, f"{s}_lsmt_B1D_ft", "gt", f"{view:03d}.png")
        cells = [gt] + [os.path.join(root, f"{s}_{m}_ft", f"renders_{stage}", f"{view:03d}.png") for m, _ in methods]
        if all(os.path.exists(c) for c in cells):
            rows.append((s, cells))
    if not rows:
        return None
    titles = ["Ground truth"] + [n for _, n in methods]
    fig, ax = plt.subplots(len(rows), len(titles), figsize=(3.3 * len(titles), 2.35 * len(rows)), squeeze=False)
    for r, (s, cells) in enumerate(rows):
        ims = [np.asarray(Image.open(c).convert("RGB"), dtype=np.float64) / 255 for c in cells]
        for c, im in enumerate(ims):
            a = ax[r, c]
            a.imshow(im)
            a.set_xticks([]); a.set_yticks([])
            for sp in a.spines.values():
                sp.set_visible(False)
            if c:
                h, w = min(im.shape[0], ims[0].shape[0]), min(im.shape[1], ims[0].shape[1])
                mse = ((im[:h, :w] - ims[0][:h, :w]) ** 2).mean()
                a.set_xlabel(f"PSNR {-10 * np.log10(mse):.2f}", fontsize=9)
            if r == 0:
                a.set_title(titles[c], fontsize=12)
            if c == 0:
                a.set_ylabel(TITLES[s], fontsize=12)
    fig.tight_layout(h_pad=0.6, w_pad=0.3)
    out = os.path.join(root, f"renders_{stage}.pdf")
    fig.savefig(out)
    fig.savefig(out.replace(".pdf", ".jpg"), dpi=150)
    return out


CURVE_METHODS = (
    ("ghap", "GHAP", dict(color="tab:blue")),
    ("exact", r"$\mathrm{MW}_2$", dict(color="tab:orange")),
    ("lsmt_Mix", r"$\mathrm{LSMT}_{2,\mathrm{G}}$", dict(color="tab:purple", ls="--")),
    ("lsmt_SMix", r"$\mathrm{LSMT}_{2,\mathrm{G1D}}$", dict(color="tab:brown", ls="--")),
    ("lsmt_B1D", r"$\mathrm{LSMT}_{1,\mathrm{B1D}}$", dict(color="tab:green")),
    ("lsmt_B", r"$\mathrm{LSMT}_{1,\mathrm{B}}$", dict(color="tab:red", ls="--", marker="x", ms=4)),
)


def curves(root, methods=CURVE_METHODS):
    """PSNR and LPIPS on the test views against fine-tuning steps, one column per scene."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, len(SCENES), figsize=(3.2 * len(SCENES), 5.6), squeeze=False)
    found = False
    for c, s in enumerate(SCENES):
        for m, name, style in methods:
            r = os.path.join(root, f"{s}_{m}_ft", "result.json")
            if not os.path.exists(r):
                continue
            curve = json.load(open(r))["curve"]
            steps = sorted(int(k) for k in curve)
            for row, key in enumerate(("PSNR", "LPIPS")):
                ax[row, c].plot(steps, [curve[str(k)][key] for k in steps], label=name, **{"marker": "o", "ms": 3, **style})
            found = True
        ax[0, c].set_title(TITLES[s])
        for row, key in enumerate(("PSNR", "LPIPS")):
            ax[row, c].set_xscale("symlog", linthresh=500)
            ax[row, c].set_xlabel("Fine-tuning steps")
            ax[row, c].set_ylabel(key)
            ax[row, c].grid(alpha=0.3)
    if not found:
        return None
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), fontsize=10, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    out = os.path.join(root, "finetune_curves.pdf")
    fig.savefig(out)
    fig.savefig(out.replace(".pdf", ".png"), dpi=150)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results/gs_compression")
    p.add_argument("--view", type=int, default=10)
    a = p.parse_args()
    t = table(a.results)
    print(t)
    open(os.path.join(a.results, "table.md"), "w").write(t + "\n")
    out = curves(a.results)
    if out:
        print("curves:", out)
    for st in ("0", "15000"):
        out = figure(a.results, st, a.view)
        if out:
            print("figure:", out)


if __name__ == "__main__":
    main()
