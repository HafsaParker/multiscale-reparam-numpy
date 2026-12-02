"""Magnitude-pruning analysis of trained networks (inference only, no retraining).

For every run directory it loads the trained checkpoint, merges RSF/fixed-mix blocks into the deployed
5x5 form, then measures
  1. layer sensitivity: prune one layer at a time (10% to 90% of its weights, smallest magnitude first,
     all other layers dense) and record accuracy;
  2. global sparsity: prune all pointwise and depthwise weights together at 50, 70, 80, 90 percent.

Example:
    python prune_sensitivity.py --runs runs/plain_half_s0 runs/rsf_half_s0 --data /content/data
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from layers import SGD, DepthwiseConv2D, PointwiseConv
from model import make_net, merge_network
from train import evaluate, load_ckpt, load_fmnist, synthetic

COLORS = {"plain": "#2E86AB", "fixed": "#6A994E", "rsf": "#F18F01"}
LAYER_FRACS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
GLOBAL_FRACS = [0.5, 0.7, 0.8, 0.9]


def prunable(layer):
    out = [layer] if isinstance(layer, (PointwiseConv, DepthwiseConv2D)) else []
    for c in layer.children():
        out += prunable(c)
    return out


def build(run_dir):
    kind, width, s = os.path.basename(os.path.normpath(run_dir)).split("_")
    cfg = dict(stem=8, widths=(16, 32, 48)) if width == "half" else dict(stem=16, widths=(32, 64, 96))
    net = make_net(kind, in_ch=1, n_classes=10, seed=int(s[1:]), **cfg)
    load_ckpt(os.path.join(run_dir, "ckpt.npz"), net, SGD(net.params()))
    net.eval()
    if kind in ("rsf", "fixed"):
        net = merge_network(net)
        net.eval()
    return kind, net


def prune_array(w, frac):
    k = int(frac * w.size)
    if k == 0:
        return w.copy()
    thr = np.partition(np.abs(w).ravel(), k - 1)[k - 1]
    return w * (np.abs(w) > thr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default="prune_results")
    ap.add_argument("--data", default="data")
    ap.add_argument("--n_eval", type=int, default=2000, help="test images used for the layer sweep")
    ap.add_argument("--synthetic", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    _, _, xte, yte = synthetic(a.synthetic) if a.synthetic else load_fmnist(a.data)
    xs, ys = xte[:a.n_eval], yte[:a.n_eval]

    rows = []  # run, kind, mode, layer, sparsity, accuracy
    layer_names = None
    for run in a.runs:
        kind, net = build(run)
        name = os.path.basename(os.path.normpath(run))
        layers = prunable(net)
        layer_names = [f"b{i // 2 + 1} {'dw' if isinstance(l, DepthwiseConv2D) else 'pw'}" for i, l in enumerate(layers)]
        orig = [l.W.data.copy() for l in layers]
        base_sub, base_full = evaluate(net, xs, ys), evaluate(net, xte, yte)
        print(f"{name}: dense accuracy {100 * base_full:.2f}% (full test), {100 * base_sub:.2f}% (subset)", flush=True)
        rows.append([name, kind, "layer", "all", 0.0, base_sub])
        rows.append([name, kind, "global", "all", 0.0, base_full])

        for l, nm, w0 in zip(layers, layer_names, orig):
            for f in LAYER_FRACS:
                l.W.data[...] = prune_array(w0, f)
                rows.append([name, kind, "layer", nm, f, evaluate(net, xs, ys)])
            l.W.data[...] = w0
            print(f"  {nm}: acc at 50% {100 * [r[5] for r in rows if r[0] == name and r[3] == nm and r[4] == 0.5][0]:.2f}%",
                  flush=True)

        allw = np.concatenate([np.abs(w).ravel() for w in orig])
        for f in GLOBAL_FRACS:
            thr = np.partition(allw, int(f * allw.size) - 1)[int(f * allw.size) - 1]
            for l, w0 in zip(layers, orig):
                l.W.data[...] = w0 * (np.abs(w0) > thr)
            acc = evaluate(net, xte, yte)
            rows.append([name, kind, "global", "all", f, acc])
            print(f"  global {int(f * 100)}% sparsity: {100 * acc:.2f}%", flush=True)
        for l, w0 in zip(layers, orig):
            l.W.data[...] = w0

    with open(os.path.join(a.out, "prune_results.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "kind", "mode", "layer", "sparsity", "accuracy"])
        w.writerows(rows)

    n = len(layer_names)
    cols = 4
    fig, axes = plt.subplots((n + cols - 1) // cols, cols, figsize=(14, 2.8 * ((n + cols - 1) // cols)), sharey=True)
    axes = np.array(axes).ravel()
    for i, nm in enumerate(layer_names):
        seen = set()
        for run in a.runs:
            name = os.path.basename(os.path.normpath(run))
            pts = sorted((r[4], 100 * r[5]) for r in rows if r[0] == name and (r[3] == nm or (r[3] == "all" and r[2] == "layer")))
            kind = rows[[r[0] for r in rows].index(name)][1]
            axes[i].plot(*zip(*pts), color=COLORS[kind], alpha=0.8, label=kind if kind not in seen else None)
            seen.add(kind)
        axes[i].set_title(nm)
        axes[i].grid(alpha=0.3)
        if i == 0:
            axes[i].legend()
    for j in range(n, len(axes)):
        axes[j].axis("off")
    fig.supxlabel("fraction of layer weights pruned")
    fig.supylabel("test accuracy (%)")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "sensitivity.png"), dpi=150)

    fig, ax = plt.subplots(figsize=(6, 4))
    seen = set()
    for run in a.runs:
        name = os.path.basename(os.path.normpath(run))
        pts = sorted((r[4], 100 * r[5]) for r in rows if r[0] == name and r[2] == "global")
        kind = rows[[r[0] for r in rows].index(name)][1]
        ax.plot(*zip(*pts), marker="o", color=COLORS[kind], alpha=0.8, label=kind if kind not in seen else None)
        seen.add(kind)
    ax.set_xlabel("global sparsity")
    ax.set_ylabel("test accuracy (%)")
    ax.set_title("Global magnitude pruning, no fine-tuning")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "global.png"), dpi=150)
    print("saved prune_results/prune_results.csv, sensitivity.png, global.png")


if __name__ == "__main__":
    main()
