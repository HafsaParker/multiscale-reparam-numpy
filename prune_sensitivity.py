"""Magnitude-pruning analysis of trained networks (inference only, no retraining).

For every run directory it loads the trained checkpoint, merges RSF/fixed-mix blocks into the
deployed 5x5 form, then measures:
  1. layer sensitivity: prune one layer at a time (10% to 90% of its weights, smallest magnitude
     first, all other layers dense), on two disjoint test subsets so the curves can be checked
     against sampling noise (R2-m4);
  2. global sparsity: one shared threshold over all pointwise + depthwise weights at 10% to 90%
     (R2-m6), with a 95% bootstrap CI on the full-test accuracy at each point;
  3. uniform sparsity: the SAME fraction removed from every prunable layer at once (the control
     that cancels per-layer weight-scale differences).

    python prune_sensitivity.py --runs runs/plain_half_s0 runs/rsf_half_s0 --data data
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import plotstyle
from layers import SGD, DepthwiseConv2D, PointwiseConv
from model import make_net, merge_network
from train import load_ckpt, load_fmnist, synthetic

plotstyle.apply()
PALETTE, NAMES = plotstyle.PALETTE, plotstyle.NAMES
LAYER_FRACS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
GLOBAL_FRACS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
UNIFORM_FRACS = [0.5, 0.7]


def prunable(layer):
    out = [layer] if isinstance(layer, (PointwiseConv, DepthwiseConv2D)) else []
    for c in layer.children():
        out += prunable(c)
    return out


def correct_mask(net, x, y, bs=250):
    net.eval()
    out = [net.forward(x[i:i + bs]).argmax(1) == y[i:i + bs] for i in range(0, len(x), bs)]
    return np.concatenate(out)


def acc(net, x, y):
    return float(correct_mask(net, x, y).mean())


def boot_ci(mask, reps=1000, seed=0):
    r = np.random.default_rng(seed)
    n = len(mask)
    means = mask[r.integers(0, n, (reps, n))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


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
    ap.add_argument("--n_eval", type=int, default=2000, help="images per subset for the layer sweep")
    ap.add_argument("--synthetic", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    _, _, xte, yte = synthetic(a.synthetic) if a.synthetic else load_fmnist(a.data)
    # two disjoint subsets for the layer sweep
    subs = [(xte[:a.n_eval], yte[:a.n_eval]), (xte[a.n_eval:2 * a.n_eval], yte[a.n_eval:2 * a.n_eval])]

    rows = []  # run, kind, mode, layer, sparsity, accuracy, subset, ci_lo, ci_hi
    layer_names = None
    for run in a.runs:
        kind, net = build(run)
        name = os.path.basename(os.path.normpath(run))
        layers = prunable(net)
        layer_names = [f"b{i // 2 + 1} {'dw' if isinstance(l, DepthwiseConv2D) else 'pw'}" for i, l in enumerate(layers)]
        orig = [l.W.data.copy() for l in layers]
        full_mask = correct_mask(net, xte, yte)
        lo, hi = boot_ci(full_mask)
        print(f"{name}: dense {100*full_mask.mean():.2f}% [{100*lo:.2f}, {100*hi:.2f}] full test; "
              f"subsets {100*acc(net, *subs[0]):.2f}% / {100*acc(net, *subs[1]):.2f}%", flush=True)
        rows.append([name, kind, "global", "all", 0.0, float(full_mask.mean()), "full", lo, hi])
        for si, (xs, ys) in enumerate(subs):
            rows.append([name, kind, "layer", "all", 0.0, acc(net, xs, ys), f"sub{si+1}", "", ""])

        # 1. layer sensitivity, one layer at a time, on both subsets
        for l, nm, w0 in zip(layers, layer_names, orig):
            for f in LAYER_FRACS:
                l.W.data[...] = prune_array(w0, f)
                for si, (xs, ys) in enumerate(subs):
                    rows.append([name, kind, "layer", nm, f, acc(net, xs, ys), f"sub{si+1}", "", ""])
            l.W.data[...] = w0

        # 2. global threshold across all prunable weights
        allw = np.concatenate([np.abs(w).ravel() for w in orig])
        for f in GLOBAL_FRACS:
            thr = np.partition(allw, int(f * allw.size) - 1)[int(f * allw.size) - 1]
            for l, w0 in zip(layers, orig):
                l.W.data[...] = w0 * (np.abs(w0) > thr)
            m = correct_mask(net, xte, yte)
            clo, chi = boot_ci(m)
            rows.append([name, kind, "global", "all", f, float(m.mean()), "full", clo, chi])
            print(f"  global {int(f*100)}%: {100*m.mean():.2f}% (thr {thr:.4f})", flush=True)
        for l, w0 in zip(layers, orig):
            l.W.data[...] = w0

        # 3. uniform: same fraction removed from every layer at once
        for f in UNIFORM_FRACS:
            for l, w0 in zip(layers, orig):
                l.W.data[...] = prune_array(w0, f)
            m = correct_mask(net, xte, yte)
            rows.append([name, kind, "uniform", "all", f, float(m.mean()), "full", "", ""])
            print(f"  uniform {int(f*100)}% every layer: {100*m.mean():.2f}%", flush=True)
        for l, w0 in zip(layers, orig):
            l.W.data[...] = w0

    with open(os.path.join(a.out, "prune_results.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "kind", "mode", "layer", "sparsity", "accuracy", "subset", "ci_lo", "ci_hi"])
        w.writerows(rows)

    # ---- Fig: layer sensitivity, 12 panels, both subsets ----
    n = len(layer_names)
    cols = 4
    nrow = (n + cols - 1) // cols
    fig, axes = plt.subplots(nrow, cols, figsize=(14, 3.1 * nrow), sharey=True)
    axes = np.array(axes).ravel()
    for i, nm in enumerate(layer_names):
        seen = set()
        for run in a.runs:
            name = os.path.basename(os.path.normpath(run))
            kind = next(r[1] for r in rows if r[0] == name)
            s1 = sorted((r[4], 100 * r[5]) for r in rows if r[0] == name and r[2] == "layer" and r[3] == nm and r[6] == "sub1")
            s2 = sorted((r[4], 100 * r[5]) for r in rows if r[0] == name and r[2] == "layer" and r[3] == nm and r[6] == "sub2")
            xs = [p[0] for p in s1]
            y1 = np.array([p[1] for p in s1]); y2 = np.array([p[1] for p in s2])
            lab = NAMES[kind] if kind not in seen else None
            seen.add(kind)
            axes[i].plot(xs, y1, color=PALETTE[kind], label=lab)
            axes[i].fill_between(xs, np.minimum(y1, y2), np.maximum(y1, y2), color=PALETTE[kind], alpha=0.25)
        axes[i].set_title(nm)
        axes[i].grid(True)
        if i == 0:
            axes[i].legend()
    for j in range(n, len(axes)):
        axes[j].axis("off")
    fig.supxlabel("fraction of layer weights pruned")
    fig.supylabel("test accuracy (%)")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "sensitivity.png"))

    # ---- Fig: global pruning with bootstrap band ----
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    seen = set()
    for run in a.runs:
        name = os.path.basename(os.path.normpath(run))
        kind = next(r[1] for r in rows if r[0] == name)
        g = sorted((r[4], 100 * r[5], 100 * r[7], 100 * r[8]) for r in rows if r[0] == name and r[2] == "global")
        xs = [p[0] for p in g]; ys = [p[1] for p in g]
        lo = [p[2] for p in g]; hi = [p[3] for p in g]
        lab = NAMES[kind] if kind not in seen else None
        seen.add(kind)
        ax.plot(xs, ys, marker="o", color=PALETTE[kind], label=lab)
        ax.fill_between(xs, lo, hi, color=PALETTE[kind], alpha=0.2)
    ax.set_xlabel("global sparsity")
    ax.set_ylabel("test accuracy (%)")
    ax.set_title("Global magnitude pruning, no fine-tuning")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "global.png"))
    print("saved prune_results/prune_results.csv, sensitivity.png, global.png")


if __name__ == "__main__":
    main()
