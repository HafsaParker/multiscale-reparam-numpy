"""Post-pruning fine-tuning at 50% global sparsity (R1-M2).

Loads a trained checkpoint, merges RSF/fixed blocks to the deployed form, applies a
fixed 50% global magnitude mask over all prunable (depthwise + pointwise) weights, then
fine-tunes for a few epochs with the mask re-applied after every optimizer step. Reports
accuracy dense, right after pruning (no fine-tuning), and after fine-tuning, so you can see
whether the weight-scale artifact survives a short recovery.

    python finetune.py --runs runs/plain_half_s0 runs/rsf_half_s0 --sparsity 0.5 --epochs 2
"""
import argparse
import json
import os

import numpy as np

from layers import SGD, DepthwiseConv2D, PointwiseConv, SoftmaxCrossEntropy
from model import make_net, merge_network
from train import evaluate, load_ckpt, load_fmnist, synthetic


def prunable(layer):
    out = [layer] if isinstance(layer, (PointwiseConv, DepthwiseConv2D)) else []
    for c in layer.children():
        out += prunable(c)
    return out


def global_masks(layers, sparsity):
    allw = np.concatenate([np.abs(l.W.data).ravel() for l in layers])
    k = int(sparsity * allw.size)
    thr = np.partition(allw, k - 1)[k - 1]
    return [(np.abs(l.W.data) > thr) for l in layers]


def build(run_dir, width):
    kind = os.path.basename(os.path.normpath(run_dir)).split("_")[0]
    seed = int(os.path.basename(os.path.normpath(run_dir)).split("_s")[-1])
    cfg = dict(stem=8, widths=(16, 32, 48)) if width == "half" else dict(stem=16, widths=(32, 64, 96))
    net = make_net(kind, in_ch=1, n_classes=10, seed=seed, **cfg)
    load_ckpt(os.path.join(run_dir, "ckpt.npz"), net, SGD(net.params()))
    net.eval()
    if kind in ("rsf", "fixed"):
        net = merge_network(net)
    net.eval()
    return kind, seed, net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--sparsity", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--width", choices=["half", "full"], default="half")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="finetune_results")
    ap.add_argument("--synthetic", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    xtr, ytr, xte, yte = synthetic(a.synthetic) if a.synthetic else load_fmnist(a.data)
    results = []
    for run in a.runs:
        kind, seed, net = build(run, a.width)
        name = os.path.basename(os.path.normpath(run))
        layers = prunable(net)

        acc_dense = evaluate(net, xte, yte)
        masks = global_masks(layers, a.sparsity)
        for l, m in zip(layers, masks):
            l.W.data *= m
        acc_pruned = evaluate(net, xte, yte)

        # fine-tune with the mask frozen
        opt = SGD(net.params(), lr=a.lr, momentum=0.9, weight_decay=5e-4)
        ce = SoftmaxCrossEntropy()
        B, nb = a.batch, len(xtr) // a.batch
        for ep in range(a.epochs):
            net.train()
            perm = np.random.default_rng(1000 + seed * 7 + ep).permutation(len(xtr))
            for b in range(nb):
                opt.lr = 0.5 * a.lr * (1 + np.cos(np.pi * (ep * nb + b) / (a.epochs * nb)))
                idx = perm[b * B:(b + 1) * B]
                ce.forward(net.forward(xtr[idx]), ytr[idx])
                net.backward(ce.backward())
                opt.step()
                for l, m in zip(layers, masks):  # keep pruned weights at zero
                    l.W.data *= m
            net.eval()
            print(f"{name}: ft epoch {ep+1}/{a.epochs} acc {100*evaluate(net, xte, yte):.2f}%", flush=True)
        acc_ft = evaluate(net, xte, yte)

        row = dict(run=name, kind=kind, seed=seed, sparsity=a.sparsity, ft_epochs=a.epochs,
                   acc_dense=acc_dense, acc_pruned_no_ft=acc_pruned, acc_after_ft=acc_ft)
        results.append(row)
        print(json.dumps(row, indent=2), flush=True)

    with open(os.path.join(a.out, "finetune_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("saved finetune_results/finetune_results.json")


if __name__ == "__main__":
    main()
