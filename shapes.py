"""Tensor-shape trace for one minibatch (SE-801 Sec. 2.3 requirement).

Walks the plain and RSF networks and records the output shape after every leaf
layer, for the training form and the merged (deployed) form, and separately lists
the three RSF branch output shapes. Writes shapes.md / shapes.csv.

    python shapes.py --width half --batch 2
"""
import argparse
import csv
import os

import numpy as np

from layers import Sequential, RSFDepthwise, DepthwiseConv2D, PointwiseConv, Conv2D, BatchNorm2D, ReLU, GlobalAvgPool, Linear
from model import make_net, merge_network

LEAF = (Conv2D, DepthwiseConv2D, PointwiseConv, RSFDepthwise, BatchNorm2D, ReLU, GlobalAvgPool, Linear)


def leaf_name(l):
    return {Conv2D: "Conv2D(stem 3x3)", DepthwiseConv2D: "Depthwise", PointwiseConv: "Pointwise 1x1",
            RSFDepthwise: "RSF (3 paths)", BatchNorm2D: "BatchNorm", ReLU: "ReLU",
            GlobalAvgPool: "GlobalAvgPool", Linear: "Linear"}[type(l)]


def trace(net, x):
    """Return [(layer name, output shape)] by stepping through leaves in order."""
    rows = []
    branch_rows = []

    def run(seq, x, tag):
        for l in seq.layers:
            if isinstance(l, Sequential):
                x = run(l, x, tag)
            else:
                if isinstance(l, RSFDepthwise):
                    # record the three branch output shapes once
                    if not branch_rows:
                        for pi, p in enumerate(l.paths):
                            y = p.forward(x)
                            branch_rows.append((f"  RSF path {pi+1} ({p.k}x{p.k}, dil {p.dilation})", tuple(y.shape)))
                x = l.forward(x)
                rows.append((leaf_name(l), tuple(x.shape)))
        return x

    run(net, x, "")
    return rows, branch_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", choices=["half", "full"], default="half")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    cfg = dict(stem=8, widths=(16, 32, 48)) if a.width == "half" else dict(stem=16, widths=(32, 64, 96))
    x = np.zeros((a.batch, 1, 28, 28), dtype=np.float32)

    lines = [f"Input: {tuple(x.shape)}  (B, C, H, W), B={a.batch}, Fashion-MNIST {a.width} width\n"]
    csv_rows = [["network", "form", "step", "layer", "output_shape"]]

    for kind in ("plain", "rsf"):
        net = make_net(kind, in_ch=1, n_classes=10, seed=0, **cfg)
        net.eval()
        rows, branches = trace(net, x)
        lines.append(f"\n## {kind.upper()} network (training form)\n")
        for i, (nm, sh) in enumerate(rows):
            lines.append(f"{i:2d}  {nm:<20s} -> {sh}")
            csv_rows.append([kind, "training", i, nm, str(sh)])
        if branches:
            lines.append("\n   RSF branch output shapes (first RSF block):")
            for nm, sh in branches:
                lines.append(f"   {nm:<30s} -> {sh}")
                csv_rows.append([kind, "branch", "", nm.strip(), str(sh)])
        if kind in ("rsf", "fixed"):
            m = merge_network(net)
            m.eval()
            mrows, _ = trace(m, x)
            lines.append(f"\n## {kind.upper()} network (merged / deployed form)\n")
            for i, (nm, sh) in enumerate(mrows):
                lines.append(f"{i:2d}  {nm:<20s} -> {sh}")
                csv_rows.append([kind, "merged", i, nm, str(sh)])

    txt = "\n".join(lines) + "\n"
    print(txt)
    with open(os.path.join(a.out, "shapes.md"), "w") as f:
        f.write("# Tensor-shape trace\n\n```\n" + txt + "```\n")
    with open(os.path.join(a.out, "shapes.csv"), "w", newline="") as f:
        csv.writer(f).writerows(csv_rows)
    print("saved shapes.md, shapes.csv")


if __name__ == "__main__":
    main()
