"""Aggregate runs/*/result.json into a results table (markdown + csv) and training curves."""
import argparse
import csv
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NAMES = {"plain": "Plain 5x5", "fixed": "Fixed-mix", "rsf": "RSF"}
COLORS = {"plain": "#2E86AB", "fixed": "#6A994E", "rsf": "#F18F01"}
ORDER = ["plain", "fixed", "rsf"]


def load(runs):
    out = []
    for p in sorted(glob.glob(os.path.join(runs, "*", "result.json"))):
        with open(p) as f:
            out.append(json.load(f))
    return out


def ms(vals, scale=1.0, d=2):
    if not vals:
        return "-"
    v = np.array(vals, dtype=float) * scale
    return f"{v.mean():.{d}f}" if len(v) == 1 else f"{v.mean():.{d}f} +- {v.std(ddof=1):.{d}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default=".")
    a = ap.parse_args()

    res = load(a.runs)
    if not res:
        raise SystemExit(f"no result.json files found under {a.runs}/*/")

    groups = {}
    for r in res:
        groups.setdefault((r["kind"], r["width"]), []).append(r)

    header = ["Model", "Width", "Seeds", "Epochs", "Train params", "Deployed params", "Test acc % (trained net)",
              "Test acc % (merged)", "Max logit diff", "ms per batch of 64 (trained net)", "ms per batch of 64 (merged)"]
    rows = []
    for (kind, width) in sorted(groups, key=lambda k: (ORDER.index(k[0]), k[1])):
        g = groups[(kind, width)]
        merged = [r["merged_test_acc"] for r in g if "merged_test_acc" in r]
        rows.append([NAMES[kind], width, str(len(g)), str(g[0]["epochs"]), str(g[0]["training_params"]),
                     str(g[0]["deployed_params"]), ms([r["test_acc"] for r in g], 100),
                     ms(merged, 100) if merged else "-",
                     f"{max(r['merge_max_logit_diff'] for r in g if 'merge_max_logit_diff' in r):.1e}" if merged else "-",
                     ms([r["ms_per_batch64_trained_net"] for r in g], 1, 0),
                     ms([r["ms_per_batch64_merged"] for r in g if "ms_per_batch64_merged" in r], 1, 0) if merged else "-"])

    md = "| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n"
    md += "\n".join("| " + " | ".join(r) + " |" for r in rows)
    print(md)
    with open(os.path.join(a.out, "results_table.md"), "w") as f:
        f.write(md + "\n")
    with open(os.path.join(a.out, "results.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    seen = set()
    for r in res:
        h = r["history"]
        ep = [e["epoch"] for e in h]
        lab = NAMES[r["kind"]] if r["kind"] not in seen else None
        seen.add(r["kind"])
        ax[0].plot(ep, [e["loss"] for e in h], color=COLORS[r["kind"]], alpha=0.8, label=lab)
        ax[1].plot(ep, [100 * e["test_acc"] for e in h], color=COLORS[r["kind"]], alpha=0.8, label=lab)
    ax[0].set_title("Training loss")
    ax[1].set_title("Test accuracy (%)")
    for x in ax:
        x.set_xlabel("epoch")
        x.grid(alpha=0.3)
        x.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "curves.png"), dpi=150)
    print("\nsaved results_table.md, results.csv, curves.png")


if __name__ == "__main__":
    main()
