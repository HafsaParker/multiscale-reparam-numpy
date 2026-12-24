"""SE-801 compute card on ONE fixed machine (R1-M3, R2-M5).

For plain, RSF (branched) and RSF (merged) it reports, all on the same host:
  - training time per epoch (read from each run's result.json history)
  - inference latency at batch=1 and batch=64, median over many reps, after warm-up
  - trained vs deployed parameter counts
  - serialized model size in KB (float32 weights written to .npz)
and prints the host CPU / OS / Python / NumPy versions so the numbers are attributable.

    python compute_card.py --runs runs --width half
"""
import argparse
import glob
import json
import os
import platform
import re
import time

import numpy as np

from model import make_net, merge_network, count_params
from train import load_ckpt, evaluate
from layers import SGD


def cpu_name():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if "model name" in line:
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def serialized_kb(net):
    tmp = "._size_probe.npz"
    np.savez(tmp, **{f"p{i}": p.data.astype(np.float32) for i, p in enumerate(net.params())})
    kb = os.path.getsize(tmp) / 1024.0
    os.remove(tmp)
    return kb


def latency_ms(net, x, reps=30, warmup=3):
    net.eval()
    for _ in range(warmup):
        net.forward(x)
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        net.forward(x)
        ts.append(time.perf_counter() - t)
    return 1000 * float(np.median(ts))


def build_from_run(run_dir, width):
    kind = os.path.basename(os.path.normpath(run_dir)).split("_")[0]
    seed = int(os.path.basename(os.path.normpath(run_dir)).split("_s")[-1])
    cfg = dict(stem=8, widths=(16, 32, 48)) if width == "half" else dict(stem=16, widths=(32, 64, 96))
    net = make_net(kind, in_ch=1, n_classes=10, seed=seed, **cfg)
    load_ckpt(os.path.join(run_dir, "ckpt.npz"), net, SGD(net.params()))
    net.eval()
    return kind, net


def mean_epoch_seconds(run_dir):
    with open(os.path.join(run_dir, "result.json")) as f:
        h = json.load(f)["history"]
    s = [e["seconds"] for e in h]
    return float(np.mean(s)) if s else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--width", choices=["half", "full"], default="half")
    ap.add_argument("--out", default=".")
    a = ap.parse_args()

    x1 = np.zeros((1, 1, 28, 28), dtype=np.float32)
    x64 = np.zeros((64, 1, 28, 28), dtype=np.float32)

    entries = []  # (label, train_params, deployed_params, size_kb, epoch_s, ms_b1, ms_b64)
    # one representative seed-0 run per kind is enough for a timing card
    for kind in ("plain", "rsf"):
        run = os.path.join(a.runs, f"{kind}_{a.width}_s0")
        if not os.path.isdir(run):
            print(f"skip {run} (not found)")
            continue
        _, net = build_from_run(run, a.width)
        ep = mean_epoch_seconds(run)
        if kind == "plain":
            entries.append(("Plain 5x5", count_params(net), count_params(net), serialized_kb(net),
                            ep, latency_ms(net, x1), latency_ms(net, x64)))
        else:
            merged = merge_network(net)
            merged.eval()
            entries.append(("RSF (branched, training form)", count_params(net), count_params(merged),
                            serialized_kb(net), ep, latency_ms(net, x1), latency_ms(net, x64)))
            entries.append(("RSF (merged, deployed form)", count_params(net), count_params(merged),
                            serialized_kb(merged), float("nan"), latency_ms(merged, x1), latency_ms(merged, x64)))

    host = (f"CPU: {cpu_name()} ({os.cpu_count()} logical cores)\n"
            f"OS: {platform.platform()}\n"
            f"Python: {platform.python_version()}  NumPy: {np.__version__}")
    header = ["Model", "Train params", "Deployed params", "Size (KB, fp32)",
              "Train s/epoch", "Inference ms (b=1)", "Inference ms (b=64)"]

    def cell(v, fmt):
        return "-" if isinstance(v, float) and np.isnan(v) else format(v, fmt)

    rows = [[lbl, f"{tp:,}", f"{dp:,}", f"{sz:.1f}", cell(ep, ".1f"), f"{m1:.1f}", f"{m64:.1f}"]
            for (lbl, tp, dp, sz, ep, m1, m64) in entries]
    md = f"Host\n----\n{host}\n\n| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n"
    md += "\n".join("| " + " | ".join(r) + " |" for r in rows) + "\n"
    print("\n" + md)
    with open(os.path.join(a.out, "compute_card.md"), "w") as f:
        f.write("# Compute card (single machine)\n\n" + md)
    with open(os.path.join(a.out, "compute_card.json"), "w") as f:
        json.dump({"host": host, "rows": [dict(zip(header, r)) for r in rows]}, f, indent=2)
    print("saved compute_card.md, compute_card.json")


if __name__ == "__main__":
    main()
