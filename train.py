"""Train plain / fixed-mix / RSF networks on Fashion-MNIST with the from-scratch NumPy layers.

Checkpoints after every epoch, so rerunning the SAME command resumes an interrupted run
(needed on Colab, where sessions disconnect). Writes <out>/<kind>_s<seed>/result.json at the end.

Example:
    python train.py --kind rsf --seed 0 --epochs 15 --width half --out runs
"""
import argparse
import gzip
import json
import os
import time
import urllib.request

import numpy as np

from layers import SGD, BatchNorm2D, SoftmaxCrossEntropy
from model import count_params, make_net, merge_network

BASE = "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/"
FILES = {"xtr": "train-images-idx3-ubyte.gz", "ytr": "train-labels-idx1-ubyte.gz",
         "xte": "t10k-images-idx3-ubyte.gz", "yte": "t10k-labels-idx1-ubyte.gz"}
MEAN, STD = 0.2860, 0.3530


def load_fmnist(root):
    os.makedirs(root, exist_ok=True)

    def get(name):
        p = os.path.join(root, name)
        if not os.path.exists(p):
            print("downloading", name, flush=True)
            urllib.request.urlretrieve(BASE + name, p)
        with gzip.open(p) as f:
            return f.read()

    xtr = np.frombuffer(get(FILES["xtr"]), np.uint8, offset=16).reshape(-1, 1, 28, 28)
    ytr = np.frombuffer(get(FILES["ytr"]), np.uint8, offset=8)
    xte = np.frombuffer(get(FILES["xte"]), np.uint8, offset=16).reshape(-1, 1, 28, 28)
    yte = np.frombuffer(get(FILES["yte"]), np.uint8, offset=8)
    prep = lambda x: ((x.astype(np.float32) / 255.0 - MEAN) / STD).astype(np.float32)
    return prep(xtr), ytr.astype(np.int64), prep(xte), yte.astype(np.int64)


def synthetic(n):
    """Learnable fake data for testing the pipeline without a download."""
    rng = np.random.default_rng(0)
    protos = rng.standard_normal((10, 1, 28, 28)).astype(np.float32)
    def make(m, seed):
        r = np.random.default_rng(seed)
        y = r.integers(0, 10, m)
        x = protos[y] + 1.5 * r.standard_normal((m, 1, 28, 28)).astype(np.float32)
        return x.astype(np.float32), y.astype(np.int64)
    xtr, ytr = make(n, 1)
    xte, yte = make(max(n // 5, 500), 2)
    return xtr, ytr, xte, yte


def bn_layers(layer):
    out = [layer] if isinstance(layer, BatchNorm2D) else []
    for c in layer.children():
        out += bn_layers(c)
    return out


def save_ckpt(path, net, opt, epoch, hist):
    d = {}
    for i, p in enumerate(net.params()):
        d[f"p{i}"] = p.data
    for i, v in enumerate(opt.v):
        d[f"v{i}"] = v
    for i, b in enumerate(bn_layers(net)):
        d[f"rm{i}"], d[f"rv{i}"] = b.running_mean, b.running_var
    d["meta"] = np.array(json.dumps({"epoch": epoch, "hist": hist}))
    tmp = path + ".tmp.npz"
    np.savez(tmp, **d)
    os.replace(tmp, path)


def load_ckpt(path, net, opt):
    z = np.load(path)
    for i, p in enumerate(net.params()):
        p.data[...] = z[f"p{i}"]
    for i, v in enumerate(opt.v):
        v[...] = z[f"v{i}"]
    for i, b in enumerate(bn_layers(net)):
        b.running_mean[...], b.running_var[...] = z[f"rm{i}"], z[f"rv{i}"]
    meta = json.loads(str(z["meta"]))
    return meta["epoch"], meta["hist"]


def evaluate(net, x, y, bs=250):
    net.eval()
    correct = 0
    for i in range(0, len(x), bs):
        correct += int((net.forward(x[i:i + bs]).argmax(1) == y[i:i + bs]).sum())
    return correct / len(x)


def latency_ms(net, x, reps=10):
    net.eval()
    net.forward(x)
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        net.forward(x)
        ts.append(time.perf_counter() - t)
    return 1000 * float(np.median(ts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["plain", "fixed", "rsf"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--width", choices=["half", "full"], default="half")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--data", default="data")
    ap.add_argument("--synthetic", type=int, default=0, help="use N fake training images (pipeline test)")
    a = ap.parse_args()

    run_dir = os.path.join(a.out, f"{a.kind}_{a.width}_s{a.seed}")
    os.makedirs(run_dir, exist_ok=True)
    ckpt = os.path.join(run_dir, "ckpt.npz")

    xtr, ytr, xte, yte = synthetic(a.synthetic) if a.synthetic else load_fmnist(a.data)
    cfg = dict(stem=8, widths=(16, 32, 48)) if a.width == "half" else dict(stem=16, widths=(32, 64, 96))
    net = make_net(a.kind, in_ch=1, n_classes=10, seed=a.seed, **cfg)
    opt = SGD(net.params(), lr=a.lr, momentum=0.9, weight_decay=5e-4)
    ce = SoftmaxCrossEntropy()

    start, hist = 0, []
    if os.path.exists(ckpt):
        start, hist = load_ckpt(ckpt, net, opt)
        print(f"resumed from epoch {start}", flush=True)
    print(f"{a.kind} {a.width} seed {a.seed}: {count_params(net)} training params, "
          f"{len(xtr)} train / {len(xte)} test images", flush=True)

    B = a.batch
    nb = len(xtr) // B
    for ep in range(start, a.epochs):
        t0 = time.time()
        perm = np.random.default_rng(a.seed * 100003 + ep).permutation(len(xtr))
        net.train()
        tot_loss, tot_correct = 0.0, 0
        for b in range(nb):
            opt.lr = 0.5 * a.lr * (1 + np.cos(np.pi * (ep * nb + b) / (a.epochs * nb)))
            idx = perm[b * B:(b + 1) * B]
            logits = net.forward(xtr[idx])
            loss = ce.forward(logits, ytr[idx])
            if not np.isfinite(loss):
                raise RuntimeError("loss is not finite; lower --lr")
            net.backward(ce.backward())
            opt.step()
            tot_loss += loss
            tot_correct += int((logits.argmax(1) == ytr[idx]).sum())
            if (b + 1) % 200 == 0:
                print(f"  epoch {ep + 1} batch {b + 1}/{nb} loss {tot_loss / (b + 1):.4f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
        te = evaluate(net, xte, yte)
        hist.append(dict(epoch=ep + 1, loss=tot_loss / nb, train_acc=tot_correct / (nb * B), test_acc=te,
                         seconds=time.time() - t0))
        print(f"epoch {ep + 1}/{a.epochs} loss {hist[-1]['loss']:.4f} train {hist[-1]['train_acc']:.4f} "
              f"test {te:.4f} ({hist[-1]['seconds']:.0f}s)", flush=True)
        save_ckpt(ckpt, net, opt, ep + 1, hist)

    res = dict(kind=a.kind, width=a.width, seed=a.seed, epochs=a.epochs, training_params=count_params(net),
               test_acc=evaluate(net, xte, yte), history=hist)
    probe = xte[:64]
    res["ms_per_batch64_trained_net"] = latency_ms(net, probe)
    if a.kind in ("rsf", "fixed"):
        merged = merge_network(net).eval()
        net.eval()
        res["deployed_params"] = count_params(merged)
        res["merged_test_acc"] = evaluate(merged, xte, yte)
        res["merge_max_logit_diff"] = float(np.abs(net.forward(xte[:500]) - merged.forward(xte[:500])).max())
        res["ms_per_batch64_merged"] = latency_ms(merged, probe)
    else:
        res["deployed_params"] = res["training_params"]
    with open(os.path.join(run_dir, "result.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps({k: v for k, v in res.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
