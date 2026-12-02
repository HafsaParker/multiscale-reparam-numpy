"""Finite-difference gradient checks for every layer and full networks (float64),
plus the exact merged-versus-branched equivalence test."""
import sys
import numpy as np
from layers import (Conv2D, PointwiseConv, DepthwiseConv2D, RSFDepthwise, BatchNorm2D,
                    ReLU, GlobalAvgPool, Linear, SoftmaxCrossEntropy)
from model import make_net, merge_network

F64 = np.float64
TOL = 1e-6
rng = np.random.default_rng(123)


def rel_err(a, b):
    return abs(a - b) / max(1e-12, abs(a) + abs(b))


# Central differences of an O(1) float64 loss carry about 1e-10 of absolute noise,
# so entries whose analytic and numeric gradients differ by less than ABS_FLOOR are
# accepted regardless of relative error (relevant only when |grad| is ~1e-5 or less).
# A genuine backward-pass bug produces differences on the order of the gradient itself.
ABS_FLOOR = 1e-8


def check_tensor(loss_fn, t, g, n=15, eps=1e-6):
    """Returns (effective error, raw max relative error, max absolute difference)."""
    worst = raw = mabs = 0.0
    for _ in range(min(n, t.size)):
        idx = tuple(int(rng.integers(0, s)) for s in t.shape)
        o = t[idx]
        t[idx] = o + eps
        lp = loss_fn()
        t[idx] = o - eps
        lm = loss_fn()
        t[idx] = o
        num = (lp - lm) / (2 * eps)
        d = abs(g[idx] - num)
        r = rel_err(g[idx], num)
        raw, mabs = max(raw, r), max(mabs, d)
        if d > ABS_FLOOR:
            worst = max(worst, r)
    return worst, raw, mabs


def check_layer(name, layer, x):
    out = layer.forward(x)
    R = rng.standard_normal(out.shape)
    loss_fn = lambda: float((layer.forward(x) * R).sum())
    layer.forward(x)
    dx = layer.backward(R.copy())
    grads = [(p, p.grad.copy()) for p in layer.params()]
    parts = [check_tensor(loss_fn, x, dx)] + [check_tensor(loss_fn, p.data, g) for p, g in grads]
    return report(name, parts)


def report(name, parts):
    worst, raw, mabs = (max(p[i] for p in parts) for i in range(3))
    ok = worst < TOL
    print(f"{'PASS' if ok else 'FAIL'}  {name:<34s} max abs diff {mabs:.1e}   raw max rel err {raw:.1e}")
    return ok


def check_net(name, net, x, y, n_classes):
    ce = SoftmaxCrossEntropy()
    loss_fn = lambda: ce.forward(net.forward(x), y)
    loss_fn()
    dx = net.backward(ce.backward())
    grads = [(p, p.grad.copy()) for p in net.params()]
    parts = [check_tensor(loss_fn, x, dx)] + [check_tensor(loss_fn, p.data, g, n=6) for p, g in grads]
    return report(name, parts)


def randomize_net(net):
    """Non-trivial mixing logits, BN affine params and running statistics."""
    from layers import RSFDepthwise as R, BatchNorm2D as B, Sequential as S
    def walk(l):
        if isinstance(l, R):
            l.logits.data[...] = rng.standard_normal(l.logits.data.shape)
        if isinstance(l, B):
            l.gamma.data[...] = 1 + 0.3 * rng.standard_normal(l.gamma.data.shape)
            l.beta.data[...] = 0.3 * rng.standard_normal(l.beta.data.shape)
            l.running_mean[...] = 0.3 * rng.standard_normal(l.running_mean.shape)
            l.running_var[...] = 1 + 0.3 * rng.random(l.running_var.shape)
        for c in l.children():
            walk(c)
    walk(net)


def check_merge(name, stride, size):
    ok = True
    from layers import Sequential, PointwiseConv as P
    blk = RSFDepthwise(5, stride=stride, dtype=F64, rng=rng)
    blk.logits.data[...] = rng.standard_normal(blk.logits.data.shape)
    x = rng.standard_normal((2, 5, size, size))
    m = blk.merged()
    a, b = blk.forward(x), m.forward(x)
    err = float(np.abs(a - b).max())
    ok = a.shape == b.shape and err < 1e-12
    print(f"{'PASS' if ok else 'FAIL'}  {name:<34s} max abs diff {err:.2e}")
    return ok


def main():
    results = []
    x = lambda *s: rng.standard_normal(s)
    results += [
        check_layer("Conv2D 3x3 s1 p1", Conv2D(3, 4, 3, 1, 1, rng, F64), x(2, 3, 7, 7)),
        check_layer("Conv2D 3x3 s2 p1", Conv2D(3, 4, 3, 2, 1, rng, F64), x(2, 3, 8, 8)),
        check_layer("PointwiseConv", PointwiseConv(4, 6, rng, F64), x(2, 4, 5, 5)),
        check_layer("DepthwiseConv 3x3", DepthwiseConv2D(4, 3, 1, 1, rng, F64), x(2, 4, 6, 6)),
        check_layer("DepthwiseConv 5x5 s2", DepthwiseConv2D(4, 5, 2, 1, rng, F64), x(2, 4, 9, 9)),
        check_layer("DepthwiseConv 3x3 dil2", DepthwiseConv2D(4, 3, 1, 2, rng, F64), x(2, 4, 8, 8)),
        check_layer("BatchNorm2D (train)", BatchNorm2D(4, dtype=F64), x(3, 4, 5, 5)),
        check_layer("ReLU", ReLU(), x(2, 3, 4, 4)),
        check_layer("GlobalAvgPool", GlobalAvgPool(), x(2, 3, 4, 4)),
        check_layer("Linear", Linear(6, 5, rng, F64), x(4, 6)),
    ]
    rsf = RSFDepthwise(4, 1, True, rng, F64)
    rsf.logits.data[...] = rng.standard_normal(rsf.logits.data.shape)
    results.append(check_layer("RSFDepthwise s1", rsf, x(2, 4, 8, 8)))
    rsf2 = RSFDepthwise(4, 2, True, rng, F64)
    rsf2.logits.data[...] = rng.standard_normal(rsf2.logits.data.shape)
    results.append(check_layer("RSFDepthwise s2", rsf2, x(2, 4, 9, 9)))

    y = rng.integers(0, 5, size=3)
    for kind in ("plain", "fixed", "rsf"):
        net = make_net(kind, in_ch=3, n_classes=5, stem=4, widths=(4, 6, 8), blocks=2,
                       seed=1, dtype=F64)
        results.append(check_net(f"full net ({kind})", net, x(3, 3, 8, 8), y, 5))

    print()
    results += [check_merge("merge equivalence stride 1, 8x8", 1, 8),
                check_merge("merge equivalence stride 2, 9x9", 2, 9),
                check_merge("merge equivalence stride 2, 8x8", 2, 8)]

    net = make_net("rsf", in_ch=3, n_classes=10, stem=8, widths=(8, 12, 16), blocks=2,
                   seed=2, dtype=F64)
    randomize_net(net)
    net.eval()
    merged = merge_network(net).eval()
    xin = x(4, 3, 16, 16)
    err = float(np.abs(net.forward(xin) - merged.forward(xin)).max())
    ok = err < 1e-10
    print(f"{'PASS' if ok else 'FAIL'}  {'full-net logits, branched vs merged':<34s} max abs diff {err:.2e}")
    results.append(ok)

    print(f"\n{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
