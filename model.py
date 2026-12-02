"""Network builder for the plain, fixed-mix and RSF variants, plus kernel merging."""
import copy
import numpy as np
from layers import (Sequential, Conv2D, DepthwiseConv2D, RSFDepthwise, PointwiseConv,
                    BatchNorm2D, ReLU, GlobalAvgPool, Linear)


def make_block(kind, cin, cout, stride, rng, dt):
    if kind == "plain":      # single 5x5 depthwise
        dw = DepthwiseConv2D(cin, 5, stride, 1, rng, dt)
    elif kind == "rsf":      # three paths, learned per-channel softmax mixing
        dw = RSFDepthwise(cin, stride, True, rng, dt)
    elif kind == "fixed":    # three paths, fixed equal weights
        dw = RSFDepthwise(cin, stride, False, rng, dt)
    else:
        raise ValueError(kind)
    return [Sequential([dw, PointwiseConv(cin, cout, rng, dt), BatchNorm2D(cout, dtype=dt), ReLU()])]


def make_net(kind="rsf", in_ch=3, n_classes=10, stem=16, widths=(32, 64, 96),
             blocks=2, seed=0, dtype=np.float32):
    rng = np.random.default_rng(seed)
    layers = [Conv2D(in_ch, stem, 3, 1, 1, rng, dtype), BatchNorm2D(stem, dtype=dtype), ReLU()]
    c = stem
    for si, w in enumerate(widths):
        for b in range(blocks):
            stride = 2 if (si > 0 and b == 0) else 1
            layers += make_block(kind, c, w, stride, rng, dtype)
            c = w
    layers += [GlobalAvgPool(), Linear(c, n_classes, rng, dtype)]
    return Sequential(layers)


def _merge_in_place(seq):
    for i, l in enumerate(seq.layers):
        if isinstance(l, RSFDepthwise):
            seq.layers[i] = l.merged()
        elif isinstance(l, Sequential):
            _merge_in_place(l)


def merge_network(net):
    """Return a copy of net with every RSF block folded into one 5x5 depthwise conv."""
    m = copy.deepcopy(net)
    _merge_in_place(m)
    return m


def count_params(net):
    return int(sum(p.data.size for p in net.params()))
