"""From-scratch NumPy layers with hand-derived backward passes.

Tensor layout is (N, C, H, W). Each layer stores what its backward pass needs
during forward(), and backward() ASSIGNS (does not accumulate) parameter grads,
so every layer must be called exactly once per backward.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


class Param:
    def __init__(self, data, decay=True):
        self.data = data
        self.grad = np.zeros_like(data)
        self.decay = decay


class Layer:
    def __init__(self):
        self.training = True

    def params(self):
        return []

    def children(self):
        return []

    def train(self, mode=True):
        self.training = mode
        for c in self.children():
            c.train(mode)
        return self

    def eval(self):
        return self.train(False)


class Sequential(Layer):
    def __init__(self, layers):
        super().__init__()
        self.layers = list(layers)

    def forward(self, x):
        for l in self.layers:
            x = l.forward(x)
        return x

    def backward(self, d):
        for l in reversed(self.layers):
            d = l.backward(d)
        return d

    def params(self):
        return [p for l in self.layers for p in l.params()]

    def children(self):
        return self.layers


class Conv2D(Layer):
    """Dense convolution via im2col (used for the stem)."""

    def __init__(self, cin, cout, k, stride=1, pad=0, rng=None, dtype=np.float32):
        super().__init__()
        rng = rng or np.random.default_rng(0)
        std = np.sqrt(2.0 / (cin * k * k))
        self.W = Param((rng.standard_normal((cout, cin, k, k)) * std).astype(dtype))
        self.cin, self.cout, self.k, self.stride, self.pad = cin, cout, k, stride, pad

    def params(self):
        return [self.W]

    def forward(self, x):
        k, s, p = self.k, self.stride, self.pad
        N, C, H, W = x.shape
        xp = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p))) if p else x
        win = sliding_window_view(xp, (k, k), axis=(2, 3))[:, :, ::s, ::s]
        Ho, Wo = win.shape[2], win.shape[3]
        cols = np.ascontiguousarray(win.transpose(0, 2, 3, 1, 4, 5)).reshape(N * Ho * Wo, C * k * k)
        out = cols @ self.W.data.reshape(self.cout, -1).T
        self.cache = (x.shape, cols, Ho, Wo)
        return np.ascontiguousarray(out.reshape(N, Ho, Wo, self.cout).transpose(0, 3, 1, 2))

    def backward(self, dout):
        (N, C, H, W), cols, Ho, Wo = self.cache
        k, s, p = self.k, self.stride, self.pad
        d2 = dout.transpose(0, 2, 3, 1).reshape(-1, self.cout)
        self.W.grad = (d2.T @ cols).reshape(self.W.data.shape)
        dcols = (d2 @ self.W.data.reshape(self.cout, -1)).reshape(N, Ho, Wo, C, k, k)
        dxp = np.zeros((N, C, H + 2 * p, W + 2 * p), dtype=dout.dtype)
        for i in range(k):
            for j in range(k):
                dxp[:, :, i:i + s * (Ho - 1) + 1:s, j:j + s * (Wo - 1) + 1:s] += \
                    dcols[:, :, :, :, i, j].transpose(0, 3, 1, 2)
        return dxp[:, :, p:p + H, p:p + W] if p else dxp


class PointwiseConv(Layer):
    """1x1 convolution as a matrix multiply over channels."""

    def __init__(self, cin, cout, rng=None, dtype=np.float32):
        super().__init__()
        rng = rng or np.random.default_rng(0)
        self.W = Param((rng.standard_normal((cout, cin)) * np.sqrt(2.0 / cin)).astype(dtype))
        self.cin, self.cout = cin, cout

    def params(self):
        return [self.W]

    def forward(self, x):
        N, C, H, W = x.shape
        xt = np.ascontiguousarray(x.transpose(0, 2, 3, 1)).reshape(-1, C)
        out = xt @ self.W.data.T
        self.cache = (x.shape, xt)
        return np.ascontiguousarray(out.reshape(N, H, W, self.cout).transpose(0, 3, 1, 2))

    def backward(self, dout):
        (N, C, H, W), xt = self.cache
        d2 = dout.transpose(0, 2, 3, 1).reshape(-1, self.cout)
        self.W.grad = d2.T @ xt
        dx = d2 @ self.W.data
        return np.ascontiguousarray(dx.reshape(N, H, W, C).transpose(0, 3, 1, 2))


class DepthwiseConv2D(Layer):
    """Per-channel k x k convolution with optional dilation.

    Implemented as a loop over the k*k kernel taps with strided slices, which
    avoids the im2col blow-up for depthwise layers.
    """

    def __init__(self, c, k, stride=1, dilation=1, rng=None, dtype=np.float32):
        super().__init__()
        rng = rng or np.random.default_rng(0)
        self.k, self.stride, self.dilation, self.c = k, stride, dilation, c
        self.keff = dilation * (k - 1) + 1
        self.pad = (self.keff - 1) // 2  # 'same' padding
        self.W = Param((rng.standard_normal((c, k, k)) * np.sqrt(2.0 / (k * k))).astype(dtype))

    def params(self):
        return [self.W]

    def _slices(self, i, j, Ho, Wo):
        s, d = self.stride, self.dilation
        return (slice(None), slice(None),
                slice(i * d, i * d + s * (Ho - 1) + 1, s),
                slice(j * d, j * d + s * (Wo - 1) + 1, s))

    def forward(self, x):
        N, C, H, W = x.shape
        p, s = self.pad, self.stride
        xp = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p))) if p else x
        Ho = (H + 2 * p - self.keff) // s + 1
        Wo = (W + 2 * p - self.keff) // s + 1
        out = np.zeros((N, C, Ho, Wo), dtype=x.dtype)
        Wd = self.W.data
        for i in range(self.k):
            for j in range(self.k):
                out += xp[self._slices(i, j, Ho, Wo)] * Wd[:, i, j].reshape(1, -1, 1, 1)
        self.cache = (x.shape, xp, Ho, Wo)
        return out

    def backward(self, dout):
        (N, C, H, W), xp, Ho, Wo = self.cache
        p = self.pad
        dW = np.zeros_like(self.W.data)
        dxp = np.zeros_like(xp)
        Wd = self.W.data
        for i in range(self.k):
            for j in range(self.k):
                sl = self._slices(i, j, Ho, Wo)
                dW[:, i, j] = (dout * xp[sl]).sum(axis=(0, 2, 3))
                dxp[sl] += dout * Wd[:, i, j].reshape(1, -1, 1, 1)
        self.W.grad = dW
        return dxp[:, :, p:p + H, p:p + W] if p else dxp


class RSFDepthwise(Layer):
    """Re-parameterizable Scale Fusion: three parallel depthwise paths
    (3x3, 5x5, 3x3 dilation 2) mixed by a learned per-channel softmax.

    The mixing weights are input independent, so merged() folds the block into
    ONE 5x5 depthwise convolution that is exactly equivalent.
    """

    def __init__(self, c, stride=1, learn_mix=True, rng=None, dtype=np.float32):
        super().__init__()
        rng = rng or np.random.default_rng(0)
        self.paths = [DepthwiseConv2D(c, 3, stride, 1, rng, dtype),
                      DepthwiseConv2D(c, 5, stride, 1, rng, dtype),
                      DepthwiseConv2D(c, 3, stride, 2, rng, dtype)]
        self.logits = Param(np.zeros((c, 3), dtype=dtype), decay=False)
        self.learn_mix = learn_mix
        self.c, self.stride = c, stride

    def params(self):
        ps = [q for p in self.paths for q in p.params()]
        return ps + ([self.logits] if self.learn_mix else [])

    def children(self):
        return self.paths

    def alpha(self):
        z = self.logits.data
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def forward(self, x):
        a = self.alpha()
        ys = [p.forward(x) for p in self.paths]
        out = sum(a[:, i].reshape(1, -1, 1, 1) * ys[i] for i in range(3))
        self.cache = (a, ys)
        return out

    def backward(self, dout):
        a, ys = self.cache
        da = np.stack([(dout * ys[i]).sum(axis=(0, 2, 3)) for i in range(3)], axis=1)
        dx = None
        for i, p in enumerate(self.paths):
            g = p.backward(dout * a[:, i].reshape(1, -1, 1, 1))
            dx = g if dx is None else dx + g
        # softmax Jacobian: dz = a * (da - sum(a * da))
        self.logits.grad = a * (da - (a * da).sum(axis=1, keepdims=True)) if self.learn_mix \
            else np.zeros_like(self.logits.data)
        return dx

    def merged(self):
        a = self.alpha()
        W3, W5, Wd = (p.W.data for p in self.paths)
        K = np.zeros((self.c, 5, 5), dtype=a.dtype)
        K[:, 1:4, 1:4] += a[:, 0, None, None] * W3   # 3x3 centered in 5x5
        K += a[:, 1, None, None] * W5                 # 5x5 as is
        K[:, 0:5:2, 0:5:2] += a[:, 2, None, None] * Wd  # dilated taps at 0, 2, 4
        m = DepthwiseConv2D(self.c, 5, self.stride, 1, dtype=a.dtype)
        m.W.data = K
        m.W.grad = np.zeros_like(K)
        return m


class BatchNorm2D(Layer):
    def __init__(self, c, momentum=0.9, eps=1e-5, dtype=np.float32):
        super().__init__()
        self.gamma = Param(np.ones(c, dtype=dtype), decay=False)
        self.beta = Param(np.zeros(c, dtype=dtype), decay=False)
        self.running_mean = np.zeros(c, dtype=dtype)
        self.running_var = np.ones(c, dtype=dtype)
        self.momentum, self.eps = momentum, eps

    def params(self):
        return [self.gamma, self.beta]

    def forward(self, x):
        g = self.gamma.data.reshape(1, -1, 1, 1)
        b = self.beta.data.reshape(1, -1, 1, 1)
        if self.training:
            mean = x.mean(axis=(0, 2, 3), keepdims=True)
            var = x.var(axis=(0, 2, 3), keepdims=True)
            m = self.momentum
            self.running_mean = m * self.running_mean + (1 - m) * mean.reshape(-1)
            self.running_var = m * self.running_var + (1 - m) * var.reshape(-1)
            invstd = 1.0 / np.sqrt(var + self.eps)
            xhat = (x - mean) * invstd
            self.cache = (xhat, invstd)
        else:
            mean = self.running_mean.reshape(1, -1, 1, 1)
            var = self.running_var.reshape(1, -1, 1, 1)
            xhat = (x - mean) / np.sqrt(var + self.eps)
            self.cache = None
        return g * xhat + b

    def backward(self, dout):
        xhat, invstd = self.cache
        m = dout.shape[0] * dout.shape[2] * dout.shape[3]
        self.gamma.grad = (dout * xhat).sum(axis=(0, 2, 3))
        self.beta.grad = dout.sum(axis=(0, 2, 3))
        dxhat = dout * self.gamma.data.reshape(1, -1, 1, 1)
        s1 = dxhat.sum(axis=(0, 2, 3), keepdims=True)
        s2 = (dxhat * xhat).sum(axis=(0, 2, 3), keepdims=True)
        return invstd / m * (m * dxhat - s1 - xhat * s2)


class ReLU(Layer):
    def forward(self, x):
        self.mask = x > 0
        return x * self.mask

    def backward(self, dout):
        return dout * self.mask


class GlobalAvgPool(Layer):
    def forward(self, x):
        self.shape = x.shape
        return x.mean(axis=(2, 3))

    def backward(self, dout):
        N, C, H, W = self.shape
        return np.broadcast_to(dout[:, :, None, None] / (H * W), self.shape).copy()


class Linear(Layer):
    def __init__(self, cin, cout, rng=None, dtype=np.float32):
        super().__init__()
        rng = rng or np.random.default_rng(0)
        self.W = Param((rng.standard_normal((cin, cout)) * np.sqrt(1.0 / cin)).astype(dtype))
        self.b = Param(np.zeros(cout, dtype=dtype), decay=False)

    def params(self):
        return [self.W, self.b]

    def forward(self, x):
        self.x = x
        return x @ self.W.data + self.b.data

    def backward(self, dout):
        self.W.grad = self.x.T @ dout
        self.b.grad = dout.sum(axis=0)
        return dout @ self.W.data.T


class SoftmaxCrossEntropy:
    def forward(self, logits, y):
        z = logits - logits.max(axis=1, keepdims=True)
        e = np.exp(z)
        self.p = e / e.sum(axis=1, keepdims=True)
        self.y = y
        n = logits.shape[0]
        return float(-np.log(self.p[np.arange(n), y] + 1e-30).mean())

    def backward(self):
        n = self.p.shape[0]
        d = self.p.copy()
        d[np.arange(n), self.y] -= 1.0
        return d / n


class SGD:
    def __init__(self, params, lr=0.05, momentum=0.9, weight_decay=5e-4):
        self.params, self.lr, self.mom, self.wd = params, lr, momentum, weight_decay
        self.v = [np.zeros_like(p.data) for p in params]

    def step(self):
        for p, v in zip(self.params, self.v):
            g = p.grad + self.wd * p.data if p.decay else p.grad
            v *= self.mom
            v += g
            p.data -= self.lr * v
