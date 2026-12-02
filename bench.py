"""Timing benchmark: forward+backward per batch, extrapolated epoch time, parameter counts."""
import time
import numpy as np
from model import make_net, merge_network, count_params
from layers import SoftmaxCrossEntropy

BATCH, ITERS = 64, 5
rng = np.random.default_rng(0)
x = rng.standard_normal((BATCH, 3, 32, 32)).astype(np.float32)
y = rng.integers(0, 10, BATCH)
ce = SoftmaxCrossEntropy()


def train_step_time(net):
    net.forward(x)  # warm up
    t = time.perf_counter()
    for _ in range(ITERS):
        ce.forward(net.forward(x), y)
        net.backward(ce.backward())
    return (time.perf_counter() - t) / ITERS


def fwd_time(net):
    net.eval()
    net.forward(x)
    t = time.perf_counter()
    for _ in range(ITERS):
        net.forward(x)
    return (time.perf_counter() - t) / ITERS


print(f"batch {BATCH}, CIFAR-10 sized input (3x32x32), float32, {ITERS} iterations\n")
print(f"{'model':<14s}{'params':>9s}{'s/step':>9s}{'min/epoch':>11s}")
for kind in ("plain", "rsf"):
    net = make_net(kind)
    dt = train_step_time(net)
    print(f"{kind + ' (train)':<14s}{count_params(net):>9d}{dt:>9.3f}{dt * 50000 / BATCH / 60:>11.1f}")

rsf = make_net("rsf")
merged = merge_network(rsf)
plain = make_net("plain")
print(f"\ndeployed params: merged RSF {count_params(merged)}, plain {count_params(plain)}")
print(f"inference per batch of {BATCH}: branched RSF {fwd_time(rsf)*1000:.0f} ms, "
      f"merged RSF {fwd_time(merged)*1000:.0f} ms, plain {fwd_time(plain)*1000:.0f} ms")
