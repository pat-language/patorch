"""The MNIST CNN's (or MLP's) GPU training step in parts: ms per step of
the batch gathering, the forward pass, forward and backward, and the
whole step (the optimizer's included), on random data, over 50 steps
each.

    patc bench/step_gpu.pat -o step_gpu --release && ./step_gpu [mlp]
"""

from std.gpu import GpuError
from patorch.tensor import Tensor, from_array, to_gpu, to_cpu, gather_rows
from patorch.autograd import Graph, Var
from patorch.nn import Params, Linear, linear, Conv2d, conv2d, rng
from patorch.optim import Adam
from patorch.gpu import use_gpu, end_step

def forward(
    g: var Graph,
    ps: list[Var],
    x: Var,
    c1: Conv2d,
    c2: Conv2d,
    l1: Linear,
    l2: Linear,
    l3: Linear,
    mlp: bool,
) -> Var:
    """The logits.

    g: the tape.
    ps: the parameters on it.
    x: a batch, n x 784.
    c1: the first convolution (CNN).
    c2: the second (CNN).
    l1: the first linear layer.
    l2: the second.
    l3: the third (MLP).
    mlp: the MLP (else the CNN).
    returns: n x 10.
    """
    if mlp:
        var h1 = g.relu(l1.forward(g, ps, x))
        var h2 = g.relu(l2.forward(g, ps, h1))
        return l3.forward(g, ps, h2)
    var img = g.reshape(x, [-1, 1, 28, 28])
    var a = g.max_pool2d(g.relu(c1.forward(g, ps, img)), 2, 2)
    var b = g.max_pool2d(g.relu(c2.forward(g, ps, a)), 2, 2)
    var h = g.relu(l1.forward(g, ps, g.flatten(b)))
    return l2.forward(g, ps, h)

def main() throws GpuError:
    """Time the parts.

    throws GpuError: no GPU.
    """
    print(use_gpu())
    var args = argv()
    var mlp = args.len() > 0 and args[0] == "mlp"
    var n = 6400
    var xs: ndarray[float32, 1] = ndarray(n * 784, float32(0.0))
    var ys: ndarray[float32, 1] = ndarray(n, float32(0.0))
    for i in range(n * 784):
        xs[i] = float32((i * 7919) % 1000) / float32(1000.0)
    for i in range(n):
        ys[i] = float32(i % 10)
    var x = to_gpu(from_array(xs, [n, 784]), true)
    var y = to_gpu(from_array(ys, [n]), true)
    var small = to_gpu(from_array(ys, [n]), true)
    var r = rng(0)
    var pc = Params()
    var pm = Params()
    var c1 = conv2d(pc, 1, 16, 5, 1, 0, r)
    var c2 = conv2d(pc, 16, 32, 5, 1, 0, r)
    var k1 = linear(pc, 512, 128, r)
    var k2 = linear(pc, 128, 10, r)
    var m1 = linear(pm, 784, 256, r)
    var m2 = linear(pm, 256, 128, r)
    var l3 = linear(pm, 128, 10, r)
    var l1 = m1 if mlp else k1
    var l2 = m2 if mlp else k2
    var params = pm if mlp else pc
    params.to_gpu()
    var opt = Adam(lr = 0.001)
    var idx: list[int] = []
    for i in range(n):
        idx.append(i)
    var names = ["gather", "forward", "forward + backward", "step"]
    var steps = n / 128
    for part in range(4):
        var best = 1e9
        for round in range(3):
            var t0 = perf_counter()
            for s in range(steps):
                var g = Graph()
                var ps = params.on(g)
                var xin = g.input(gather_rows(x, idx, s * 128, s * 128 + 128))
                var lab = gather_rows(y, idx, s * 128, s * 128 + 128)
                if part >= 1:
                    var loss = g.cross_entropy(forward(g, ps, xin, c1, c2, l1, l2, l3, mlp), lab)
                    if part >= 2:
                        var grads = g.backward(loss)
                        params.back(g)
                        if part == 3:
                            opt.step(params, ps, grads)
                    else:
                        params.back(g)
                else:
                    params.back(g)
                end_step()
            var c = to_cpu(small)
            end_step()
            best = min(best, (perf_counter() - t0) * 1000.0 / float(steps))
        print(names[part], best)
