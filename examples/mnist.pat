"""MNIST with patorch: an MLP (784-256-128-10, ReLU) or a CNN (two 5 x 5
convolutions with ReLU and 2 x 2 max pooling, 16 and 32 channels, then
512-128-10), Adam, batches of 128, on the CPU or the GPU; the test
accuracy and the seconds of each epoch.

    python3 tools/mnist.py data/mnist   # writes data/mnist/*.npy, once
    patc examples/mnist.pat -o mnist --release
    ./mnist mlp cpu [epochs] [data dir]       # or: cnn, gpu

The dataset is copied to the device once; each step gathers its batch
there (bench/mnist_torch.py does the same in PyTorch).
"""

from std.gpu import GpuError
from patorch.tensor import Tensor, from_array, to_gpu, argmax_rows, gather_rows
from patorch.autograd import Graph, Var
from patorch.nn import Params, Linear, linear, Conv2d, conv2d, rng
from patorch.optim import Adam
from patorch.gpu import use_gpu, end_step

class Net:
    """The MLP or the CNN.

    cnn: the CNN (else the MLP).
    c1: the first convolution (CNN).
    c2: the second (CNN).
    l1: the first linear layer.
    l2: the second.
    l3: the third (MLP).
    """
    cnn: bool
    c1: list[Conv2d]
    c2: list[Conv2d]
    l1: Linear
    l2: Linear
    l3: list[Linear]

    def forward(self, g: var Graph, ps: list[Var], x: Var) -> Var:
        """The logits.

        g: the tape.
        ps: the parameters on the tape.
        x: a batch, n x 784.
        returns: n x 10.
        """
        if self.cnn:
            var img = g.reshape(x, [-1, 1, 28, 28])
            var a = g.max_pool2d(g.relu(self.c1[0].forward(g, ps, img)), 2, 2)
            var b = g.max_pool2d(g.relu(self.c2[0].forward(g, ps, a)), 2, 2)
            var h = g.relu(self.l1.forward(g, ps, g.flatten(b)))
            return self.l2.forward(g, ps, h)
        var h1 = g.relu(self.l1.forward(g, ps, x))
        var h2 = g.relu(self.l2.forward(g, ps, h1))
        return self.l3[0].forward(g, ps, h2)

def net(cnn: bool, params: var Params) -> Net:
    """A network, its parameters initialized as PyTorch's layers do.

    cnn: the CNN (else the MLP).
    params: the store.
    returns: the network.
    """
    var r = rng(0)
    if cnn:
        var c1 = conv2d(params, 1, 16, 5, 1, 0, r)
        var c2 = conv2d(params, 16, 32, 5, 1, 0, r)
        var l1 = linear(params, 512, 128, r)
        var l2 = linear(params, 128, 10, r)
        return Net(true, [c1], [c2], l1, l2, [])
    var l1 = linear(params, 784, 256, r)
    var l2 = linear(params, 256, 128, r)
    var l3 = linear(params, 128, 10, r)
    return Net(false, [], [], l1, l2, [l3])

def accuracy(m: Net, params: var Params, x: Tensor, y: ndarray[float32, 1]) -> float:
    """The share of images classified right, 1000 at a time.

    m: the network.
    params: its parameters.
    x: the images (on the parameters' device).
    y: the labels.
    returns: the accuracy.
    """
    var n = x.shape[0]
    var idx: list[int] = []
    for i in range(n):
        idx.append(i)
    var right = 0
    var lo = 0
    while lo < n:
        var hi = min(lo + 1000, n)
        var g = Graph()
        var ps = params.on(g)
        var xin = g.input(gather_rows(x, idx, lo, hi))
        var pred = argmax_rows(g.value(m.forward(g, ps, xin)))
        params.back(g)
        for r in range(hi - lo):
            if float(pred[r]) == float(y[lo + r]):
                right += 1
        end_step()
        lo = hi
    return float(right) / float(n)

def main() throws IoError, GpuError:
    """Train and report.

    throws IoError: the data is missing.
    throws GpuError: no GPU (device gpu).
    """
    var args = argv()
    var cnn = args.len() > 0 and args[0] == "cnn"
    var on_gpu = args.len() > 1 and args[1] == "gpu"
    var epochs = args[2].parse_int().unwrap() if args.len() > 2 else 5
    var dir = args[3] if args.len() > 3 else "data/mnist"
    var xtr: ndarray[float32, 2] = load_npy(dir + "/train_x.npy")?
    var ytr: ndarray[float32, 1] = load_npy(dir + "/train_y.npy")?
    var xte: ndarray[float32, 2] = load_npy(dir + "/test_x.npy")?
    var yte: ndarray[float32, 1] = load_npy(dir + "/test_y.npy")?
    var n = len(xtr)
    var x = from_array(xtr.reshape((n * 784,)), [n, 784])
    var y = from_array(ytr, [n])
    var xt = from_array(xte.reshape((len(xte) * 784,)), [len(xte), 784])
    var params = Params()
    var m = net(cnn, params)
    if on_gpu:
        print(use_gpu())
        params.to_gpu()
        x = to_gpu(x, true)
        y = to_gpu(y, true)
        xt = to_gpu(xt, true)
    print(
        "model",
        "cnn" if cnn else "mlp",
        "device",
        "gpu" if on_gpu else "cpu",
        "parameters",
        params.count(),
    )
    var opt = Adam(lr = 0.001)
    var r = rng(1)
    var bs = 128
    for ep in range(epochs):
        var t0 = perf_counter()
        var idx: list[int] = []
        for i in range(n):
            idx.append(i)
        r.shuffle(idx)
        var lo = 0
        var total = 0.0
        var seen = 0
        var step = 0
        while lo < n:
            var hi = min(lo + bs, n)
            var g = Graph()
            var ps = params.on(g)
            var xin = g.input(gather_rows(x, idx, lo, hi))
            var loss = g.cross_entropy(m.forward(g, ps, xin), gather_rows(y, idx, lo, hi))
            var grads = g.backward(loss)
            params.back(g)
            opt.step(params, ps, grads)
            # the loss read every 50 steps (a read waits for the GPU)
            if step % 50 == 0:
                total += g.value(loss).item()
                seen += 1
            end_step()
            step += 1
            lo = hi
        var acc = accuracy(m, params, xt, yte)
        print(
            "epoch",
            ep + 1,
            "loss",
            total / float(seen),
            "test accuracy",
            acc,
            "seconds",
            perf_counter() - t0,
        )
