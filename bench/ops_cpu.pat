"""Micro-benchmarks of the MNIST CNN's CPU ops, at its sizes: ms per call.

patc bench/ops_cpu.pat -o ops --release && ./ops
"""

from patorch.tensor import Tensor, from_array, im2col, col2im, sum_to, maxpool, maxpool_back, grad_of, binary, to_images, from_images, G_RELU, OP_ADD

def t(n: int, shape: list[int]) -> Tensor:
    """A tensor of varied values.

    n: its size.
    shape: its shape.
    returns: the tensor.
    """
    var a: ndarray[float32, 1] = ndarray(n, float32(0.0))
    for i in range(n):
        a[i] = float32(((i * 7919) % 1000) - 500) / float32(100.0)
    return from_array(a, shape)

def main():
    """Run each op 100 times; ms per call."""
    var x1 = t(128 * 784, [128, 1, 28, 28])
    var y1 = t(128 * 16 * 576, [128, 16, 24, 24])
    var x2 = t(128 * 16 * 144, [128, 16, 12, 12])
    var c2 = t(400 * 128 * 64, [400, 128 * 64])
    var b = t(16, [16, 1, 1])
    var reps = 100
    var t0 = perf_counter()
    for r in range(reps):
        var c = im2col(x1, 5, 5, 1, 0)
    print("im2col1", (perf_counter() - t0) * 1000.0 / float(reps))
    t0 = perf_counter()
    for r in range(reps):
        var c = im2col(x2, 5, 5, 1, 0)
    print("im2col2", (perf_counter() - t0) * 1000.0 / float(reps))
    t0 = perf_counter()
    for r in range(reps):
        var c = col2im(c2, [128, 16, 12, 12], 5, 5, 1, 0)
    print("col2im2", (perf_counter() - t0) * 1000.0 / float(reps))
    t0 = perf_counter()
    for r in range(reps):
        var s = sum_to(y1, [16, 1, 1])
    print("sum_to1", (perf_counter() - t0) * 1000.0 / float(reps))
    t0 = perf_counter()
    for r in range(reps):
        var s = binary(y1, b, OP_ADD)
    print("biasadd1", (perf_counter() - t0) * 1000.0 / float(reps))
    t0 = perf_counter()
    for r in range(reps):
        var p = maxpool(y1, 2, 2)
    print("maxpool1", (perf_counter() - t0) * 1000.0 / float(reps))
    var pr = maxpool(y1, 2, 2)
    t0 = perf_counter()
    for r in range(reps):
        var q = maxpool_back(pr[0], pr[1], [128, 16, 24, 24], 2, 2)
    print("maxpool_back1", (perf_counter() - t0) * 1000.0 / float(reps))
    t0 = perf_counter()
    for r in range(reps):
        var g = grad_of(y1, y1, G_RELU)
    print("relu_back1", (perf_counter() - t0) * 1000.0 / float(reps))
