"""The DNA example's GPU operations one by one, at its shapes (a batch
of 64 fragments of 1,024): ms per call, over 20 calls each.

    patc bench/ops_dna.pat -o ops_dna --release && ./ops_dna
"""

from std.gpu import GpuError
from patorch.tensor import Tensor, to_gpu, mm_t, bmm, sum_to, unary, grad_of, binary, embed_rows, embed_back, unfold1d, fold1d, layer_norm, layer_norm_back, softmax_last, softmax_back, permute, U_GELU, G_GELU, OP_ADD
from patorch.nn import rng, uniform_tensor
from patorch.gpu import use_gpu, end_step, GPU

def gpu_rand(shape: list[int], lo: float, hi: float) -> Tensor:
    """A random GPU tensor.

    shape: its extents.
    lo: the lowest value.
    hi: the highest.
    returns: the tensor (kept).
    """
    var r = rng(numel_of_list(shape))
    return to_gpu(uniform_tensor(shape, lo, hi, r), true)

def numel_of_list(s: list[int]) -> int:
    """A shape's element count.

    s: the shape.
    returns: the product.
    """
    var n = 1
    for e in s:
        n = n * e
    return n

def report(name: str, t0: float, calls: int):
    """Wait for the GPU and print the ms per call.

    name: the operation.
    t0: when the calls started.
    calls: how many.
    """
    GPU[0].flush()
    print(name, (perf_counter() - t0) * 1000.0 / float(calls))
    end_step()

def main() throws GpuError:
    """Time each operation.

    throws GpuError: no GPU.
    """
    print(use_gpu())
    var n = 20
    var idx = gpu_rand([64, 1024], 0.0, 4.99)
    var table = gpu_rand([5, 32], -1.0, 1.0)
    var e = gpu_rand([64, 1024, 32], -1.0, 1.0)
    var h1 = gpu_rand([64, 1024, 64], -1.0, 1.0)
    var cols = gpu_rand([65536, 288], -1.0, 1.0)
    var w1 = gpu_rand([64, 288], -1.0, 1.0)
    var g1 = gpu_rand([65536, 64], -1.0, 1.0)
    var h2 = gpu_rand([64, 64, 128], -1.0, 1.0)
    var gam = gpu_rand([128], 0.5, 1.5)
    var bet = gpu_rand([128], -1.0, 1.0)
    var q = gpu_rand([256, 64, 32], -1.0, 1.0)
    var s = gpu_rand([256, 64, 64], -1.0, 1.0)
    var hx = gpu_rand([64, 64, 4, 32], -1.0, 1.0)
    for warm in range(2):
        var t0 = perf_counter()
        for i in range(n):
            embed_rows(table, idx)
        report("embed", t0, n)
        t0 = perf_counter()
        for i in range(n):
            embed_back(e, idx, 5)
        report("embed_back", t0, n)
        t0 = perf_counter()
        for i in range(n):
            unfold1d(e, 9, 1, 4)
        report("unfold c1", t0, n)
        t0 = perf_counter()
        for i in range(n):
            fold1d(cols, [64, 1024, 32], 9, 1, 4)
        report("fold c1", t0, n)
        t0 = perf_counter()
        for i in range(n):
            mm_t(cols, w1, false, true)
        report("mm c1 forward (65536x288 . 288x64)", t0, n)
        t0 = perf_counter()
        for i in range(n):
            mm_t(g1, cols, true, false)
        report("mm c1 dW (64x65536 . 65536x288)", t0, n)
        t0 = perf_counter()
        for i in range(n):
            mm_t(g1, w1, false, false)
        report("mm c1 dcols (65536x64 . 64x288)", t0, n)
        t0 = perf_counter()
        for i in range(n):
            sum_to(g1, [64])
        report("bias grad c1 (65536x64 -> 64)", t0, n)
        t0 = perf_counter()
        for i in range(n):
            unary(h1, U_GELU)
        report("gelu c1", t0, n)
        t0 = perf_counter()
        for i in range(n):
            grad_of(h1, h1, G_GELU)
        report("gelu grad c1", t0, n)
        t0 = perf_counter()
        for i in range(n):
            binary(h1, h1, OP_ADD)
        report("add c1", t0, n)
        t0 = perf_counter()
        for i in range(n):
            layer_norm(h2, gam, bet, 1e-05)
        report("layer_norm (4096 x 128)", t0, n)
        var ln = layer_norm(h2, gam, bet, 1e-05)
        t0 = perf_counter()
        for i in range(n):
            layer_norm_back(h2, ln[1], ln[2], gam)
        report("layer_norm_back", t0, n)
        t0 = perf_counter()
        for i in range(n):
            sum_to(h2, [128])
        report("ln param grad (4096x128 -> 128)", t0, n)
        t0 = perf_counter()
        for i in range(n):
            bmm(q, q, false, true)
        report("bmm scores (256 x 64x32 . 32x64)", t0, n)
        t0 = perf_counter()
        for i in range(n):
            bmm(s, q, false, false)
        report("bmm out (256 x 64x64 . 64x32)", t0, n)
        t0 = perf_counter()
        for i in range(n):
            softmax_last(s)
        report("softmax (16384 x 64)", t0, n)
        t0 = perf_counter()
        for i in range(n):
            softmax_back(s, s)
        report("softmax_back", t0, n)
        t0 = perf_counter()
        for i in range(n):
            permute(hx, [0, 2, 1, 3])
        report("permute (64,64,4,32)", t0, n)
        t0 = perf_counter()
        for i in range(n):
            sum_to(h2, [64, 1, 128])
        report("mean pool (64x64x128 -> 64x1x128)", t0, n)
        print("--")
