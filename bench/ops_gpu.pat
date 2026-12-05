"""Micro-benchmarks of the MNIST CNN's GPU ops, at its sizes: ms per
call. Each op runs 200 times, 20 per step (the steps' buffers pooled
as in training); a read of a small tensor then waits for the GPU. The
best of three rounds.

    patc bench/ops_gpu.pat -o ops_gpu --release && ./ops_gpu
"""

from std.gpu import GpuError
from patorch.tensor import Tensor, from_array, to_gpu, to_cpu, im2col, col2im, sum_to, maxpool, maxpool_back, grad_of, binary, mm_t, to_images, from_images, unary, G_RELU, OP_ADD, U_RELU
from patorch.gpu import use_gpu, end_step

NAMES = [
    "im2col conv1",
    "im2col conv2",
    "col2im conv2",
    "mm conv1 fwd 16x25x73728",
    "mm conv2 fwd 32x400x8192",
    "mm conv1 wgrad 16x73728x25",
    "mm conv2 wgrad 32x8192x400",
    "mm conv2 dcols 400x32x8192",
    "to_images conv1",
    "from_images conv1",
    "bias add conv1",
    "sum_to conv1",
    "relu conv1",
    "relu_back conv1",
    "maxpool conv1",
    "maxpool_back conv1",
]

def t(n: int, shape: list[int]) -> Tensor:
    """A GPU tensor of varied values.

    n: its size.
    shape: its shape.
    returns: the tensor.
    """
    var a: ndarray[float32, 1] = ndarray(n, float32(0.0))
    for i in range(n):
        a[i] = float32(((i * 7919) % 1000) - 500) / float32(100.0)
    return to_gpu(from_array(a, shape), true)

def op(code: int, ts: list[Tensor]) -> Tensor:
    """One op of NAMES on the inputs.

    code: its position in NAMES.
    ts: x1, y1, x2, c1, c2, w1, w2, d1, d2, b, pooled maxima, positions.
    returns: its result.
    """
    if code == 0:
        return im2col(ts[0], 5, 5, 1, 0)
    if code == 1:
        return im2col(ts[2], 5, 5, 1, 0)
    if code == 2:
        return col2im(ts[4], [128, 16, 12, 12], 5, 5, 1, 0)
    if code == 3:
        return mm_t(ts[5], ts[3], false, false)
    if code == 4:
        return mm_t(ts[6], ts[4], false, false)
    if code == 5:
        return mm_t(ts[7], ts[3], false, true)
    if code == 6:
        return mm_t(ts[8], ts[4], false, true)
    if code == 7:
        return mm_t(ts[6], ts[8], true, false)
    if code == 8:
        return to_images(ts[7], 128, 16, 576)
    if code == 9:
        return from_images(ts[1], 128, 16, 576)
    if code == 10:
        return binary(ts[1], ts[9], OP_ADD)
    if code == 11:
        return sum_to(ts[1], [16, 1, 1])
    if code == 12:
        return unary(ts[1], U_RELU)
    if code == 13:
        return grad_of(ts[1], ts[1], G_RELU)
    if code == 14:
        return maxpool(ts[1], 2, 2)[0].clone()
    return maxpool_back(ts[10], ts[11], [128, 16, 24, 24], 2, 2)

def main() throws GpuError:
    """Time each op.

    throws GpuError: no GPU.
    """
    print(use_gpu())
    var small = t(16, [16])
    var y1 = t(128 * 16 * 576, [128, 16, 24, 24])
    var pr = maxpool(y1, 2, 2)
    var ts = [
        t(128 * 784, [128, 1, 28, 28]),
        y1.clone(),
        t(128 * 16 * 144, [128, 16, 12, 12]),
        t(25 * 73728, [25, 73728]),
        t(400 * 8192, [400, 8192]),
        t(16 * 25, [16, 25]),
        t(32 * 400, [32, 400]),
        t(16 * 73728, [16, 73728]),
        t(32 * 8192, [32, 8192]),
        t(16, [16, 1, 1]),
        pr[0].clone(),
        pr[1].clone(),
    ]
    end_step()
    var reps = 200
    var total = 0.0
    for code in range(NAMES.len()):
        var best = 1e9
        for round in range(3):
            var t0 = perf_counter()
            var rs: list[Tensor] = []
            for i in range(reps):
                rs.append(op(code, ts))
                if i % 20 == 19:
                    rs = []
                    end_step()
            var c = to_cpu(small)
            end_step()
            best = min(best, (perf_counter() - t0) * 1000.0 / float(reps))
        total += best
        print(NAMES[code], best)
    print("total", total)
