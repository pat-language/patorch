"""patorch.tensor: float32 tensors on the CPU or the GPU, and their
operations (the forward kernels; patorch.autograd records them for
gradients).

A Tensor is its shape and its elements, row-major: on the CPU in an
`ndarray[float32, 1]`, on the GPU in a buffer of patorch.gpu's context
(`h`, its handle; `data` is then empty). An operation takes tensors of
one device and returns one there: a loop or BLAS on the CPU, a kernel
recorded into the step's batch on the GPU. Tensors are values: no
operation changes its operands (a GPU tensor's buffer is the step's; see
patorch.gpu.end_step).

Elementwise operations broadcast as NumPy and PyTorch do: the shapes
align on their last dimensions, an extent of 1 (or a missing one)
repeats. On the GPU, shapes have at most 4 dimensions.
"""

from gpu import GPU, use_gpu, on_gpu, run_grid, run_rows, end_step, K_BINARY, K_UNARY, K_GRAD, K_SUM_TO, K_MATMUL, K_LOG_SOFTMAX, K_NLL, K_NLL_BACK, K_IM2COL, K_COL2IM, K_PERMUTE, K_MAXPOOL, K_MAXPOOL_BACK, K_GATHER, K_ARGMAX, K_MATMUL_WIDE, K_MATMUL_SMALL, K_SUM_PARTS, K_MATMUL_COOP, K_MATMUL_COOP_WIDE, K_MATMUL_COOP_THIN, K_MATMUL_COOP_SMALL, K_IMAGES_BIAS, K_EMBED, K_EMBED_BACK, K_SOFTMAX_BACK, K_PERMUTE4, K_LAYERNORM, K_LAYERNORM_BACK, K_UNFOLD, K_FOLD, K_SUM_SMALL, K_PAD_SEQ, K_BIAS_ACT, K_BIAS_ACT_GRAD, K_SOFTMAX, coop_on
from std.gpu import f32_bits

@clone
class Tensor:
    """A float32 tensor.

    data: the elements, row-major (empty on the GPU).
    shape: the extents.
    h: the GPU buffer's handle (-1: on the CPU).
    """
    data: ndarray[float32, 1]
    shape: list[int]
    h: int = (-1)

    def numel(self) -> int:
        """The element count.

        returns: the product of the extents.
        """
        return numel_of(self.shape)

    def is_gpu(self) -> bool:
        """Is the tensor on the GPU?

        returns: whether it is.
        """
        return self.h >= 0

    def item(self) -> float:
        """The single element of a one-element tensor (read back from the
        GPU).

        returns: its value.
        """
        if self.h >= 0:
            return float(GPU[0].read(self.h)[0])
        return float(self.data[0])

    def at(self, i: int) -> float:
        """An element by its row-major position (CPU).

        i: the position.
        returns: its value.
        """
        return float(self.data[i])

    def rows(self) -> int:
        """The first extent (1 for a scalar).

        returns: the extent.
        """
        if self.shape.len() == 0:
            return 1
        return self.shape[0]

    def cols(self) -> int:
        """The elements per first-dimension slice.

        returns: numel / rows.
        """
        return self.numel() / self.rows()

def numel_of(shape: list[int]) -> int:
    """The element count of a shape.

    shape: the extents.
    returns: their product (1 for a scalar).
    """
    var n = 1
    for e in shape:
        n = n * e
    return n

def __none() -> ndarray[float32, 1]:
    """The data of a GPU tensor.

    returns: an empty array.
    """
    return ndarray(0, float32(0.0))

def gpu_empty(shape: list[int]) -> Tensor:
    """A GPU tensor of the step (contents undefined until a kernel writes).

    shape: the extents.
    returns: the tensor.
    """
    return Tensor(__none(), shape.clone(), GPU[0].alloc(numel_of(shape), false))

def zeros(shape: list[int]) -> Tensor:
    """A CPU tensor of zeros.

    shape: the extents.
    returns: the tensor.
    """
    var d: ndarray[float32, 1] = ndarray(numel_of(shape), float32(0.0))
    return Tensor(d, shape.clone())

def full(shape: list[int], v: float) -> Tensor:
    """A CPU tensor of one value.

    shape: the extents.
    v: the value.
    returns: the tensor.
    """
    var d: ndarray[float32, 1] = ndarray(numel_of(shape), float32(v))
    return Tensor(d, shape.clone())

def ones(shape: list[int]) -> Tensor:
    """A CPU tensor of ones.

    shape: the extents.
    returns: the tensor.
    """
    return full(shape, 1.0)

def full_like(t: Tensor, v: float) -> Tensor:
    """A tensor of one value, of t's shape, on t's device.

    t: the model tensor.
    v: the value.
    returns: the tensor.
    """
    if t.h >= 0:
        var out = gpu_empty(t.shape)
        # (the fill reads no input: a one-element buffer stands for it,
        # a buffer bound twice would be read and written by one dispatch)
        var dummy = GPU[0].alloc(1, false)
        run_grid(
            K_UNARY,
            [GPU[0].bufs[dummy].arg(), GPU[0].bufs[out.h].arg()],
            out.numel(),
            [uint32(10), f32_bits(v)],
        )
        return out
    return full(t.shape, v)

def from_list(xs: list[float], shape: list[int]) -> Tensor:
    """A CPU tensor of given elements.

    xs: the elements, row-major.
    shape: the extents (their product is xs.len()).
    returns: the tensor.
    """
    var t = zeros(shape)
    for i in range(xs.len()):
        t.data[i] = float32(xs[i])
    return t

def from_array(a: ndarray[float32, 1], shape: list[int]) -> Tensor:
    """A CPU tensor over a copy of an array's elements.

    a: the elements, row-major.
    shape: the extents.
    returns: the tensor.
    """
    return Tensor(a.clone(), shape.clone())

def from_array2(a: ndarray[float32, 2]) -> Tensor:
    """A CPU tensor from a matrix (copied).

    a: the matrix.
    returns: the tensor, of the matrix's shape.
    """
    var s = a.shape()
    return Tensor(a.clone().reshape((s[0] * s[1],)).clone(), [s[0], s[1]])

def to_list(t: Tensor) -> list[float]:
    """The elements as floats.

    t: the tensor (either device).
    returns: its elements, row-major.
    """
    var c = to_cpu(t)
    var out: list[float] = []
    for i in range(c.numel()):
        out.append(float(c.data[i]))
    return out

def to_gpu(t: Tensor, keep: bool) -> Tensor:
    """A tensor's copy on the GPU (use_gpu() first).

    t: the tensor (a GPU tensor is returned as is).
    keep: whether its buffer outlives the step (a parameter, a dataset).
    returns: the GPU tensor.
    """
    if t.h >= 0:
        return t.clone()
    var h = GPU[0].alloc(t.numel(), keep)
    GPU[0].write(h, t.data)
    return Tensor(__none(), t.shape.clone(), h)

def to_cpu(t: Tensor) -> Tensor:
    """A tensor's copy on the CPU (a GPU tensor is read back, once the
    recorded work has run).

    t: the tensor.
    returns: the CPU tensor.
    """
    if t.h < 0:
        return t.clone()
    var d = GPU[0].read(t.h)
    if len(d) != t.numel():
        d = d.reshape((len(d),))[0:t.numel()].clone()
    return Tensor(d, t.shape.clone())

def write_into(dst: Tensor, src: Tensor):
    """Copy a CPU tensor's elements into a GPU tensor's buffer (a kept
    buffer, such as a parameter's).

    dst: the GPU tensor.
    src: the CPU elements, of dst's size.
    """
    GPU[0].write(dst.h, src.data)

def same_shape(a: list[int], b: list[int]) -> bool:
    """Whether two shapes are equal.

    a, b: the shapes.
    returns: equality.
    """
    if a.len() != b.len():
        return false
    for i in range(a.len()):
        if a[i] != b[i]:
            return false
    return true

def shape_text(s: list[int]) -> str:
    """A shape as text.

    s: the shape.
    returns: "(2, 3)".
    """
    var parts: list[str] = []
    for e in s:
        parts.append(str(e))
    return "(" + ", ".join(parts) + ")"

def __arg(t: Tensor) -> GpuArg:
    """A GPU tensor as a kernel argument.

    t: the tensor.
    returns: its buffer's argument.
    """
    return GPU[0].bufs[t.h].arg()

def __pad4(s: list[int]) -> list[int]:
    """A shape of at most 4 dimensions padded on the left with 1s.

    s: the shape.
    returns: 4 extents.
    """
    if s.len() > 4:
        panic("ValueError: a GPU tensor has at most 4 dimensions, not " + shape_text(s))
    var out: list[int] = []
    for k in range(4 - s.len()):
        out.append(1)
    for e in s:
        out.append(e)
    return out

# ---------------------------------------------------------------- broadcasting

def broadcast_shape(a: list[int], b: list[int]) -> list[int]:
    """The shape two shapes broadcast to (panics when they do not).

    a, b: the shapes.
    returns: the broadcast shape.
    """
    var n = max(a.len(), b.len())
    var out: list[int] = []
    for k in range(n):
        var ia = a.len() - n + k
        var ib = b.len() - n + k
        var da = a[ia] if ia >= 0 else 1
        var db = b[ib] if ib >= 0 else 1
        if da == db or db == 1:
            out.append(da)
        elif da == 1:
            out.append(db)
        else:
            panic("ValueError: shapes " + shape_text(a) + " and " + shape_text(b) + " do not broadcast")
    return out

def __bstrides(s: list[int], out: list[int]) -> list[int]:
    """The strides that read a tensor of shape s at the positions of a
    tensor of shape out (0 along a broadcast dimension).

    s: the operand's shape.
    out: the broadcast shape.
    returns: one stride per dimension of out.
    """
    var n = out.len()
    var st: list[int] = []
    for k in range(n):
        st.append(0)
    var step = 1
    var k = n - 1
    while k >= 0:
        var i = s.len() - n + k
        if i >= 0:
            if s[i] != 1:
                st[k] = step
            step = step * s[i]
        k -= 1
    return st

# the elementwise binary operation codes (B_RELU_MASK: a where b > 0)
OP_ADD = 0
OP_SUB = 1
OP_MUL = 2
OP_DIV = 3
OP_MAX = 4
OP_MASK = 5

def __op(x: float32, y: float32, op: int) -> float32:
    """One elementwise binary operation.

    x: the left value.
    y: the right value.
    op: an OP_ code.
    returns: the result.
    """
    if op == OP_ADD:
        return x + y
    if op == OP_SUB:
        return x - y
    if op == OP_MUL:
        return x * y
    if op == OP_DIV:
        return x / y
    if op == OP_MAX:
        return x if x >= y else y
    return x if y > float32(0.0) else float32(0.0)

def binary(a: Tensor, b: Tensor, op: int) -> Tensor:
    """An elementwise binary operation, broadcasting.

    a, b: the operands (one device).
    op: an OP_ code.
    returns: the result.
    """
    var shp = broadcast_shape(a.shape, b.shape)
    if a.h >= 0:
        var out = gpu_empty(shp)
        var s4 = __pad4(shp)
        var sa = __bstrides(a.shape, s4)
        var sb = __bstrides(b.shape, s4)
        var w = [uint32(op), uint32(s4[1]), uint32(s4[2]), uint32(s4[3])]
        for k in range(4):
            w.append(uint32(sa[k]))
        for k in range(4):
            w.append(uint32(sb[k]))
        w.append(uint32(1 if same_shape(a.shape, b.shape) else 0))
        run_grid(K_BINARY, [__arg(a), __arg(b), __arg(out)], out.numel(), w)
        return out
    var n = numel_of(shp)
    var out: ndarray[float32, 1] = ndarray(n, float32(0.0))
    var x = a.data
    var y = b.data
    if same_shape(a.shape, b.shape):
        if op == OP_ADD:
            for i in range(n):
                out[i] = x[i] + y[i]
        elif op == OP_SUB:
            for i in range(n):
                out[i] = x[i] - y[i]
        elif op == OP_MUL:
            for i in range(n):
                out[i] = x[i] * y[i]
        else:
            for i in range(n):
                out[i] = __op(x[i], y[i], op)
        return Tensor(out, shp)
    var m = shp[shp.len() - 1]
    # a row vector across every row (a bias)
    if a.numel() == n and b.numel() == m and b.shape[b.shape.len() - 1] == m:
        if op == OP_ADD:
            for r in range(n / m):
                var base = r * m
                for j in range(m):
                    out[base + j] = x[base + j] + y[j]
            return Tensor(out, shp)
        for r in range(n / m):
            for j in range(m):
                out[r * m + j] = __op(x[r * m + j], y[j], op)
        return Tensor(out, shp)
    var sa = __bstrides(a.shape, shp)
    var sb = __bstrides(b.shape, shp)
    # b constant over trailing dimensions (a channel's bias over an image):
    # blocks of a, one value of b each
    var nd0 = shp.len()
    var inner = 1
    var lead = nd0
    while lead > 0 and sb[lead - 1] == 0:
        lead -= 1
        inner = inner * shp[lead]
    if a.numel() == n and inner > 1 and lead < nd0:
        for blk in range(n / inner):
            # b's position: the block's index over the leading dimensions
            var pb = 0
            var rest = blk
            var k = lead - 1
            while k >= 0:
                pb += (rest % shp[k]) * sb[k]
                rest = rest / shp[k]
                k -= 1
            var v = y[pb]
            var base = blk * inner
            if op == OP_ADD:
                for e in range(inner):
                    out[base + e] = x[base + e] + v
            elif op == OP_MUL:
                for e in range(inner):
                    out[base + e] = x[base + e] * v
            else:
                for e in range(inner):
                    out[base + e] = __op(x[base + e], v, op)
        return Tensor(out, shp)
    var nd = shp.len()
    var idx: list[int] = []
    for k in range(nd):
        idx.append(0)
    var pa = 0
    var pb = 0
    for i in range(n):
        out[i] = __op(x[pa], y[pb], op)
        # advance the multi-index
        var k = nd - 1
        while k >= 0:
            idx[k] += 1
            pa += sa[k]
            pb += sb[k]
            if idx[k] < shp[k]:
                break
            pa -= sa[k] * shp[k]
            pb -= sb[k] * shp[k]
            idx[k] = 0
            k -= 1
    return Tensor(out, shp)

def sum_to(t: Tensor, shape: list[int]) -> Tensor:
    """Sum a broadcast tensor back to an operand's shape (the gradient
    of broadcasting).

    t: the tensor, of the broadcast shape.
    shape: the operand's shape.
    returns: t summed over the broadcast dimensions.
    """
    if same_shape(t.shape, shape):
        return t.clone()
    if t.h >= 0:
        var out = gpu_empty(shape)
        var f = __pad4(t.shape)
        var st = __bstrides(shape, f)
        var w = [uint32(f[0]), uint32(f[1]), uint32(f[2]), uint32(f[3])]
        for k in range(4):
            w.append(uint32(1 if st[k] != 0 or f[k] == 1 else 0))
        var outs = out.numel()
        if t.numel() / outs <= 128 and outs >= 1024:
            # many outputs of few terms each: an invocation per output
            run_grid(K_SUM_SMALL, [__arg(t), __arg(out)], outs, w)
            return out
        # a workgroup per output element; for few elements over many
        # terms, several, their partial sums then summed
        var parts = 1
        if outs < 128 and t.numel() / outs >= 8192:
            parts = min(64, max(1, 256 / outs), t.numel() / outs / 4096)
        var groups = outs * parts
        var gx = min(groups, 65535)
        var words = [uint32(groups), uint32(gx)]
        for x in w:
            words.append(x)
        words.append(uint32(parts))
        if parts == 1:
            GPU[0].run(K_SUM_TO, [__arg(t), __arg(out)], words, gx, (groups + gx - 1) / gx)
            return out
        var sums = gpu_empty([outs, parts])
        GPU[0].run(K_SUM_TO, [__arg(t), __arg(sums)], words, gx, (groups + gx - 1) / gx)
        return reshape(sum_to(sums, [outs, 1]), shape)
    var out: ndarray[float32, 1] = ndarray(numel_of(shape), float32(0.0))
    var x = t.data
    var n = t.numel()
    var m = t.shape[t.shape.len() - 1]
    # the column sums of a matrix (a bias's gradient)
    if shape.len() >= 1 and numel_of(shape) == m and shape[shape.len() - 1] == m:
        for r in range(n / m):
            var base = r * m
            for j in range(m):
                out[j] = out[j] + x[base + j]
        return Tensor(out, shape.clone())
    var st = __bstrides(shape, t.shape)
    # trailing dimensions summed whole (a channel's bias gradient over an
    # image): each block's sum into its output
    var nt = t.shape.len()
    var inner = 1
    var lead = nt
    while lead > 0 and st[lead - 1] == 0:
        lead -= 1
        inner = inner * t.shape[lead]
    if inner > 1 and lead < nt:
        for blk in range(n / inner):
            var pos = 0
            var rest = blk
            var k = lead - 1
            while k >= 0:
                pos += (rest % t.shape[k]) * st[k]
                rest = rest / t.shape[k]
                k -= 1
            out[pos] = out[pos] + __block_sum(x, blk * inner, inner)
        return Tensor(out, shape.clone())
    var nd = t.shape.len()
    var idx: list[int] = []
    for k in range(nd):
        idx.append(0)
    var p = 0
    for i in range(n):
        out[p] = out[p] + x[i]
        var k = nd - 1
        while k >= 0:
            idx[k] += 1
            p += st[k]
            if idx[k] < t.shape[k]:
                break
            p -= st[k] * t.shape[k]
            idx[k] = 0
            k -= 1
    return Tensor(out, shape.clone())

def __block_sum(x: ndarray[float32, 1], base: int, n: int) -> float32:
    """The sum of n elements from base, in eight interleaved partial sums
    (vector adds: a reduction's order is free, as in PyTorch).

    x: the elements.
    base: the first.
    n: the count.
    returns: the sum.
    """
    var a0 = float32(0.0)
    var a1 = float32(0.0)
    var a2 = float32(0.0)
    var a3 = float32(0.0)
    var a4 = float32(0.0)
    var a5 = float32(0.0)
    var a6 = float32(0.0)
    var a7 = float32(0.0)
    var b1 = base + 1
    var b2 = base + 2
    var b3 = base + 3
    var b4 = base + 4
    var b5 = base + 5
    var b6 = base + 6
    var b7 = base + 7
    for q in range(n / 8):
        a0 = a0 + x[8 * q + base]
        a1 = a1 + x[8 * q + b1]
        a2 = a2 + x[8 * q + b2]
        a3 = a3 + x[8 * q + b3]
        a4 = a4 + x[8 * q + b4]
        a5 = a5 + x[8 * q + b5]
        a6 = a6 + x[8 * q + b6]
        a7 = a7 + x[8 * q + b7]
    for e in range(n / 8 * 8, n):
        a0 = a0 + x[base + e]
    return ((a0 + a4) + (a1 + a5)) + ((a2 + a6) + (a3 + a7))

# the elementwise unary operation codes
U_NEG = 0
U_EXP = 1
U_LOG = 2
U_RELU = 3
U_SIGMOID = 4
U_TANH = 5
U_SQRT = 6
U_SQUARE = 7
U_SCALE = 8
U_ADD = 9
U_FILL = 10
U_COPY = 11
U_ABS = 12
U_GELU = 13

def unary_k(t: Tensor, op: int, k: float) -> Tensor:
    """An elementwise function, with a constant for U_SCALE and U_ADD.

    t: the tensor.
    op: a U_ code.
    k: the constant.
    returns: the result.
    """
    if t.h >= 0:
        var out = gpu_empty(t.shape)
        run_grid(K_UNARY, [__arg(t), __arg(out)], t.numel(), [uint32(op), f32_bits(k)])
        return out
    var n = t.numel()
    var out: ndarray[float32, 1] = ndarray(n, float32(0.0))
    var x = t.data
    var f = float32(k)
    if op == U_SCALE:
        for i in range(n):
            out[i] = x[i] * f
    elif op == U_ADD:
        for i in range(n):
            out[i] = x[i] + f
    elif op == U_RELU:
        for i in range(n):
            # (a select, not a branch: activations' signs do not predict)
            var xi = x[i]
            out[i] = xi if xi > float32(0.0) else float32(0.0)
    elif op == U_SQUARE:
        for i in range(n):
            out[i] = x[i] * x[i]
    elif op == U_NEG:
        for i in range(n):
            out[i] = -x[i]
    else:
        for i in range(n):
            var v = float(x[i])
            var r = 0.0
            if op == U_EXP:
                r = exp(v)
            elif op == U_LOG:
                r = log(v)
            elif op == U_SIGMOID:
                if v >= 0.0:
                    r = 1.0 / (1.0 + exp(-v))
                else:
                    var e = exp(v)
                    r = e / (1.0 + e)
            elif op == U_TANH:
                r = tanh(v)
            elif op == U_SQRT:
                r = sqrt(v)
            elif op == U_FILL:
                r = k
            elif op == U_COPY:
                r = v
            elif op == U_GELU:
                r = 0.5 * v * (1.0 + tanh(__gelu_u(v)))
            else:
                r = abs(v)
            out[i] = float32(r)
    return Tensor(out, t.shape.clone())

def unary(t: Tensor, op: int) -> Tensor:
    """An elementwise function.

    t: the tensor.
    op: a U_ code.
    returns: the result.
    """
    return unary_k(t, op, 0.0)

def scale(t: Tensor, s: float) -> Tensor:
    """t times a scalar.

    t: the tensor.
    s: the scalar.
    returns: the product.
    """
    return unary_k(t, U_SCALE, s)

def add_scalar(t: Tensor, s: float) -> Tensor:
    """t plus a scalar.

    t: the tensor.
    s: the scalar.
    returns: the sum.
    """
    return unary_k(t, U_ADD, s)

# the gradient codes of grad_of
G_RELU = 0
G_SIGMOID = 1
G_TANH = 2
G_GELU = 3

def __gelu_u(v: float) -> float:
    """The argument of GELU's tanh form, c (x + 0.044715 x^3), within
    [-15, 15] (tanh is 1 there to float32's precision).

    v: x.
    returns: the argument.
    """
    return min(max(0.7978845608028654 * (v + 0.044715 * v * v * v), -15.0), 15.0)

def grad_of(g: Tensor, x: Tensor, op: int) -> Tensor:
    """An elementwise function's gradient from the upstream gradient and
    a saved value.

    g: the upstream gradient.
    x: the input (G_RELU, G_GELU) or the output (G_SIGMOID, G_TANH).
    op: a G_ code.
    returns: the gradient.
    """
    if g.h >= 0:
        var out = gpu_empty(g.shape)
        run_grid(K_GRAD, [__arg(g), __arg(x), __arg(out)], g.numel(), [uint32(op)])
        return out
    var n = g.numel()
    var out: ndarray[float32, 1] = ndarray(n, float32(0.0))
    var a = g.data
    var v = x.data
    var one = float32(1.0)
    if op == G_RELU:
        for i in range(n):
            # both read, then a select (no branch: the loop vectorizes)
            var ai = a[i]
            out[i] = ai if v[i] > float32(0.0) else float32(0.0)
    elif op == G_SIGMOID:
        for i in range(n):
            out[i] = a[i] * v[i] * (one - v[i])
    elif op == G_GELU:
        for i in range(n):
            var xv = float(v[i])
            var t = tanh(__gelu_u(xv))
            var du = 0.7978845608028654 * (1.0 + 0.134145 * xv * xv)
            out[i] = float32(float(a[i]) * (0.5 * (1.0 + t) + 0.5 * xv * (1.0 - t * t) * du))
    else:
        for i in range(n):
            out[i] = a[i] * (one - v[i] * v[i])
    return Tensor(out, g.shape.clone())

# ---------------------------------------------------------------- linear algebra

def mm_t(a: Tensor, b: Tensor, ta: bool, tb: bool) -> Tensor:
    """The matrix product op(a) op(b) of two 2-D tensors, op a transpose
    where flagged (BLAS sgemm on the CPU, a tiled kernel on the GPU).

    a: m x k (k x m transposed).
    b: k x n (n x k transposed).
    ta: a is transposed.
    tb: b is transposed.
    returns: m x n.
    """
    var m = a.shape[1] if ta else a.shape[0]
    var k = a.shape[0] if ta else a.shape[1]
    var kb = b.shape[1] if tb else b.shape[0]
    var n = b.shape[0] if tb else b.shape[1]
    if kb != k:
        panic("ValueError: mm of " + shape_text(a.shape) + " and " + shape_text(b.shape))
    if a.h >= 0:
        return __mm_gpu(a, b, ta, tb, m, n, k, 1, 0, 0, m if ta else k, k if tb else n)
    var x = a.data.reshape((a.shape[0], a.shape[1]))
    var y = b.data.reshape((b.shape[0], b.shape[1]))
    var c = matmul(x.transpose() if ta else x, y.transpose() if tb else y)
    return Tensor(c.into_shape((m * n,)), [m, n])

def __mm_gpu(
    a: Tensor,
    b: Tensor,
    ta: bool,
    tb: bool,
    m: int,
    n: int,
    k: int,
    batch: int,
    sa: int,
    sb: int,
    lda: int,
    ldb: int,
) -> Tensor:
    """op(a) op(b) on the GPU, for one product or a batch of them.

    a: the left matrices.
    b: the right matrices.
    ta: a's are transposed.
    tb: b's are transposed.
    m, n, k: each product's extents (op(a) m x k, op(b) k x n).
    batch: the products (1: one, m x n).
    sa: the elements between two of a's matrices (0: one for all).
    sb: the elements between two of b's.
    lda: a's row stride as stored (k, or m transposed; wider for a
        sequence's windows).
    ldb: b's (n, or k transposed).
    returns: m x n, or batch x m x n.
    """
    # a block of 64 x 64; 32 x 128 for few rows and many columns; 16 x
    # 32 for a small product
    var bm = 64
    var bn = 64
    var kern = K_MATMUL
    if m <= 32 and n >= 128:
        bm = 32
        bn = 128
        kern = K_MATMUL_WIDE
    elif m <= 16 and n <= 64:
        bm = 16
        bn = 32
        kern = K_MATMUL_SMALL
    if coop_on():
        # the matrix units: 64 x 64, 32 x 128, 16 x 256 for one row
        # of 16, 16 x 32 for a small product
        if m <= 16 and n >= 256:
            bm = 16
            bn = 256
            kern = K_MATMUL_COOP_THIN
        elif kern == K_MATMUL_WIDE:
            kern = K_MATMUL_COOP_WIDE
        elif kern == K_MATMUL:
            kern = K_MATMUL_COOP
        else:
            kern = K_MATMUL_COOP_SMALL
    var tiles = ((n + bn - 1) / bn) * ((m + bm - 1) / bm)
    # few output tiles over a long k (a convolution's weight gradient):
    # split-K, each workgroup layer summing a chunk of k, the layers
    # then summed
    var splits = 1
    if batch > 1:
        # (a batch: one workgroup layer per matrix, no split)
        splits = 1
    elif tiles < 64 and k >= 2048:
        splits = min(64, max(1, (64 / tiles) * 2), k / 512)
        if kern != K_MATMUL and kern != K_MATMUL_COOP:
            # (a smaller block: more, shorter chunks)
            splits = min(256, max(1, (256 / tiles) * 2), k / 256)
    elif tiles < 64 and k >= 256:
        # few tiles over a moderate k (a linear layer of a small
        # batch): enough workgroups for the GPU's cores
        splits = min(max(1, 128 / tiles), k / 64)
    elif tiles < 16 and k >= 128 and m * n >= 4096:
        splits = min(max(1, 64 / tiles), k / 32)
    var chunk = ((k + splits - 1) / splits + 15) / 16 * 16
    splits = max((k + chunk - 1) / chunk, 1)
    var w = [
        uint32(m),
        uint32(n),
        uint32(k),
        uint32(1 if ta else 0),
        uint32(1 if tb else 0),
        uint32(0),
        uint32(chunk),
        uint32(sa if batch > 1 else 0),
        uint32(sb if batch > 1 else 0),
        uint32(1 if batch > 1 else 0),
        uint32(1 if k % 8 == 0 else 0),
        uint32(lda),
        uint32(ldb),
    ]
    if splits == 1:
        var out = gpu_empty([m, n] if batch == 1 else [batch, m, n])
        GPU[0].run3(
            kern,
            [__arg(a), __arg(b), __arg(out)],
            w,
            (n + bn - 1) / bn,
            (m + bm - 1) / bm,
            batch,
        )
        return out
    var part = gpu_empty([splits, m * n])
    GPU[0].run3(
        kern,
        [__arg(a), __arg(b), __arg(part)],
        w,
        (n + bn - 1) / bn,
        (m + bm - 1) / bm,
        splits,
    )
    # the layers summed: a workgroup per element for few elements, an
    # invocation per element for many
    if m * n < 4096:
        return reshape(sum_to(part, [m * n]), [m, n])
    var out = gpu_empty([m, n])
    run_grid(K_SUM_PARTS, [__arg(part), __arg(out)], m * n, [uint32(splits)])
    return out

def bmm(a: Tensor, b: Tensor, ta: bool, tb: bool) -> Tensor:
    """The batched matrix product op(a[z]) op(b[z]) of two 3-D tensors
    (PyTorch's torch.bmm, op a transpose where flagged).

    a: B x m x k (B x k x m transposed).
    b: B x k x n (B x n x k transposed).
    ta: a's matrices are transposed.
    tb: b's are.
    returns: B x m x n.
    """
    var bt = a.shape[0]
    var m = a.shape[2] if ta else a.shape[1]
    var k = a.shape[1] if ta else a.shape[2]
    var kb = b.shape[2] if tb else b.shape[1]
    var n = b.shape[1] if tb else b.shape[2]
    if kb != k or b.shape[0] != bt:
        panic("ValueError: bmm of " + shape_text(a.shape) + " and " + shape_text(b.shape))
    if a.h >= 0:
        return reshape(
            __mm_gpu(a, b, ta, tb, m, n, k, bt, m * k, k * n, m if ta else k, k if tb else n),
            [bt, m, n],
        )
    var out: ndarray[float32, 1] = ndarray(bt * m * n, float32(0.0))
    var ra = a.shape[1]
    var ca = a.shape[2]
    var rb = b.shape[1]
    var cb = b.shape[2]
    for z in range(bt):
        var x = a.data[z * m * k:(z + 1) * m * k].clone().reshape((ra, ca))
        var y = b.data[z * k * n:(z + 1) * k * n].clone().reshape((rb, cb))
        var c = matmul(x.transpose() if ta else x, y.transpose() if tb else y)
        out[z * m * n:(z + 1) * m * n] = c.into_shape((m * n,))
    return Tensor(out, [bt, m, n])

def mm(a: Tensor, b: Tensor) -> Tensor:
    """The matrix product of two 2-D tensors.

    a: m x k.
    b: k x n.
    returns: m x n.
    """
    return mm_t(a, b, false, false)

def transpose2(t: Tensor) -> Tensor:
    """The transpose of a 2-D tensor (on the GPU, a product with the
    identity would do; patorch's ops take transposes as flags instead).

    t: n x m (CPU).
    returns: m x n.
    """
    var n = t.shape[0]
    var m = t.shape[1]
    var c = t.data.reshape((n, m)).transpose().clone()
    return Tensor(c.into_shape((n * m,)), [m, n])

def reshape(t: Tensor, shape: list[int]) -> Tensor:
    """The same elements under another shape (a GPU tensor shares its
    buffer, tensors being values).

    t: the tensor.
    shape: the new extents (one may be -1: inferred).
    returns: the reshaped tensor.
    """
    var s = shape.clone()
    var known = 1
    var free = -1
    for k in range(s.len()):
        if s[k] == -1:
            free = k
        else:
            known = known * s[k]
    if free >= 0:
        s[free] = t.numel() / known
    if numel_of(s) != t.numel():
        panic("ValueError: cannot reshape " + shape_text(t.shape) + " to " + shape_text(shape))
    if t.h >= 0:
        return Tensor(__none(), s, t.h)
    return Tensor(t.data.clone(), s)

# ---------------------------------------------------------------- reductions

def sum_all(t: Tensor) -> Tensor:
    """The sum of every element (in double precision on the CPU), as a
    scalar.

    t: the tensor.
    returns: a shape-[] tensor.
    """
    if t.h >= 0:
        return sum_to(t, [])
    var s = 0.0
    var x = t.data
    for i in range(t.numel()):
        s += float(x[i])
    return full([], s)

def sum_rows(t: Tensor) -> Tensor:
    """The column sums of a 2-D tensor (sum over dimension 0).

    t: n x m.
    returns: m.
    """
    return sum_to(t, [t.shape[1]])

def log_softmax_rows(t: Tensor) -> Tensor:
    """log softmax along the last dimension of a 2-D tensor (the max
    subtracted first; sums in double precision on the CPU).

    t: n x m logits.
    returns: n x m log-probabilities.
    """
    var n = t.shape[0]
    var m = t.shape[1]
    if t.h >= 0:
        var out = gpu_empty(t.shape)
        run_rows(K_LOG_SOFTMAX, [__arg(t), __arg(out)], n, [uint32(n), uint32(m)])
        return out
    var out: ndarray[float32, 1] = ndarray(n * m, float32(0.0))
    var x = t.data
    for i in range(n):
        var mx = float(x[i * m])
        for j in range(1, m):
            mx = max(mx, float(x[i * m + j]))
        var s = 0.0
        for j in range(m):
            s += exp(float(x[i * m + j]) - mx)
        var lse = mx + log(s)
        for j in range(m):
            out[i * m + j] = float32(float(x[i * m + j]) - lse)
    return Tensor(out, t.shape.clone())

def __rows8(k: int, args: list[GpuArg], rows: int, cols: int):
    """Record a kernel that takes 8 rows per workgroup of 256, 32
    invocations per row (k_softmax's layout): its words are rows, cols and
    the workgroups along x.

    k: the kernel.
    args: its buffers.
    rows: the rows.
    cols: their length.
    """
    var groups = max((rows + 7) / 8, 1)
    var gx = min(groups, 65535)
    GPU[0].run(k, args, [uint32(rows), uint32(cols), uint32(gx)], gx, (groups + gx - 1) / gx)

def softmax_last(t: Tensor) -> Tensor:
    """softmax along the last dimension (the max subtracted first; sums in
    double precision on the CPU).

    t: the logits (any shape; the rows are the last dimension).
    returns: the probabilities, of t's shape.
    """
    var m = t.shape[t.shape.len() - 1]
    var n = t.numel() / m
    if t.h >= 0:
        var out = gpu_empty(t.shape)
        __rows8(K_SOFTMAX, [__arg(t), __arg(out)], n, m)
        return out
    var out: ndarray[float32, 1] = ndarray(n * m, float32(0.0))
    var x = t.data
    for i in range(n):
        var mx = float(x[i * m])
        for j in range(1, m):
            mx = max(mx, float(x[i * m + j]))
        var s = 0.0
        for j in range(m):
            s += exp(float(x[i * m + j]) - mx)
        for j in range(m):
            out[i * m + j] = float32(exp(float(x[i * m + j]) - mx) / s)
    return Tensor(out, t.shape.clone())

def softmax_back(y: Tensor, g: Tensor) -> Tensor:
    """The gradient of softmax_last: y (g - sum(g y)) along the last
    dimension.

    y: the softmax.
    g: the upstream gradient.
    returns: the gradient of the logits.
    """
    var m = y.shape[y.shape.len() - 1]
    var n = y.numel() / m
    if y.h >= 0:
        var out = gpu_empty(y.shape)
        __rows8(K_SOFTMAX_BACK, [__arg(y), __arg(g), __arg(out)], n, m)
        return out
    var out: ndarray[float32, 1] = ndarray(n * m, float32(0.0))
    var yd = y.data
    var gd = g.data
    for i in range(n):
        var s = 0.0
        for j in range(m):
            s += float(gd[i * m + j]) * float(yd[i * m + j])
        for j in range(m):
            out[i * m + j] = float32(float(yd[i * m + j]) * (float(gd[i * m + j]) - s))
    return Tensor(out, y.shape.clone())

def nll_rows(lp: Tensor, labels: Tensor) -> Tensor:
    """Each row's negative log-likelihood of its label.

    lp: n x m log-probabilities.
    labels: n class indices (float32, exact).
    returns: n losses.
    """
    var n = lp.shape[0]
    var m = lp.shape[1]
    if lp.h >= 0:
        var out = gpu_empty([n])
        run_rows(K_NLL, [__arg(lp), __arg(labels), __arg(out)], n, [uint32(n), uint32(m)])
        return out
    var out: ndarray[float32, 1] = ndarray(n, float32(0.0))
    for i in range(n):
        out[i] = -lp.data[i * m + int(labels.data[i])]
    return Tensor(out, [n])

def nll_back(lp: Tensor, labels: Tensor, g: Tensor) -> Tensor:
    """The gradient of the mean cross-entropy with respect to the logits:
    (softmax - onehot) g / n.

    lp: n x m log-probabilities.
    labels: n class indices.
    g: the upstream gradient (a scalar).
    returns: n x m.
    """
    var n = lp.shape[0]
    var m = lp.shape[1]
    if lp.h >= 0:
        var out = gpu_empty(lp.shape)
        run_grid(
            K_NLL_BACK,
            [__arg(lp), __arg(labels), __arg(g), __arg(out)],
            n * m,
            [uint32(n), uint32(m)],
        )
        return out
    var out: ndarray[float32, 1] = ndarray(n * m, float32(0.0))
    var f = g.item() / float(n)
    for r in range(n):
        var lab = int(labels.data[r])
        for j in range(m):
            var p = exp(float(lp.data[r * m + j]))
            if j == lab:
                p -= 1.0
            out[r * m + j] = float32(p * f)
    return Tensor(out, lp.shape.clone())

def argmax_rows(t: Tensor) -> list[int]:
    """Each row's position of its largest element (the first on a tie).

    t: n x m (either device).
    returns: n positions.
    """
    var n = t.shape[0]
    var m = t.shape[1]
    var out: list[int] = []
    if t.h >= 0:
        var pos = gpu_empty([n])
        run_rows(K_ARGMAX, [__arg(t), __arg(pos)], n, [uint32(n), uint32(m), uint32(0)])
        var c = to_cpu(pos)
        for i in range(n):
            out.append(int(c.data[i]))
        return out
    var x = t.data
    for i in range(n):
        var best = 0
        for j in range(1, m):
            if x[i * m + j] > x[i * m + best]:
                best = j
        out.append(best)
    return out

def argmax_rows_into(t: Tensor, dst: Tensor, off: int):
    """Each row's position of its largest element written into a GPU
    tensor at an offset, without reading it back (an evaluation's
    batches into one kept buffer, read once at the end).

    t: n x m (on the GPU).
    dst: the positions' tensor (on the GPU, kept), at least off + n.
    off: the first row's position in dst.
    """
    if t.h < 0 or dst.h < 0:
        panic("ValueError: argmax_rows_into takes GPU tensors")
    var n = t.shape[0]
    run_rows(K_ARGMAX, [__arg(t), __arg(dst)], n, [uint32(n), uint32(t.shape[1]), uint32(off)])

# ---------------------------------------------------------------- convolution

def conv_out(size: int, k: int, stride: int, pad: int) -> int:
    """A convolution's or a pooling's output extent.

    size: the input extent.
    k: the window.
    stride: the step.
    pad: the zeros added on each side.
    returns: (size + 2 pad - k) / stride + 1.
    """
    return (size + 2 * pad - k) / stride + 1

def im2col(x: Tensor, kh: int, kw: int, stride: int, pad: int) -> Tensor:
    """The patches of a batch of images as the columns of a matrix:
    cols[(c kh + i) kw + j, (n ho + y) wo + x] = x[n, c, y stride - pad + i,
    x stride - pad + j] (0 outside).

    x: N x C x H x W.
    kh: the window's height.
    kw: its width.
    stride: the step.
    pad: the zeros added on each side.
    returns: (C kh kw) x (N ho wo).
    """
    var nn = x.shape[0]
    var cc = x.shape[1]
    var h = x.shape[2]
    var w = x.shape[3]
    var ho = conv_out(h, kh, stride, pad)
    var wo = conv_out(w, kw, stride, pad)
    var rows = cc * kh * kw
    var width = nn * ho * wo
    if x.h >= 0:
        var out = gpu_empty([rows, width])
        var p = [
            uint32(width),
            uint32(rows),
            uint32(cc),
            uint32(h),
            uint32(w),
            uint32(kh),
            uint32(kw),
            uint32(stride),
            uint32(pad),
            uint32(ho),
            uint32(wo),
        ]
        GPU[0].run(K_IM2COL, [__arg(x), __arg(out)], p, (width + 255) / 256, cc)
        return out
    var out: ndarray[float32, 1] = ndarray(rows * width, float32(0.0))
    var src = x.data
    for c in range(cc):
        for i in range(kh):
            for j in range(kw):
                var q = ((c * kh + i) * kw + j) * width
                for n in range(nn):
                    var plane = (n * cc + c) * h * w
                    for oy in range(ho):
                        var iy = oy * stride - pad + i
                        if iy < 0 or iy >= h:
                            continue
                        var o = q + (n * ho + oy) * wo
                        var row = plane + iy * w
                        var first = j - pad
                        if stride == 1 and first >= 0 and first + wo <= w:
                            # the whole row inside the image: a straight copy
                            var at = row + first
                            for ox in range(wo):
                                out[o + ox] = src[at + ox]
                            continue
                        for ox in range(wo):
                            var ix = ox * stride - pad + j
                            if ix >= 0 and ix < w:
                                out[o + ox] = src[row + ix]
    return Tensor(out, [rows, width])

def col2im(cols: Tensor, shape: list[int], kh: int, kw: int, stride: int, pad: int) -> Tensor:
    """The adjoint of im2col: each image element sums the patch entries
    that read it.

    cols: (C kh kw) x (N ho wo).
    shape: the images' shape (N, C, H, W).
    kh: the window's height.
    kw: its width.
    stride: the step.
    pad: the zeros added on each side.
    returns: N x C x H x W.
    """
    var nn = shape[0]
    var cc = shape[1]
    var h = shape[2]
    var w = shape[3]
    var ho = conv_out(h, kh, stride, pad)
    var wo = conv_out(w, kw, stride, pad)
    var width = nn * ho * wo
    if cols.h >= 0:
        var out = gpu_empty(shape)
        var p = [
            uint32(nn),
            uint32(cc),
            uint32(h),
            uint32(w),
            uint32(kh),
            uint32(kw),
            uint32(stride),
            uint32(pad),
            uint32(ho),
            uint32(wo),
        ]
        GPU[0].run3(K_COL2IM, [__arg(cols), __arg(out)], p, (h * w + 255) / 256, cc, nn)
        return out
    var out: ndarray[float32, 1] = ndarray(numel_of(shape), float32(0.0))
    var src = cols.data
    for c in range(cc):
        for i in range(kh):
            for j in range(kw):
                var q = ((c * kh + i) * kw + j) * width
                for n in range(nn):
                    var plane = (n * cc + c) * h * w
                    for oy in range(ho):
                        var iy = oy * stride - pad + i
                        if iy < 0 or iy >= h:
                            continue
                        var o = q + (n * ho + oy) * wo
                        var row = plane + iy * w
                        var first = j - pad
                        if stride == 1 and first >= 0 and first + wo <= w:
                            var at = row + first
                            for ox in range(wo):
                                out[at + ox] = out[at + ox] + src[o + ox]
                            continue
                        for ox in range(wo):
                            var ix = ox * stride - pad + j
                            if ix >= 0 and ix < w:
                                out[row + ix] = out[row + ix] + src[o + ox]
    return Tensor(out, shape.clone())

def to_images(t: Tensor, nn: int, oo: int, ss: int) -> Tensor:
    """A convolution's product O x (N S) as images N x O x S.

    t: O x (N S).
    nn: N.
    oo: O.
    ss: S (the output's pixels).
    returns: N x O x S.
    """
    if t.h >= 0:
        var out = gpu_empty([nn, oo, ss])
        GPU[0].run3(
            K_PERMUTE,
            [__arg(t), __arg(out)],
            [uint32(nn), uint32(oo), uint32(ss), uint32(0)],
            (ss + 255) / 256,
            oo,
            nn,
        )
        return out
    var out: ndarray[float32, 1] = ndarray(nn * oo * ss, float32(0.0))
    var src = t.data
    for n in range(nn):
        for o in range(oo):
            var d = (n * oo + o) * ss
            var f = (o * nn + n) * ss
            # a run of ss elements: one copy
            out[d:d + ss] = src[f:f + ss]
    return Tensor(out, [nn, oo, ss])

def images_bias(t: Tensor, b: Tensor, nn: int, oo: int, ss: int) -> Tensor:
    """A convolution's product O x (N S) as images N x O x S, plus the
    bias of each channel (to_images, then the add; one kernel on the
    GPU).

    t: O x (N S).
    b: the bias (O).
    nn: N.
    oo: O.
    ss: S (the output's pixels).
    returns: N x O x S.
    """
    if t.h >= 0:
        var out = gpu_empty([nn, oo, ss])
        GPU[0].run3(
            K_IMAGES_BIAS,
            [__arg(t), __arg(b), __arg(out)],
            [uint32(nn), uint32(oo), uint32(ss)],
            (ss + 255) / 256,
            oo,
            nn,
        )
        return out
    return binary(to_images(t, nn, oo, ss), reshape(b, [oo, 1]), OP_ADD)

def embed_rows(w: Tensor, idx: Tensor) -> Tensor:
    """An embedding's rows by index (PyTorch's F.embedding): the result's
    shape is idx's, then the table's width.

    w: the table (rows x dim).
    idx: the indices (float32 integers, on w's device); a negative index
        gives a zero vector, and no gradient (a sequence's padding).
    returns: the rows.
    """
    var dim = w.shape[1]
    var n = idx.numel()
    var shape = idx.shape.clone()
    shape.append(dim)
    if w.h >= 0:
        var out = gpu_empty(shape)
        run_grid(
            K_EMBED,
            [__arg(w), __arg(idx), __arg(out)],
            n * dim,
            [uint32(dim), uint32(w.shape[0])],
        )
        return out
    var out: ndarray[float32, 1] = ndarray(n * dim, float32(0.0))
    var src = w.data
    var ix = idx.data
    for i in range(n):
        var row = int(ix[i])
        if row >= w.shape[0]:
            panic("IndexError: embedding index " + str(row) + " outside a table of " + str(w.shape[0]))
        if row >= 0:
            out[i * dim:(i + 1) * dim] = src[row * dim:(row + 1) * dim]
    return Tensor(out, shape)

def embed_back(g: Tensor, idx: Tensor, rows: int) -> Tensor:
    """The gradient of an embedding's table: each row the sum of the
    gradients of the positions that took it.

    g: the rows' gradients (idx's shape, then the width).
    idx: the indices.
    rows: the table's rows.
    returns: rows x dim.
    """
    var n = idx.numel()
    var dim = g.numel() / max(n, 1)
    if g.h >= 0:
        # the indices in chunks (a few hundred indices each, at most 256
        # chunks, their tables at most 4M floats in all), each chunk's
        # table summed by one column of invocations, then the tables
        # summed
        var chunks = max(1, min(256, n / 256, 4194304 / max(rows * dim, 1)))
        var clen = (n + chunks - 1) / chunks
        chunks = max(1, (n + clen - 1) / clen)
        var part = gpu_empty([chunks, rows * dim])
        GPU[0].run(
            K_EMBED_BACK,
            [__arg(g), __arg(idx), __arg(part)],
            [uint32(n), uint32(dim), uint32(rows), uint32(clen)],
            (dim + 63) / 64,
            chunks,
        )
        if chunks == 1:
            return reshape(part, [rows, dim])
        return reshape(sum_to(part, [rows * dim]), [rows, dim])
    var out: ndarray[float32, 1] = ndarray(rows * dim, float32(0.0))
    var gd = g.data
    var ix = idx.data
    for i in range(n):
        var row = int(ix[i])
        if row < 0:
            continue
        for d in range(dim):
            out[row * dim + d] = out[row * dim + d] + gd[i * dim + d]
    return Tensor(out, [rows, dim])

def from_images(t: Tensor, nn: int, oo: int, ss: int) -> Tensor:
    """Images N x O x S as a matrix O x (N S) (to_images' inverse).

    t: N x O x S (any shape of that size).
    nn: N.
    oo: O.
    ss: S.
    returns: O x (N S).
    """
    if t.h >= 0:
        var out = gpu_empty([oo, nn * ss])
        GPU[0].run3(
            K_PERMUTE,
            [__arg(t), __arg(out)],
            [uint32(nn), uint32(oo), uint32(ss), uint32(1)],
            (ss + 255) / 256,
            oo,
            nn,
        )
        return out
    var out: ndarray[float32, 1] = ndarray(nn * oo * ss, float32(0.0))
    var src = t.data
    for n in range(nn):
        for o in range(oo):
            var d = (n * oo + o) * ss
            var f = (o * nn + n) * ss
            out[f:f + ss] = src[d:d + ss]
    return Tensor(out, [oo, nn * ss])

def maxpool(x: Tensor, k: int, stride: int) -> (Tensor, Tensor):
    """Max pooling of N x C x H x W images over k x k windows (no
    padding): each output the largest of its window (the first on a
    tie), and that element's position.

    x: the images.
    k: the window.
    stride: the step.
    returns: the maxima (N x C x ho x wo) and their positions in x.
    """
    var nc = x.shape[0] * x.shape[1]
    var h = x.shape[2]
    var w = x.shape[3]
    var ho = conv_out(h, k, stride, 0)
    var wo = conv_out(w, k, stride, 0)
    var shp = [x.shape[0], x.shape[1], ho, wo]
    if x.h >= 0:
        var out = gpu_empty(shp)
        var arg = gpu_empty(shp)
        run_grid(
            K_MAXPOOL,
            [__arg(x), __arg(out), __arg(arg)],
            nc * ho * wo,
            [uint32(h), uint32(w), uint32(k), uint32(stride), uint32(ho), uint32(wo)],
        )
        return (out, arg)
    var out: ndarray[float32, 1] = ndarray(nc * ho * wo, float32(0.0))
    var arg: ndarray[float32, 1] = ndarray(nc * ho * wo, float32(0.0))
    var src = x.data
    if k == 2 and stride == 2:
        # 2 x 2 windows, stride 2: the four reads of a row of outputs at
        # once (the window visited in the same order: ties go the same way)
        for p in range(nc):
            var base = p * h * w
            for oy in range(ho):
                var r0 = base + 2 * oy * w
                var r1 = r0 + 1
                var r2 = r0 + w
                var r3 = r2 + 1
                var ob = (p * ho + oy) * wo
                for ox in range(wo):
                    # the four read, then selects (no branch)
                    var x0 = src[2 * ox + r0]
                    var x1 = src[2 * ox + r1]
                    var x2 = src[2 * ox + r2]
                    var x3 = src[2 * ox + r3]
                    var m = x0
                    var best = 0
                    best = 1 if x1 > m else best
                    m = x1 if x1 > m else m
                    best = 2 if x2 > m else best
                    m = x2 if x2 > m else m
                    best = 3 if x3 > m else best
                    m = x3 if x3 > m else m
                    out[ob + ox] = m
                    # r0 + 2 ox, plus 0, 1, w or w + 1
                    var dy = best / 2
                    arg[ob + ox] = float32(r0 + 2 * ox + dy * w + (best - 2 * dy))
        return (Tensor(out, shp.clone()), Tensor(arg, shp))
    for p in range(nc):
        var base = p * h * w
        for oy in range(ho):
            for ox in range(wo):
                var best = base + oy * stride * w + ox * stride
                var m = src[best]
                for i in range(k):
                    for j in range(k):
                        var at = base + (oy * stride + i) * w + ox * stride + j
                        if src[at] > m:
                            m = src[at]
                            best = at
                var e = (p * ho + oy) * wo + ox
                out[e] = m
                arg[e] = float32(best)
    return (Tensor(out, shp.clone()), Tensor(arg, shp))

def maxpool_back(g: Tensor, arg: Tensor, shape: list[int], k: int, stride: int) -> Tensor:
    """The gradient of max pooling: each image element sums the
    gradients of the windows whose maximum it is.

    g: the output gradients (N x C x ho x wo).
    arg: the maxima's positions.
    shape: the images' shape.
    k: the window.
    stride: the step.
    returns: the image gradients.
    """
    var h = shape[2]
    var w = shape[3]
    var ho = g.shape[2]
    var wo = g.shape[3]
    if g.h >= 0:
        var out = gpu_empty(shape)
        # windows tiling the image: an invocation per window
        var tiled = k == stride and h == ho * k and w == wo * k
        run_grid(
            K_MAXPOOL_BACK,
            [__arg(g), __arg(arg), __arg(out)],
            g.numel() if tiled else numel_of(shape),
            [uint32(h), uint32(w), uint32(k), uint32(stride), uint32(ho), uint32(wo), uint32(1 if tiled else 0)],
        )
        return out
    var out: ndarray[float32, 1] = ndarray(numel_of(shape), float32(0.0))
    var gd = g.data
    var pos = arg.data
    if k <= stride:
        # disjoint windows: each element the maximum of one at most
        for e in range(g.numel()):
            out[int(pos[e])] = gd[e]
        return Tensor(out, shape.clone())
    for e in range(g.numel()):
        var at = int(pos[e])
        out[at] = out[at] + gd[e]
    return Tensor(out, shape.clone())

# ---------------------------------------------------------------- batches

def gather_rows(src: Tensor, idx: list[int], lo: int, hi: int) -> Tensor:
    """Rows of a tensor by position (a batch out of a dataset): rows
    idx[lo], ..., idx[hi - 1], each of src's later dimensions.

    src: the dataset (first dimension: the samples), either device.
    idx: the order.
    lo: the first position.
    hi: the end.
    returns: (hi - lo) x src's other extents.
    """
    var shp = src.shape.clone()
    shp[0] = hi - lo
    var cols = src.numel() / src.shape[0]
    if src.h >= 0:
        var pos: list[uint32] = []
        for r in range(lo, hi):
            pos.append(uint32(idx[r]))
        var u = GPU[0].ualloc(hi - lo, false)
        GPU[0].uwrite(u, pos)
        var out = gpu_empty(shp)
        run_grid(
            K_GATHER,
            [__arg(src), GPU[0].ubufs[u].arg(), __arg(out)],
            (hi - lo) * cols,
            [uint32(cols)],
        )
        return out
    var out: ndarray[float32, 1] = ndarray((hi - lo) * cols, float32(0.0))
    var x = src.data
    for r in range(hi - lo):
        var s = idx[lo + r] * cols
        out[r * cols:(r + 1) * cols] = x[s:s + cols]
    return Tensor(out, shp)

# ---------------------------------------------------------------- layout

def permute(t: Tensor, axes: list[int]) -> Tensor:
    """A tensor's dimensions reordered (PyTorch's permute, copied): the
    result's dimension d is t's axes[d].

    t: the tensor (at most 4 dimensions).
    axes: a permutation of t's dimensions.
    returns: the permuted tensor.
    """
    var nd = t.shape.len()
    if axes.len() != nd or nd > 4:
        panic("ValueError: permute of " + shape_text(t.shape) + " by " + shape_text(axes))
    # t's strides, then taken in the result's order
    var st: list[int] = []
    for k in range(nd):
        st.append(0)
    var step = 1
    var k = nd - 1
    while k >= 0:
        st[k] = step
        step = step * t.shape[k]
        k -= 1
    var shp: list[int] = []
    var ps: list[int] = []
    for d in range(nd):
        shp.append(t.shape[axes[d]])
        ps.append(st[axes[d]])
    # padded to 4 on the left (extent 1, stride 0)
    var s4 = __pad4(shp)
    var p4: list[int] = []
    for d in range(4 - nd):
        p4.append(0)
    for x in ps:
        p4.append(x)
    var n = t.numel()
    if t.h >= 0:
        var out = gpu_empty(shp)
        run_grid(
            K_PERMUTE4,
            [__arg(t), __arg(out)],
            n,
            [uint32(s4[1]), uint32(s4[2]), uint32(s4[3]), uint32(p4[0]), uint32(p4[1]), uint32(p4[2]), uint32(p4[3])],
        )
        return out
    var out: ndarray[float32, 1] = ndarray(n, float32(0.0))
    var x = t.data
    var i = 0
    for i0 in range(s4[0]):
        for i1 in range(s4[1]):
            for i2 in range(s4[2]):
                var base = i0 * p4[0] + i1 * p4[1] + i2 * p4[2]
                var s3 = p4[3]
                for i3 in range(s4[3]):
                    out[i] = x[base + i3 * s3]
                    i += 1
    return Tensor(out, shp)

def inverse_axes(axes: list[int]) -> list[int]:
    """The permutation that undoes a permute.

    axes: the permutation.
    returns: its inverse.
    """
    var inv: list[int] = []
    for d in range(axes.len()):
        inv.append(0)
    for d in range(axes.len()):
        inv[axes[d]] = d
    return inv

# ---------------------------------------------------------------- normalization

def layer_norm(x: Tensor, gamma: Tensor, beta: Tensor, eps: float) -> (Tensor, Tensor, Tensor):
    """Layer normalization over the last dimension (PyTorch's
    F.layer_norm): xhat = (x - mean) / sqrt(var + eps), the variance
    biased; y = xhat gamma + beta.

    x: the tensor (rows along the last dimension, d).
    gamma: the scale (d).
    beta: the shift (d).
    eps: added to the variance.
    returns: y, xhat (x's shape) and each row's 1 / sqrt(var + eps).
    """
    var d = x.shape[x.shape.len() - 1]
    var rows = x.numel() / d
    if x.h >= 0:
        var y = gpu_empty(x.shape)
        var xh = gpu_empty(x.shape)
        var inv = gpu_empty([rows])
        var groups = (rows + 7) / 8
        var gx = min(groups, 65535)
        GPU[0].run(
            K_LAYERNORM,
            [__arg(x), __arg(gamma), __arg(beta), __arg(y), __arg(xh), __arg(inv)],
            [uint32(rows), uint32(d), f32_bits(eps), uint32(gx)],
            gx,
            (groups + gx - 1) / gx,
        )
        return (y, xh, inv)
    var y: ndarray[float32, 1] = ndarray(rows * d, float32(0.0))
    var xh: ndarray[float32, 1] = ndarray(rows * d, float32(0.0))
    var inv: ndarray[float32, 1] = ndarray(rows, float32(0.0))
    var xd = x.data
    var gd = gamma.data
    var bd = beta.data
    for r in range(rows):
        var base = r * d
        var s = 0.0
        for j in range(d):
            s += float(xd[base + j])
        var mean = s / float(d)
        var v = 0.0
        for j in range(d):
            var e = float(xd[base + j]) - mean
            v += e * e
        var iv = 1.0 / sqrt(v / float(d) + eps)
        inv[r] = float32(iv)
        for j in range(d):
            var h = (float(xd[base + j]) - mean) * iv
            xh[base + j] = float32(h)
            y[base + j] = float32(h * float(gd[j]) + float(bd[j]))
    return (Tensor(y, x.shape.clone()), Tensor(xh, x.shape.clone()), Tensor(inv, [rows]))

def layer_norm_back(g: Tensor, xhat: Tensor, inv: Tensor, gamma: Tensor) -> Tensor:
    """The gradient of layer_norm with respect to x: with h = g gamma, dx =
    inv (h - mean(h) - xhat mean(h xhat)) along each row.

    g: the upstream gradient.
    xhat: the normalized rows.
    inv: each row's 1 / sqrt(var + eps).
    gamma: the scale.
    returns: dx.
    """
    var d = g.shape[g.shape.len() - 1]
    var rows = g.numel() / d
    if g.h >= 0:
        var out = gpu_empty(g.shape)
        var groups = (rows + 7) / 8
        var gx = min(groups, 65535)
        GPU[0].run(
            K_LAYERNORM_BACK,
            [__arg(g), __arg(xhat), __arg(inv), __arg(gamma), __arg(out)],
            [uint32(rows), uint32(d), uint32(gx)],
            gx,
            (groups + gx - 1) / gx,
        )
        return out
    var out: ndarray[float32, 1] = ndarray(rows * d, float32(0.0))
    var gd = g.data
    var xd = xhat.data
    var gm = gamma.data
    for r in range(rows):
        var base = r * d
        var a = 0.0
        var b = 0.0
        for j in range(d):
            var h = float(gd[base + j]) * float(gm[j])
            a += h
            b += h * float(xd[base + j])
        a = a / float(d)
        b = b / float(d)
        var iv = float(inv.data[r])
        for j in range(d):
            out[base + j] = float32(
                iv * (float(gd[base + j]) * float(gm[j]) - a - float(xd[base + j]) * b),
            )
    return Tensor(out, g.shape.clone())

# ---------------------------------------------------------------- sequences

def unfold1d(x: Tensor, k: int, stride: int, pad: int) -> Tensor:
    """The windows of a batch of sequences, channels last, as rows: row
    (b, o) holds x[b, o stride - pad + j, c] at j C + c (0 outside), a run
    of the sequence (a convolution is then a product with the weight in
    the order (O, K, C)).

    x: B x L x C.
    k: the window.
    stride: the step.
    pad: the zeros added on each side.
    returns: B x Lo x (k C).
    """
    var bb = x.shape[0]
    var ll = x.shape[1]
    var cc = x.shape[2]
    var lo = conv_out(ll, k, stride, pad)
    var n = bb * lo * cc * k
    if x.h >= 0:
        var out = gpu_empty([bb, lo, cc * k])
        GPU[0].run3(
            K_UNFOLD,
            [__arg(x), __arg(out)],
            [uint32(ll), uint32(cc), uint32(k), uint32(stride), uint32(pad), uint32(lo)],
            (lo * cc * k + 255) / 256,
            1,
            bb,
        )
        return out
    var out: ndarray[float32, 1] = ndarray(n, float32(0.0))
    var src = x.data
    for b in range(bb):
        for o in range(lo):
            var row = (b * lo + o) * cc * k
            for j in range(k):
                var pos = o * stride - pad + j
                if pos < 0 or pos >= ll:
                    continue
                var at = (b * ll + pos) * cc
                for c in range(cc):
                    out[row + j * cc + c] = src[at + c]
    return Tensor(out, [bb, lo, cc * k])

def fold1d(cols: Tensor, shape: list[int], k: int, stride: int, pad: int) -> Tensor:
    """The adjoint of unfold1d: each sequence element sums the window
    entries that read it.

    cols: B x Lo x (k C).
    shape: the sequences' shape (B, L, C).
    k: the window.
    stride: the step.
    pad: the zeros added on each side.
    returns: B x L x C.
    """
    var bb = shape[0]
    var ll = shape[1]
    var cc = shape[2]
    var lo = conv_out(ll, k, stride, pad)
    if cols.h >= 0:
        var out = gpu_empty(shape)
        GPU[0].run3(
            K_FOLD,
            [__arg(cols), __arg(out)],
            [uint32(ll), uint32(cc), uint32(k), uint32(stride), uint32(pad), uint32(lo)],
            (ll * cc + 255) / 256,
            1,
            bb,
        )
        return out
    var out: ndarray[float32, 1] = ndarray(bb * ll * cc, float32(0.0))
    var src = cols.data
    for b in range(bb):
        for o in range(lo):
            var row = (b * lo + o) * cc * k
            for j in range(k):
                var pos = o * stride - pad + j
                if pos < 0 or pos >= ll:
                    continue
                var at = (b * ll + pos) * cc
                for c in range(cc):
                    out[at + c] = out[at + c] + src[row + j * cc + c]
    return Tensor(out, shape.clone())

def pad_seq(x: Tensor, pad: int) -> Tensor:
    """Sequences, channels last, with pad zero positions added at each end
    (a convolution's padding, made once).

    x: B x L x C.
    pad: the positions added at each end.
    returns: B x (L + 2 pad) x C.
    """
    var bb = x.shape[0]
    var ll = x.shape[1]
    var cc = x.shape[2]
    var lp = ll + 2 * pad
    if pad == 0:
        return x.clone()
    if x.h >= 0:
        var out = gpu_empty([bb, lp, cc])
        GPU[0].run3(
            K_PAD_SEQ,
            [__arg(x), __arg(out)],
            [uint32(ll), uint32(cc), uint32(pad)],
            (lp * cc + 255) / 256,
            1,
            bb,
        )
        return out
    var out: ndarray[float32, 1] = ndarray(bb * lp * cc, float32(0.0))
    for b in range(bb):
        out[(b * lp + pad) * cc:(b * lp + pad + ll) * cc] = x.data[b * ll * cc:(b + 1) * ll * cc]
    return Tensor(out, [bb, lp, cc])

def seq_conv(xp: Tensor, w: Tensor, k: int, stride: int) -> Tensor:
    """A convolution of padded sequences (GPU), its windows read in place:
    window o of sequence b is the run of k C elements at (o stride) C,
    so each sequence's windows are the rows of a matrix whose rows are
    stride C elements apart, multiplied by the weight (one product per
    sequence, batched).

    xp: the padded sequences (B x Lp x C, on the GPU).
    w: the weight in the order (O, K, C), as O x (K C).
    k: the window.
    stride: the step.
    returns: B x Lo x O (no bias).
    """
    var bb = xp.shape[0]
    var lp = xp.shape[1]
    var cc = xp.shape[2]
    var oo = w.shape[0]
    var lo = conv_out(lp, k, stride, 0)
    return reshape(
        __mm_gpu(xp, w, false, true, lo, oo, k * cc, bb, lp * cc, 0, stride * cc, k * cc),
        [bb, lo, oo],
    )

def seq_conv_weight_grad(g: Tensor, xp: Tensor, k: int, stride: int) -> Tensor:
    """The gradient of seq_conv's weight (GPU): for each sequence, its
    output gradient (transposed) times its windows read in place, summed
    over the sequences.

    g: the output's gradient (B x Lo x O).
    xp: the padded sequences (B x Lp x C).
    k: the window.
    stride: the step.
    returns: O x (K C).
    """
    var bb = xp.shape[0]
    var lp = xp.shape[1]
    var cc = xp.shape[2]
    var lo = g.shape[1]
    var oo = g.shape[2]
    var per = __mm_gpu(g, xp, true, false, oo, k * cc, lo, bb, lo * oo, lp * cc, oo, stride * cc)
    if bb == 1:
        return reshape(per, [oo, k * cc])
    return reshape(sum_to(reshape(per, [bb, oo * k * cc]), [oo * k * cc]), [oo, k * cc])

# the activations of bias_act
ACT_NONE = 0
ACT_GELU = 1

def bias_act(y: Tensor, b: Tensor, act: int) -> Tensor:
    """A bias along the last dimension, then an activation (one pass on
    the GPU).

    y: the values (... x n).
    b: the bias (n).
    act: ACT_NONE or ACT_GELU (GELU's tanh form).
    returns: act(y + b).
    """
    if y.h >= 0:
        var out = gpu_empty(y.shape)
        run_grid(
            K_BIAS_ACT,
            [__arg(y), __arg(b), __arg(out)],
            y.numel(),
            [uint32(b.numel()), uint32(act)],
        )
        return out
    var z = binary(y, b, OP_ADD)
    if act == ACT_GELU:
        return unary(z, U_GELU)
    return z

def bias_act_grad(g: Tensor, y: Tensor, b: Tensor) -> Tensor:
    """The gradient of bias_act's GELU with respect to y + b.

    g: the upstream gradient.
    y: the values before the bias.
    b: the bias.
    returns: g gelu'(y + b).
    """
    if g.h >= 0:
        var out = gpu_empty(g.shape)
        run_grid(
            K_BIAS_ACT_GRAD,
            [__arg(g), __arg(y), __arg(b), __arg(out)],
            g.numel(),
            [uint32(b.numel())],
        )
        return out
    return grad_of(g, binary(y, b, OP_ADD), G_GELU)
