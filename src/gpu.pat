"""patorch.gpu: the GPU device of a process (pat's std.gpu over wgpu:
Metal, Vulkan, DX12), its buffers and its kernels, written in pat
(`@kernel`, lowered to WGSL).

One context per process, opened by `use_gpu()`. A tensor on the GPU is a
handle into the context's float32 buffers (patorch.tensor dispatches on
it). The kernels of a step are recorded into one command batch and run
when a value is read back or the step ends (`end_step`).

Buffers are pooled. A buffer made during a step is the step's: `end_step`
returns it to the pool, where the next step's request of the same size
takes it (after the first step, a training step allocates nothing). A
kept buffer (parameters, optimizer moments, a dataset) lives until it is
freed.

A kernel error or a lost device panics (`RuntimeError`): the kernels and
their bindings are patorch's own, so a failure is a fault, not a
condition a program handles; opening the device is the one call that
throws (`GpuError`: no adapter).
"""

from std.gpu import gpu, gpu_buffer, kernel, GpuError, GpuBuffer, GpuBatch, Device, Kernel, GpuArg, f32_from_bits, Workgroup, WorkgroupSize, workgroup_barrier

# ------------------------------------------------------------------ kernels
# Every kernel but k_adam and k_sgd takes its parameter words last (`p`);
# an elementwise kernel's invocation i is id[1] * p[1] + id[0] (a grid of
# up to 65535 x 65535 workgroups of 256), p[0] its count. k_adam and k_sgd
# take their scalars as parameters (`n`, `width`, ...): the host builds the
# words with `k_adam__params(...)` and `k_sgd__params(...)`, and runs the
# kernel with run_grid_params.

@kernel(WorkgroupSize[256, 1, 1])
def k_binary(
    a: GpuBuffer[float32],
    b: GpuBuffer[float32],
    out: var GpuBuffer[float32],
    p: GpuBuffer[uint32],
    id: simd[int, 4],
):
    """out = a op b, broadcast over up to 4 dimensions.

    a: the left operand.
    b: the right operand.
    out: the result (n elements).
    p: n, the row width, op (0 add, 1 sub, 2 mul, 3 div, 4 max, 5 a where
        b > 0), the shape's last three extents, a's strides (4), b's
        strides (4), same shape (1: no broadcast, element i of each).
    id: the invocation.
    """
    var i = id[1] * int(p[1]) + id[0]
    if i < int(p[0]):
        var x = a[i]
        var y = b[i]
        if p[14] == 0:
            # broadcast: the operands' positions from the output's
            var s1 = int(p[3])
            var s2 = int(p[4])
            var s3 = int(p[5])
            var i3 = i % s3
            var r = i / s3
            var i2 = r % s2
            r = r / s2
            var i1 = r % s1
            var i0 = r / s1
            x = a[i0 * int(p[6]) + i1 * int(p[7]) + i2 * int(p[8]) + i3 * int(p[9])]
            y = b[i0 * int(p[10]) + i1 * int(p[11]) + i2 * int(p[12]) + i3 * int(p[13])]
        var op = int(p[2])
        var v: float32 = 0.0
        if op == 0:
            v = x + y
        elif op == 1:
            v = x - y
        elif op == 2:
            v = x * y
        elif op == 3:
            v = x / y
        elif op == 4:
            v = max(x, y)
        elif y > 0.0:
            v = x
        out[i] = v

@kernel(WorkgroupSize[256, 1, 1])
def k_unary(
    x: GpuBuffer[float32],
    out: var GpuBuffer[float32],
    p: GpuBuffer[uint32],
    id: simd[int, 4],
):
    """out = f(x), elementwise.

    x: the operand.
    out: the result.
    p: n, the row width, op (0 neg, 1 exp, 2 log, 3 relu, 4 sigmoid,
        5 tanh, 6 sqrt, 7 square, 8 times k, 9 plus k, 10 k, 11 copy,
        12 abs, 13 GELU's tanh form), k's bits.
    id: the invocation.
    """
    var i = id[1] * int(p[1]) + id[0]
    if i < int(p[0]):
        var op = int(p[2])
        var v: float32 = 0.0
        if op != 10:
            v = x[i]
        var k = f32_from_bits(p[3])
        var r: float32 = 0.0
        if op == 0:
            r = -v
        elif op == 1:
            r = exp(v)
        elif op == 2:
            r = log(v)
        elif op == 3:
            r = max(v, 0.0)
        elif op == 4:
            r = 1.0 / (1.0 + exp(-v))
        elif op == 5:
            r = tanh(v)
        elif op == 6:
            r = sqrt(v)
        elif op == 7:
            r = v * v
        elif op == 8:
            r = v * k
        elif op == 9:
            r = v + k
        elif op == 10:
            r = k
        elif op == 11:
            r = v
        elif op == 12:
            r = abs(v)
        else:
            # GELU, tanh form: x (1 + tanh(c (x + 0.044715 x^3))) / 2
            var u = min(max(0.7978845608 * (v + 0.044715 * v * v * v), -15.0), 15.0)
            r = 0.5 * v * (1.0 + tanh(u))
        out[i] = r

@kernel(WorkgroupSize[256, 1, 1])
def k_grad(
    g: GpuBuffer[float32],
    x: GpuBuffer[float32],
    out: var GpuBuffer[float32],
    p: GpuBuffer[uint32],
    id: simd[int, 4],
):
    """An elementwise gradient from the upstream gradient g and a saved
    value x.

    g: the upstream gradient.
    x: the saved value (the input, or the output).
    out: the gradient.
    p: n, the row width, op (0 ReLU: g (x > 0); 1 sigmoid from its
        output: g x (1 - x); 2 tanh from its output: g (1 - x^2); 3 GELU's
        tanh form from its input).
    id: the invocation.
    """
    var i = id[1] * int(p[1]) + id[0]
    if i < int(p[0]):
        var v = x[i]
        var op = int(p[2])
        var r: float32 = 0.0
        if op == 0:
            if v > 0.0:
                r = g[i]
        elif op == 1:
            r = g[i] * v * (1.0 - v)
        elif op == 2:
            r = g[i] * (1.0 - v * v)
        else:
            var u = min(max(0.7978845608 * (v + 0.044715 * v * v * v), -15.0), 15.0)
            var t = tanh(u)
            var du = 0.7978845608 * (1.0 + 0.134145 * v * v)
            r = g[i] * (0.5 * (1.0 + t) + 0.5 * v * (1.0 - t * t) * du)
        out[i] = r

@kernel(WorkgroupSize[256, 1, 1])
def k_sum_to(
    t: GpuBuffer[float32],
    out: var GpuBuffer[float32],
    p: GpuBuffer[uint32],
    part: Workgroup[float32, 256],
    group_id: simd[int, 4],
    local_id: simd[int, 4],
):
    """Sum a tensor over the dimensions a smaller shape broadcasts (the
    gradient of broadcasting): `parts` workgroups per output element (one
    for many elements), their 256 invocations each summing every
    (256 parts)-th of the element's terms, then a tree reduction in
    workgroup memory; with several parts, out holds each element's
    partial sums in a row.

    t: the tensor, of the full shape.
    out: the sums, of the kept shape.
    p: the workgroup count (outputs times parts), the workgroups along x,
        the full shape (4 extents), the kept flags (4: 1 where the output
        keeps the dimension), the parts.
    part: the invocations' partial sums.
    group_id: the workgroup (the output element).
    local_id: the invocation in its workgroup.
    """
    var wg = group_id[1] * int(p[1]) + group_id[0]
    var parts = int(p[10])
    var o = wg / parts
    var lane = local_id[0]
    var first = (wg % parts) * 256 + lane
    var step = 256 * parts
    var f0 = int(p[2])
    var f1 = int(p[3])
    var f2 = int(p[4])
    var f3 = int(p[5])
    # the output's extents; the reduced dimensions run over r0 .. r3
    var o0 = f0 if p[6] == 1 else 1
    var o1 = f1 if p[7] == 1 else 1
    var o2 = f2 if p[8] == 1 else 1
    var o3 = f3 if p[9] == 1 else 1
    var r1 = f1 / o1
    var r2 = f2 / o2
    var r3 = f3 / o3
    var count = (f0 / o0) * r1 * r2 * r3
    var j3 = o % o3
    var q = o / o3
    var j2 = q % o2
    q = q / o2
    var j1 = q % o1
    var j0 = q / o1
    var s: float32 = 0.0
    if wg < int(p[0]):
        # the term r as digits a0 .. a3 in the radices r1 .. r3, and the
        # step as digits b0 .. b3: the loop adds them with carries (no
        # division)
        var a3 = first % r3
        var w = first / r3
        var a2 = w % r2
        w = w / r2
        var a1 = w % r1
        var a0 = w / r1
        var b3 = step % r3
        w = step / r3
        var b2 = w % r2
        w = w / r2
        var b1 = w % r1
        var b0 = w / r1
        var r = first
        while r < count:
            s = s + t[(((j0 + a0) * f1 + j1 + a1) * f2 + j2 + a2) * f3 + j3 + a3]
            r = r + step
            a3 = a3 + b3
            var c3 = 1 if a3 >= r3 else 0
            a3 = a3 - c3 * r3
            a2 = a2 + b2 + c3
            var c2 = 1 if a2 >= r2 else 0
            a2 = a2 - c2 * r2
            a1 = a1 + b1 + c2
            var c1 = 1 if a1 >= r1 else 0
            a1 = a1 - c1 * r1
            a0 = a0 + b0 + c1
    part[lane] = s
    workgroup_barrier()
    var width = 128
    while width > 0:
        if lane < width:
            part[lane] = part[lane] + part[lane + width]
        workgroup_barrier()
        width = width / 2
    if lane == 0 and wg < int(p[0]):
        out[wg] = part[0]

@kernel(WorkgroupSize[256, 1, 1])
def k_sum_parts(
    part: GpuBuffer[float32],
    out: var GpuBuffer[float32],
    p: GpuBuffer[uint32],
    id: simd[int, 4],
):
    """The sum of a split-K product's layers: out[i] = part[0, i] + ... +
    part[splits - 1, i], an invocation per element (in layer order).

    part: the layers, splits x n.
    out: the sums.
    p: n, the row width, the layer count.
    id: the invocation.
    """
    var i = id[1] * int(p[1]) + id[0]
    var n = int(p[0])
    if i < n:
        var s: float32 = 0.0
        for z in range(0, int(p[2])):
            s = s + part[z * n + i]
        out[i] = s

@kernel(WorkgroupSize[16, 16, 1])
def k_matmul(
    a: GpuBuffer[float32],
    b: GpuBuffer[float32],
    c: var GpuBuffer[float32],
    p: GpuBuffer[uint32],
    ta: Workgroup[float32, 1024],
    tb: Workgroup[float32, 1024],
    group_id: simd[int, 4],
    local_id: simd[int, 4],
):
    """c (m x n) = op(a) op(b), op a transpose where flagged; added to c
    where flagged. A workgroup of 16 x 16 computes a 64 x 64 block of c,
    each invocation 4 x 4 elements of it 16 apart (neighbouring
    invocations read neighbouring tile elements and write neighbouring
    columns), through 64 x 16 tiles of op(a)
    and 16 x 64 tiles of op(b) in workgroup memory (stored k-major); a
    tile is loaded with neighbouring invocations reading neighbouring
    elements, whichever operand is transposed.

    a: the left matrix (m x k, or k x m transposed).
    b: the right (k x n, or n x k transposed).
    c: the product.
    p: m, n, k, a transposed, b transposed, accumulate, the k chunk of
        a workgroup along z (split-K: its block of c at z m n), a's and
        b's batch strides, batched (1: workgroup z multiplies matrix z),
        unused, a's and b's row strides as stored.
    ta: op(a)'s tile, ta[kk * 64 + r].
    tb: op(b)'s tile, tb[kk * 64 + col].
    group_id: the workgroup (64-column block, 64-row block, k chunk).
    local_id: the invocation in its workgroup.
    """
    var m = int(p[0])
    var n = int(p[1])
    var k = int(p[2])
    var tra = p[3] == 1
    var trb = p[4] == 1
    var acc = p[5] == 1
    # split-K: workgroup z sums k's terms kbeg .. kbeg + chunk into its own
    # m x n block of c (summed by the caller)
    var chunk = int(p[6])
    # a batch (p[9] = 1): workgroup z multiplies matrix z of a and of b
    # (p[7] and p[8] elements apart; 0: one matrix for all) over the whole
    # of k, into its block of c
    var zb = group_id[2]
    var kbeg = 0 if p[9] == 1 else zb * chunk
    var abase = zb * int(p[7])
    var bbase = zb * int(p[8])
    # the operands' row strides as stored (p[11], p[12]): k or m, n or
    # k, or wider (a sequence\'s windows, rows apart by a stride)
    var lda = int(p[11])
    var ldb = int(p[12])
    var kend = min(k, kbeg + chunk)
    var cbase = group_id[2] * m * n
    var tx = local_id[0]
    var ty = local_id[1]
    var lin = ty * 16 + tx
    var row0 = group_id[1] * 64
    var col0 = group_id[0] * 64
    var c00: float32 = 0.0
    var c01: float32 = 0.0
    var c02: float32 = 0.0
    var c03: float32 = 0.0
    var c10: float32 = 0.0
    var c11: float32 = 0.0
    var c12: float32 = 0.0
    var c13: float32 = 0.0
    var c20: float32 = 0.0
    var c21: float32 = 0.0
    var c22: float32 = 0.0
    var c23: float32 = 0.0
    var c30: float32 = 0.0
    var c31: float32 = 0.0
    var c32: float32 = 0.0
    var c33: float32 = 0.0
    for t in range(kbeg / 16, (kend + 15) / 16):
        var k0 = t * 16
        for e in range(0, 4):
            var idx = lin + e * 256
            # op(a)'s element (r, kk)
            var r = idx / 16
            var kk = idx % 16
            if tra:
                r = idx % 64
                kk = idx / 64
            var av: float32 = 0.0
            if row0 + r < m and k0 + kk < kend:
                if tra:
                    av = a[abase + (k0 + kk) * lda + row0 + r]
                else:
                    av = a[abase + (row0 + r) * lda + k0 + kk]
            ta[kk * 64 + r] = av
            # op(b)'s element (kk, col)
            var kb = idx / 64
            var cb = idx % 64
            if trb:
                kb = idx % 16
                cb = idx / 16
            var bv: float32 = 0.0
            if k0 + kb < kend and col0 + cb < n:
                if trb:
                    bv = b[bbase + (col0 + cb) * ldb + k0 + kb]
                else:
                    bv = b[bbase + (k0 + kb) * ldb + col0 + cb]
            tb[kb * 64 + cb] = bv
        workgroup_barrier()
        for q in range(0, 16):
            var a0 = ta[q * 64 + ty]
            var a1 = ta[q * 64 + ty + 16]
            var a2 = ta[q * 64 + ty + 32]
            var a3 = ta[q * 64 + ty + 48]
            var b0 = tb[q * 64 + tx]
            var b1 = tb[q * 64 + tx + 16]
            var b2 = tb[q * 64 + tx + 32]
            var b3 = tb[q * 64 + tx + 48]
            c00 = c00 + a0 * b0
            c01 = c01 + a0 * b1
            c02 = c02 + a0 * b2
            c03 = c03 + a0 * b3
            c10 = c10 + a1 * b0
            c11 = c11 + a1 * b1
            c12 = c12 + a1 * b2
            c13 = c13 + a1 * b3
            c20 = c20 + a2 * b0
            c21 = c21 + a2 * b1
            c22 = c22 + a2 * b2
            c23 = c23 + a2 * b3
            c30 = c30 + a3 * b0
            c31 = c31 + a3 * b1
            c32 = c32 + a3 * b2
            c33 = c33 + a3 * b3
        workgroup_barrier()
    var r0 = row0 + ty
    var r1 = row0 + ty + 16
    var r2 = row0 + ty + 32
    var r3 = row0 + ty + 48
    var q0 = col0 + tx
    var q1 = col0 + tx + 16
    var q2 = col0 + tx + 32
    var q3 = col0 + tx + 48
    if r0 < m and q0 < n:
        if acc:
            c[cbase + r0 * n + q0] = c[cbase + r0 * n + q0] + c00
        else:
            c[cbase + r0 * n + q0] = c00
    if r0 < m and q1 < n:
        if acc:
            c[cbase + r0 * n + q1] = c[cbase + r0 * n + q1] + c01
        else:
            c[cbase + r0 * n + q1] = c01
    if r0 < m and q2 < n:
        if acc:
            c[cbase + r0 * n + q2] = c[cbase + r0 * n + q2] + c02
        else:
            c[cbase + r0 * n + q2] = c02
    if r0 < m and q3 < n:
        if acc:
            c[cbase + r0 * n + q3] = c[cbase + r0 * n + q3] + c03
        else:
            c[cbase + r0 * n + q3] = c03
    if r1 < m and q0 < n:
        if acc:
            c[cbase + r1 * n + q0] = c[cbase + r1 * n + q0] + c10
        else:
            c[cbase + r1 * n + q0] = c10
    if r1 < m and q1 < n:
        if acc:
            c[cbase + r1 * n + q1] = c[cbase + r1 * n + q1] + c11
        else:
            c[cbase + r1 * n + q1] = c11
    if r1 < m and q2 < n:
        if acc:
            c[cbase + r1 * n + q2] = c[cbase + r1 * n + q2] + c12
        else:
            c[cbase + r1 * n + q2] = c12
    if r1 < m and q3 < n:
        if acc:
            c[cbase + r1 * n + q3] = c[cbase + r1 * n + q3] + c13
        else:
            c[cbase + r1 * n + q3] = c13
    if r2 < m and q0 < n:
        if acc:
            c[cbase + r2 * n + q0] = c[cbase + r2 * n + q0] + c20
        else:
            c[cbase + r2 * n + q0] = c20
    if r2 < m and q1 < n:
        if acc:
            c[cbase + r2 * n + q1] = c[cbase + r2 * n + q1] + c21
        else:
            c[cbase + r2 * n + q1] = c21
    if r2 < m and q2 < n:
        if acc:
            c[cbase + r2 * n + q2] = c[cbase + r2 * n + q2] + c22
        else:
            c[cbase + r2 * n + q2] = c22
    if r2 < m and q3 < n:
        if acc:
            c[cbase + r2 * n + q3] = c[cbase + r2 * n + q3] + c23
        else:
            c[cbase + r2 * n + q3] = c23
    if r3 < m and q0 < n:
        if acc:
            c[cbase + r3 * n + q0] = c[cbase + r3 * n + q0] + c30
        else:
            c[cbase + r3 * n + q0] = c30
    if r3 < m and q1 < n:
        if acc:
            c[cbase + r3 * n + q1] = c[cbase + r3 * n + q1] + c31
        else:
            c[cbase + r3 * n + q1] = c31
    if r3 < m and q2 < n:
        if acc:
            c[cbase + r3 * n + q2] = c[cbase + r3 * n + q2] + c32
        else:
            c[cbase + r3 * n + q2] = c32
    if r3 < m and q3 < n:
        if acc:
            c[cbase + r3 * n + q3] = c[cbase + r3 * n + q3] + c33
        else:
            c[cbase + r3 * n + q3] = c33

@kernel(WorkgroupSize[16, 16, 1])
def k_matmul_wide(
    a: GpuBuffer[float32],
    b: GpuBuffer[float32],
    c: var GpuBuffer[float32],
    p: GpuBuffer[uint32],
    ta: Workgroup[float32, 512],
    tb: Workgroup[float32, 2048],
    group_id: simd[int, 4],
    local_id: simd[int, 4],
):
    """k_matmul for few rows (m up to 32: a convolution's output channels):
    a workgroup computes a 32 x 128 block of c, each invocation 2 x 8
    elements of it 16 apart, through 32 x 16 tiles of op(a) and 16 x 128
    tiles of op(b). Same parameters, split-K included.

    a: the left matrix (m x k, or k x m transposed).
    b: the right (k x n, or n x k transposed).
    c: the product.
    p: m, n, k, a transposed, b transposed, accumulate, the k chunk of
        a workgroup along z (split-K: its block of c at z m n), a's and
        b's batch strides, batched (1: workgroup z multiplies matrix z),
        unused, a's and b's row strides as stored.
    ta: op(a)'s tile, ta[kk * 32 + r].
    tb: op(b)'s tile, tb[kk * 128 + col].
    group_id: the workgroup (128-column block, 32-row block, k chunk).
    local_id: the invocation in its workgroup.
    """
    var m = int(p[0])
    var n = int(p[1])
    var k = int(p[2])
    var tra = p[3] == 1
    var trb = p[4] == 1
    var acc = p[5] == 1
    var chunk = int(p[6])
    # a batch (p[9] = 1): workgroup z multiplies matrix z of a and of b
    # (p[7] and p[8] elements apart; 0: one matrix for all) over the whole
    # of k, into its block of c
    var zb = group_id[2]
    var kbeg = 0 if p[9] == 1 else zb * chunk
    var abase = zb * int(p[7])
    var bbase = zb * int(p[8])
    # the operands' row strides as stored (p[11], p[12]): k or m, n or
    # k, or wider (a sequence\'s windows, rows apart by a stride)
    var lda = int(p[11])
    var ldb = int(p[12])
    var kend = min(k, kbeg + chunk)
    var cbase = group_id[2] * m * n
    var tx = local_id[0]
    var ty = local_id[1]
    var lin = ty * 16 + tx
    var row0 = group_id[1] * 32
    var col0 = group_id[0] * 128
    var c00: float32 = 0.0
    var c01: float32 = 0.0
    var c02: float32 = 0.0
    var c03: float32 = 0.0
    var c04: float32 = 0.0
    var c05: float32 = 0.0
    var c06: float32 = 0.0
    var c07: float32 = 0.0
    var c10: float32 = 0.0
    var c11: float32 = 0.0
    var c12: float32 = 0.0
    var c13: float32 = 0.0
    var c14: float32 = 0.0
    var c15: float32 = 0.0
    var c16: float32 = 0.0
    var c17: float32 = 0.0
    for t in range(kbeg / 16, (kend + 15) / 16):
        var k0 = t * 16
        for e in range(0, 2):
            var idx = lin + e * 256
            # op(a)'s element (r, kk)
            var r = idx / 16
            var kk = idx % 16
            if tra:
                r = idx % 32
                kk = idx / 32
            var av: float32 = 0.0
            if row0 + r < m and k0 + kk < kend:
                if tra:
                    av = a[abase + (k0 + kk) * lda + row0 + r]
                else:
                    av = a[abase + (row0 + r) * lda + k0 + kk]
            ta[kk * 32 + r] = av
        for e in range(0, 8):
            var idx = lin + e * 256
            # op(b)'s element (kk, col)
            var kb = idx / 128
            var cb = idx % 128
            if trb:
                kb = idx % 16
                cb = idx / 16
            var bv: float32 = 0.0
            if k0 + kb < kend and col0 + cb < n:
                if trb:
                    bv = b[bbase + (col0 + cb) * ldb + k0 + kb]
                else:
                    bv = b[bbase + (k0 + kb) * ldb + col0 + cb]
            tb[kb * 128 + cb] = bv
        workgroup_barrier()
        for q in range(0, 16):
            var a0 = ta[q * 32 + ty]
            var a1 = ta[q * 32 + ty + 16]
            var b0 = tb[q * 128 + tx]
            var b1 = tb[q * 128 + tx + 16]
            var b2 = tb[q * 128 + tx + 32]
            var b3 = tb[q * 128 + tx + 48]
            var b4 = tb[q * 128 + tx + 64]
            var b5 = tb[q * 128 + tx + 80]
            var b6 = tb[q * 128 + tx + 96]
            var b7 = tb[q * 128 + tx + 112]
            c00 = c00 + a0 * b0
            c01 = c01 + a0 * b1
            c02 = c02 + a0 * b2
            c03 = c03 + a0 * b3
            c04 = c04 + a0 * b4
            c05 = c05 + a0 * b5
            c06 = c06 + a0 * b6
            c07 = c07 + a0 * b7
            c10 = c10 + a1 * b0
            c11 = c11 + a1 * b1
            c12 = c12 + a1 * b2
            c13 = c13 + a1 * b3
            c14 = c14 + a1 * b4
            c15 = c15 + a1 * b5
            c16 = c16 + a1 * b6
            c17 = c17 + a1 * b7
        workgroup_barrier()
    var r0 = row0 + ty
    var r1 = row0 + ty + 16
    var q0 = col0 + tx
    var q1 = col0 + tx + 16
    var q2 = col0 + tx + 32
    var q3 = col0 + tx + 48
    var q4 = col0 + tx + 64
    var q5 = col0 + tx + 80
    var q6 = col0 + tx + 96
    var q7 = col0 + tx + 112
    if r0 < m and q0 < n:
        if acc:
            c[cbase + r0 * n + q0] = c[cbase + r0 * n + q0] + c00
        else:
            c[cbase + r0 * n + q0] = c00
    if r0 < m and q1 < n:
        if acc:
            c[cbase + r0 * n + q1] = c[cbase + r0 * n + q1] + c01
        else:
            c[cbase + r0 * n + q1] = c01
    if r0 < m and q2 < n:
        if acc:
            c[cbase + r0 * n + q2] = c[cbase + r0 * n + q2] + c02
        else:
            c[cbase + r0 * n + q2] = c02
    if r0 < m and q3 < n:
        if acc:
            c[cbase + r0 * n + q3] = c[cbase + r0 * n + q3] + c03
        else:
            c[cbase + r0 * n + q3] = c03
    if r0 < m and q4 < n:
        if acc:
            c[cbase + r0 * n + q4] = c[cbase + r0 * n + q4] + c04
        else:
            c[cbase + r0 * n + q4] = c04
    if r0 < m and q5 < n:
        if acc:
            c[cbase + r0 * n + q5] = c[cbase + r0 * n + q5] + c05
        else:
            c[cbase + r0 * n + q5] = c05
    if r0 < m and q6 < n:
        if acc:
            c[cbase + r0 * n + q6] = c[cbase + r0 * n + q6] + c06
        else:
            c[cbase + r0 * n + q6] = c06
    if r0 < m and q7 < n:
        if acc:
            c[cbase + r0 * n + q7] = c[cbase + r0 * n + q7] + c07
        else:
            c[cbase + r0 * n + q7] = c07
    if r1 < m and q0 < n:
        if acc:
            c[cbase + r1 * n + q0] = c[cbase + r1 * n + q0] + c10
        else:
            c[cbase + r1 * n + q0] = c10
    if r1 < m and q1 < n:
        if acc:
            c[cbase + r1 * n + q1] = c[cbase + r1 * n + q1] + c11
        else:
            c[cbase + r1 * n + q1] = c11
    if r1 < m and q2 < n:
        if acc:
            c[cbase + r1 * n + q2] = c[cbase + r1 * n + q2] + c12
        else:
            c[cbase + r1 * n + q2] = c12
    if r1 < m and q3 < n:
        if acc:
            c[cbase + r1 * n + q3] = c[cbase + r1 * n + q3] + c13
        else:
            c[cbase + r1 * n + q3] = c13
    if r1 < m and q4 < n:
        if acc:
            c[cbase + r1 * n + q4] = c[cbase + r1 * n + q4] + c14
        else:
            c[cbase + r1 * n + q4] = c14
    if r1 < m and q5 < n:
        if acc:
            c[cbase + r1 * n + q5] = c[cbase + r1 * n + q5] + c15
        else:
            c[cbase + r1 * n + q5] = c15
    if r1 < m and q6 < n:
        if acc:
            c[cbase + r1 * n + q6] = c[cbase + r1 * n + q6] + c16
        else:
            c[cbase + r1 * n + q6] = c16
    if r1 < m and q7 < n:
        if acc:
            c[cbase + r1 * n + q7] = c[cbase + r1 * n + q7] + c17
        else:
            c[cbase + r1 * n + q7] = c17

@kernel(WorkgroupSize[16, 16, 1])
def k_matmul_small(
    a: GpuBuffer[float32],
    b: GpuBuffer[float32],
    c: var GpuBuffer[float32],
    p: GpuBuffer[uint32],
    ta: Workgroup[float32, 256],
    tb: Workgroup[float32, 512],
    group_id: simd[int, 4],
    local_id: simd[int, 4],
):
    """k_matmul for a small product (up to 16 x 32 per block: a
    convolution's weight gradient, split along k): a workgroup computes a
    16 x 32 block of c, each invocation 1 x 2 elements of it 16 apart,
    through 16 x 16 tiles of op(a) and 16 x 32 tiles of op(b). Same
    parameters, split-K included.

    a: the left matrix (m x k, or k x m transposed).
    b: the right (k x n, or n x k transposed).
    c: the product.
    p: m, n, k, a transposed, b transposed, accumulate, the k chunk of
        a workgroup along z (split-K: its block of c at z m n), a's and
        b's batch strides, batched (1: workgroup z multiplies matrix z),
        unused, a's and b's row strides as stored.
    ta: op(a)'s tile, ta[kk * 16 + r].
    tb: op(b)'s tile, tb[kk * 32 + col].
    group_id: the workgroup (32-column block, 16-row block, k chunk).
    local_id: the invocation in its workgroup.
    """
    var m = int(p[0])
    var n = int(p[1])
    var k = int(p[2])
    var tra = p[3] == 1
    var trb = p[4] == 1
    var acc = p[5] == 1
    var chunk = int(p[6])
    # a batch (p[9] = 1): workgroup z multiplies matrix z of a and of b
    # (p[7] and p[8] elements apart; 0: one matrix for all) over the whole
    # of k, into its block of c
    var zb = group_id[2]
    var kbeg = 0 if p[9] == 1 else zb * chunk
    var abase = zb * int(p[7])
    var bbase = zb * int(p[8])
    # the operands' row strides as stored (p[11], p[12]): k or m, n or
    # k, or wider (a sequence\'s windows, rows apart by a stride)
    var lda = int(p[11])
    var ldb = int(p[12])
    var kend = min(k, kbeg + chunk)
    var cbase = group_id[2] * m * n
    var tx = local_id[0]
    var ty = local_id[1]
    var lin = ty * 16 + tx
    var row0 = group_id[1] * 16
    var col0 = group_id[0] * 32
    var c0: float32 = 0.0
    var c1: float32 = 0.0
    for t in range(kbeg / 16, (kend + 15) / 16):
        var k0 = t * 16
        # op(a)'s element (r, kk)
        var r = lin / 16
        var kk = lin % 16
        if tra:
            r = lin % 16
            kk = lin / 16
        var av: float32 = 0.0
        if row0 + r < m and k0 + kk < kend:
            if tra:
                av = a[abase + (k0 + kk) * lda + row0 + r]
            else:
                av = a[abase + (row0 + r) * lda + k0 + kk]
        ta[kk * 16 + r] = av
        for e in range(0, 2):
            var idx = lin + e * 256
            # op(b)'s element (kk, col)
            var kb = idx / 32
            var cb = idx % 32
            if trb:
                kb = idx % 16
                cb = idx / 16
            var bv: float32 = 0.0
            if k0 + kb < kend and col0 + cb < n:
                if trb:
                    bv = b[bbase + (col0 + cb) * ldb + k0 + kb]
                else:
                    bv = b[bbase + (k0 + kb) * ldb + col0 + cb]
            tb[kb * 32 + cb] = bv
        workgroup_barrier()
        for q in range(0, 16):
            var a0 = ta[q * 16 + ty]
            c0 = c0 + a0 * tb[q * 32 + tx]
            c1 = c1 + a0 * tb[q * 32 + tx + 16]
        workgroup_barrier()
    var r0 = row0 + ty
    var q0 = col0 + tx
    var q1 = col0 + tx + 16
    if r0 < m and q0 < n:
        if acc:
            c[cbase + r0 * n + q0] = c[cbase + r0 * n + q0] + c0
        else:
            c[cbase + r0 * n + q0] = c0
    if r0 < m and q1 < n:
        if acc:
            c[cbase + r0 * n + q1] = c[cbase + r0 * n + q1] + c1
        else:
            c[cbase + r0 * n + q1] = c1

@kernel(WorkgroupSize[64, 1, 1])
def k_log_softmax(
    z: GpuBuffer[float32],
    out: var GpuBuffer[float32],
    p: GpuBuffer[uint32],
    id: simd[int, 4],
):
    """The log-softmax of each row.

    z: the logits (rows x cols).
    out: the log-probabilities.
    p: rows, cols.
    id: the invocation (the row).
    """
    var r = id[0]
    var cols = int(p[1])
    if r < int(p[0]):
        var m = z[r * cols]
        for j in range(1, cols):
            m = max(m, z[r * cols + j])
        var s: float32 = 0.0
        for j in range(0, cols):
            s = s + exp(z[r * cols + j] - m)
        var lse = m + log(s)
        for j in range(0, cols):
            out[r * cols + j] = z[r * cols + j] - lse

@kernel(WorkgroupSize[64, 1, 1])
def k_nll(
    lp: GpuBuffer[float32],
    labels: GpuBuffer[float32],
    out: var GpuBuffer[float32],
    p: GpuBuffer[uint32],
    id: simd[int, 4],
):
    """Each row's negative log-likelihood of its label.

    lp: the log-probabilities (rows x cols).
    labels: the class of each row (exact in float32).
    out: the losses (rows).
    p: rows, cols.
    id: the invocation (the row).
    """
    var r = id[0]
    if r < int(p[0]):
        out[r] = -lp[r * int(p[1]) + int(labels[r])]

@kernel(WorkgroupSize[256, 1, 1])
def k_nll_back(
    lp: GpuBuffer[float32],
    labels: GpuBuffer[float32],
    g: GpuBuffer[float32],
    out: var GpuBuffer[float32],
    p: GpuBuffer[uint32],
    id: simd[int, 4],
):
    """The gradient of the mean cross-entropy with respect to the logits:
    (softmax - onehot) g / rows.

    lp: the log-probabilities (rows x cols).
    labels: the class of each row (exact in float32).
    g: the upstream gradient (one element).
    out: the gradient (rows x cols).
    p: rows x cols, the row width, rows, cols.
    id: the invocation.
    """
    var i = id[1] * int(p[1]) + id[0]
    if i < int(p[0]):
        var cols = int(p[3])
        var q = exp(lp[i])
        if i % cols == int(labels[i / cols]):
            q = q - 1.0
        out[i] = q * g[0] / float32(int(p[2]))

@kernel(WorkgroupSize[256, 1, 1])
def k_im2col(
    x: GpuBuffer[float32],
    cols: var GpuBuffer[float32],
    p: GpuBuffer[uint32],
    id: simd[int, 4],
):
    """The patches of a batch of images as the columns of a matrix:
    cols[(c kh + i) kw + j, (n ho + y) wo + x] = img[n, c, y s - pad + i,
    x s - pad + j] (0 outside). A 2-D grid: x the column, y the channel;
    an invocation writes its column's kh kw rows of the channel.

    x: the images (N x C x H x W).
    cols: the patches ((C kh kw) x (N ho wo)).
    p: the column count (N ho wo), the row count (C kh kw), C, H, W, kh,
        kw, stride, pad, ho, wo.
    id: the invocation (column, channel).
    """
    var t = id[0]
    var c = id[1]
    var width = int(p[0])
    if t < width and c < int(p[2]):
        var cc = int(p[2])
        var h = int(p[3])
        var w = int(p[4])
        var kh = int(p[5])
        var kw = int(p[6])
        var st = int(p[7])
        var pad = int(p[8])
        var ho = int(p[9])
        var wo = int(p[10])
        var ox = t % wo
        var tt = t / wo
        var oy = tt % ho
        var n = tt / ho
        var src = (n * cc + c) * h * w
        var q = c * kh * kw
        for i in range(0, kh):
            var iy = oy * st - pad + i
            for j in range(0, kw):
                var ix = ox * st - pad + j
                var v: float32 = 0.0
                if iy >= 0 and iy < h and ix >= 0 and ix < w:
                    v = x[src + iy * w + ix]
                cols[(q + i * kw + j) * width + t] = v

@kernel(WorkgroupSize[256, 1, 1])
def k_col2im(
    cols: GpuBuffer[float32],
    x: var GpuBuffer[float32],
    p: GpuBuffer[uint32],
    id: simd[int, 4],
):
    """The adjoint of k_im2col: each image element sums the patch entries
    that read it. A 3-D grid: x the element in its image plane, y the
    channel, z the image.

    cols: the patch gradients ((C kh kw) x (N ho wo)).
    x: the image gradients (N x C x H x W).
    p: N, C, H, W, kh, kw, stride, pad, ho, wo.
    id: the invocation (element, channel, image).
    """
    var h = int(p[2])
    var w = int(p[3])
    var e = id[0]
    if e < h * w:
        var c = id[1]
        var n = id[2]
        var cc = int(p[1])
        var kh = int(p[4])
        var kw = int(p[5])
        var st = int(p[6])
        var pad = int(p[7])
        var ho = int(p[8])
        var wo = int(p[9])
        var ix = e % w
        var iy = e / w
        var width = int(p[0]) * ho * wo
        var s: float32 = 0.0
        if st == 1:
            for i in range(0, kh):
                var ty = iy + pad - i
                if ty >= 0 and ty < ho:
                    for j in range(0, kw):
                        var tx = ix + pad - j
                        if tx >= 0 and tx < wo:
                            var q = (c * kh + i) * kw + j
                            s = s + cols[q * width + (n * ho + ty) * wo + tx]
        else:
            for i in range(0, kh):
                var ty = iy + pad - i
                if ty >= 0 and ty % st == 0 and ty / st < ho:
                    for j in range(0, kw):
                        var tx = ix + pad - j
                        if tx >= 0 and tx % st == 0 and tx / st < wo:
                            var q = (c * kh + i) * kw + j
                            s = s + cols[q * width + (n * ho + ty / st) * wo + tx / st]
        x[((n * cc + c) * h + iy) * w + ix] = s

@kernel(WorkgroupSize[256, 1, 1])
def k_permute(
    src: GpuBuffer[float32],
    dst: var GpuBuffer[float32],
    p: GpuBuffer[uint32],
    id: simd[int, 4],
):
    """From O x (N S) (a convolution's product) to N x O x S (its
    images), or back: the N x O x S element (n, o, s) is the O x (N S)
    element (o N + n) S + s. A 3-D grid: x the pixel, y o, z n.

    src: the source.
    dst: the destination.
    p: N, O, S, the direction (0: to N x O x S, 1: back).
    id: the invocation (pixel, o, n).
    """
    var ss = int(p[2])
    var s = id[0]
    if s < ss:
        var o = id[1]
        var n = id[2]
        var e = (n * int(p[1]) + o) * ss + s
        var f = (o * int(p[0]) + n) * ss + s
        if p[3] == 0:
            dst[e] = src[f]
        else:
            dst[f] = src[e]

@kernel(WorkgroupSize[256, 1, 1])
def k_images_bias(
    src: GpuBuffer[float32],
    bias: GpuBuffer[float32],
    dst: var GpuBuffer[float32],
    p: GpuBuffer[uint32],
    id: simd[int, 4],
):
    """A convolution's product O x (N S) as its images N x O x S plus the
    bias of each channel o (k_permute's direction 0, and the add). The
    grid is 3-D: x the pixel, y o, z n.

    src: the product.
    bias: the bias (O).
    dst: the images.
    p: N, O, S.
    id: the invocation (pixel, o, n).
    """
    var ss = int(p[2])
    var s = id[0]
    if s < ss:
        var o = id[1]
        var n = id[2]
        dst[(n * int(p[1]) + o) * ss + s] = src[(o * int(p[0]) + n) * ss + s] + bias[o]

@kernel(WorkgroupSize[256, 1, 1])
def k_maxpool(
    x: GpuBuffer[float32],
    out: var GpuBuffer[float32],
    arg: var GpuBuffer[float32],
    p: GpuBuffer[uint32],
    id: simd[int, 4],
):
    """Max pooling of N x C x H x W images: each output element the
    largest of its k x k window (the first, on a tie) and its position.

    x: the images.
    out: the maxima (N x C x ho x wo).
    arg: their positions in x (exact as float32 below 2^24).
    p: the output count, the row width, H, W, k, stride, ho, wo.
    id: the invocation.
    """
    var e = id[1] * int(p[1]) + id[0]
    if e < int(p[0]):
        var h = int(p[2])
        var w = int(p[3])
        var k = int(p[4])
        var st = int(p[5])
        var ho = int(p[6])
        var wo = int(p[7])
        var ox = e % wo
        var oy = (e / wo) % ho
        var base = (e / (wo * ho)) * h * w
        var best = base + oy * st * w + ox * st
        var m = x[best]
        for i in range(0, k):
            for j in range(0, k):
                var at = base + (oy * st + i) * w + ox * st + j
                if x[at] > m:
                    m = x[at]
                    best = at
        out[e] = m
        arg[e] = float32(best)

@kernel(WorkgroupSize[256, 1, 1])
def k_maxpool_back(
    g: GpuBuffer[float32],
    arg: GpuBuffer[float32],
    dx: var GpuBuffer[float32],
    p: GpuBuffer[uint32],
    id: simd[int, 4],
):
    """The gradient of max pooling: each image element sums the gradients
    of the windows whose maximum it is. Windows that tile the image
    (k = stride, H = ho k, W = wo k) take an invocation per window, which
    writes the window's k x k elements: the gradient at the maximum,
    0 elsewhere.

    g: the output gradients (N x C x ho x wo).
    arg: the maxima's positions.
    dx: the image gradients (N x C x H x W).
    p: the invocation count (image elements, or windows when tiled), the
        row width, H, W, k, stride, ho, wo, tiled (1).
    id: the invocation.
    """
    var e = id[1] * int(p[1]) + id[0]
    if e < int(p[0]) and p[8] == 1:
        var h = int(p[2])
        var w = int(p[3])
        var k = int(p[4])
        var ho = int(p[6])
        var wo = int(p[7])
        var ox = e % wo
        var t = e / wo
        var oy = t % ho
        var base = ((t / ho) * h + oy * k) * w + ox * k
        var at = int(arg[e])
        var gv = g[e]
        for i in range(0, k):
            for j in range(0, k):
                var pos = base + i * w + j
                dx[pos] = gv if pos == at else float32(0.0)
    elif e < int(p[0]):
        var h = int(p[2])
        var w = int(p[3])
        var k = int(p[4])
        var st = int(p[5])
        var ho = int(p[6])
        var wo = int(p[7])
        var ix = e % w
        var iy = (e / w) % h
        var nc = e / (w * h)
        var s: float32 = 0.0
        for i in range(0, k):
            var ty = iy - i
            if ty >= 0 and ty % st == 0 and ty / st < ho:
                for j in range(0, k):
                    var tx = ix - j
                    if tx >= 0 and tx % st == 0 and tx / st < wo:
                        var o = (nc * ho + ty / st) * wo + tx / st
                        if int(arg[o]) == e:
                            s = s + g[o]
        dx[e] = s

@kernel(WorkgroupSize[256, 1, 1])
def k_adam(
    w: var GpuBuffer[float32],
    mv: var GpuBuffer[float32],
    g: GpuBuffer[float32],
    n: int,
    width: int,
    step: float32,
    root_c2: float32,
    eps: float32,
    b1: float32,
    g1: float32,
    b2: float32,
    g2: float32,
    decay: float32,
    l2: float32,
    id: simd[int, 4],
):
    """One Adam (AdamW) update in place: d = g + l2 w; m = b1 m + (1 - b1)
    d; v = b2 v + (1 - b2) d^2; w = decay w - step m / (sqrt(v) / sqrt(c2)
    + eps).

    w: the parameter (n elements).
    mv: its first moments, then its second ones (2 n).
    g: its gradient.
    n: the element count.
    width: the grid's row width.
    step: lr / c1.
    root_c2: sqrt(c2).
    eps: the denominator's term.
    b1: the first moment's decay.
    g1: 1 - b1.
    b2: the second moment's decay.
    g2: 1 - b2.
    decay: the decay factor (AdamW: 1 - lr wd, else 1).
    l2: the L2 weight (Adam: wd, else 0).
    id: the invocation.
    """
    var e = id[1] * width + id[0]
    if e < n:
        var x = w[e]
        var d = g[e] + l2 * x
        var m = b1 * mv[e] + g1 * d
        var v = b2 * mv[n + e] + g2 * d * d
        mv[e] = m
        mv[n + e] = v
        w[e] = x * decay - step * m / (sqrt(v) / root_c2 + eps)

@kernel(WorkgroupSize[256, 1, 1])
def k_sgd(
    w: var GpuBuffer[float32],
    buf: var GpuBuffer[float32],
    g: GpuBuffer[float32],
    n: int,
    width: int,
    lr: float32,
    mu: float32,
    wd: float32,
    first: bool,
    nesterov: bool,
    id: simd[int, 4],
):
    """One SGD update in place (PyTorch's: momentum, weight decay,
    Nesterov): d = g + wd w; b = mu b + d (b = d on the first step);
    w -= lr b (Nesterov: lr (d + mu b)).

    w: the parameter.
    buf: its momentum buffer.
    g: its gradient.
    n: the element count.
    width: the grid's row width.
    lr: the learning rate.
    mu: the momentum.
    wd: the weight decay.
    first: the first step.
    nesterov: Nesterov momentum.
    id: the invocation.
    """
    var e = id[1] * width + id[0]
    if e < n:
        var d = g[e] + wd * w[e]
        if mu != 0.0:
            var v = d
            if not first:
                v = mu * buf[e] + d
            buf[e] = v
            if nesterov:
                d = d + mu * v
            else:
                d = v
        w[e] = w[e] - lr * d

@kernel(WorkgroupSize[256, 1, 1])
def k_gather(
    src: GpuBuffer[float32],
    idx: GpuBuffer[uint32],
    out: var GpuBuffer[float32],
    p: GpuBuffer[uint32],
    id: simd[int, 4],
):
    """Rows of a matrix by position (a batch out of a dataset kept on the
    GPU).

    src: the matrix (rows of `cols` elements).
    idx: the rows taken.
    out: them (len(idx) x cols).
    p: the element count, the row width, cols.
    id: the invocation.
    """
    var e = id[1] * int(p[1]) + id[0]
    if e < int(p[0]):
        var cols = int(p[2])
        out[e] = src[int(idx[e / cols]) * cols + e % cols]

@kernel(WorkgroupSize[256, 1, 1])
def k_embed(
    w: GpuBuffer[float32],
    idx: GpuBuffer[float32],
    out: var GpuBuffer[float32],
    p: GpuBuffer[uint32],
    id: simd[int, 4],
):
    """An embedding's rows by index: out[i, d] = w[idx[i], d] (0 for an
    index outside the table), an invocation per element.

    w: the table (rows x dim).
    idx: the indices (float32, exact below 2^24).
    out: the rows (len(idx) x dim).
    p: the element count (len(idx) dim), the row width, dim, the table's
        rows.
    id: the invocation.
    """
    var e = id[1] * int(p[1]) + id[0]
    if e < int(p[0]):
        var dim = int(p[2])
        var i = e / dim
        var d = e % dim
        var row = int(idx[i])
        var v: float32 = 0.0
        if row >= 0 and row < int(p[3]):
            v = w[row * dim + d]
        out[e] = v

@kernel(WorkgroupSize[64, 1, 1])
def k_embed_back(
    g: GpuBuffer[float32],
    idx: GpuBuffer[float32],
    dw: var GpuBuffer[float32],
    p: GpuBuffer[uint32],
    id: simd[int, 4],
):
    """The gradient of an embedding's table, by chunks of the indices:
    chunk z's table dw[z, r, d] sums g[i, d] over its indices i with
    idx[i] = r (the caller sums the chunks' tables). An invocation per
    column d and chunk clears its column, then adds its chunk's terms in

    g: the rows' gradients (len(idx) x dim).
    idx: the indices.
    dw: the chunks' tables (chunks x rows x dim).
    p: the index count, dim, the table's rows, the chunk's length.
    id: the invocation (d, chunk).
    order: no two invocations write one element (no atomics), and the
    sums are deterministic. [not a parameter]
    """
    var d = id[0]
    var z = id[1]
    var dim = int(p[1])
    if d < dim:
        var rows = int(p[2])
        var base = z * rows * dim
        for r in range(0, rows):
            dw[base + r * dim + d] = 0.0
        var lo = z * int(p[3])
        var hi = min(lo + int(p[3]), int(p[0]))
        for i in range(lo, hi):
            var row = int(idx[i])
            if row >= 0 and row < rows:
                dw[base + row * dim + d] = dw[base + row * dim + d] + g[i * dim + d]

@kernel(WorkgroupSize[64, 1, 1])
def k_argmax(
    z: GpuBuffer[float32],
    out: var GpuBuffer[float32],
    p: GpuBuffer[uint32],
    id: simd[int, 4],
):
    """The position of each row's largest element (the first, on a tie).

    z: the rows (rows x cols).
    out: the positions, row r's at the offset plus r.
    p: rows, cols, the offset.
    id: the invocation (the row).
    """
    var r = id[0]
    var cols = int(p[1])
    if r < int(p[0]):
        var best = 0
        for j in range(1, cols):
            if z[r * cols + j] > z[r * cols + best]:
                best = j
        out[int(p[2]) + r] = float32(best)

@kernel(WorkgroupSize[128, 1, 1])
def k_matmul_coop(
    a: GpuBuffer[float32],
    b: GpuBuffer[float32],
    c: var GpuBuffer[float32],
    p: GpuBuffer[uint32],
    sh: Workgroup[float32, 2368],
    group_id: simd[int, 4],
    local_id: simd[int, 4],
):
    """k_matmul on the GPU's matrix units (cooperative 8 x 8 matrices: Apple
    SIMD-group matrices, tensor cores): a workgroup of four SIMD groups
    (2 x 2) computes a 64 x 64 block of c, each SIMD group 32 x
    32 of it as 4 x 4 accumulators. A block inside c, when k is a
    multiple of 8, loads its fragments straight from a and b (coop_load,
    coop_load_t where transposed); else through 64 x 16 tiles of op(a)
    and 16 x 64 tiles of op(b) staged in workgroup memory (zeros past
    the edges). A block inside c is stored directly; an edge block goes
    through workgroup memory, 8 rows at a time. Same parameters as
    k_matmul, split-K included (accumulate unused).

    a: the left matrix (m x k, or k x m transposed).
    b: the right (k x n, or n x k transposed).
    c: the product.
    p: m, n, k, a transposed, b transposed, accumulate, the k chunk of
        a workgroup along z (split-K: its block of c at z m n), a's and
        b's batch strides, batched (1: workgroup z multiplies matrix z),
        direct (1: k a multiple of 8, the blocks inside c load their
        fragments from a and b), a's and b's row strides as stored.
    sh: op(a)'s tile at sh[r * 20 + kk], op(b)'s at sh[1280 + kk * 68 +
        col]; then a SIMD group's 8 x 32 rows of c at sh[g * 256 + rr *
        32 + cc].
    group_id: the workgroup (64-column block, 64-row block, k chunk).
    local_id: the invocation in its workgroup.
    """
    var m = int(p[0])
    var n = int(p[1])
    var k = int(p[2])
    var tra = p[3] == 1
    var trb = p[4] == 1
    var chunk = int(p[6])
    # a batch (p[9] = 1): workgroup z multiplies matrix z of a and of b
    # (p[7] and p[8] elements apart; 0: one matrix for all) over the whole
    # of k, into its block of c
    var zb = group_id[2]
    var kbeg = 0 if p[9] == 1 else zb * chunk
    var abase = zb * int(p[7])
    var bbase = zb * int(p[8])
    # the operands' row strides as stored (p[11], p[12]): k or m, n or
    # k, or wider (a sequence's windows, rows apart by a stride)
    var lda = int(p[11])
    var ldb = int(p[12])
    var kend = min(k, kbeg + chunk)
    var cbase = group_id[2] * m * n
    var lin = local_id[0]
    var g = lin / 32
    var sr = (g / 2) * 32
    var sc = (g % 2) * 32
    var row0 = group_id[1] * 64
    var col0 = group_id[0] * 64
    var c0_0: CoopMat[8, 8, float32, C] = coop_mat()
    var c0_1: CoopMat[8, 8, float32, C] = coop_mat()
    var c0_2: CoopMat[8, 8, float32, C] = coop_mat()
    var c0_3: CoopMat[8, 8, float32, C] = coop_mat()
    var c1_0: CoopMat[8, 8, float32, C] = coop_mat()
    var c1_1: CoopMat[8, 8, float32, C] = coop_mat()
    var c1_2: CoopMat[8, 8, float32, C] = coop_mat()
    var c1_3: CoopMat[8, 8, float32, C] = coop_mat()
    var c2_0: CoopMat[8, 8, float32, C] = coop_mat()
    var c2_1: CoopMat[8, 8, float32, C] = coop_mat()
    var c2_2: CoopMat[8, 8, float32, C] = coop_mat()
    var c2_3: CoopMat[8, 8, float32, C] = coop_mat()
    var c3_0: CoopMat[8, 8, float32, C] = coop_mat()
    var c3_1: CoopMat[8, 8, float32, C] = coop_mat()
    var c3_2: CoopMat[8, 8, float32, C] = coop_mat()
    var c3_3: CoopMat[8, 8, float32, C] = coop_mat()
    # the block inside c and k a multiple of 8: each SIMD group loads
    # its fragments from a and b (transposed where they are), no
    # workgroup memory, no barrier. Each path is a loop that runs no step
    # unless it applies: naga takes a matrix operation's control flow as
    # uniform only under conditions on the parameter words themselves,
    # while a loop's bounds may be anything
    var direct = 1 if p[10] == 1 and row0 + 64 <= m and col0 + 64 <= n else 0
    var ar = row0 + sr
    var bc = col0 + sc
    var d0 = kbeg / 8
    var d_tt = kend / 8 if direct == 1 and p[3] == 1 and p[4] == 1 else d0
    for t in range(d0, d_tt):
        var k0 = t * 8
        var a0: CoopMat[8, 8, float32, A] = coop_load_t(a, abase + k0 * lda + ar + 0, lda)
        var a1: CoopMat[8, 8, float32, A] = coop_load_t(a, abase + k0 * lda + ar + 8, lda)
        var a2: CoopMat[8, 8, float32, A] = coop_load_t(a, abase + k0 * lda + ar + 16, lda)
        var a3: CoopMat[8, 8, float32, A] = coop_load_t(a, abase + k0 * lda + ar + 24, lda)
        var b0: CoopMat[8, 8, float32, B] = coop_load_t(b, bbase + (bc + 0) * ldb + k0, ldb)
        var b1: CoopMat[8, 8, float32, B] = coop_load_t(b, bbase + (bc + 8) * ldb + k0, ldb)
        var b2: CoopMat[8, 8, float32, B] = coop_load_t(b, bbase + (bc + 16) * ldb + k0, ldb)
        var b3: CoopMat[8, 8, float32, B] = coop_load_t(b, bbase + (bc + 24) * ldb + k0, ldb)
        c0_0 = coop_mul_add(a0, b0, c0_0)
        c0_1 = coop_mul_add(a0, b1, c0_1)
        c0_2 = coop_mul_add(a0, b2, c0_2)
        c0_3 = coop_mul_add(a0, b3, c0_3)
        c1_0 = coop_mul_add(a1, b0, c1_0)
        c1_1 = coop_mul_add(a1, b1, c1_1)
        c1_2 = coop_mul_add(a1, b2, c1_2)
        c1_3 = coop_mul_add(a1, b3, c1_3)
        c2_0 = coop_mul_add(a2, b0, c2_0)
        c2_1 = coop_mul_add(a2, b1, c2_1)
        c2_2 = coop_mul_add(a2, b2, c2_2)
        c2_3 = coop_mul_add(a2, b3, c2_3)
        c3_0 = coop_mul_add(a3, b0, c3_0)
        c3_1 = coop_mul_add(a3, b1, c3_1)
        c3_2 = coop_mul_add(a3, b2, c3_2)
        c3_3 = coop_mul_add(a3, b3, c3_3)
    var d_tn = kend / 8 if direct == 1 and p[3] == 1 and p[4] == 0 else d0
    for t in range(d0, d_tn):
        var k0 = t * 8
        var a0: CoopMat[8, 8, float32, A] = coop_load_t(a, abase + k0 * lda + ar + 0, lda)
        var a1: CoopMat[8, 8, float32, A] = coop_load_t(a, abase + k0 * lda + ar + 8, lda)
        var a2: CoopMat[8, 8, float32, A] = coop_load_t(a, abase + k0 * lda + ar + 16, lda)
        var a3: CoopMat[8, 8, float32, A] = coop_load_t(a, abase + k0 * lda + ar + 24, lda)
        var b0: CoopMat[8, 8, float32, B] = coop_load(b, bbase + k0 * ldb + bc + 0, ldb)
        var b1: CoopMat[8, 8, float32, B] = coop_load(b, bbase + k0 * ldb + bc + 8, ldb)
        var b2: CoopMat[8, 8, float32, B] = coop_load(b, bbase + k0 * ldb + bc + 16, ldb)
        var b3: CoopMat[8, 8, float32, B] = coop_load(b, bbase + k0 * ldb + bc + 24, ldb)
        c0_0 = coop_mul_add(a0, b0, c0_0)
        c0_1 = coop_mul_add(a0, b1, c0_1)
        c0_2 = coop_mul_add(a0, b2, c0_2)
        c0_3 = coop_mul_add(a0, b3, c0_3)
        c1_0 = coop_mul_add(a1, b0, c1_0)
        c1_1 = coop_mul_add(a1, b1, c1_1)
        c1_2 = coop_mul_add(a1, b2, c1_2)
        c1_3 = coop_mul_add(a1, b3, c1_3)
        c2_0 = coop_mul_add(a2, b0, c2_0)
        c2_1 = coop_mul_add(a2, b1, c2_1)
        c2_2 = coop_mul_add(a2, b2, c2_2)
        c2_3 = coop_mul_add(a2, b3, c2_3)
        c3_0 = coop_mul_add(a3, b0, c3_0)
        c3_1 = coop_mul_add(a3, b1, c3_1)
        c3_2 = coop_mul_add(a3, b2, c3_2)
        c3_3 = coop_mul_add(a3, b3, c3_3)
    var d_nt = kend / 8 if direct == 1 and p[3] == 0 and p[4] == 1 else d0
    for t in range(d0, d_nt):
        var k0 = t * 8
        var a0: CoopMat[8, 8, float32, A] = coop_load(a, abase + (ar + 0) * lda + k0, lda)
        var a1: CoopMat[8, 8, float32, A] = coop_load(a, abase + (ar + 8) * lda + k0, lda)
        var a2: CoopMat[8, 8, float32, A] = coop_load(a, abase + (ar + 16) * lda + k0, lda)
        var a3: CoopMat[8, 8, float32, A] = coop_load(a, abase + (ar + 24) * lda + k0, lda)
        var b0: CoopMat[8, 8, float32, B] = coop_load_t(b, bbase + (bc + 0) * ldb + k0, ldb)
        var b1: CoopMat[8, 8, float32, B] = coop_load_t(b, bbase + (bc + 8) * ldb + k0, ldb)
        var b2: CoopMat[8, 8, float32, B] = coop_load_t(b, bbase + (bc + 16) * ldb + k0, ldb)
        var b3: CoopMat[8, 8, float32, B] = coop_load_t(b, bbase + (bc + 24) * ldb + k0, ldb)
        c0_0 = coop_mul_add(a0, b0, c0_0)
        c0_1 = coop_mul_add(a0, b1, c0_1)
        c0_2 = coop_mul_add(a0, b2, c0_2)
        c0_3 = coop_mul_add(a0, b3, c0_3)
        c1_0 = coop_mul_add(a1, b0, c1_0)
        c1_1 = coop_mul_add(a1, b1, c1_1)
        c1_2 = coop_mul_add(a1, b2, c1_2)
        c1_3 = coop_mul_add(a1, b3, c1_3)
        c2_0 = coop_mul_add(a2, b0, c2_0)
        c2_1 = coop_mul_add(a2, b1, c2_1)
        c2_2 = coop_mul_add(a2, b2, c2_2)
        c2_3 = coop_mul_add(a2, b3, c2_3)
        c3_0 = coop_mul_add(a3, b0, c3_0)
        c3_1 = coop_mul_add(a3, b1, c3_1)
        c3_2 = coop_mul_add(a3, b2, c3_2)
        c3_3 = coop_mul_add(a3, b3, c3_3)
    var d_nn = kend / 8 if direct == 1 and p[3] == 0 and p[4] == 0 else d0
    for t in range(d0, d_nn):
        var k0 = t * 8
        var a0: CoopMat[8, 8, float32, A] = coop_load(a, abase + (ar + 0) * lda + k0, lda)
        var a1: CoopMat[8, 8, float32, A] = coop_load(a, abase + (ar + 8) * lda + k0, lda)
        var a2: CoopMat[8, 8, float32, A] = coop_load(a, abase + (ar + 16) * lda + k0, lda)
        var a3: CoopMat[8, 8, float32, A] = coop_load(a, abase + (ar + 24) * lda + k0, lda)
        var b0: CoopMat[8, 8, float32, B] = coop_load(b, bbase + k0 * ldb + bc + 0, ldb)
        var b1: CoopMat[8, 8, float32, B] = coop_load(b, bbase + k0 * ldb + bc + 8, ldb)
        var b2: CoopMat[8, 8, float32, B] = coop_load(b, bbase + k0 * ldb + bc + 16, ldb)
        var b3: CoopMat[8, 8, float32, B] = coop_load(b, bbase + k0 * ldb + bc + 24, ldb)
        c0_0 = coop_mul_add(a0, b0, c0_0)
        c0_1 = coop_mul_add(a0, b1, c0_1)
        c0_2 = coop_mul_add(a0, b2, c0_2)
        c0_3 = coop_mul_add(a0, b3, c0_3)
        c1_0 = coop_mul_add(a1, b0, c1_0)
        c1_1 = coop_mul_add(a1, b1, c1_1)
        c1_2 = coop_mul_add(a1, b2, c1_2)
        c1_3 = coop_mul_add(a1, b3, c1_3)
        c2_0 = coop_mul_add(a2, b0, c2_0)
        c2_1 = coop_mul_add(a2, b1, c2_1)
        c2_2 = coop_mul_add(a2, b2, c2_2)
        c2_3 = coop_mul_add(a2, b3, c2_3)
        c3_0 = coop_mul_add(a3, b0, c3_0)
        c3_1 = coop_mul_add(a3, b1, c3_1)
        c3_2 = coop_mul_add(a3, b2, c3_2)
        c3_3 = coop_mul_add(a3, b3, c3_3)
    # else the staged path
    var s1 = kbeg / 16 if direct == 1 else (kend + 15) / 16
    for t in range(kbeg / 16, s1):
        var k0 = t * 16
        for e in range(0, 8):
            var idx = lin + e * 128
            # op(a)'s element (r, kk), read along a's rows
            var r = idx / 16
            var kk = idx % 16
            if tra:
                r = idx % 64
                kk = idx / 64
            var av: float32 = 0.0
            if row0 + r < m and k0 + kk < kend:
                if tra:
                    av = a[abase + (k0 + kk) * lda + row0 + r]
                else:
                    av = a[abase + (row0 + r) * lda + k0 + kk]
            sh[r * 20 + kk] = av
        for e in range(0, 8):
            var idx = lin + e * 128
            # op(b)'s element (kk, col)
            var col = idx % 64
            var kb = idx / 64
            if trb:
                col = idx / 16
                kb = idx % 16
            var bv: float32 = 0.0
            if col0 + col < n and k0 + kb < kend:
                if trb:
                    bv = b[bbase + (col0 + col) * ldb + k0 + kb]
                else:
                    bv = b[bbase + (k0 + kb) * ldb + col0 + col]
            sh[1280 + kb * 68 + col] = bv
        workgroup_barrier()
        for s in range(0, 2):
            var a0: CoopMat[8, 8, float32, A] = coop_load(sh, (sr + 0) * 20 + s * 8, 20)
            var a1: CoopMat[8, 8, float32, A] = coop_load(sh, (sr + 8) * 20 + s * 8, 20)
            var a2: CoopMat[8, 8, float32, A] = coop_load(sh, (sr + 16) * 20 + s * 8, 20)
            var a3: CoopMat[8, 8, float32, A] = coop_load(sh, (sr + 24) * 20 + s * 8, 20)
            var b0: CoopMat[8, 8, float32, B] = coop_load(sh, 1280 + s * 544 + sc + 0, 68)
            var b1: CoopMat[8, 8, float32, B] = coop_load(sh, 1280 + s * 544 + sc + 8, 68)
            var b2: CoopMat[8, 8, float32, B] = coop_load(sh, 1280 + s * 544 + sc + 16, 68)
            var b3: CoopMat[8, 8, float32, B] = coop_load(sh, 1280 + s * 544 + sc + 24, 68)
            c0_0 = coop_mul_add(a0, b0, c0_0)
            c0_1 = coop_mul_add(a0, b1, c0_1)
            c0_2 = coop_mul_add(a0, b2, c0_2)
            c0_3 = coop_mul_add(a0, b3, c0_3)
            c1_0 = coop_mul_add(a1, b0, c1_0)
            c1_1 = coop_mul_add(a1, b1, c1_1)
            c1_2 = coop_mul_add(a1, b2, c1_2)
            c1_3 = coop_mul_add(a1, b3, c1_3)
            c2_0 = coop_mul_add(a2, b0, c2_0)
            c2_1 = coop_mul_add(a2, b1, c2_1)
            c2_2 = coop_mul_add(a2, b2, c2_2)
            c2_3 = coop_mul_add(a2, b3, c2_3)
            c3_0 = coop_mul_add(a3, b0, c3_0)
            c3_1 = coop_mul_add(a3, b1, c3_1)
            c3_2 = coop_mul_add(a3, b2, c3_2)
            c3_3 = coop_mul_add(a3, b3, c3_3)
        workgroup_barrier()
    if row0 + 64 <= m and col0 + 64 <= n:
        var o = cbase + (row0 + sr) * n + col0 + sc
        coop_store(c, o + 0 * n + 0, n, c0_0)
        coop_store(c, o + 0 * n + 8, n, c0_1)
        coop_store(c, o + 0 * n + 16, n, c0_2)
        coop_store(c, o + 0 * n + 24, n, c0_3)
        coop_store(c, o + 8 * n + 0, n, c1_0)
        coop_store(c, o + 8 * n + 8, n, c1_1)
        coop_store(c, o + 8 * n + 16, n, c1_2)
        coop_store(c, o + 8 * n + 24, n, c1_3)
        coop_store(c, o + 16 * n + 0, n, c2_0)
        coop_store(c, o + 16 * n + 8, n, c2_1)
        coop_store(c, o + 16 * n + 16, n, c2_2)
        coop_store(c, o + 16 * n + 24, n, c2_3)
        coop_store(c, o + 24 * n + 0, n, c3_0)
        coop_store(c, o + 24 * n + 8, n, c3_1)
        coop_store(c, o + 24 * n + 16, n, c3_2)
        coop_store(c, o + 24 * n + 24, n, c3_3)
    else:
        # rows 0..7 of each SIMD group's block
        coop_store(sh, g * 256 + 0, 32, c0_0)
        coop_store(sh, g * 256 + 8, 32, c0_1)
        coop_store(sh, g * 256 + 16, 32, c0_2)
        coop_store(sh, g * 256 + 24, 32, c0_3)
        workgroup_barrier()
        for e in range(0, 8):
            var idx = lin + e * 128
            var q = idx / 256
            var row = row0 + (q / 2) * 32 + 0 + (idx % 256) / 32
            var col = col0 + (q % 2) * 32 + idx % 32
            if row < m and col < n:
                c[cbase + row * n + col] = sh[idx]
        workgroup_barrier()
        # rows 8..15 of each SIMD group's block
        coop_store(sh, g * 256 + 0, 32, c1_0)
        coop_store(sh, g * 256 + 8, 32, c1_1)
        coop_store(sh, g * 256 + 16, 32, c1_2)
        coop_store(sh, g * 256 + 24, 32, c1_3)
        workgroup_barrier()
        for e in range(0, 8):
            var idx = lin + e * 128
            var q = idx / 256
            var row = row0 + (q / 2) * 32 + 8 + (idx % 256) / 32
            var col = col0 + (q % 2) * 32 + idx % 32
            if row < m and col < n:
                c[cbase + row * n + col] = sh[idx]
        workgroup_barrier()
        # rows 16..23 of each SIMD group's block
        coop_store(sh, g * 256 + 0, 32, c2_0)
        coop_store(sh, g * 256 + 8, 32, c2_1)
        coop_store(sh, g * 256 + 16, 32, c2_2)
        coop_store(sh, g * 256 + 24, 32, c2_3)
        workgroup_barrier()
        for e in range(0, 8):
            var idx = lin + e * 128
            var q = idx / 256
            var row = row0 + (q / 2) * 32 + 16 + (idx % 256) / 32
            var col = col0 + (q % 2) * 32 + idx % 32
            if row < m and col < n:
                c[cbase + row * n + col] = sh[idx]
        workgroup_barrier()
        # rows 24..31 of each SIMD group's block
        coop_store(sh, g * 256 + 0, 32, c3_0)
        coop_store(sh, g * 256 + 8, 32, c3_1)
        coop_store(sh, g * 256 + 16, 32, c3_2)
        coop_store(sh, g * 256 + 24, 32, c3_3)
        workgroup_barrier()
        for e in range(0, 8):
            var idx = lin + e * 128
            var q = idx / 256
            var row = row0 + (q / 2) * 32 + 24 + (idx % 256) / 32
            var col = col0 + (q % 2) * 32 + idx % 32
            if row < m and col < n:
                c[cbase + row * n + col] = sh[idx]
        workgroup_barrier()

@kernel(WorkgroupSize[128, 1, 1])
def k_matmul_coop_wide(
    a: GpuBuffer[float32],
    b: GpuBuffer[float32],
    c: var GpuBuffer[float32],
    p: GpuBuffer[uint32],
    sh: Workgroup[float32, 2752],
    group_id: simd[int, 4],
    local_id: simd[int, 4],
):
    """k_matmul on the GPU's matrix units (cooperative 8 x 8 matrices: Apple
    SIMD-group matrices, tensor cores): a workgroup of four SIMD groups
    (1 x 4) computes a 32 x 128 block of c, each SIMD group 32 x
    32 of it as 4 x 4 accumulators. A block inside c, when k is a
    multiple of 8, loads its fragments straight from a and b (coop_load,
    coop_load_t where transposed); else through 32 x 16 tiles of op(a)
    and 16 x 128 tiles of op(b) staged in workgroup memory (zeros past
    the edges). A block inside c is stored directly; an edge block goes
    through workgroup memory, 8 rows at a time. Same parameters as
    k_matmul, split-K included (accumulate unused).

    a: the left matrix (m x k, or k x m transposed).
    b: the right (k x n, or n x k transposed).
    c: the product.
    p: m, n, k, a transposed, b transposed, accumulate, the k chunk of
        a workgroup along z (split-K: its block of c at z m n), a's and
        b's batch strides, batched (1: workgroup z multiplies matrix z),
        direct (1: k a multiple of 8, the blocks inside c load their
        fragments from a and b), a's and b's row strides as stored.
    sh: op(a)'s tile at sh[r * 20 + kk], op(b)'s at sh[640 + kk * 132 +
        col]; then a SIMD group's 8 x 32 rows of c at sh[g * 256 + rr *
        32 + cc].
    group_id: the workgroup (128-column block, 32-row block, k chunk).
    local_id: the invocation in its workgroup.
    """
    var m = int(p[0])
    var n = int(p[1])
    var k = int(p[2])
    var tra = p[3] == 1
    var trb = p[4] == 1
    var chunk = int(p[6])
    # a batch (p[9] = 1): workgroup z multiplies matrix z of a and of b
    # (p[7] and p[8] elements apart; 0: one matrix for all) over the whole
    # of k, into its block of c
    var zb = group_id[2]
    var kbeg = 0 if p[9] == 1 else zb * chunk
    var abase = zb * int(p[7])
    var bbase = zb * int(p[8])
    # the operands' row strides as stored (p[11], p[12]): k or m, n or
    # k, or wider (a sequence's windows, rows apart by a stride)
    var lda = int(p[11])
    var ldb = int(p[12])
    var kend = min(k, kbeg + chunk)
    var cbase = group_id[2] * m * n
    var lin = local_id[0]
    var g = lin / 32
    var sr = (g / 4) * 32
    var sc = (g % 4) * 32
    var row0 = group_id[1] * 32
    var col0 = group_id[0] * 128
    var c0_0: CoopMat[8, 8, float32, C] = coop_mat()
    var c0_1: CoopMat[8, 8, float32, C] = coop_mat()
    var c0_2: CoopMat[8, 8, float32, C] = coop_mat()
    var c0_3: CoopMat[8, 8, float32, C] = coop_mat()
    var c1_0: CoopMat[8, 8, float32, C] = coop_mat()
    var c1_1: CoopMat[8, 8, float32, C] = coop_mat()
    var c1_2: CoopMat[8, 8, float32, C] = coop_mat()
    var c1_3: CoopMat[8, 8, float32, C] = coop_mat()
    var c2_0: CoopMat[8, 8, float32, C] = coop_mat()
    var c2_1: CoopMat[8, 8, float32, C] = coop_mat()
    var c2_2: CoopMat[8, 8, float32, C] = coop_mat()
    var c2_3: CoopMat[8, 8, float32, C] = coop_mat()
    var c3_0: CoopMat[8, 8, float32, C] = coop_mat()
    var c3_1: CoopMat[8, 8, float32, C] = coop_mat()
    var c3_2: CoopMat[8, 8, float32, C] = coop_mat()
    var c3_3: CoopMat[8, 8, float32, C] = coop_mat()
    # the block inside c and k a multiple of 8: each SIMD group loads
    # its fragments from a and b (transposed where they are), no
    # workgroup memory, no barrier. Each path is a loop that runs no step
    # unless it applies: naga takes a matrix operation's control flow as
    # uniform only under conditions on the parameter words themselves,
    # while a loop's bounds may be anything
    var direct = 1 if p[10] == 1 and row0 + 32 <= m and col0 + 128 <= n else 0
    var ar = row0 + sr
    var bc = col0 + sc
    var d0 = kbeg / 8
    var d_tt = kend / 8 if direct == 1 and p[3] == 1 and p[4] == 1 else d0
    for t in range(d0, d_tt):
        var k0 = t * 8
        var a0: CoopMat[8, 8, float32, A] = coop_load_t(a, abase + k0 * lda + ar + 0, lda)
        var a1: CoopMat[8, 8, float32, A] = coop_load_t(a, abase + k0 * lda + ar + 8, lda)
        var a2: CoopMat[8, 8, float32, A] = coop_load_t(a, abase + k0 * lda + ar + 16, lda)
        var a3: CoopMat[8, 8, float32, A] = coop_load_t(a, abase + k0 * lda + ar + 24, lda)
        var b0: CoopMat[8, 8, float32, B] = coop_load_t(b, bbase + (bc + 0) * ldb + k0, ldb)
        var b1: CoopMat[8, 8, float32, B] = coop_load_t(b, bbase + (bc + 8) * ldb + k0, ldb)
        var b2: CoopMat[8, 8, float32, B] = coop_load_t(b, bbase + (bc + 16) * ldb + k0, ldb)
        var b3: CoopMat[8, 8, float32, B] = coop_load_t(b, bbase + (bc + 24) * ldb + k0, ldb)
        c0_0 = coop_mul_add(a0, b0, c0_0)
        c0_1 = coop_mul_add(a0, b1, c0_1)
        c0_2 = coop_mul_add(a0, b2, c0_2)
        c0_3 = coop_mul_add(a0, b3, c0_3)
        c1_0 = coop_mul_add(a1, b0, c1_0)
        c1_1 = coop_mul_add(a1, b1, c1_1)
        c1_2 = coop_mul_add(a1, b2, c1_2)
        c1_3 = coop_mul_add(a1, b3, c1_3)
        c2_0 = coop_mul_add(a2, b0, c2_0)
        c2_1 = coop_mul_add(a2, b1, c2_1)
        c2_2 = coop_mul_add(a2, b2, c2_2)
        c2_3 = coop_mul_add(a2, b3, c2_3)
        c3_0 = coop_mul_add(a3, b0, c3_0)
        c3_1 = coop_mul_add(a3, b1, c3_1)
        c3_2 = coop_mul_add(a3, b2, c3_2)
        c3_3 = coop_mul_add(a3, b3, c3_3)
    var d_tn = kend / 8 if direct == 1 and p[3] == 1 and p[4] == 0 else d0
    for t in range(d0, d_tn):
        var k0 = t * 8
        var a0: CoopMat[8, 8, float32, A] = coop_load_t(a, abase + k0 * lda + ar + 0, lda)
        var a1: CoopMat[8, 8, float32, A] = coop_load_t(a, abase + k0 * lda + ar + 8, lda)
        var a2: CoopMat[8, 8, float32, A] = coop_load_t(a, abase + k0 * lda + ar + 16, lda)
        var a3: CoopMat[8, 8, float32, A] = coop_load_t(a, abase + k0 * lda + ar + 24, lda)
        var b0: CoopMat[8, 8, float32, B] = coop_load(b, bbase + k0 * ldb + bc + 0, ldb)
        var b1: CoopMat[8, 8, float32, B] = coop_load(b, bbase + k0 * ldb + bc + 8, ldb)
        var b2: CoopMat[8, 8, float32, B] = coop_load(b, bbase + k0 * ldb + bc + 16, ldb)
        var b3: CoopMat[8, 8, float32, B] = coop_load(b, bbase + k0 * ldb + bc + 24, ldb)
        c0_0 = coop_mul_add(a0, b0, c0_0)
        c0_1 = coop_mul_add(a0, b1, c0_1)
        c0_2 = coop_mul_add(a0, b2, c0_2)
        c0_3 = coop_mul_add(a0, b3, c0_3)
        c1_0 = coop_mul_add(a1, b0, c1_0)
        c1_1 = coop_mul_add(a1, b1, c1_1)
        c1_2 = coop_mul_add(a1, b2, c1_2)
        c1_3 = coop_mul_add(a1, b3, c1_3)
        c2_0 = coop_mul_add(a2, b0, c2_0)
        c2_1 = coop_mul_add(a2, b1, c2_1)
        c2_2 = coop_mul_add(a2, b2, c2_2)
        c2_3 = coop_mul_add(a2, b3, c2_3)
        c3_0 = coop_mul_add(a3, b0, c3_0)
        c3_1 = coop_mul_add(a3, b1, c3_1)
        c3_2 = coop_mul_add(a3, b2, c3_2)
        c3_3 = coop_mul_add(a3, b3, c3_3)
    var d_nt = kend / 8 if direct == 1 and p[3] == 0 and p[4] == 1 else d0
    for t in range(d0, d_nt):
        var k0 = t * 8
        var a0: CoopMat[8, 8, float32, A] = coop_load(a, abase + (ar + 0) * lda + k0, lda)
        var a1: CoopMat[8, 8, float32, A] = coop_load(a, abase + (ar + 8) * lda + k0, lda)
        var a2: CoopMat[8, 8, float32, A] = coop_load(a, abase + (ar + 16) * lda + k0, lda)
        var a3: CoopMat[8, 8, float32, A] = coop_load(a, abase + (ar + 24) * lda + k0, lda)
        var b0: CoopMat[8, 8, float32, B] = coop_load_t(b, bbase + (bc + 0) * ldb + k0, ldb)
        var b1: CoopMat[8, 8, float32, B] = coop_load_t(b, bbase + (bc + 8) * ldb + k0, ldb)
        var b2: CoopMat[8, 8, float32, B] = coop_load_t(b, bbase + (bc + 16) * ldb + k0, ldb)
        var b3: CoopMat[8, 8, float32, B] = coop_load_t(b, bbase + (bc + 24) * ldb + k0, ldb)
        c0_0 = coop_mul_add(a0, b0, c0_0)
        c0_1 = coop_mul_add(a0, b1, c0_1)
        c0_2 = coop_mul_add(a0, b2, c0_2)
        c0_3 = coop_mul_add(a0, b3, c0_3)
        c1_0 = coop_mul_add(a1, b0, c1_0)
        c1_1 = coop_mul_add(a1, b1, c1_1)
        c1_2 = coop_mul_add(a1, b2, c1_2)
        c1_3 = coop_mul_add(a1, b3, c1_3)
        c2_0 = coop_mul_add(a2, b0, c2_0)
        c2_1 = coop_mul_add(a2, b1, c2_1)
        c2_2 = coop_mul_add(a2, b2, c2_2)
        c2_3 = coop_mul_add(a2, b3, c2_3)
        c3_0 = coop_mul_add(a3, b0, c3_0)
        c3_1 = coop_mul_add(a3, b1, c3_1)
        c3_2 = coop_mul_add(a3, b2, c3_2)
        c3_3 = coop_mul_add(a3, b3, c3_3)
    var d_nn = kend / 8 if direct == 1 and p[3] == 0 and p[4] == 0 else d0
    for t in range(d0, d_nn):
        var k0 = t * 8
        var a0: CoopMat[8, 8, float32, A] = coop_load(a, abase + (ar + 0) * lda + k0, lda)
        var a1: CoopMat[8, 8, float32, A] = coop_load(a, abase + (ar + 8) * lda + k0, lda)
        var a2: CoopMat[8, 8, float32, A] = coop_load(a, abase + (ar + 16) * lda + k0, lda)
        var a3: CoopMat[8, 8, float32, A] = coop_load(a, abase + (ar + 24) * lda + k0, lda)
        var b0: CoopMat[8, 8, float32, B] = coop_load(b, bbase + k0 * ldb + bc + 0, ldb)
        var b1: CoopMat[8, 8, float32, B] = coop_load(b, bbase + k0 * ldb + bc + 8, ldb)
        var b2: CoopMat[8, 8, float32, B] = coop_load(b, bbase + k0 * ldb + bc + 16, ldb)
        var b3: CoopMat[8, 8, float32, B] = coop_load(b, bbase + k0 * ldb + bc + 24, ldb)
        c0_0 = coop_mul_add(a0, b0, c0_0)
        c0_1 = coop_mul_add(a0, b1, c0_1)
        c0_2 = coop_mul_add(a0, b2, c0_2)
        c0_3 = coop_mul_add(a0, b3, c0_3)
        c1_0 = coop_mul_add(a1, b0, c1_0)
        c1_1 = coop_mul_add(a1, b1, c1_1)
        c1_2 = coop_mul_add(a1, b2, c1_2)
        c1_3 = coop_mul_add(a1, b3, c1_3)
        c2_0 = coop_mul_add(a2, b0, c2_0)
        c2_1 = coop_mul_add(a2, b1, c2_1)
        c2_2 = coop_mul_add(a2, b2, c2_2)
        c2_3 = coop_mul_add(a2, b3, c2_3)
        c3_0 = coop_mul_add(a3, b0, c3_0)
        c3_1 = coop_mul_add(a3, b1, c3_1)
        c3_2 = coop_mul_add(a3, b2, c3_2)
        c3_3 = coop_mul_add(a3, b3, c3_3)
    # else the staged path
    var s1 = kbeg / 16 if direct == 1 else (kend + 15) / 16
    for t in range(kbeg / 16, s1):
        var k0 = t * 16
        for e in range(0, 4):
            var idx = lin + e * 128
            # op(a)'s element (r, kk), read along a's rows
            var r = idx / 16
            var kk = idx % 16
            if tra:
                r = idx % 32
                kk = idx / 32
            var av: float32 = 0.0
            if row0 + r < m and k0 + kk < kend:
                if tra:
                    av = a[abase + (k0 + kk) * lda + row0 + r]
                else:
                    av = a[abase + (row0 + r) * lda + k0 + kk]
            sh[r * 20 + kk] = av
        for e in range(0, 16):
            var idx = lin + e * 128
            # op(b)'s element (kk, col)
            var col = idx % 128
            var kb = idx / 128
            if trb:
                col = idx / 16
                kb = idx % 16
            var bv: float32 = 0.0
            if col0 + col < n and k0 + kb < kend:
                if trb:
                    bv = b[bbase + (col0 + col) * ldb + k0 + kb]
                else:
                    bv = b[bbase + (k0 + kb) * ldb + col0 + col]
            sh[640 + kb * 132 + col] = bv
        workgroup_barrier()
        for s in range(0, 2):
            var a0: CoopMat[8, 8, float32, A] = coop_load(sh, (sr + 0) * 20 + s * 8, 20)
            var a1: CoopMat[8, 8, float32, A] = coop_load(sh, (sr + 8) * 20 + s * 8, 20)
            var a2: CoopMat[8, 8, float32, A] = coop_load(sh, (sr + 16) * 20 + s * 8, 20)
            var a3: CoopMat[8, 8, float32, A] = coop_load(sh, (sr + 24) * 20 + s * 8, 20)
            var b0: CoopMat[8, 8, float32, B] = coop_load(sh, 640 + s * 1056 + sc + 0, 132)
            var b1: CoopMat[8, 8, float32, B] = coop_load(sh, 640 + s * 1056 + sc + 8, 132)
            var b2: CoopMat[8, 8, float32, B] = coop_load(sh, 640 + s * 1056 + sc + 16, 132)
            var b3: CoopMat[8, 8, float32, B] = coop_load(sh, 640 + s * 1056 + sc + 24, 132)
            c0_0 = coop_mul_add(a0, b0, c0_0)
            c0_1 = coop_mul_add(a0, b1, c0_1)
            c0_2 = coop_mul_add(a0, b2, c0_2)
            c0_3 = coop_mul_add(a0, b3, c0_3)
            c1_0 = coop_mul_add(a1, b0, c1_0)
            c1_1 = coop_mul_add(a1, b1, c1_1)
            c1_2 = coop_mul_add(a1, b2, c1_2)
            c1_3 = coop_mul_add(a1, b3, c1_3)
            c2_0 = coop_mul_add(a2, b0, c2_0)
            c2_1 = coop_mul_add(a2, b1, c2_1)
            c2_2 = coop_mul_add(a2, b2, c2_2)
            c2_3 = coop_mul_add(a2, b3, c2_3)
            c3_0 = coop_mul_add(a3, b0, c3_0)
            c3_1 = coop_mul_add(a3, b1, c3_1)
            c3_2 = coop_mul_add(a3, b2, c3_2)
            c3_3 = coop_mul_add(a3, b3, c3_3)
        workgroup_barrier()
    if row0 + 32 <= m and col0 + 128 <= n:
        var o = cbase + (row0 + sr) * n + col0 + sc
        coop_store(c, o + 0 * n + 0, n, c0_0)
        coop_store(c, o + 0 * n + 8, n, c0_1)
        coop_store(c, o + 0 * n + 16, n, c0_2)
        coop_store(c, o + 0 * n + 24, n, c0_3)
        coop_store(c, o + 8 * n + 0, n, c1_0)
        coop_store(c, o + 8 * n + 8, n, c1_1)
        coop_store(c, o + 8 * n + 16, n, c1_2)
        coop_store(c, o + 8 * n + 24, n, c1_3)
        coop_store(c, o + 16 * n + 0, n, c2_0)
        coop_store(c, o + 16 * n + 8, n, c2_1)
        coop_store(c, o + 16 * n + 16, n, c2_2)
        coop_store(c, o + 16 * n + 24, n, c2_3)
        coop_store(c, o + 24 * n + 0, n, c3_0)
        coop_store(c, o + 24 * n + 8, n, c3_1)
        coop_store(c, o + 24 * n + 16, n, c3_2)
        coop_store(c, o + 24 * n + 24, n, c3_3)
    else:
        # rows 0..7 of each SIMD group's block
        coop_store(sh, g * 256 + 0, 32, c0_0)
        coop_store(sh, g * 256 + 8, 32, c0_1)
        coop_store(sh, g * 256 + 16, 32, c0_2)
        coop_store(sh, g * 256 + 24, 32, c0_3)
        workgroup_barrier()
        for e in range(0, 8):
            var idx = lin + e * 128
            var q = idx / 256
            var row = row0 + (q / 4) * 32 + 0 + (idx % 256) / 32
            var col = col0 + (q % 4) * 32 + idx % 32
            if row < m and col < n:
                c[cbase + row * n + col] = sh[idx]
        workgroup_barrier()
        # rows 8..15 of each SIMD group's block
        coop_store(sh, g * 256 + 0, 32, c1_0)
        coop_store(sh, g * 256 + 8, 32, c1_1)
        coop_store(sh, g * 256 + 16, 32, c1_2)
        coop_store(sh, g * 256 + 24, 32, c1_3)
        workgroup_barrier()
        for e in range(0, 8):
            var idx = lin + e * 128
            var q = idx / 256
            var row = row0 + (q / 4) * 32 + 8 + (idx % 256) / 32
            var col = col0 + (q % 4) * 32 + idx % 32
            if row < m and col < n:
                c[cbase + row * n + col] = sh[idx]
        workgroup_barrier()
        # rows 16..23 of each SIMD group's block
        coop_store(sh, g * 256 + 0, 32, c2_0)
        coop_store(sh, g * 256 + 8, 32, c2_1)
        coop_store(sh, g * 256 + 16, 32, c2_2)
        coop_store(sh, g * 256 + 24, 32, c2_3)
        workgroup_barrier()
        for e in range(0, 8):
            var idx = lin + e * 128
            var q = idx / 256
            var row = row0 + (q / 4) * 32 + 16 + (idx % 256) / 32
            var col = col0 + (q % 4) * 32 + idx % 32
            if row < m and col < n:
                c[cbase + row * n + col] = sh[idx]
        workgroup_barrier()
        # rows 24..31 of each SIMD group's block
        coop_store(sh, g * 256 + 0, 32, c3_0)
        coop_store(sh, g * 256 + 8, 32, c3_1)
        coop_store(sh, g * 256 + 16, 32, c3_2)
        coop_store(sh, g * 256 + 24, 32, c3_3)
        workgroup_barrier()
        for e in range(0, 8):
            var idx = lin + e * 128
            var q = idx / 256
            var row = row0 + (q / 4) * 32 + 24 + (idx % 256) / 32
            var col = col0 + (q % 4) * 32 + idx % 32
            if row < m and col < n:
                c[cbase + row * n + col] = sh[idx]
        workgroup_barrier()

@kernel(WorkgroupSize[128, 1, 1])
def k_matmul_coop_thin(
    a: GpuBuffer[float32],
    b: GpuBuffer[float32],
    c: var GpuBuffer[float32],
    p: GpuBuffer[uint32],
    sh: Workgroup[float32, 4480],
    group_id: simd[int, 4],
    local_id: simd[int, 4],
):
    """k_matmul on the GPU's matrix units (cooperative 8 x 8 matrices: Apple
    SIMD-group matrices, tensor cores): a workgroup of four SIMD groups
    (1 x 4) computes a 16 x 256 block of c, each SIMD group 16 x
    64 of it as 2 x 8 accumulators. A block inside c, when k is a
    multiple of 8, loads its fragments straight from a and b (coop_load,
    coop_load_t where transposed); else through 16 x 16 tiles of op(a)
    and 16 x 256 tiles of op(b) staged in workgroup memory (zeros past
    the edges). A block inside c is stored directly; an edge block goes
    through workgroup memory, 8 rows at a time. Same parameters as
    k_matmul, split-K included (accumulate unused).

    a: the left matrix (m x k, or k x m transposed).
    b: the right (k x n, or n x k transposed).
    c: the product.
    p: m, n, k, a transposed, b transposed, accumulate, the k chunk of
        a workgroup along z (split-K: its block of c at z m n), a's and
        b's batch strides, batched (1: workgroup z multiplies matrix z),
        direct (1: k a multiple of 8, the blocks inside c load their
        fragments from a and b), a's and b's row strides as stored.
    sh: op(a)'s tile at sh[r * 20 + kk], op(b)'s at sh[320 + kk * 260 +
        col]; then a SIMD group's 8 x 64 rows of c at sh[g * 512 + rr *
        64 + cc].
    group_id: the workgroup (256-column block, 16-row block, k chunk).
    local_id: the invocation in its workgroup.
    """
    var m = int(p[0])
    var n = int(p[1])
    var k = int(p[2])
    var tra = p[3] == 1
    var trb = p[4] == 1
    var chunk = int(p[6])
    # a batch (p[9] = 1): workgroup z multiplies matrix z of a and of b
    # (p[7] and p[8] elements apart; 0: one matrix for all) over the whole
    # of k, into its block of c
    var zb = group_id[2]
    var kbeg = 0 if p[9] == 1 else zb * chunk
    var abase = zb * int(p[7])
    var bbase = zb * int(p[8])
    # the operands' row strides as stored (p[11], p[12]): k or m, n or
    # k, or wider (a sequence's windows, rows apart by a stride)
    var lda = int(p[11])
    var ldb = int(p[12])
    var kend = min(k, kbeg + chunk)
    var cbase = group_id[2] * m * n
    var lin = local_id[0]
    var g = lin / 32
    var sr = (g / 4) * 16
    var sc = (g % 4) * 64
    var row0 = group_id[1] * 16
    var col0 = group_id[0] * 256
    var c0_0: CoopMat[8, 8, float32, C] = coop_mat()
    var c0_1: CoopMat[8, 8, float32, C] = coop_mat()
    var c0_2: CoopMat[8, 8, float32, C] = coop_mat()
    var c0_3: CoopMat[8, 8, float32, C] = coop_mat()
    var c0_4: CoopMat[8, 8, float32, C] = coop_mat()
    var c0_5: CoopMat[8, 8, float32, C] = coop_mat()
    var c0_6: CoopMat[8, 8, float32, C] = coop_mat()
    var c0_7: CoopMat[8, 8, float32, C] = coop_mat()
    var c1_0: CoopMat[8, 8, float32, C] = coop_mat()
    var c1_1: CoopMat[8, 8, float32, C] = coop_mat()
    var c1_2: CoopMat[8, 8, float32, C] = coop_mat()
    var c1_3: CoopMat[8, 8, float32, C] = coop_mat()
    var c1_4: CoopMat[8, 8, float32, C] = coop_mat()
    var c1_5: CoopMat[8, 8, float32, C] = coop_mat()
    var c1_6: CoopMat[8, 8, float32, C] = coop_mat()
    var c1_7: CoopMat[8, 8, float32, C] = coop_mat()
    # the block inside c and k a multiple of 8: each SIMD group loads
    # its fragments from a and b (transposed where they are), no
    # workgroup memory, no barrier. Each path is a loop that runs no step
    # unless it applies: naga takes a matrix operation's control flow as
    # uniform only under conditions on the parameter words themselves,
    # while a loop's bounds may be anything
    var direct = 1 if p[10] == 1 and row0 + 16 <= m and col0 + 256 <= n else 0
    var ar = row0 + sr
    var bc = col0 + sc
    var d0 = kbeg / 8
    var d_tt = kend / 8 if direct == 1 and p[3] == 1 and p[4] == 1 else d0
    for t in range(d0, d_tt):
        var k0 = t * 8
        var a0: CoopMat[8, 8, float32, A] = coop_load_t(a, abase + k0 * lda + ar + 0, lda)
        var a1: CoopMat[8, 8, float32, A] = coop_load_t(a, abase + k0 * lda + ar + 8, lda)
        var b0: CoopMat[8, 8, float32, B] = coop_load_t(b, bbase + (bc + 0) * ldb + k0, ldb)
        var b1: CoopMat[8, 8, float32, B] = coop_load_t(b, bbase + (bc + 8) * ldb + k0, ldb)
        var b2: CoopMat[8, 8, float32, B] = coop_load_t(b, bbase + (bc + 16) * ldb + k0, ldb)
        var b3: CoopMat[8, 8, float32, B] = coop_load_t(b, bbase + (bc + 24) * ldb + k0, ldb)
        var b4: CoopMat[8, 8, float32, B] = coop_load_t(b, bbase + (bc + 32) * ldb + k0, ldb)
        var b5: CoopMat[8, 8, float32, B] = coop_load_t(b, bbase + (bc + 40) * ldb + k0, ldb)
        var b6: CoopMat[8, 8, float32, B] = coop_load_t(b, bbase + (bc + 48) * ldb + k0, ldb)
        var b7: CoopMat[8, 8, float32, B] = coop_load_t(b, bbase + (bc + 56) * ldb + k0, ldb)
        c0_0 = coop_mul_add(a0, b0, c0_0)
        c0_1 = coop_mul_add(a0, b1, c0_1)
        c0_2 = coop_mul_add(a0, b2, c0_2)
        c0_3 = coop_mul_add(a0, b3, c0_3)
        c0_4 = coop_mul_add(a0, b4, c0_4)
        c0_5 = coop_mul_add(a0, b5, c0_5)
        c0_6 = coop_mul_add(a0, b6, c0_6)
        c0_7 = coop_mul_add(a0, b7, c0_7)
        c1_0 = coop_mul_add(a1, b0, c1_0)
        c1_1 = coop_mul_add(a1, b1, c1_1)
        c1_2 = coop_mul_add(a1, b2, c1_2)
        c1_3 = coop_mul_add(a1, b3, c1_3)
        c1_4 = coop_mul_add(a1, b4, c1_4)
        c1_5 = coop_mul_add(a1, b5, c1_5)
        c1_6 = coop_mul_add(a1, b6, c1_6)
        c1_7 = coop_mul_add(a1, b7, c1_7)
    var d_tn = kend / 8 if direct == 1 and p[3] == 1 and p[4] == 0 else d0
    for t in range(d0, d_tn):
        var k0 = t * 8
        var a0: CoopMat[8, 8, float32, A] = coop_load_t(a, abase + k0 * lda + ar + 0, lda)
        var a1: CoopMat[8, 8, float32, A] = coop_load_t(a, abase + k0 * lda + ar + 8, lda)
        var b0: CoopMat[8, 8, float32, B] = coop_load(b, bbase + k0 * ldb + bc + 0, ldb)
        var b1: CoopMat[8, 8, float32, B] = coop_load(b, bbase + k0 * ldb + bc + 8, ldb)
        var b2: CoopMat[8, 8, float32, B] = coop_load(b, bbase + k0 * ldb + bc + 16, ldb)
        var b3: CoopMat[8, 8, float32, B] = coop_load(b, bbase + k0 * ldb + bc + 24, ldb)
        var b4: CoopMat[8, 8, float32, B] = coop_load(b, bbase + k0 * ldb + bc + 32, ldb)
        var b5: CoopMat[8, 8, float32, B] = coop_load(b, bbase + k0 * ldb + bc + 40, ldb)
        var b6: CoopMat[8, 8, float32, B] = coop_load(b, bbase + k0 * ldb + bc + 48, ldb)
        var b7: CoopMat[8, 8, float32, B] = coop_load(b, bbase + k0 * ldb + bc + 56, ldb)
        c0_0 = coop_mul_add(a0, b0, c0_0)
        c0_1 = coop_mul_add(a0, b1, c0_1)
        c0_2 = coop_mul_add(a0, b2, c0_2)
        c0_3 = coop_mul_add(a0, b3, c0_3)
        c0_4 = coop_mul_add(a0, b4, c0_4)
        c0_5 = coop_mul_add(a0, b5, c0_5)
        c0_6 = coop_mul_add(a0, b6, c0_6)
        c0_7 = coop_mul_add(a0, b7, c0_7)
        c1_0 = coop_mul_add(a1, b0, c1_0)
        c1_1 = coop_mul_add(a1, b1, c1_1)
        c1_2 = coop_mul_add(a1, b2, c1_2)
        c1_3 = coop_mul_add(a1, b3, c1_3)
        c1_4 = coop_mul_add(a1, b4, c1_4)
        c1_5 = coop_mul_add(a1, b5, c1_5)
        c1_6 = coop_mul_add(a1, b6, c1_6)
        c1_7 = coop_mul_add(a1, b7, c1_7)
    var d_nt = kend / 8 if direct == 1 and p[3] == 0 and p[4] == 1 else d0
    for t in range(d0, d_nt):
        var k0 = t * 8
        var a0: CoopMat[8, 8, float32, A] = coop_load(a, abase + (ar + 0) * lda + k0, lda)
        var a1: CoopMat[8, 8, float32, A] = coop_load(a, abase + (ar + 8) * lda + k0, lda)
        var b0: CoopMat[8, 8, float32, B] = coop_load_t(b, bbase + (bc + 0) * ldb + k0, ldb)
        var b1: CoopMat[8, 8, float32, B] = coop_load_t(b, bbase + (bc + 8) * ldb + k0, ldb)
        var b2: CoopMat[8, 8, float32, B] = coop_load_t(b, bbase + (bc + 16) * ldb + k0, ldb)
        var b3: CoopMat[8, 8, float32, B] = coop_load_t(b, bbase + (bc + 24) * ldb + k0, ldb)
        var b4: CoopMat[8, 8, float32, B] = coop_load_t(b, bbase + (bc + 32) * ldb + k0, ldb)
        var b5: CoopMat[8, 8, float32, B] = coop_load_t(b, bbase + (bc + 40) * ldb + k0, ldb)
        var b6: CoopMat[8, 8, float32, B] = coop_load_t(b, bbase + (bc + 48) * ldb + k0, ldb)
        var b7: CoopMat[8, 8, float32, B] = coop_load_t(b, bbase + (bc + 56) * ldb + k0, ldb)
        c0_0 = coop_mul_add(a0, b0, c0_0)
        c0_1 = coop_mul_add(a0, b1, c0_1)
        c0_2 = coop_mul_add(a0, b2, c0_2)
        c0_3 = coop_mul_add(a0, b3, c0_3)
        c0_4 = coop_mul_add(a0, b4, c0_4)
        c0_5 = coop_mul_add(a0, b5, c0_5)
        c0_6 = coop_mul_add(a0, b6, c0_6)
        c0_7 = coop_mul_add(a0, b7, c0_7)
        c1_0 = coop_mul_add(a1, b0, c1_0)
        c1_1 = coop_mul_add(a1, b1, c1_1)
        c1_2 = coop_mul_add(a1, b2, c1_2)
        c1_3 = coop_mul_add(a1, b3, c1_3)
        c1_4 = coop_mul_add(a1, b4, c1_4)
        c1_5 = coop_mul_add(a1, b5, c1_5)
        c1_6 = coop_mul_add(a1, b6, c1_6)
        c1_7 = coop_mul_add(a1, b7, c1_7)
    var d_nn = kend / 8 if direct == 1 and p[3] == 0 and p[4] == 0 else d0
    for t in range(d0, d_nn):
        var k0 = t * 8
        var a0: CoopMat[8, 8, float32, A] = coop_load(a, abase + (ar + 0) * lda + k0, lda)
        var a1: CoopMat[8, 8, float32, A] = coop_load(a, abase + (ar + 8) * lda + k0, lda)
        var b0: CoopMat[8, 8, float32, B] = coop_load(b, bbase + k0 * ldb + bc + 0, ldb)
        var b1: CoopMat[8, 8, float32, B] = coop_load(b, bbase + k0 * ldb + bc + 8, ldb)
        var b2: CoopMat[8, 8, float32, B] = coop_load(b, bbase + k0 * ldb + bc + 16, ldb)
        var b3: CoopMat[8, 8, float32, B] = coop_load(b, bbase + k0 * ldb + bc + 24, ldb)
        var b4: CoopMat[8, 8, float32, B] = coop_load(b, bbase + k0 * ldb + bc + 32, ldb)
        var b5: CoopMat[8, 8, float32, B] = coop_load(b, bbase + k0 * ldb + bc + 40, ldb)
        var b6: CoopMat[8, 8, float32, B] = coop_load(b, bbase + k0 * ldb + bc + 48, ldb)
        var b7: CoopMat[8, 8, float32, B] = coop_load(b, bbase + k0 * ldb + bc + 56, ldb)
        c0_0 = coop_mul_add(a0, b0, c0_0)
        c0_1 = coop_mul_add(a0, b1, c0_1)
        c0_2 = coop_mul_add(a0, b2, c0_2)
        c0_3 = coop_mul_add(a0, b3, c0_3)
        c0_4 = coop_mul_add(a0, b4, c0_4)
        c0_5 = coop_mul_add(a0, b5, c0_5)
        c0_6 = coop_mul_add(a0, b6, c0_6)
        c0_7 = coop_mul_add(a0, b7, c0_7)
        c1_0 = coop_mul_add(a1, b0, c1_0)
        c1_1 = coop_mul_add(a1, b1, c1_1)
        c1_2 = coop_mul_add(a1, b2, c1_2)
        c1_3 = coop_mul_add(a1, b3, c1_3)
        c1_4 = coop_mul_add(a1, b4, c1_4)
        c1_5 = coop_mul_add(a1, b5, c1_5)
        c1_6 = coop_mul_add(a1, b6, c1_6)
        c1_7 = coop_mul_add(a1, b7, c1_7)
    # else the staged path
    var s1 = kbeg / 16 if direct == 1 else (kend + 15) / 16
    for t in range(kbeg / 16, s1):
        var k0 = t * 16
        for e in range(0, 2):
            var idx = lin + e * 128
            # op(a)'s element (r, kk), read along a's rows
            var r = idx / 16
            var kk = idx % 16
            if tra:
                r = idx % 16
                kk = idx / 16
            var av: float32 = 0.0
            if row0 + r < m and k0 + kk < kend:
                if tra:
                    av = a[abase + (k0 + kk) * lda + row0 + r]
                else:
                    av = a[abase + (row0 + r) * lda + k0 + kk]
            sh[r * 20 + kk] = av
        for e in range(0, 32):
            var idx = lin + e * 128
            # op(b)'s element (kk, col)
            var col = idx % 256
            var kb = idx / 256
            if trb:
                col = idx / 16
                kb = idx % 16
            var bv: float32 = 0.0
            if col0 + col < n and k0 + kb < kend:
                if trb:
                    bv = b[bbase + (col0 + col) * ldb + k0 + kb]
                else:
                    bv = b[bbase + (k0 + kb) * ldb + col0 + col]
            sh[320 + kb * 260 + col] = bv
        workgroup_barrier()
        for s in range(0, 2):
            var a0: CoopMat[8, 8, float32, A] = coop_load(sh, (sr + 0) * 20 + s * 8, 20)
            var a1: CoopMat[8, 8, float32, A] = coop_load(sh, (sr + 8) * 20 + s * 8, 20)
            var b0: CoopMat[8, 8, float32, B] = coop_load(sh, 320 + s * 2080 + sc + 0, 260)
            var b1: CoopMat[8, 8, float32, B] = coop_load(sh, 320 + s * 2080 + sc + 8, 260)
            var b2: CoopMat[8, 8, float32, B] = coop_load(sh, 320 + s * 2080 + sc + 16, 260)
            var b3: CoopMat[8, 8, float32, B] = coop_load(sh, 320 + s * 2080 + sc + 24, 260)
            var b4: CoopMat[8, 8, float32, B] = coop_load(sh, 320 + s * 2080 + sc + 32, 260)
            var b5: CoopMat[8, 8, float32, B] = coop_load(sh, 320 + s * 2080 + sc + 40, 260)
            var b6: CoopMat[8, 8, float32, B] = coop_load(sh, 320 + s * 2080 + sc + 48, 260)
            var b7: CoopMat[8, 8, float32, B] = coop_load(sh, 320 + s * 2080 + sc + 56, 260)
            c0_0 = coop_mul_add(a0, b0, c0_0)
            c0_1 = coop_mul_add(a0, b1, c0_1)
            c0_2 = coop_mul_add(a0, b2, c0_2)
            c0_3 = coop_mul_add(a0, b3, c0_3)
            c0_4 = coop_mul_add(a0, b4, c0_4)
            c0_5 = coop_mul_add(a0, b5, c0_5)
            c0_6 = coop_mul_add(a0, b6, c0_6)
            c0_7 = coop_mul_add(a0, b7, c0_7)
            c1_0 = coop_mul_add(a1, b0, c1_0)
            c1_1 = coop_mul_add(a1, b1, c1_1)
            c1_2 = coop_mul_add(a1, b2, c1_2)
            c1_3 = coop_mul_add(a1, b3, c1_3)
            c1_4 = coop_mul_add(a1, b4, c1_4)
            c1_5 = coop_mul_add(a1, b5, c1_5)
            c1_6 = coop_mul_add(a1, b6, c1_6)
            c1_7 = coop_mul_add(a1, b7, c1_7)
        workgroup_barrier()
    if row0 + 16 <= m and col0 + 256 <= n:
        var o = cbase + (row0 + sr) * n + col0 + sc
        coop_store(c, o + 0 * n + 0, n, c0_0)
        coop_store(c, o + 0 * n + 8, n, c0_1)
        coop_store(c, o + 0 * n + 16, n, c0_2)
        coop_store(c, o + 0 * n + 24, n, c0_3)
        coop_store(c, o + 0 * n + 32, n, c0_4)
        coop_store(c, o + 0 * n + 40, n, c0_5)
        coop_store(c, o + 0 * n + 48, n, c0_6)
        coop_store(c, o + 0 * n + 56, n, c0_7)
        coop_store(c, o + 8 * n + 0, n, c1_0)
        coop_store(c, o + 8 * n + 8, n, c1_1)
        coop_store(c, o + 8 * n + 16, n, c1_2)
        coop_store(c, o + 8 * n + 24, n, c1_3)
        coop_store(c, o + 8 * n + 32, n, c1_4)
        coop_store(c, o + 8 * n + 40, n, c1_5)
        coop_store(c, o + 8 * n + 48, n, c1_6)
        coop_store(c, o + 8 * n + 56, n, c1_7)
    else:
        # rows 0..7 of each SIMD group's block
        coop_store(sh, g * 512 + 0, 64, c0_0)
        coop_store(sh, g * 512 + 8, 64, c0_1)
        coop_store(sh, g * 512 + 16, 64, c0_2)
        coop_store(sh, g * 512 + 24, 64, c0_3)
        coop_store(sh, g * 512 + 32, 64, c0_4)
        coop_store(sh, g * 512 + 40, 64, c0_5)
        coop_store(sh, g * 512 + 48, 64, c0_6)
        coop_store(sh, g * 512 + 56, 64, c0_7)
        workgroup_barrier()
        for e in range(0, 16):
            var idx = lin + e * 128
            var q = idx / 512
            var row = row0 + (q / 4) * 16 + 0 + (idx % 512) / 64
            var col = col0 + (q % 4) * 64 + idx % 64
            if row < m and col < n:
                c[cbase + row * n + col] = sh[idx]
        workgroup_barrier()
        # rows 8..15 of each SIMD group's block
        coop_store(sh, g * 512 + 0, 64, c1_0)
        coop_store(sh, g * 512 + 8, 64, c1_1)
        coop_store(sh, g * 512 + 16, 64, c1_2)
        coop_store(sh, g * 512 + 24, 64, c1_3)
        coop_store(sh, g * 512 + 32, 64, c1_4)
        coop_store(sh, g * 512 + 40, 64, c1_5)
        coop_store(sh, g * 512 + 48, 64, c1_6)
        coop_store(sh, g * 512 + 56, 64, c1_7)
        workgroup_barrier()
        for e in range(0, 16):
            var idx = lin + e * 128
            var q = idx / 512
            var row = row0 + (q / 4) * 16 + 8 + (idx % 512) / 64
            var col = col0 + (q % 4) * 64 + idx % 64
            if row < m and col < n:
                c[cbase + row * n + col] = sh[idx]
        workgroup_barrier()

@kernel(WorkgroupSize[128, 1, 1])
def k_matmul_coop_small(
    a: GpuBuffer[float32],
    b: GpuBuffer[float32],
    c: var GpuBuffer[float32],
    p: GpuBuffer[uint32],
    sh: Workgroup[float32, 896],
    group_id: simd[int, 4],
    local_id: simd[int, 4],
):
    """k_matmul on the GPU's matrix units (cooperative 8 x 8 matrices: Apple
    SIMD-group matrices, tensor cores): a workgroup of four SIMD groups
    (2 x 2) computes a 16 x 32 block of c, each SIMD group 8 x
    16 of it as 1 x 2 accumulators. A block inside c, when k is a
    multiple of 8, loads its fragments straight from a and b (coop_load,
    coop_load_t where transposed); else through 16 x 16 tiles of op(a)
    and 16 x 32 tiles of op(b) staged in workgroup memory (zeros past
    the edges). A block inside c is stored directly; an edge block goes
    through workgroup memory, 8 rows at a time. Same parameters as
    k_matmul, split-K included (accumulate unused).

    a: the left matrix (m x k, or k x m transposed).
    b: the right (k x n, or n x k transposed).
    c: the product.
    p: m, n, k, a transposed, b transposed, accumulate, the k chunk of
        a workgroup along z (split-K: its block of c at z m n), a's and
        b's batch strides, batched (1: workgroup z multiplies matrix z),
        direct (1: k a multiple of 8, the blocks inside c load their
        fragments from a and b), a's and b's row strides as stored.
    sh: op(a)'s tile at sh[r * 20 + kk], op(b)'s at sh[320 + kk * 36 +
        col]; then a SIMD group's 8 x 16 rows of c at sh[g * 128 + rr *
        16 + cc].
    group_id: the workgroup (32-column block, 16-row block, k chunk).
    local_id: the invocation in its workgroup.
    """
    var m = int(p[0])
    var n = int(p[1])
    var k = int(p[2])
    var tra = p[3] == 1
    var trb = p[4] == 1
    var chunk = int(p[6])
    # a batch (p[9] = 1): workgroup z multiplies matrix z of a and of b
    # (p[7] and p[8] elements apart; 0: one matrix for all) over the whole
    # of k, into its block of c
    var zb = group_id[2]
    var kbeg = 0 if p[9] == 1 else zb * chunk
    var abase = zb * int(p[7])
    var bbase = zb * int(p[8])
    # the operands' row strides as stored (p[11], p[12]): k or m, n or
    # k, or wider (a sequence's windows, rows apart by a stride)
    var lda = int(p[11])
    var ldb = int(p[12])
    var kend = min(k, kbeg + chunk)
    var cbase = group_id[2] * m * n
    var lin = local_id[0]
    var g = lin / 32
    var sr = (g / 2) * 8
    var sc = (g % 2) * 16
    var row0 = group_id[1] * 16
    var col0 = group_id[0] * 32
    var c0_0: CoopMat[8, 8, float32, C] = coop_mat()
    var c0_1: CoopMat[8, 8, float32, C] = coop_mat()
    # the block inside c and k a multiple of 8: each SIMD group loads
    # its fragments from a and b (transposed where they are), no
    # workgroup memory, no barrier. Each path is a loop that runs no step
    # unless it applies: naga takes a matrix operation's control flow as
    # uniform only under conditions on the parameter words themselves,
    # while a loop's bounds may be anything
    var direct = 1 if p[10] == 1 and row0 + 16 <= m and col0 + 32 <= n else 0
    var ar = row0 + sr
    var bc = col0 + sc
    var d0 = kbeg / 8
    var d_tt = kend / 8 if direct == 1 and p[3] == 1 and p[4] == 1 else d0
    for t in range(d0, d_tt):
        var k0 = t * 8
        var a0: CoopMat[8, 8, float32, A] = coop_load_t(a, abase + k0 * lda + ar + 0, lda)
        var b0: CoopMat[8, 8, float32, B] = coop_load_t(b, bbase + (bc + 0) * ldb + k0, ldb)
        var b1: CoopMat[8, 8, float32, B] = coop_load_t(b, bbase + (bc + 8) * ldb + k0, ldb)
        c0_0 = coop_mul_add(a0, b0, c0_0)
        c0_1 = coop_mul_add(a0, b1, c0_1)
    var d_tn = kend / 8 if direct == 1 and p[3] == 1 and p[4] == 0 else d0
    for t in range(d0, d_tn):
        var k0 = t * 8
        var a0: CoopMat[8, 8, float32, A] = coop_load_t(a, abase + k0 * lda + ar + 0, lda)
        var b0: CoopMat[8, 8, float32, B] = coop_load(b, bbase + k0 * ldb + bc + 0, ldb)
        var b1: CoopMat[8, 8, float32, B] = coop_load(b, bbase + k0 * ldb + bc + 8, ldb)
        c0_0 = coop_mul_add(a0, b0, c0_0)
        c0_1 = coop_mul_add(a0, b1, c0_1)
    var d_nt = kend / 8 if direct == 1 and p[3] == 0 and p[4] == 1 else d0
    for t in range(d0, d_nt):
        var k0 = t * 8
        var a0: CoopMat[8, 8, float32, A] = coop_load(a, abase + (ar + 0) * lda + k0, lda)
        var b0: CoopMat[8, 8, float32, B] = coop_load_t(b, bbase + (bc + 0) * ldb + k0, ldb)
        var b1: CoopMat[8, 8, float32, B] = coop_load_t(b, bbase + (bc + 8) * ldb + k0, ldb)
        c0_0 = coop_mul_add(a0, b0, c0_0)
        c0_1 = coop_mul_add(a0, b1, c0_1)
    var d_nn = kend / 8 if direct == 1 and p[3] == 0 and p[4] == 0 else d0
    for t in range(d0, d_nn):
        var k0 = t * 8
        var a0: CoopMat[8, 8, float32, A] = coop_load(a, abase + (ar + 0) * lda + k0, lda)
        var b0: CoopMat[8, 8, float32, B] = coop_load(b, bbase + k0 * ldb + bc + 0, ldb)
        var b1: CoopMat[8, 8, float32, B] = coop_load(b, bbase + k0 * ldb + bc + 8, ldb)
        c0_0 = coop_mul_add(a0, b0, c0_0)
        c0_1 = coop_mul_add(a0, b1, c0_1)
    # else the staged path
    var s1 = kbeg / 16 if direct == 1 else (kend + 15) / 16
    for t in range(kbeg / 16, s1):
        var k0 = t * 16
        for e in range(0, 2):
            var idx = lin + e * 128
            # op(a)'s element (r, kk), read along a's rows
            var r = idx / 16
            var kk = idx % 16
            if tra:
                r = idx % 16
                kk = idx / 16
            var av: float32 = 0.0
            if row0 + r < m and k0 + kk < kend:
                if tra:
                    av = a[abase + (k0 + kk) * lda + row0 + r]
                else:
                    av = a[abase + (row0 + r) * lda + k0 + kk]
            sh[r * 20 + kk] = av
        for e in range(0, 4):
            var idx = lin + e * 128
            # op(b)'s element (kk, col)
            var col = idx % 32
            var kb = idx / 32
            if trb:
                col = idx / 16
                kb = idx % 16
            var bv: float32 = 0.0
            if col0 + col < n and k0 + kb < kend:
                if trb:
                    bv = b[bbase + (col0 + col) * ldb + k0 + kb]
                else:
                    bv = b[bbase + (k0 + kb) * ldb + col0 + col]
            sh[320 + kb * 36 + col] = bv
        workgroup_barrier()
        for s in range(0, 2):
            var a0: CoopMat[8, 8, float32, A] = coop_load(sh, (sr + 0) * 20 + s * 8, 20)
            var b0: CoopMat[8, 8, float32, B] = coop_load(sh, 320 + s * 288 + sc + 0, 36)
            var b1: CoopMat[8, 8, float32, B] = coop_load(sh, 320 + s * 288 + sc + 8, 36)
            c0_0 = coop_mul_add(a0, b0, c0_0)
            c0_1 = coop_mul_add(a0, b1, c0_1)
        workgroup_barrier()
    if row0 + 16 <= m and col0 + 32 <= n:
        var o = cbase + (row0 + sr) * n + col0 + sc
        coop_store(c, o + 0 * n + 0, n, c0_0)
        coop_store(c, o + 0 * n + 8, n, c0_1)
    else:
        # rows 0..7 of each SIMD group's block
        coop_store(sh, g * 128 + 0, 16, c0_0)
        coop_store(sh, g * 128 + 8, 16, c0_1)
        workgroup_barrier()
        for e in range(0, 4):
            var idx = lin + e * 128
            var q = idx / 128
            var row = row0 + (q / 2) * 8 + 0 + (idx % 128) / 16
            var col = col0 + (q % 2) * 16 + idx % 16
            if row < m and col < n:
                c[cbase + row * n + col] = sh[idx]
        workgroup_barrier()

@kernel(WorkgroupSize[256, 1, 1])
def k_softmax(
    z: GpuBuffer[float32],
    out: var GpuBuffer[float32],
    p: GpuBuffer[uint32],
    part: Workgroup[float32, 256],
    group_id: simd[int, 4],
    local_id: simd[int, 4],
):
    """The softmax of each row (attention's: many short rows). A workgroup
    takes 8 rows, 32 invocations each: the maximum, then the sum of the
    exponentials, reduced in workgroup memory.

    z: the logits (rows x cols).
    out: the probabilities.
    p: rows, cols, the workgroups along x.
    part: the partial maxima, then sums.
    group_id: the workgroup (8 rows).
    local_id: the invocation (row in the group: lane / 32).
    """
    var lane = local_id[0]
    var r = (group_id[1] * int(p[2]) + group_id[0]) * 8 + lane / 32
    var j0 = lane % 32
    var cols = int(p[1])
    var live = r < int(p[0])
    var base = r * cols
    var m: float32 = -3.0e38
    if live:
        var j = j0
        while j < cols:
            m = max(m, z[base + j])
            j = j + 32
    part[lane] = m
    workgroup_barrier()
    var w = 16
    while w > 0:
        if j0 < w:
            part[lane] = max(part[lane], part[lane + w])
        workgroup_barrier()
        w = w / 2
    var mx = part[lane - j0]
    workgroup_barrier()
    var s: float32 = 0.0
    if live:
        var j = j0
        while j < cols:
            s = s + exp(z[base + j] - mx)
            j = j + 32
    part[lane] = s
    workgroup_barrier()
    w = 16
    while w > 0:
        if j0 < w:
            part[lane] = part[lane] + part[lane + w]
        workgroup_barrier()
        w = w / 2
    var tot = part[lane - j0]
    if live:
        var j = j0
        while j < cols:
            out[base + j] = exp(z[base + j] - mx) / tot
            j = j + 32

@kernel(WorkgroupSize[256, 1, 1])
def k_softmax_back(
    y: GpuBuffer[float32],
    g: GpuBuffer[float32],
    out: var GpuBuffer[float32],
    p: GpuBuffer[uint32],
    part: Workgroup[float32, 256],
    group_id: simd[int, 4],
    local_id: simd[int, 4],
):
    """The gradient of each row's softmax: y (g - sum(g y)). A workgroup
    takes 8 rows, 32 invocations each (k_softmax's layout).

    y: the softmax (rows x cols).
    g: the upstream gradient.
    out: the gradient of the logits.
    p: rows, cols, the workgroups along x.
    part: the partial sums.
    group_id: the workgroup (8 rows).
    local_id: the invocation.
    """
    var lane = local_id[0]
    var r = (group_id[1] * int(p[2]) + group_id[0]) * 8 + lane / 32
    var j0 = lane % 32
    var cols = int(p[1])
    var live = r < int(p[0])
    var base = r * cols
    var s: float32 = 0.0
    if live:
        var j = j0
        while j < cols:
            s = s + g[base + j] * y[base + j]
            j = j + 32
    part[lane] = s
    workgroup_barrier()
    var w = 16
    while w > 0:
        if j0 < w:
            part[lane] = part[lane] + part[lane + w]
        workgroup_barrier()
        w = w / 2
    var tot = part[lane - j0]
    if live:
        var j = j0
        while j < cols:
            out[base + j] = y[base + j] * (g[base + j] - tot)
            j = j + 32

@kernel(WorkgroupSize[256, 1, 1])
def k_permute4(
    src: GpuBuffer[float32],
    dst: var GpuBuffer[float32],
    p: GpuBuffer[uint32],
    id: simd[int, 4],
):
    """A 4-D tensor's dimensions reordered: dst's element (i0, i1, i2, i3)
    is src's at i0 s0 + i1 s1 + i2 s2 + i3 s3, s the strides of src's
    dimensions in dst's order.

    src: the tensor.
    dst: the permuted tensor.
    p: n, the row width, dst's last three extents, the strides s (4).
    id: the invocation.
    """
    var i = id[1] * int(p[1]) + id[0]
    if i < int(p[0]):
        var e1 = int(p[2])
        var e2 = int(p[3])
        var e3 = int(p[4])
        var i3 = i % e3
        var r = i / e3
        var i2 = r % e2
        r = r / e2
        var i1 = r % e1
        var i0 = r / e1
        dst[i] = src[i0 * int(p[5]) + i1 * int(p[6]) + i2 * int(p[7]) + i3 * int(p[8])]

@kernel(WorkgroupSize[256, 1, 1])
def k_layernorm(
    x: GpuBuffer[float32],
    gamma: GpuBuffer[float32],
    beta: GpuBuffer[float32],
    y: var GpuBuffer[float32],
    xhat: var GpuBuffer[float32],
    inv: var GpuBuffer[float32],
    p: GpuBuffer[uint32],
    part: Workgroup[float32, 256],
    group_id: simd[int, 4],
    local_id: simd[int, 4],
):
    """Layer normalization of each row: xhat = (x - mean) / sqrt(var +
    eps) (the biased variance), y = xhat gamma + beta. A workgroup takes
    8 rows, 32 invocations each: their partial sums reduced in workgroup
    memory.

    x: the rows (rows x d).
    gamma: the scale (d).
    beta: the shift (d).
    y: the result.
    xhat: the normalized rows.
    inv: each row's 1 / sqrt(var + eps).
    p: rows, d, eps's bits, the workgroups along x.
    part: the partial sums.
    group_id: the workgroup (8 rows).
    local_id: the invocation (row in the group: lane / 32).
    """
    var lane = local_id[0]
    var r = (group_id[1] * int(p[3]) + group_id[0]) * 8 + lane / 32
    var j0 = lane % 32
    var d = int(p[1])
    var live = r < int(p[0])
    var base = r * d
    var s: float32 = 0.0
    if live:
        var j = j0
        while j < d:
            s = s + x[base + j]
            j = j + 32
    part[lane] = s
    workgroup_barrier()
    var w = 16
    while w > 0:
        if j0 < w:
            part[lane] = part[lane] + part[lane + w]
        workgroup_barrier()
        w = w / 2
    var mean = part[lane - j0] / float32(d)
    workgroup_barrier()
    var v: float32 = 0.0
    if live:
        var j = j0
        while j < d:
            var e = x[base + j] - mean
            v = v + e * e
            j = j + 32
    part[lane] = v
    workgroup_barrier()
    w = 16
    while w > 0:
        if j0 < w:
            part[lane] = part[lane] + part[lane + w]
        workgroup_barrier()
        w = w / 2
    var iv = 1.0 / sqrt(part[lane - j0] / float32(d) + f32_from_bits(p[2]))
    if live:
        if j0 == 0:
            inv[r] = iv
        var j = j0
        while j < d:
            var h = (x[base + j] - mean) * iv
            xhat[base + j] = h
            y[base + j] = h * gamma[j] + beta[j]
            j = j + 32

@kernel(WorkgroupSize[256, 1, 1])
def k_layernorm_back(
    g: GpuBuffer[float32],
    xhat: GpuBuffer[float32],
    inv: GpuBuffer[float32],
    gamma: GpuBuffer[float32],
    dx: var GpuBuffer[float32],
    p: GpuBuffer[uint32],
    part: Workgroup[float32, 512],
    group_id: simd[int, 4],
    local_id: simd[int, 4],
):
    """The gradient of layer normalization with respect to x: with h = g
    gamma, dx = inv (h - mean(h) - xhat mean(h xhat)). A workgroup takes 8
    rows, 32 invocations each (k_layernorm's layout).

    g: the upstream gradient (rows x d).
    xhat: the normalized rows.
    inv: each row's 1 / sqrt(var + eps).
    gamma: the scale (d).
    dx: the gradient.
    p: rows, d, the workgroups along x.
    part: the partial sums of h and of h xhat.
    group_id: the workgroup (8 rows).
    local_id: the invocation.
    """
    var lane = local_id[0]
    var r = (group_id[1] * int(p[2]) + group_id[0]) * 8 + lane / 32
    var j0 = lane % 32
    var d = int(p[1])
    var live = r < int(p[0])
    var base = r * d
    var a: float32 = 0.0
    var b: float32 = 0.0
    if live:
        var j = j0
        while j < d:
            var h = g[base + j] * gamma[j]
            a = a + h
            b = b + h * xhat[base + j]
            j = j + 32
    part[lane] = a
    part[256 + lane] = b
    workgroup_barrier()
    var w = 16
    while w > 0:
        if j0 < w:
            part[lane] = part[lane] + part[lane + w]
            part[256 + lane] = part[256 + lane] + part[256 + lane + w]
        workgroup_barrier()
        w = w / 2
    if live:
        var ma = part[lane - j0] / float32(d)
        var mb = part[256 + lane - j0] / float32(d)
        var iv = inv[r]
        var j = j0
        while j < d:
            dx[base + j] = iv * (g[base + j] * gamma[j] - ma - xhat[base + j] * mb)
            j = j + 32

@kernel(WorkgroupSize[256, 1, 1])
def k_unfold(
    x: GpuBuffer[float32],
    cols: var GpuBuffer[float32],
    p: GpuBuffer[uint32],
    id: simd[int, 4],
):
    """The windows of a batch of sequences, channels last, as the rows of
    a matrix: cols[(b lo + o) (K C) + j C + c] = x[b, o stride - pad + j,
    c] (0 outside): a window is a run of the sequence. A grid of x the
    element of a sequence's windows (o, j C + c), z the sequence: two
    divisions per element.

    x: the sequences (B x L x C).
    cols: the windows ((B Lo) x (C K)).
    p: L, C, K, stride, pad, Lo.
    id: the invocation (element, -, sequence).
    """
    var ll = int(p[0])
    var cc = int(p[1])
    var kk = int(p[2])
    var lo = int(p[5])
    var ck = cc * kk
    var e = id[0]
    if e < lo * ck:
        var b = id[2]
        var o = e / ck
        var col = e - o * ck
        var j = col / cc
        var c = col - j * cc
        var pos = o * int(p[3]) - int(p[4]) + j
        var v: float32 = 0.0
        if pos >= 0 and pos < ll:
            v = x[(b * ll + pos) * cc + c]
        cols[b * lo * ck + e] = v

@kernel(WorkgroupSize[256, 1, 1])
def k_fold(
    cols: GpuBuffer[float32],
    x: var GpuBuffer[float32],
    p: GpuBuffer[uint32],
    id: simd[int, 4],
):
    """The adjoint of k_unfold: each sequence element sums the window
    entries that read it. A grid of x the element of a sequence (l, c), z
    the sequence.

    cols: the windows' gradients ((B Lo) x (C K)).
    x: the sequences' gradients (B x L x C).
    p: L, C, K, stride, pad, Lo.
    id: the invocation (element, -, sequence).
    """
    var ll = int(p[0])
    var cc = int(p[1])
    var e = id[0]
    if e < ll * cc:
        var kk = int(p[2])
        var st = int(p[3])
        var pad = int(p[4])
        var lo = int(p[5])
        var b = id[2]
        var l = e / cc
        var c = e - l * cc
        var base = b * lo * cc * kk + c
        var s: float32 = 0.0
        if st == 1:
            for j in range(0, kk):
                var q = l + pad - j
                if q >= 0 and q < lo:
                    s = s + cols[base + q * cc * kk + j * cc]
        else:
            for j in range(0, kk):
                var q = l + pad - j
                if q >= 0 and q % st == 0 and q / st < lo:
                    s = s + cols[base + (q / st) * cc * kk + j * cc]
        x[b * ll * cc + e] = s

@kernel(WorkgroupSize[256, 1, 1])
def k_sum_small(
    t: GpuBuffer[float32],
    out: var GpuBuffer[float32],
    p: GpuBuffer[uint32],
    id: simd[int, 4],
):
    """k_sum_to for few terms per output (a mean over a sequence's
    positions): an invocation per output element, its terms summed in
    order.

    t: the tensor, of the full shape.
    out: the sums, of the kept shape.
    p: the output count, the row width, the full shape (4 extents), the
        kept flags (4: 1 where the output keeps the dimension).
    id: the invocation.
    """
    var o = id[1] * int(p[1]) + id[0]
    if o < int(p[0]):
        var f1 = int(p[3])
        var f2 = int(p[4])
        var f3 = int(p[5])
        var o0 = int(p[2]) if p[6] == 1 else 1
        var o1 = f1 if p[7] == 1 else 1
        var o2 = f2 if p[8] == 1 else 1
        var o3 = f3 if p[9] == 1 else 1
        var j3 = o % o3
        var q = o / o3
        var j2 = q % o2
        q = q / o2
        var j1 = q % o1
        var j0 = q / o1
        var s: float32 = 0.0
        for a0 in range(0, int(p[2]) / o0):
            for a1 in range(0, f1 / o1):
                for a2 in range(0, f2 / o2):
                    var base = (((j0 + a0) * f1 + j1 + a1) * f2 + j2 + a2) * f3 + j3
                    for a3 in range(0, f3 / o3):
                        s = s + t[base + a3]
        out[o] = s

@kernel(WorkgroupSize[256, 1, 1])
def k_pad_seq(
    x: GpuBuffer[float32],
    out: var GpuBuffer[float32],
    p: GpuBuffer[uint32],
    id: simd[int, 4],
):
    """Sequences, channels last, with pad zero positions added at each
    end. A grid of x the element of a padded sequence, z the sequence.

    x: the sequences (B x L x C).
    out: the padded ones (B x (L + 2 pad) x C).
    p: L, C, pad.
    id: the invocation (element, -, sequence).
    """
    var ll = int(p[0])
    var cc = int(p[1])
    var pad = int(p[2])
    var e = id[0]
    var lp = ll + 2 * pad
    if e < lp * cc:
        var b = id[2]
        var t = e / cc - pad
        var v: float32 = 0.0
        if t >= 0 and t < ll:
            v = x[(b * ll + t) * cc + e - (t + pad) * cc]
        out[b * lp * cc + e] = v

@kernel
def gelu_u(v: float32) -> float32:
    """GELU's tanh argument, held to [-15, 15] (k_bias_act and
    k_bias_act_grad).

    v: the value.
    returns: sqrt(2 / pi) (v + 0.044715 v^3), clamped.
    """
    return min(max(0.7978845608 * (v + 0.044715 * v * v * v), -15.0), 15.0)

@kernel(WorkgroupSize[256, 1, 1])
def k_bias_act(
    y: GpuBuffer[float32],
    bias: GpuBuffer[float32],
    out: var GpuBuffer[float32],
    p: GpuBuffer[uint32],
    id: simd[int, 4],
):
    """A bias along the last dimension, then an activation, in one pass:
    out = act(y + bias[i mod n]).

    y: the values (rows x n).
    bias: the bias (n).
    out: the result.
    p: the element count, the row width, n, the activation (0 none, 1
        GELU's tanh form).
    id: the invocation.
    """
    var i = id[1] * int(p[1]) + id[0]
    if i < int(p[0]):
        var v = y[i] + bias[i % int(p[2])]
        if p[3] == 1:
            v = 0.5 * v * (1.0 + tanh(gelu_u(v)))
        out[i] = v

@kernel(WorkgroupSize[256, 1, 1])
def k_bias_act_grad(
    g: GpuBuffer[float32],
    y: GpuBuffer[float32],
    bias: GpuBuffer[float32],
    out: var GpuBuffer[float32],
    p: GpuBuffer[uint32],
    id: simd[int, 4],
):
    """The gradient through k_bias_act's GELU: g gelu'(y + bias[i mod n]).

    g: the upstream gradient.
    y: the values before the bias.
    bias: the bias (n).
    out: the gradient of y + bias.
    p: the element count, the row width, n.
    id: the invocation.
    """
    var i = id[1] * int(p[1]) + id[0]
    if i < int(p[0]):
        var v = y[i] + bias[i % int(p[2])]
        var t = tanh(gelu_u(v))
        var du = 0.7978845608 * (1.0 + 0.134145 * v * v)
        out[i] = g[i] * (0.5 * (1.0 + t) + 0.5 * v * (1.0 - t * t) * du)

# the kernels, by position in Gpu.kernels
K_BINARY = 0
K_UNARY = 1
K_GRAD = 2
K_SUM_TO = 3
K_MATMUL = 4
K_LOG_SOFTMAX = 5
K_NLL = 6
K_NLL_BACK = 7
K_IM2COL = 8
K_COL2IM = 9
K_PERMUTE = 10
K_MAXPOOL = 11
K_MAXPOOL_BACK = 12
K_ADAM = 13
K_SGD = 14
K_GATHER = 15
K_ARGMAX = 16
K_MATMUL_WIDE = 17
K_MATMUL_SMALL = 18
K_SUM_PARTS = 19
K_MATMUL_COOP = 20
K_MATMUL_COOP_WIDE = 21
K_MATMUL_COOP_THIN = 22
K_MATMUL_COOP_SMALL = 23
K_IMAGES_BIAS = 24
K_EMBED = 25
K_EMBED_BACK = 26
K_SOFTMAX_BACK = 27
K_PERMUTE4 = 28
K_LAYERNORM = 29
K_LAYERNORM_BACK = 30
K_UNFOLD = 31
K_FOLD = 32
K_SUM_SMALL = 33
K_PAD_SEQ = 34
K_BIAS_ACT = 35
K_BIAS_ACT_GRAD = 36
K_SOFTMAX = 37

# ------------------------------------------------------------------ context

class Gpu:
    """The device, its kernels, its buffers and the batch being recorded.

    dev: the device.
    batch: the commands recorded since the last submit.
    kernels: the compiled kernels (K_ order).
    bufs: the float32 buffers, by handle.
    sizes: each buffer's element count.
    used: whether the buffer is taken (by a kept tensor or this step).
    kept: whether it outlives the step.
    ubufs: the uint32 buffers (labels, positions), by handle.
    usizes: their element counts.
    uused: whether taken.
    ukept: whether kept.
    pending: commands recorded and not yet submitted.
    coop: the device has cooperative 8 x 8 float32 matrices
        (K_MATMUL_COOP; else that slot holds k_matmul).
    """
    dev: Device
    batch: GpuBatch
    kernels: list[Kernel]
    bufs: list[GpuBuffer[float32]] = []
    sizes: list[int] = []
    used: list[bool] = []
    kept: list[bool] = []
    ubufs: list[GpuBuffer[uint32]] = []
    usizes: list[int] = []
    uused: list[bool] = []
    ukept: list[bool] = []
    pending: bool = false
    coop: bool = false

    def alloc(var self, n: int, keep: bool) -> int:
        """A float32 buffer of n elements (contents undefined): a free one
        of that size from the pool, else a new one.

        n: the element count.
        keep: whether it outlives the step.
        returns: its handle.
        """
        var m = max(n, 1)
        for h in range(self.bufs.len()):
            if not self.used[h] and self.sizes[h] == m:
                self.used[h] = true
                self.kept[h] = keep
                return h
        try:
            var b: GpuBuffer[float32] = gpu_buffer(self.dev, m)
            self.bufs.append(move b)
        except GpuError as e:
            panic("RuntimeError: GPU allocation of " + str(m) + " floats: " + e.message())
        self.sizes.append(m)
        self.used.append(true)
        self.kept.append(keep)
        return self.bufs.len() - 1

    def ualloc(var self, n: int, keep: bool) -> int:
        """A uint32 buffer of n elements, as alloc.

        n: the element count.
        keep: whether it outlives the step.
        returns: its handle.
        """
        var m = max(n, 1)
        for h in range(self.ubufs.len()):
            if not self.uused[h] and self.usizes[h] == m:
                self.uused[h] = true
                self.ukept[h] = keep
                return h
        try:
            var b: GpuBuffer[uint32] = gpu_buffer(self.dev, m)
            self.ubufs.append(move b)
        except GpuError as e:
            panic("RuntimeError: GPU allocation of " + str(m) + " words: " + e.message())
        self.usizes.append(m)
        self.uused.append(true)
        self.ukept.append(keep)
        return self.ubufs.len() - 1

    def run(var self, k: int, args: list[GpuArg], words: list[uint32], x: int, y: int):
        """Record a dispatch.

        k: the kernel (K_ position).
        args: its buffers, in parameter order.
        words: its parameter words.
        x: the workgroups along x.
        y: the workgroups along y.
        """
        self.run3(k, args, words, x, y, 1)

    def run3(var self, k: int, args: list[GpuArg], words: list[uint32], x: int, y: int, z: int):
        """Record a dispatch over a 3-D grid of workgroups.

        k: the kernel (K_ position).
        args: its buffers, in parameter order.
        words: its parameter words.
        x: the workgroups along x.
        y: the workgroups along y.
        z: the workgroups along z.
        """
        try:
            self.batch.run(self.kernels[k], args, words, x, y, z)
        except GpuError as e:
            panic("RuntimeError: GPU dispatch: " + e.message())
        self.pending = true

    def flush(var self):
        """Run what was recorded and wait for it."""
        if self.pending:
            try:
                self.batch.submit()
            except GpuError as e:
                panic("RuntimeError: GPU submit: " + e.message())
            self.pending = false

    def write(var self, h: int, data: ndarray[float32, 1]):
        """Fill a float32 buffer from the CPU. The write lands before the
        recorded work runs: the buffer is one no recorded command uses (a
        new one, or a kept one written between steps).

        h: the buffer.
        data: its elements (the buffer's size).
        """
        try:
            self.bufs[h].write_array(data)
        except GpuError as e:
            panic("RuntimeError: GPU write: " + e.message())

    def uwrite(var self, h: int, data: list[uint32]):
        """Fill a uint32 buffer from the CPU, as write.

        h: the buffer.
        data: its elements (the buffer's size).
        """
        try:
            self.ubufs[h].write(data)
        except GpuError as e:
            panic("RuntimeError: GPU write: " + e.message())

    def read(var self, h: int) -> ndarray[float32, 1]:
        """A float32 buffer's elements, once the recorded work has run.

        h: the buffer.
        returns: them.
        """
        self.flush()
        try:
            return self.bufs[h].read_array()
        except GpuError as e:
            panic("RuntimeError: GPU read: " + e.message())
        return ndarray(1, float32(0.0))

    def uread(var self, h: int) -> list[uint32]:
        """A uint32 buffer's elements, once the recorded work has run.

        h: the buffer.
        returns: them.
        """
        self.flush()
        try:
            return self.ubufs[h].read()
        except GpuError as e:
            panic("RuntimeError: GPU read: " + e.message())
        return []

    def commit(var self):
        """Queue the recorded work without waiting for it (the GPU runs it
        in order; a read waits)."""
        if self.pending:
            try:
                self.batch.commit()
            except GpuError as e:
                panic("RuntimeError: GPU commit: " + e.message())
            self.pending = false

    def end_step(var self):
        """Queue the recorded work and return the step's buffers to the
        pool: the next step's kernels, queued after this step's, may
        reuse them."""
        self.commit()
        for h in range(self.bufs.len()):
            if not self.kept[h]:
                self.used[h] = false
        for h in range(self.ubufs.len()):
            if not self.ukept[h]:
                self.uused[h] = false

# the process's context: empty until use_gpu()
var GPU: list[Gpu] = []

# whether matrix products take the matrix units when the device has them
# (a switch for the tests and benchmarks: [false] runs the plain kernels)
var USE_COOP: list[bool] = [true]

def coop_on() -> bool:
    """Do matrix products take the matrix units?

    returns: the device has them and USE_COOP allows them.
    """
    return GPU[0].coop and USE_COOP[0]

def use_gpu() -> str throws GpuError:
    """Open the default GPU (once per process) and compile the kernels.

    returns: the adapter's description.
    throws GpuError: no adapter, or a kernel the driver rejects.
    """
    if GPU.len() == 0:
        var dev = gpu()
        var ks: list[Kernel] = []
        ks.append(kernel(dev, k_binary__wgsl(), "k_binary"))
        ks.append(kernel(dev, k_unary__wgsl(), "k_unary"))
        ks.append(kernel(dev, k_grad__wgsl(), "k_grad"))
        ks.append(kernel(dev, k_sum_to__wgsl(), "k_sum_to"))
        ks.append(kernel(dev, k_matmul__wgsl(), "k_matmul"))
        ks.append(kernel(dev, k_log_softmax__wgsl(), "k_log_softmax"))
        ks.append(kernel(dev, k_nll__wgsl(), "k_nll"))
        ks.append(kernel(dev, k_nll_back__wgsl(), "k_nll_back"))
        ks.append(kernel(dev, k_im2col__wgsl(), "k_im2col"))
        ks.append(kernel(dev, k_col2im__wgsl(), "k_col2im"))
        ks.append(kernel(dev, k_permute__wgsl(), "k_permute"))
        ks.append(kernel(dev, k_maxpool__wgsl(), "k_maxpool"))
        ks.append(kernel(dev, k_maxpool_back__wgsl(), "k_maxpool_back"))
        ks.append(kernel(dev, k_adam__wgsl(), "k_adam"))
        ks.append(kernel(dev, k_sgd__wgsl(), "k_sgd"))
        ks.append(kernel(dev, k_gather__wgsl(), "k_gather"))
        ks.append(kernel(dev, k_argmax__wgsl(), "k_argmax"))
        ks.append(kernel(dev, k_matmul_wide__wgsl(), "k_matmul_wide"))
        ks.append(kernel(dev, k_matmul_small__wgsl(), "k_matmul_small"))
        ks.append(kernel(dev, k_sum_parts__wgsl(), "k_sum_parts"))
        # the matrix units where the adapter has them (slots 20 to 23)
        var coop = true
        try:
            ks.append(kernel(dev, k_matmul_coop__wgsl(), "k_matmul_coop"))
            ks.append(kernel(dev, k_matmul_coop_wide__wgsl(), "k_matmul_coop_wide"))
            ks.append(kernel(dev, k_matmul_coop_thin__wgsl(), "k_matmul_coop_thin"))
            ks.append(kernel(dev, k_matmul_coop_small__wgsl(), "k_matmul_coop_small"))
        except GpuError:
            coop = false
            while ks.len() < 24:
                ks.append(kernel(dev, k_matmul__wgsl(), "k_matmul"))
        ks.append(kernel(dev, k_images_bias__wgsl(), "k_images_bias"))
        ks.append(kernel(dev, k_embed__wgsl(), "k_embed"))
        ks.append(kernel(dev, k_embed_back__wgsl(), "k_embed_back"))
        ks.append(kernel(dev, k_softmax_back__wgsl(), "k_softmax_back"))
        ks.append(kernel(dev, k_permute4__wgsl(), "k_permute4"))
        ks.append(kernel(dev, k_layernorm__wgsl(), "k_layernorm"))
        ks.append(kernel(dev, k_layernorm_back__wgsl(), "k_layernorm_back"))
        ks.append(kernel(dev, k_unfold__wgsl(), "k_unfold"))
        ks.append(kernel(dev, k_fold__wgsl(), "k_fold"))
        ks.append(kernel(dev, k_sum_small__wgsl(), "k_sum_small"))
        ks.append(kernel(dev, k_pad_seq__wgsl(), "k_pad_seq"))
        ks.append(kernel(dev, k_bias_act__wgsl(), "k_bias_act"))
        ks.append(kernel(dev, k_bias_act_grad__wgsl(), "k_bias_act_grad"))
        ks.append(kernel(dev, k_softmax__wgsl(), "k_softmax"))
        var b = dev.batch()
        GPU.append(Gpu(move dev, move b, move ks, coop = coop))
    return GPU[0].dev.info()

def on_gpu() -> bool:
    """Has use_gpu() opened the device?

    returns: whether it has.
    """
    return GPU.len() > 0

def run_grid(k: int, args: list[GpuArg], n: int, words: list[uint32]):
    """Record a kernel over n invocations in workgroups of 256 (a grid
    of up to 65535 x 65535): its parameter words are n, the grid's row
    width, then `words`.

    k: the kernel.
    args: its buffers.
    n: the invocations.
    words: the rest of its parameters.
    """
    var groups = max((n + 255) / 256, 1)
    var x = min(groups, 65535)
    var p = [uint32(n), uint32(x * 256)]
    for w in words:
        p.append(w)
    GPU[0].run(k, args, p, x, (groups + x - 1) / x)

def grid_width(n: int) -> int:
    """The row width of run_grid's grid over n invocations (a kernel
    whose scalars are its parameters takes it).

    n: the invocations.
    returns: the invocations of a row of the grid.
    """
    return min(max((n + 255) / 256, 1), 65535) * 256

def run_grid_params(k: int, args: list[GpuArg], n: int, words: list[uint32]):
    """Record a kernel over n invocations in workgroups of 256, as
    run_grid does, its parameter words whole (`k_name__params(...)`).

    k: the kernel.
    args: its buffers.
    n: the invocations.
    words: its parameter words.
    """
    var groups = max((n + 255) / 256, 1)
    var x = min(groups, 65535)
    GPU[0].run(k, args, words, x, (groups + x - 1) / x)

def run_rows(k: int, args: list[GpuArg], rows: int, words: list[uint32]):
    """Record a kernel with one invocation per row, in workgroups of 64.

    k: the kernel.
    args: its buffers.
    rows: the invocations.
    words: its parameters.
    """
    GPU[0].run(k, args, words, max((rows + 63) / 64, 1), 1)

def end_step():
    """Queue the recorded work and return the step's buffers to the pool
    (a training step's last call: the step's GPU tensors are invalid
    after it)."""
    if GPU.len() > 0:
        GPU[0].end_step()
