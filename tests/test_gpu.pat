"""patorch on the GPU against patorch on the CPU: every operation of the
tape, forward and backward, and the optimizers' steps, on the same
inputs (float32 kernels against the CPU's loops and BLAS: 1e-4
relative). Needs a GPU (use_gpu())."""

from std.gpu import GpuError
from patorch.tensor import Tensor, zeros, to_gpu, to_cpu, from_list, mm_t, sum_to, bmm, shape_text, ACT_GELU
from patorch.autograd import Graph, Var, Grads
from patorch.nn import Params, rng, Rng, uniform_tensor, BatchNorm, batch_norm, Embedding, embedding, Conv1d, conv1d, LayerNorm, layer_norm, SelfAttention, self_attention
from patorch.optim import Adam, SGD
from patorch.gpu import use_gpu, end_step, USE_COOP

def close(label: str, got: Tensor, want: Tensor, bad: var list[str]):
    """Compare a GPU result with the CPU's (1e-4 relative, 1e-5 absolute).

    label: the case.
    got: the GPU's (read back).
    want: the CPU's.
    bad: the mismatches, appended.
    """
    var g = to_cpu(got)
    if g.numel() != want.numel():
        bad.append(label + ": " + str(g.numel()) + " elements, CPU " + str(want.numel()))
        return
    for i in range(g.numel()):
        var x = float(g.data[i])
        var y = float(want.data[i])
        if abs(x - y) > 1e-04 * abs(y) + 1e-05:
            bad.append(label + "[" + str(i) + "]: GPU " + str(x) + ", CPU " + str(y))
            return

def inputs() -> list[Tensor]:
    """The inputs of the cases: images, conv filters and bias, a weight
    and bias, a matrix, a positive matrix, labels, a target, a row and a
    column.

    returns: the tensors, on the CPU.
    """
    var r = rng(7)
    var lab = zeros([4])
    for i in range(4):
        lab.data[i] = float32(float(r.randint(5)))
    return [
        uniform_tensor([4, 2, 9, 8], -1.0, 1.0, r),
        uniform_tensor([3, 2, 3, 3], -0.5, 0.5, r),
        uniform_tensor([3], -0.5, 0.5, r),
        uniform_tensor([5, 48], -0.3, 0.3, r),
        uniform_tensor([5], -0.3, 0.3, r),
        uniform_tensor([4, 5], -1.0, 1.0, r),
        uniform_tensor([4, 5], 0.5, 2.0, r),
        lab,
        uniform_tensor([4, 5], -1.0, 1.0, r),
        uniform_tensor([5], -1.0, 1.0, r),
        uniform_tensor([4, 1], 0.5, 1.5, r),
    ]

def forward(g: var Graph, ps: list[Var], ts: list[Tensor]) -> Var:
    """A model touching every operation: conv, ReLU, max pooling,
    flatten, linear, broadcasting arithmetic, the elementwise functions,
    the reductions and the losses.

    g: the tape.
    ps: the parameters' nodes (every input as a parameter).
    ts: the inputs (for the labels).
    returns: the scalar loss.
    """
    var c = g.conv2d(ps[0], ps[1], ps[2], 1, 1)
    var h = g.relu(c)
    var p = g.max_pool2d(h, 2, 2)
    var f = g.flatten(p)
    var z = g.linear(f, ps[3], ps[4])
    var a = g.add(z, ps[9])
    var b = g.sub(a, ps[10])
    var m = g.mul(b, ps[5])
    var d = g.div(m, ps[6])
    var s = g.sigmoid(d)
    var t = g.tanh(z)
    var e = g.exp(g.scale(t, 0.5))
    var l = g.log(ps[6])
    var q = g.square(g.neg(s))
    var mm = g.mm(ps[5], g.reshape(ps[6], [5, 4]))
    var l1 = g.cross_entropy(z, ts[7])
    var l2 = g.mse_loss(g.add(e, l), ps[8])
    var l3 = g.mean(q)
    var l4 = g.sum(g.mul(mm, mm))
    return g.add(g.add(l1, l2), g.add(l3, g.scale(l4, 0.01)))

def test_tape_on_gpu() throws GpuError:
    """Every node's value and every parameter's gradient, GPU against
    CPU.

    throws GpuError: no GPU.
    """
    use_gpu()
    var ts = inputs()
    var bad: list[str] = []
    var gc = Graph()
    var pc: list[Var] = []
    for t in ts:
        pc.append(gc.param(t))
    var lc = forward(gc, pc, ts)
    var grc = gc.backward(lc)
    var gg = Graph()
    var pg: list[Var] = []
    var tg: list[Tensor] = []
    for t in ts:
        tg.append(to_gpu(t, false))
    for t in tg:
        pg.append(gg.param(t))
    var lg = forward(gg, pg, tg)
    var grg = gg.backward(lg)
    for i in range(gc.nodes.len()):
        close(
            "node " + str(i) + " (kind " + str(gc.nodes[i].kind) + ")",
            gg.value(Var(i)),
            gc.value(Var(i)),
            bad,
        )
    for i in range(pc.len()):
        if i != 7:
            close("gradient " + str(i), grg.of(pg[i]), grc.of(pc[i]), bad)
    end_step()
    for b in bad:
        print(b)
    assert bad.len() == 0, str(bad.len()) + " mismatches"

def test_optimizers_on_gpu() throws GpuError:
    """Three Adam, AdamW and SGD (momentum, Nesterov) steps, GPU against
    CPU.

    throws GpuError: no GPU.
    """
    use_gpu()
    var r = rng(3)
    var w0 = uniform_tensor([300], -1.0, 1.0, r)
    var gs: list[Tensor] = []
    for k in range(3):
        gs.append(uniform_tensor([300], -1.0, 1.0, r))
    var bad: list[str] = []
    for which in range(4):
        var cpu = Params()
        cpu.add(w0.clone())
        var dev = Params()
        dev.add(w0.clone())
        dev.to_gpu()
        var a1 = Adam(lr = 0.01)
        var a2 = Adam(lr = 0.01)
        if which == 1:
            a1 = Adam(lr = 0.01, weight_decay = 0.1, decoupled = true)
            a2 = Adam(lr = 0.01, weight_decay = 0.1, decoupled = true)
        var s1 = SGD(lr = 0.1, momentum = 0.9, weight_decay = 0.01, nesterov = which == 3)
        var s2 = SGD(lr = 0.1, momentum = 0.9, weight_decay = 0.01, nesterov = which == 3)
        for k in range(3):
            var g1 = Graph()
            var p1 = cpu.on(g1)
            var g2 = Graph()
            var p2 = dev.on(g2)
            var gr1 = Grads([gs[k].clone()], [true], [[300]])
            var gr2 = Grads([to_gpu(gs[k], false)], [true], [[300]])
            cpu.back(g1)
            dev.back(g2)
            if which >= 2:
                s1.step(cpu, p1, gr1)
                s2.step(dev, p2, gr2)
            else:
                a1.step(cpu, p1, gr1)
                a2.step(dev, p2, gr2)
            end_step()
        close("optimizer " + str(which), dev.ts[0], cpu.ts[0], bad)
    for b in bad:
        print(b)
    assert bad.len() == 0, str(bad.len()) + " mismatches"

def test_matmul_kernels_on_gpu() throws GpuError:
    """Matrix products through each of the GPU's kernels (64 x 64 blocks,
    32 x 128 for few rows, 16 x 32 for a small product; on the matrix
    units where the device has them, 64 x 64, 32 x 128 and 16 x 256, and
    without them; on the matrix units, blocks inside the product loading
    their fragments directly when k is a multiple of 8, the edges through
    workgroup memory), split along a long k (the layers summed by either
    kernel), each operand transposed or not, GPU against CPU. The entries
    are positive: long sums without cancellation, so the 1e-4 tolerance
    holds whatever the order.

    throws GpuError: no GPU.
    """
    use_gpu()
    var r = rng(11)
    # m, n, k
    var shapes = [
        [70, 90, 50],
        [20, 300, 40],
        [10, 30, 3000],
        [32, 400, 4096],
        [100, 70, 2500],
        [12, 600, 70],
        [16, 1000, 3000],
        [130, 200, 4096],
        [256, 192, 64],
    ]
    var bad: list[str] = []
    for units in range(2):
        USE_COOP[0] = units == 0
        for sh in shapes:
            var m = sh[0]
            var n = sh[1]
            var k = sh[2]
            for flags in range(4):
                var ta = flags % 2 == 1
                var tb = flags / 2 == 1
                var a = uniform_tensor([k, m] if ta else [m, k], 0.5, 1.0, r)
                var b = uniform_tensor([n, k] if tb else [k, n], 0.5, 1.0, r)
                var want = mm_t(a, b, ta, tb)
                var got = mm_t(to_gpu(a, false), to_gpu(b, false), ta, tb)
                close(
                    "mm " + str(sh) + " ta " + str(ta) + " tb " + str(tb) + " units " + str(units == 0),
                    got,
                    want,
                    bad,
                )
                end_step()
    USE_COOP[0] = true
    for b in bad:
        print(b)
    assert bad.len() == 0, str(bad.len()) + " mismatches"

def test_convolution_and_pooling_on_gpu() throws GpuError:
    """Convolutions and max pooling over strides, paddings and windows
    (windows tiling the image, overlapping, and leaving a margin): the
    value and every gradient of sum((pool(conv(x)))^2), GPU against CPU.

    throws GpuError: no GPU.
    """
    use_gpu()
    var r = rng(5)
    # input H, W, conv stride, padding, pool window, pool stride
    var cases = [[8, 8, 1, 0, 3, 3], [11, 9, 2, 1, 3, 2], [10, 10, 1, 2, 2, 2], [9, 12, 1, 1, 2, 2]]
    var bad: list[str] = []
    for cs in cases:
        var x = uniform_tensor([3, 2, cs[0], cs[1]], -1.0, 1.0, r)
        var w = uniform_tensor([4, 2, 3, 3], -0.5, 0.5, r)
        var b = uniform_tensor([4], -0.5, 0.5, r)
        var ts = [x, w, b]
        var grads: list[list[Tensor]] = []
        var losses: list[Tensor] = []
        for dev in range(2):
            var g = Graph()
            var ps: list[Var] = []
            for t in ts:
                ps.append(g.param(to_gpu(t, false) if dev == 1 else t))
            var c = g.conv2d(ps[0], ps[1], ps[2], cs[2], cs[3])
            var p = g.max_pool2d(c, cs[4], cs[5])
            var loss = g.sum(g.mul(p, p))
            var gr = g.backward(loss)
            losses.append(to_cpu(g.value(loss)))
            grads.append([to_cpu(gr.of(ps[0])), to_cpu(gr.of(ps[1])), to_cpu(gr.of(ps[2]))])
            end_step()
        var label = "case " + str(cs)
        close(label + " loss", losses[1], losses[0], bad)
        for i in range(3):
            close(label + " gradient " + str(i), grads[1][i], grads[0][i], bad)
    for b in bad:
        print(b)
    assert bad.len() == 0, str(bad.len()) + " mismatches"

def test_large_sums_on_gpu() throws GpuError:
    """Broadcast sums over many terms (several workgroups per output,
    their partial sums summed): a convolution's bias gradient, a full
    sum, the column and row sums of a long matrix, GPU against CPU.

    throws GpuError: no GPU.
    """
    use_gpu()
    var r = rng(9)
    var cases = [
        [[64, 16, 30, 30], [16, 1, 1]],
        [[200000], [1]],
        [[40000, 3], [3]],
        [[3, 40000], [3, 1]],
        [[2, 5, 9000], [5, 1]],
    ]
    var bad: list[str] = []
    for c in cases:
        var x = uniform_tensor(c[0], 0.5, 1.0, r)
        close("sum " + str(c), sum_to(to_gpu(x, false), c[1]), sum_to(x, c[1]), bad)
        end_step()
    for b in bad:
        print(b)
    assert bad.len() == 0, str(bad.len()) + " mismatches"

def test_normalization_and_embedding_on_gpu() throws GpuError:
    """BatchNorm (training and evaluation, on N x C and on images: output,
    gradients, running statistics) and an embedding (300 lookups with
    repeats into 50 rows of 70: output and the table's gradient), GPU
    against CPU.

    throws GpuError: no GPU.
    """
    use_gpu()
    var r = rng(13)
    var bad: list[str] = []
    for sh in [[64, 20], [8, 6, 9, 7]]:
        for train in [true, false]:
            var x = uniform_tensor(sh, -2.0, 2.0, r)
            var w = uniform_tensor(sh, -1.0, 1.0, r)
            var ys: list[Tensor] = []
            var gx: list[Tensor] = []
            var gg: list[Tensor] = []
            var st: list[Tensor] = []
            for dev in range(2):
                var params = Params()
                var bn = batch_norm(params, sh[1])
                if dev == 1:
                    params.to_gpu()
                    bn.to_gpu()
                var g = Graph()
                var ps = params.on(g)
                var vx = g.param(to_gpu(x, false) if dev == 1 else x)
                var y = bn.forward(g, ps, vx, train)
                var loss = g.sum(g.mul(y, g.input(to_gpu(w, false) if dev == 1 else w)))
                var gr = g.backward(loss)
                ys.append(to_cpu(g.value(y)))
                gx.append(to_cpu(gr.of(vx)))
                gg.append(to_cpu(gr.of(ps[bn.gamma])))
                st.append(to_cpu(bn.stats[1]))
                params.back(g)
                end_step()
            var label = "batch norm " + str(sh) + " train " + str(train)
            close(label + " y", ys[1], ys[0], bad)
            close(label + " gx", gx[1], gx[0], bad)
            close(label + " ggamma", gg[1], gg[0], bad)
            close(label + " running var", st[1], st[0], bad)
    var idx = zeros([3, 100])
    for i in range(300):
        idx.data[i] = float32(float(r.randint(50)))
    # padding positions (negative: zero vectors, no gradient)
    for i in range(0, 300, 37):
        idx.data[i] = float32(-1.0)
    var wr = uniform_tensor([3, 100, 70], -1.0, 1.0, r)
    var es: list[Tensor] = []
    var eg: list[Tensor] = []
    for dev in range(2):
        var params = Params()
        var e = embedding(params, 50, 70, r)
        if dev == 1:
            params.ts[0] = to_gpu(es[0], true)
        else:
            es.append(params.ts[0].clone())
        var g = Graph()
        var ps = params.on(g)
        var y = e.forward(g, ps, to_gpu(idx, false) if dev == 1 else idx)
        var loss = g.sum(g.mul(y, g.input(to_gpu(wr, false) if dev == 1 else wr)))
        var gr = g.backward(loss)
        es.append(to_cpu(g.value(y)))
        eg.append(to_cpu(gr.of(ps[e.w])))
        params.back(g)
        end_step()
    close("embedding y", es[2], es[1], bad)
    close("embedding gw", eg[1], eg[0], bad)
    for b in bad:
        print(b)
    assert bad.len() == 0, str(bad.len()) + " mismatches"

def seq_forward(
    g: var Graph,
    ps: list[Var],
    att: SelfAttention,
    convs: list[Conv1d],
    ln: LayerNorm,
    x: Var,
) -> Var:
    """The sequence model's operations on one tape: Conv1d (three strides
    and paddings; the first with GELU fused), GELU, LayerNorm, self-attention, softmax, batched
    products (each operand transposed or not), permute and a partial sum.

    g: the tape.
    ps: the store's nodes.
    att: the attention layer (width 16, 4 heads).
    convs: the convolutions (16 to 16 channels).
    ln: the layer normalization (16).
    x: the input (3 x 40 x 16).
    returns: the scalar loss.
    """
    var h = convs[0].forward_act(g, ps, x, ACT_GELU)
    var h2 = g.gelu(convs[1].forward(g, ps, h))
    var h3 = convs[2].forward(g, ps, h2)
    var n = ln.forward(g, ps, h3)
    var a = g.add(h3, att.forward(g, ps, n))
    var s = g.sum_to(a, [3, 1, 16])
    var b1 = g.bmm(a, a, false, true)
    var b2 = g.bmm(a, a, true, false)
    var ll = g.shape(a)[1]
    var at = g.reshape(g.permute(g.reshape(a, [3, 1, ll, 16]), [0, 1, 3, 2]), [3, 16, ll])
    var b3 = g.bmm(at, a, false, false)
    var b4 = g.bmm(b1, a, true, false)
    var p = g.softmax(b1)
    var l1 = g.mean(g.square(s))
    var l2 = g.scale(g.sum(g.mul(p, b1)), 0.01)
    var l3 = g.scale(g.mean(g.square(b2)), 0.01)
    var l4 = g.scale(g.mean(g.square(g.reshape(b3, [3, 16, 16]))), 0.01)
    var l5 = g.scale(g.mean(g.square(b4)), 0.001)
    return g.add(g.add(g.add(l1, l2), g.add(l3, l4)), l5)

def test_sequence_tape_on_gpu() throws GpuError:
    """The sequence model's operations, every node's value and every
    parameter's gradient, GPU against CPU (with and without the matrix
    units).

    throws GpuError: no GPU.
    """
    use_gpu()
    var bad: list[str] = []
    for units in range(2):
        USE_COOP[0] = units == 0
        var r = rng(21)
        var params = Params()
        var convs = [
            conv1d(params, 16, 16, 5, 1, 2, r),
            conv1d(params, 16, 16, 4, 2, 1, r),
            conv1d(params, 16, 16, 3, 3, 0, r),
        ]
        var ln = layer_norm(params, 16)
        var att = self_attention(params, 16, 4, r)
        var x = uniform_tensor([3, 40, 16], -1.0, 1.0, r)
        var dev = Params()
        for t in params.ts:
            dev.add(t.clone())
        dev.to_gpu()
        var gc = Graph()
        var pc = params.on(gc)
        var xc = gc.param(x.clone())
        var lc = seq_forward(gc, pc, att, convs, ln, xc)
        var grc = gc.backward(lc)
        var gg = Graph()
        var pg = dev.on(gg)
        var xg = gg.param(to_gpu(x, false))
        var lg = seq_forward(gg, pg, att, convs, ln, xg)
        var grg = gg.backward(lg)
        for i in range(gc.nodes.len()):
            close(
                "units " + str(units) + " node " + str(i) + " (kind " + str(gc.nodes[i].kind) + ")",
                gg.value(Var(i)),
                gc.value(Var(i)),
                bad,
            )
        for i in range(pc.len()):
            close("units " + str(units) + " gradient " + str(i), grg.of(pg[i]), grc.of(pc[i]), bad)
        close("units " + str(units) + " input gradient", grg.of(xg), grc.of(xc), bad)
        params.back(gc)
        dev.back(gg)
        end_step()
    USE_COOP[0] = true
    for b in bad:
        print(b)
    assert bad.len() == 0, str(bad.len()) + " mismatches"

def test_batched_products_on_gpu() throws GpuError:
    """Batched products through each kernel's shapes (attention's: many
    small matrices; and larger ones), each operand transposed or not, with
    and without the matrix units, GPU against CPU (positive entries, as
    test_matmul_kernels_on_gpu).

    throws GpuError: no GPU.
    """
    use_gpu()
    var r = rng(5)
    # batch, m, n, k
    var shapes = [
        [64, 32, 32, 16],
        [16, 125, 125, 32],
        [8, 70, 16, 125],
        [5, 12, 300, 40],
        [3, 100, 90, 300],
    ]
    var bad: list[str] = []
    for units in range(2):
        USE_COOP[0] = units == 0
        for sh in shapes:
            for flags in range(4):
                var ta = flags / 2 == 1
                var tb = flags % 2 == 1
                var a = uniform_tensor(
                    [sh[0], sh[3], sh[1]] if ta else [sh[0], sh[1], sh[3]],
                    0.0,
                    1.0,
                    r,
                )
                var b = uniform_tensor(
                    [sh[0], sh[2], sh[3]] if tb else [sh[0], sh[3], sh[2]],
                    0.0,
                    1.0,
                    r,
                )
                var want = bmm(a, b, ta, tb)
                var got = bmm(to_gpu(a, false), to_gpu(b, false), ta, tb)
                close(
                    "bmm " + shape_text(sh) + " " + str(flags) + " units " + str(units),
                    got,
                    want,
                    bad,
                )
                end_step()
    USE_COOP[0] = true
    for b in bad:
        print(b)
    assert bad.len() == 0, str(bad.len()) + " mismatches"

def test_short_sums_on_gpu() throws GpuError:
    """Sums of few terms into many outputs (an invocation per output: a
    mean over a sequence's positions, over channels, over a leading
    dimension), GPU against CPU.

    throws GpuError: no GPU.
    """
    use_gpu()
    var r = rng(9)
    var bad: list[str] = []
    var cases = [
        [[64, 40, 32], [64, 1, 32]],
        [[8, 128, 3], [8, 128, 1]],
        [[5, 30, 70], [30, 70]],
        [[2, 3, 40, 50], [2, 1, 40, 50]],
    ]
    for c in cases:
        var t = uniform_tensor(c[0], -1.0, 1.0, r)
        close(
            "sum " + shape_text(c[0]) + " to " + shape_text(c[1]),
            sum_to(to_gpu(t, false), c[1]),
            sum_to(t, c[1]),
            bad,
        )
        end_step()
    for b in bad:
        print(b)
    assert bad.len() == 0, str(bad.len()) + " mismatches"
